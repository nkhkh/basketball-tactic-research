"""Separate final A/B joint fits. Default CLI only describes; never opens Testing."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.models.activity_finetuning import load_trainable_encoder, improved
from src.models.temporal_team_language import TemporalTeamProjector
from src.models.language_v2 import load_frozen_v2_language
from src.models.activity_final_abc import features as model_features, head_for, projected_features
from src.evaluation.embedding_probe import score
from src.training.activity_temporal_team_finetuning import cpu_state, atomic_save
from src.training.activity_no_alignment import training_scaling
from src.training.final_abc_common import (config, locations, read, write, write_once, process_lock,
    verify_preparation, check_deadline, verify_hashes)


def head_penalty(head, coefficient):
    return coefficient * sum(layer.weight.square().sum() for layer in head.modules() if isinstance(layer, nn.Linear)) / 2


def execution_artifact_hashes(method_out, initial_cache):
    return {key: file_hash(path) for key, path in (
        ('protocol_sha256', method_out / 'execution_protocol.json'),
        ('runtime_source_hashes_sha256', method_out / 'runtime_source_hashes.json'),
        ('preflight_sha256', method_out / 'preflight.json'),
        ('initial_features_sha256', initial_cache))}


def verify_permutation_parity(reference, permuted, projected_reference, projected_permuted, uses_qwen):
    torch.testing.assert_close(projected_permuted, projected_reference, atol=1e-4, rtol=1e-4)
    feature_tolerance = 2e-3 if uses_qwen else 1e-4
    torch.testing.assert_close(permuted, reference, atol=feature_tolerance, rtol=feature_tolerance)
    return {'projected_atol_rtol': 1e-4, 'feature_atol_rtol': feature_tolerance,
            'maximum_projected_delta': float((projected_permuted - projected_reference).abs().max()),
            'maximum_feature_delta': float((permuted - reference).abs().max())}


def validate_recovery(state, count, cfg):
    position, epoch, updates = (state[key] for key in ('position', 'epoch', 'updates'))
    per_epoch = math.ceil(count / cfg['batch_size'])
    assert 1 <= epoch <= cfg['max_epochs'] + 1
    assert 0 <= position <= count
    assert position == count or position % cfg['batch_size'] == 0
    assert updates == (epoch - 1) * per_epoch + math.ceil(position / cfg['batch_size'])
    if state['order'] is None:
        assert position == 0
    else:
        assert sorted(state['order'].tolist()) == list(range(count))
    assert all(int(value['step']) == updates for value in state['optimizer_state']['state'].values())
    if updates:
        assert state['optimizer_state']['state']


def feasibility_gate(root, preflight, specs):
    method = next(iter(preflight['methods'].values()))
    maximum_updates = sum(math.ceil(spec['Training_count'] / 8) * spec['max_epochs'] for spec in specs)
    estimate = (maximum_updates * (8 / preflight['common_microbatch']) * max(method['repeat_microbatch_FB_seconds'])
                + len(specs) * 30 * 23 * method['Validation_batch8_seconds']) * 1.4 + 900
    suite, _, _ = locations(root)
    record = {'projected_maximum_fit_seconds': estimate, 'estimate_not_guarantee': True}
    if (suite / 'deadline.json').exists():
        available = read(suite / 'deadline.json')['stop_work_unix'] - time.time()
        record.update(available_seconds=available, passed=estimate < available)
        if not record['passed']:
            write(suite / 'classification_feasibility.json', record)
            raise RuntimeError('Maximum-epoch fitting estimate exceeds deadline; no new optimizer launched')
    write(suite / 'classification_feasibility.json', record)


def run(root, method, train=False, resume=False, preflight_only=False):
    root = Path(root)
    cfg = config(root)
    if method not in cfg['methods']:
        raise ValueError(method)
    if resume and not train:
        raise ValueError('Resume requires explicit train')
    if not train and not preflight_only:
        return {'mode': 'describe_only', 'method': method, 'fits': 6, 'Testing_opened': False}
    suite, out, saved = locations(root)
    with process_lock(out):
        return _run(root, method, resume, preflight_only)


def _run(root, requested_method, resume, preflight_only):
    cfg = config(root)
    suite, out, saved = locations(root)
    verify_preparation(root)
    check_deadline(root)
    method_out = out / requested_method
    method_out.mkdir(parents=True, exist_ok=True)
    saved.mkdir(parents=True, exist_ok=True)
    if (method_out / 'complete.json').exists():
        raise FileExistsError('Method complete; do not retrain')
    if (method_out / 'execution_lock.json').exists() and not resume:
        raise FileExistsError('Partial execution requires --resume')
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS required; do not silently change device or precision')
    torch.set_num_threads(2)
    started = time.perf_counter()
    prep = read(out / 'preparation.json')
    data = torch.load(root / prep['data_cache'], map_location='cpu', weights_only=True)
    inputs, labels, rows = data['inputs'], data['labels'], data['rows']
    assert len(inputs['Training']) == 565 and len(inputs['Validation']) == 184
    subsets = {row['key']: row for row in read(out / 'subsets.json')}
    schedule = [spec for spec in read(out / 'schedule.json') if spec['method'] == requested_method]
    assert len(schedule) == 6
    alignment_path = cfg['alignment_path'] if requested_method == 'ordered_noqwen' else cfg['shuffled_alignment_path']
    hashes = read(suite / 'source_hashes.json')
    hashes = {**hashes, alignment_path: file_hash(root / alignment_path)}
    if requested_method == 'shuffled_qwen':
        alignment_complete = read(root / 'outputs/alignment/alignment-final-shuffled-pairing-2026-11-14/B/complete.json')
        assert alignment_complete['checkpoint_sha256'] == hashes[alignment_path]
        assert alignment_complete['updates'] == 2000
    write_once(method_out / 'runtime_source_hashes.json', hashes)
    tokenizer = llm = None
    versions = []
    if requested_method == 'shuffled_qwen':
        tokenizer, llm, language = load_frozen_v2_language(root, 'mps')
        assert language['revision'] == '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
        versions = [parameter._version for parameter in llm.parameters()]
    source_mlp = torch.load(root / alignment_path, map_location='cpu', weights_only=True)['projector_state']
    previous = read(root / 'configs/activity_temporal_team_finetuning.json')
    interface = {**read(root / 'configs/activity_v1.json'), **previous['temporal_interface']}
    assert interface['classes'] == ['picks', 'handoffs']
    width = 18432 if requested_method == 'ordered_noqwen' else 6144
    write_once(method_out / 'execution_protocol.json', {'design_config': cfg, 'interface': interface,
        'method': requested_method, 'readout_width': width, 'Testing': 'separate, all twelve selections first'})

    def check_frozen(hash_check=False):
        if llm is not None:
            assert versions == [parameter._version for parameter in llm.parameters()]
            assert not llm.training and all(not parameter.requires_grad and parameter.grad is None for parameter in llm.parameters())
        if hash_check:
            verify_hashes(root, hashes)
            verify_preparation(root)

    def models(method, seed):
        encoder = load_trainable_encoder(root / cfg['encoder_path'], 'mps')
        projector = TemporalTeamProjector(2048, input_dim=96, hidden_dim=512).to('mps')
        projector.load_state_dict(source_mlp)
        return encoder, projector, head_for(method, seed).to('mps'), 'mps'

    def feature(method, encoder, projector, observed):
        return model_features(method, encoder, projector, llm, tokenizer, observed, interface)
    initial_cache=saved/f'initial_features_{requested_method}.pt'
    if initial_cache.exists():
        initial=torch.load(initial_cache,map_location='cpu',weights_only=True)
        assert initial['runtime_source_hashes']==hashes
        preflight=json.loads((method_out/'preflight.json').read_text())
    else:
        initial={'runtime_source_hashes':hashes};preflight={'status':'passed','optimizer_steps':0,'methods':{}}
        for method in [requested_method]:
            encoder,projector,head,device=models(method,42)
            modules={'encoder':encoder,'head':head}
            if projector is not None:modules['projector']=projector
            originals={component:cpu_state(value) for component,value in modules.items()}
            for module in modules.values():module.eval()
            with torch.no_grad():
                full=torch.cat([feature(method,encoder,projector,selected_inputs.to(device)).cpu() for selected_inputs in inputs['Training'].split(8)])
                single=feature(method,encoder,projector,inputs['Training'][:1].to(device)).cpu()
            torch.testing.assert_close(single,full[:1],atol=2e-3,rtol=2e-3)
            with torch.no_grad():
                permutation = [1, 2, 3, 4, 0, 6, 7, 8, 9, 5, 10]
                permutation_reference = feature(method,encoder,projector,inputs['Training'][:4].to(device)).cpu()
                permuted = feature(method,encoder,projector,inputs['Training'][:4,:,permutation].to(device)).cpu()
                projected_reference = projected_features(encoder,projector,inputs['Training'][:4].to(device)).cpu()
                projected_permuted = projected_features(encoder,projector,inputs['Training'][:4,:,permutation].to(device)).cpu()
            permutation_check = verify_permutation_parity(permutation_reference,permuted,projected_reference,projected_permuted,method=='shuffled_qwen')
            initial[method]=full
            ids=torch.tensor(subsets['seed42-pct025']['indices']);mean,std=training_scaling(full[ids])
            micro=cfg['microbatch'];torch.manual_seed(42)
            projected_output={}
            def retain_projected(module,args,output):
                if output.requires_grad:output.retain_grad();projected_output['value']=output
            handle=projector.register_forward_hook(retain_projected)
            while True:
                try:
                    for module in modules.values():module.train();module.zero_grad(set_to_none=True)
                    tick=time.perf_counter();chosen=ids[:micro]
                    current=feature(method,encoder,projector,inputs['Training'][chosen].to(device))
                    assert current.shape==(len(chosen),width)
                    current.retain_grad()
                    logits=head((current-mean.to(device))/std.to(device))
                    nn.functional.cross_entropy(logits,labels['Training'][chosen].to(device)).backward()
                    torch.mps.synchronize()
                    elapsed=time.perf_counter()-tick
                    output_gradients=current.grad.reshape(len(chosen),width//2048,2048).norm(dim=(0,2)).detach().cpu().tolist()
                    assert all(value>0 and math.isfinite(value) for value in output_gradients)
                    norms={component:{sample_count:float(parameter.grad.norm()) if parameter.grad is not None else None for sample_count,parameter in module.named_parameters()} for component,module in modules.items()}
                    assert all(value is not None and value>0 and math.isfinite(value) for values in norms.values() for value in values.values())
                    break
                except RuntimeError as error:
                    if 'out of memory' not in str(error).lower() or micro==1:raise
                    micro=cfg['preflight_fallback_microbatch'];torch.mps.empty_cache()
            vector_gradients=projected_output['value'].grad.norm(dim=(0,2)).detach().cpu().tolist()
            assert all(value>0 and math.isfinite(value) for value in vector_gradients)
            handle.remove();projected_output.clear()
            for key,module in modules.items():assert all(torch.equal(value,originals[key][component]) for component,value in cpu_state(module).items())
            repeat_times=[]
            for repeat in range(3):
                for module in modules.values():module.train();module.zero_grad(set_to_none=True)
                torch.mps.synchronize();tick=time.perf_counter()
                fv=feature(method,encoder,projector,inputs['Training'][ids[:micro]].to(device))
                loss=nn.functional.cross_entropy(head((fv-mean.to(device))/std.to(device)),labels['Training'][ids[:micro]].to(device));loss.backward();torch.mps.synchronize()
                repeat_times.append(time.perf_counter()-tick)
            for module in modules.values():module.eval();module.zero_grad(set_to_none=True)
            with torch.no_grad():
                torch.mps.synchronize();tick=time.perf_counter()
                feature(method,encoder,projector,inputs['Validation'][:8].to(device));torch.mps.synchronize()
                validation_batch_seconds=time.perf_counter()-tick
            del fv,loss
            preflight['methods'][method]={'trainable_parameters':{component:sum(parameter.numel() for parameter in module.parameters()) for component,module in modules.items()},'Qwen_used_in_forward':method=='shuffled_qwen','Qwen_parameters':sum(parameter.numel() for parameter in llm.parameters()) if method=='shuffled_qwen' else 0,'nine_input_gradient_norms':vector_gradients,'repeat_microbatch_FB_seconds':repeat_times,'Validation_batch8_seconds':validation_batch_seconds,'microbatch':micro,'gradient_norms':norms,'readout_group_gradient_norms':output_gradients,'unchanged_parameters':True,
                'within_team_permutation_max_feature_delta':float((permuted-permutation_reference).abs().max()),
                'within_team_permutation_check':permutation_check,
                'initial_batch_vs_single_max_delta':float((single-full[:1]).abs().max()),
                'sample_microbatch_forward_backward_seconds':elapsed,'microbatch_examples':len(chosen),
                'driver_allocation_sample_bytes':torch.mps.driver_allocated_memory()}
            print('FINAL_ABC_JOINT_PREFLIGHT',method,'microbatch',micro,'seconds',elapsed,flush=True)
            for key,module in modules.items():assert all(torch.equal(value,originals[key][component]) for component,value in cpu_state(module).items())
            del encoder,projector,head,modules,logits,current,full,single
            torch.mps.empty_cache();check_frozen()
        preflight['common_microbatch']=min(value['microbatch'] for value in preflight['methods'].values())
        atomic_save(initial_cache,initial);write(method_out/'preflight.json',preflight)
    assert preflight['status']=='passed';micro=preflight['common_microbatch']
    if preflight_only:
        print('PREFLIGHT_COMPLETE_NO_OPTIMIZER',flush=True);return
    check_frozen(True)
    if not (method_out/'execution_lock.json').exists():
        feasibility_gate(root,preflight,schedule)
        write(method_out/'execution_lock.json',{'status':'LOCKED_BEFORE_OPTIMIZER',
            **execution_artifact_hashes(method_out, initial_cache),
            'common_microbatch':micro,'planned_fits':6,'Testing_after_all_fits':True})
    lock=json.loads((method_out/'execution_lock.json').read_text())
    for key, expected in execution_artifact_hashes(method_out, initial_cache).items():assert expected==lock[key]
    active_fit=None
    try:
        for spec in schedule:
            fit_id=spec['fit_id'];active_fit=fit_id;fo=out/'fits'/fit_id;fs=saved/'fits'/fit_id
            fo.mkdir(parents=True,exist_ok=True);fs.mkdir(parents=True,exist_ok=True)
            if (fo/'results.json').exists():
                fit_result=json.loads((fo/'results.json').read_text());assert file_hash(fs/'best.pt')==fit_result['best_checkpoint_sha256'];continue
            method=spec['method'];seed=spec['seed'];subset=subsets[spec['subset_key']];ids=torch.tensor(subset['indices'])
            selected_inputs=inputs['Training'][ids];selected_labels=labels['Training'][ids];sample_count=len(ids)
            mean,std=training_scaling(initial[method][ids]);weights=sample_count/(2*torch.bincount(selected_labels,minlength=2).float())
            encoder,projector,head,device=models(method,seed)
            modules={'encoder':encoder,'head':head}
            if projector is not None:modules['projector']=projector
            originals={component:cpu_state(value) for component,value in modules.items()}
            rates={'encoder':cfg['encoder_lr'],'projector':cfg['projector_lr'],'head':cfg['head_lr']}
            optimizer=torch.optim.Adam([{'params':module.parameters(),'lr':rates[component]} for component,module in modules.items()],foreach=False)
            rng=torch.Generator().manual_seed(seed);torch.manual_seed(seed)
            epoch=1;position=0;order=None;updates=0;online=0.;batches=0;history=[];best=None;best_epoch=None;meaningful=-1.;bad=0;first=None
            feature_mean,feature_std,device_class_weights=mean.to(device),std.to(device),weights.to(device)
            def checkpoint(path):
                st={'encoder_state':cpu_state(encoder),'head_state':cpu_state(head),
                    'projector_state':cpu_state(projector) if projector is not None else None,
                    'optimizer_state':optimizer.state_dict(),'mean':mean,'std':std,'class_weights':weights,'indices':ids,
                    'epoch':epoch,'position':position,'order':order,'updates':updates,'online':online,'batches':batches,
                    'best':best,'best_epoch':best_epoch,'meaningful':meaningful,'bad':bad,'history':history,'first_gradients':first,
                    'shuffle_state':rng.get_state(),'cpu_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state(),
                    'fit_spec':spec,'runtime_source_hashes':hashes,'execution_protocol_sha256':lock['protocol_sha256']}
                atomic_save(path,st)
            last=fs/'last.pt'
            if last.exists():
                if not resume:raise FileExistsError('Partial fit needs --resume')
                st=torch.load(last,map_location='cpu',weights_only=True);assert st['runtime_source_hashes']==hashes and st['fit_spec']==spec
                assert torch.equal(st['indices'],ids) and torch.equal(st['mean'],mean) and torch.equal(st['std'],std)
                validate_recovery(st, sample_count, cfg)
                assert st['execution_protocol_sha256']==lock['protocol_sha256']
                for key,module in modules.items():module.load_state_dict(st[key+'_state'])
                optimizer.load_state_dict(st['optimizer_state']);rng.set_state(st['shuffle_state']);torch.set_rng_state(st['cpu_rng']);torch.mps.set_rng_state(st['mps_rng'])
                epoch,position,order,updates,online,batches=[st[component] for component in ('epoch','position','order','updates','online','batches')]
                best,best_epoch,meaningful,bad,history,first=[st[component] for component in ('best','best_epoch','meaningful','bad','history','first_gradients')]
            else:
                checkpoint(fs/'initial.pt');checkpoint(last)
            @torch.no_grad()
            def evaluate(array,truth,selections):
                for module in modules.values():module.eval()
                feats=[];values=[]
                for chunk in array.split(8):
                    check_deadline(root)
                    batch_features=feature(method,encoder,projector,chunk.to(device));feats.append(batch_features.cpu());values.append(head((batch_features-feature_mean)/feature_std).cpu())
                features=torch.cat(feats);logits=torch.cat(values);pred=logits.argmax(1);metric=score(truth,pred)
                metric['weighted_cross_entropy']=float(nn.functional.cross_entropy(logits,truth,weight=weights,reduction='sum')/weights[truth].sum())
                metric['by_game']={game:score(truth[mask],pred[mask]) for game in sorted({fit_result['game_id'] for fit_result in selections})
                                   for mask in [torch.tensor([fit_result['game_id']==game for fit_result in selections])]}
                return metric,{'features':features,'logits':logits,'predictions':pred,'labels':truth,'rows':selections}
            write(out/'live.json',{'status':'training','fit_id':fit_id,'method':method,'seed':seed,'Training_count':sample_count,'epoch':epoch,'updates':updates,'completed_fits':sum((out/'fits'/batch_features['fit_id']/'results.json').exists() for batch_features in schedule),'planned_fits':6})
            print('FINAL_ABC_JOINT_FIT_START',fit_id,sample_count,flush=True)
            while epoch<=cfg['max_epochs'] and bad<cfg['patience']:
                for module in modules.values():module.train()
                if order is None:order=torch.randperm(sample_count,generator=rng);position=0;online=0.;batches=0
                while position<sample_count:
                    check_deadline(root)
                    chosen=order[position:position+cfg['batch_size']];den=weights[selected_labels[chosen]].sum().to(device)
                    optimizer.zero_grad(set_to_none=True);objective=0.
                    for offset in range(0,len(chosen),micro):
                        selected=chosen[offset:offset+micro]
                        logits=head((feature(method,encoder,projector,selected_inputs[selected].to(device))-feature_mean)/feature_std)
                        loss=nn.functional.cross_entropy(logits,selected_labels[selected].to(device),weight=device_class_weights,reduction='sum')/den
                        assert torch.isfinite(loss);loss.backward();objective+=float(loss.detach())
                    penalty=head_penalty(head,cfg['head_l2']);penalty.backward();objective+=float(penalty.detach())
                    for module in modules.values():assert torch.isfinite(torch.nn.utils.clip_grad_norm_(module.parameters(),cfg['clip_each_component'],foreach=False))
                    if first is None:
                        first={component:{name:float(parameter.grad.norm()) if parameter.grad is not None else None for name,parameter in module.named_parameters()} for component,module in modules.items()}
                        assert all(value is not None and value>0 and math.isfinite(value) for values in first.values() for value in values.values())
                    optimizer.step();updates+=1;position+=len(chosen);online+=objective;batches+=1
                    if updates%cfg['recovery_every_updates']==0:
                        checkpoint(last);check_frozen()
                        write(out/'live.json',{'status':'training','fit_id':fit_id,'method':method,'seed':seed,'Training_count':sample_count,
                            'epoch':epoch,'updates':updates,'completed_fits':sum((out/'fits'/batch_features['fit_id']/'results.json').exists() for batch_features in schedule),
                            'planned_fits':6,'elapsed_seconds':time.perf_counter()-started})
                        print('FINAL_ABC_JOINT_UPDATE',fit_id,epoch,updates,flush=True)
                metric,_=evaluate(inputs['Validation'],labels['Validation'],rows['Validation']);check_frozen()
                if improved(metric,best):best=metric;best_epoch=epoch;checkpoint(fs/'best.pt')
                if metric['balanced_accuracy']>meaningful+cfg['meaningful_BACC_delta']:meaningful=metric['balanced_accuracy'];bad=0
                else:bad+=1
                history.append({'epoch':epoch,'updates':updates,'training_online_objective':online/batches,'Validation':metric,'best_epoch':best_epoch,'patience_used':bad})
                write(fo/'history.json',history);print('FINAL_ABC_JOINT_EPOCH',fit_id,epoch,'BACC',metric['balanced_accuracy'],'best',best_epoch,'patience',bad,flush=True)
                epoch+=1;position=0;order=None;checkpoint(last)
            selected=torch.load(fs/'best.pt',map_location='cpu',weights_only=True)
            for key,module in modules.items():module.load_state_dict(selected[key+'_state'])
            evaluations={};metrics={}
            for part,array,truth,selections in [('Training_selected',selected_inputs,selected_labels,[rows['Training'][index] for index in ids.tolist()]),
                                               ('Validation',inputs['Validation'],labels['Validation'],rows['Validation'])]:
                metrics[part],evaluations[part]=evaluate(array,truth,selections)
            for key,value in selected['best'].items():
                if key=='weighted_cross_entropy':assert abs(metrics['Validation'][key]-value)<1e-5
                else:assert metrics['Validation'][key]==value
            changes={component:{parameter:float((value-originals[component][parameter]).norm()) for parameter,value in cpu_state(module).items() if value.is_floating_point()} for component,module in modules.items()}
            for component,module in modules.items():assert all(changes[component][parameter]>0 for parameter,_ in module.named_parameters())
            check_frozen(True)
            atomic_save(fs/'evaluation.pt',{'data':evaluations,'mean':mean,'std':std,'head_state':cpu_state(head),'fit_spec':spec})
            fit_result={'status':'complete','fit_spec':spec,'subset':subset,'selected_epoch':selected['epoch'],'stopped_epoch':history[-1]['epoch'],
                'updates':updates,'selected_updates':selected['updates'],'metrics':metrics,'history':history,
                'first_gradients':first,'parameter_changes':changes,'all_originals_preserved':True,'Qwen_frozen':True,
                'best_checkpoint':str((fs/'best.pt').relative_to(root)),'best_checkpoint_sha256':file_hash(fs/'best.pt'),
                'evaluation':str((fs/'evaluation.pt').relative_to(root)),'evaluation_sha256':file_hash(fs/'evaluation.pt')}
            write(fo/'results.json',fit_result);print('FINAL_ABC_JOINT_FIT_COMPLETE',fit_id,'ValidationBACC',metrics['Validation']['balanced_accuracy'],flush=True)
            del encoder,projector,head,modules,optimizer,selected,evaluations;torch.mps.empty_cache()
        check_frozen(True)
        write(method_out / 'complete.json', {'status': 'complete', 'method': requested_method,
              'training_fits': 6, 'Testing_opened': False})
    except KeyboardInterrupt:
        write(out / 'pause.json', {'status': 'paused', 'fit_id': active_fit,
              'recovery': 'Discard partial accumulation and unsaved updates; restore last.pt with Adam and RNG'})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['ordered_noqwen', 'shuffled_qwen'], default='ordered_noqwen')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    print(run(Path(__file__).resolve().parents[2], args.method, args.train, args.resume, args.preflight_only))


if __name__ == '__main__':
    main()
