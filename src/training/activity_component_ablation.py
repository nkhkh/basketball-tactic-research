"""Authorized45component-control joint fits; reuse immutable aligned-Qwen/NETS references."""
import argparse
from src.training.component_deadline import check_deadline
import fcntl
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import time

import torch
from torch import nn
from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.models.activity_finetuning import load_trainable_encoder,improved
from src.models.activity_label_budget import nets_temporal_features,NetsTemporalClassifier
from src.models.temporal_team_language import TemporalTeamProjector
from src.models.language_v2 import load_frozen_v2_language
from src.evaluation.embedding_probe import score
from src.training.activity_temporal_team_finetuning import language_features,cpu_state,atomic_save
from src.training.activity_no_alignment import training_scaling
from src.training.activity import provenance

CONFIG='configs/activity_component_ablation.json'


def write(path,value):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def head_penalty(head,coefficient):
    return coefficient*sum(layer.weight.square().sum() for layer in head.modules() if isinstance(layer,nn.Linear))/2


def model_features(method,encoder,projector,llm,tokenizer,x,interface):
    from src.models.activity_component_ablation import component_features
    return component_features(method,encoder,projector,llm,tokenizer,x,interface)


def run(root,resume=False,preflight_only=False):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());name=cfg['study_name']
    out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    out.mkdir(parents=True,exist_ok=True);saved.mkdir(parents=True,exist_ok=True)
    process_guard=(out/'process.lock').open('w');fcntl.flock(process_guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'complete.json').exists():raise FileExistsError('Study complete; use saved report')
    if (out/'execution_lock.json').exists() and not resume:raise FileExistsError('Partial execution requires --resume; never duplicate')
    if not torch.backends.mps.is_available():raise RuntimeError('MPS required for language pipeline')
    check_deadline(root)
    torch.set_num_threads(2);started=time.perf_counter()
    prep=json.loads((out/'preparation.json').read_text());assert file_hash(root/prep['data_cache'])==prep['data_cache_sha256']
    for p,h in json.loads((out/'source_hashes.json').read_text()).items():assert file_hash(root/p)==h,p
    data=torch.load(root/prep['data_cache'],map_location='cpu',weights_only=True)
    inputs,labels,rows=data['inputs'],data['labels'],data['rows']
    subsets={r['key']:r for r in json.loads((out/'subsets.json').read_text())}
    schedule=json.loads((out/'schedule.json').read_text());assert len(schedule)==45
    paths=['src/training/component_deadline.py','src/models/activity_component_ablation.py','src/training/component_study.py','src/evaluation/activity_component_ablation_report.py',cfg['component_plan'],cfg['random_projector_path'],CONFIG,'src/training/activity_component_ablation.py','src/models/activity_three_ball.py','src/models/activity_label_budget.py',
           'src/models/activity_finetuning.py','src/models/movement.py','src/models/temporal_team_language.py',
           'src/models/language.py','src/models/language_v2.py','src/data/activity.py','src/data/temporal_team.py',
           'src/evaluation/embedding_probe.py','src/evaluation/activity_readouts.py','src/training/activity_temporal_team_finetuning.py',
           'src/training/activity_no_alignment.py','src/training/activity.py','configs/activity_v1.json',
           'configs/language_model_v2_qwen3_1_7b.json','configs/activity_temporal_team_finetuning.json',cfg['encoder_path'],cfg['alignment_path'],
           prep['data_cache'],str((out/'subsets.json').relative_to(root)),str((out/'schedule.json').relative_to(root)),str((out/'reference_lock.json').relative_to(root)),
           'configs/activity_nets_language_label_budget.json','src/training/activity_label_budget.py']
    hashes={p:file_hash(root/p) for p in paths}
    references=json.loads((out/'reference_lock.json').read_text())
    for path,expected in references['files'].items():assert file_hash(root/path)==expected,path
    assert hashes[cfg['encoder_path']]==cfg['encoder_sha256'] and hashes[cfg['alignment_path']]==cfg['alignment_sha256']
    if (out/'runtime_source_hashes.json').exists():assert hashes==json.loads((out/'runtime_source_hashes.json').read_text())
    else:
        write(out/'runtime_source_hashes.json',hashes)
        for p in paths:
            if p.startswith(('src/','configs/')):
                dest=out/'runtime_sources'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/p,dest)
    tokenizer,llm,language=load_frozen_v2_language(root,'mps')
    assert language['revision']=='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
    versions=[p._version for p in llm.parameters()]
    source_mlp=torch.load(root/cfg['alignment_path'],map_location='cpu',weights_only=True)['projector_state']
    random_mlp=torch.load(root/cfg['random_projector_path'],map_location='cpu',weights_only=True)['projector_state']
    assert hashes[cfg['random_projector_path']]==cfg['random_projector_sha256']
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42);fresh=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512)
    assert all(torch.equal(v,random_mlp[k]) for k,v in fresh.state_dict().items())
    del fresh
    previous=json.loads((root/'configs/activity_temporal_team_finetuning.json').read_text())
    interface={**json.loads((root/'configs/activity_v1.json').read_text()),**previous['temporal_interface']}
    # Interface is locked explicitly, including the source configuration hash.
    if (out/'execution_protocol.json').exists():
        ep=json.loads((out/'execution_protocol.json').read_text());assert ep['design_config']==cfg and ep['interface']==interface
    else:
        write(out/'execution_protocol.json',{'status':'AUTHORIZED_TRAIN_VALIDATION_THEN_TESTING','design_config':cfg,
            'interface':interface,'Testing_authorized':True,'Testing_timing':'After all45Validationselected fits locked; noTestingmodelselection',
            'Testing_disclosure':'Existing178Testing scenes already inspected; development-informed comparison',
            'training_data':'OnlyselectedTrainingindices enter gradients/classweights/normalization',
            'new_fit_starts':'All45newfitsindependentoriginalstarts; nohead-onlyorfull-labeladaptedstarts',
            'references':'PriorNETS/single/threeBalljointfits immutable; no reference retraining',
            'classification_features':'6144dimensions: QwenBallstates or fixedcausalprefixmeans; exact condition design in config',
            'parameter_difference':'Head12290parametersvs4098singlehead; sameinitialization/LR/L2rule, notidenticaltensororcapacity'})
    def check_frozen(hash_check=False):
        assert versions==[p._version for p in llm.parameters()]
        assert not llm.training and all(not p.requires_grad and p.grad is None for p in llm.parameters())
        if hash_check:
            for p,h in hashes.items():assert file_hash(root/p)==h,p
            for p,h in references['files'].items():assert file_hash(root/p)==h,p
    def models(method,seed):
        device='cpu' if method=='nets' else 'mps'
        encoder=load_trainable_encoder(root/cfg['encoder_path'],device)
        projector=None
        projector=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512).to(device)
        projector.load_state_dict(source_mlp if method=='aligned_bypass' else random_mlp)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            head=NetsTemporalClassifier() if method=='nets' else nn.Linear(6144,2)
            for layer in head.modules():
                if isinstance(layer,nn.Linear):nn.init.normal_(layer.weight,std=.01);nn.init.zeros_(layer.bias)
        return encoder,projector,head.to(device),device
    def feature(method,encoder,projector,x):
        return model_features(method,encoder,projector,llm,tokenizer,x,interface)
    initial_cache=saved/'initial_features.pt'
    if initial_cache.exists():
        initial=torch.load(initial_cache,map_location='cpu',weights_only=True)
        assert initial['runtime_source_hashes']==hashes
        preflight=json.loads((out/'preflight.json').read_text())
    else:
        initial={'runtime_source_hashes':hashes};preflight={'status':'passed','optimizer_steps':0,'methods':{}}
        # All565unlabeledTraining coordinates can be cached; scaler/classweights use selectedindices only.
        for method in cfg['methods']:
            encoder,projector,head,device=models(method,42)
            modules={'encoder':encoder,'head':head}
            if projector is not None:modules['projector']=projector
            originals={k:cpu_state(v) for k,v in modules.items()}
            for module in modules.values():module.eval()
            with torch.no_grad():
                full=torch.cat([feature(method,encoder,projector,x.to(device)).cpu() for x in inputs['Training'].split(8)])
                single=feature(method,encoder,projector,inputs['Training'][:1].to(device)).cpu()
            torch.testing.assert_close(single,full[:1],atol=2e-3,rtol=2e-3)
            initial[method]=full
            ids=torch.tensor(subsets['seed42-pct005']['indices']);mean,std=training_scaling(full[ids])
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
                    assert current.shape==(len(chosen),6144)
                    current.retain_grad()
                    logits=head((current-mean.to(device))/std.to(device))
                    nn.functional.cross_entropy(logits,labels['Training'][chosen].to(device)).backward()
                    torch.mps.synchronize()
                    elapsed=time.perf_counter()-tick
                    output_gradients=current.grad.reshape(len(chosen),3,2048).norm(dim=(0,2)).detach().cpu().tolist()
                    assert all(v>0 and math.isfinite(v) for v in output_gradients)
                    norms={k:{n:float(p.grad.norm()) if p.grad is not None else None for n,p in m.named_parameters()} for k,m in modules.items()}
                    assert all(v is not None and v>0 and math.isfinite(v) for values in norms.values() for v in values.values())
                    break
                except RuntimeError as error:
                    if 'out of memory' not in str(error).lower() or micro==1:raise
                    micro=cfg['preflight_fallback_microbatch'];torch.mps.empty_cache()
            vector_gradients=projected_output['value'].grad.norm(dim=(0,2)).detach().cpu().tolist()
            assert all(v>0 and math.isfinite(v) for v in vector_gradients)
            handle.remove();projected_output.clear()
            for key,module in modules.items():assert all(torch.equal(v,originals[key][k]) for k,v in cpu_state(module).items())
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
            preflight['methods'][method]={'trainable_parameters':{k:sum(p.numel() for p in module.parameters()) for k,module in modules.items()},'Qwen_used_in_forward':method=='unaligned_qwen','Qwen_parameters':sum(p.numel() for p in llm.parameters()) if method=='unaligned_qwen' else 0,'nine_input_gradient_norms':vector_gradients,'repeat_microbatch_FB_seconds':repeat_times,'Validation_batch8_seconds':validation_batch_seconds,'microbatch':micro,'gradient_norms':norms,'three_output_gradient_norms':output_gradients,'unchanged_parameters':True,
                'initial_batch_vs_single_max_delta':float((single-full[:1]).abs().max()),
                'sample_microbatch_forward_backward_seconds':elapsed,'microbatch_examples':len(chosen),
                'driver_allocation_sample_bytes':torch.mps.driver_allocated_memory()}
            print('THREE_BALL_JOINT_PREFLIGHT',method,'microbatch',micro,'seconds',elapsed,flush=True)
            for key,module in modules.items():assert all(torch.equal(v,originals[key][k]) for k,v in cpu_state(module).items())
            del encoder,projector,head,modules,logits,current,full,single
            torch.mps.empty_cache();check_frozen()
        # A common microbatch keeps the same chunk boundaries across both pipelines.
        preflight['common_microbatch']=min(v['microbatch'] for v in preflight['methods'].values())
        atomic_save(initial_cache,initial);write(out/'preflight.json',preflight)
    assert preflight['status']=='passed';micro=preflight['common_microbatch']
    if preflight_only:
        print('PREFLIGHT_COMPLETE_NO_OPTIMIZER',flush=True);return
    check_frozen(True)
    from src.training.component_study import feasibility_gate
    feasibility_gate(root,preflight)
    if not (out/'execution_lock.json').exists():
        write(out/'execution_lock.json',{'status':'LOCKED_BEFORE_OPTIMIZER','protocol_sha256':file_hash(out/'execution_protocol.json'),
            'runtime_source_hashes_sha256':file_hash(out/'runtime_source_hashes.json'),'preflight_sha256':file_hash(out/'preflight.json'),
            'initial_features_sha256':file_hash(initial_cache),'common_microbatch':micro,'planned_fits':45,'Testing_after_all_fits':True})
    lock=json.loads((out/'execution_lock.json').read_text())
    for key,path in [('protocol_sha256',out/'execution_protocol.json'),('runtime_source_hashes_sha256',out/'runtime_source_hashes.json'),
                     ('preflight_sha256',out/'preflight.json'),('initial_features_sha256',initial_cache)]:assert file_hash(path)==lock[key]
    active_fit=None
    try:
        for spec in schedule:
            fit_id=spec['fit_id'];active_fit=fit_id;fo=out/'fits'/fit_id;fs=saved/'fits'/fit_id
            fo.mkdir(parents=True,exist_ok=True);fs.mkdir(parents=True,exist_ok=True)
            if (fo/'results.json').exists():
                r=json.loads((fo/'results.json').read_text());assert file_hash(fs/'best.pt')==r['best_checkpoint_sha256'];continue
            method=spec['method'];seed=spec['seed'];subset=subsets[spec['subset_key']];ids=torch.tensor(subset['indices'])
            x=inputs['Training'][ids];y=labels['Training'][ids];n=len(ids)
            mean,std=training_scaling(initial[method][ids]);weights=n/(2*torch.bincount(y,minlength=2).float())
            encoder,projector,head,device=models(method,seed)
            modules={'encoder':encoder,'head':head}
            if projector is not None:modules['projector']=projector
            originals={k:cpu_state(v) for k,v in modules.items()}
            rates={'encoder':cfg['encoder_lr'],'projector':cfg['projector_lr'],'head':cfg['head_lr']}
            optimizer=torch.optim.Adam([{'params':module.parameters(),'lr':rates[k]} for k,module in modules.items()],foreach=False)
            rng=torch.Generator().manual_seed(seed);torch.manual_seed(seed)
            epoch=1;position=0;order=None;updates=0;online=0.;batches=0;history=[];best=None;best_epoch=None;meaningful=-1.;bad=0;first=None
            m,s,w=mean.to(device),std.to(device),weights.to(device)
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
                for key,module in modules.items():module.load_state_dict(st[key+'_state'])
                optimizer.load_state_dict(st['optimizer_state']);rng.set_state(st['shuffle_state']);torch.set_rng_state(st['cpu_rng']);torch.mps.set_rng_state(st['mps_rng'])
                epoch,position,order,updates,online,batches=[st[k] for k in ('epoch','position','order','updates','online','batches')]
                best,best_epoch,meaningful,bad,history,first=[st[k] for k in ('best','best_epoch','meaningful','bad','history','first_gradients')]
            else:checkpoint(fs/'initial.pt')
            @torch.no_grad()
            def evaluate(array,truth,selections):
                for module in modules.values():module.eval()
                feats=[];values=[]
                for chunk in array.split(8):
                    check_deadline(root)
                    f=feature(method,encoder,projector,chunk.to(device));feats.append(f.cpu());values.append(head((f-m)/s).cpu())
                features=torch.cat(feats);logits=torch.cat(values);pred=logits.argmax(1);metric=score(truth,pred)
                metric['weighted_cross_entropy']=float(nn.functional.cross_entropy(logits,truth,weight=weights,reduction='sum')/weights[truth].sum())
                metric['by_game']={g:score(truth[mask],pred[mask]) for g in sorted({r['game_id'] for r in selections})
                                   for mask in [torch.tensor([r['game_id']==g for r in selections])]}
                return metric,{'features':features,'logits':logits,'predictions':pred,'labels':truth,'rows':selections}
            write(out/'live.json',{'status':'training','fit_id':fit_id,'method':method,'seed':seed,'Training_count':n,'epoch':epoch,'updates':updates,'completed_fits':sum((out/'fits'/f['fit_id']/'results.json').exists() for f in schedule),'planned_fits':45})
            print('THREE_BALL_JOINT_FIT_START',fit_id,n,flush=True)
            while epoch<=cfg['max_epochs'] and bad<cfg['patience']:
                for module in modules.values():module.train()
                if order is None:order=torch.randperm(n,generator=rng);position=0;online=0.;batches=0
                while position<n:
                    check_deadline(root)
                    chosen=order[position:position+cfg['batch_size']];den=weights[y[chosen]].sum().to(device)
                    optimizer.zero_grad(set_to_none=True);objective=0.
                    for offset in range(0,len(chosen),micro):
                        selected=chosen[offset:offset+micro]
                        logits=head((feature(method,encoder,projector,x[selected].to(device))-m)/s)
                        loss=nn.functional.cross_entropy(logits,y[selected].to(device),weight=w,reduction='sum')/den
                        assert torch.isfinite(loss);loss.backward();objective+=float(loss.detach())
                    penalty=head_penalty(head,cfg['head_l2']);penalty.backward();objective+=float(penalty.detach())
                    for module in modules.values():assert torch.isfinite(torch.nn.utils.clip_grad_norm_(module.parameters(),cfg['clip_each_component'],foreach=False))
                    if first is None:
                        first={k:{name:float(p.grad.norm()) if p.grad is not None else None for name,p in module.named_parameters()} for k,module in modules.items()}
                        assert all(v is not None and v>0 and math.isfinite(v) for values in first.values() for v in values.values())
                    optimizer.step();updates+=1;position+=len(chosen);online+=objective;batches+=1
                    if updates%cfg['recovery_every_updates']==0:
                        checkpoint(last);check_frozen()
                        write(out/'live.json',{'status':'training','fit_id':fit_id,'method':method,'seed':seed,'Training_count':n,
                            'epoch':epoch,'updates':updates,'completed_fits':sum((out/'fits'/f['fit_id']/'results.json').exists() for f in schedule),
                            'planned_fits':45,'elapsed_seconds':time.perf_counter()-started})
                        print('THREE_BALL_JOINT_UPDATE',fit_id,epoch,updates,flush=True)
                metric,_=evaluate(inputs['Validation'],labels['Validation'],rows['Validation']);check_frozen()
                if improved(metric,best):best=metric;best_epoch=epoch;checkpoint(fs/'best.pt')
                if metric['balanced_accuracy']>meaningful+cfg['meaningful_BACC_delta']:meaningful=metric['balanced_accuracy'];bad=0
                else:bad+=1
                history.append({'epoch':epoch,'updates':updates,'training_online_objective':online/batches,'Validation':metric,'best_epoch':best_epoch,'patience_used':bad})
                write(fo/'history.json',history);print('THREE_BALL_JOINT_EPOCH',fit_id,epoch,'BACC',metric['balanced_accuracy'],'best',best_epoch,'patience',bad,flush=True)
                epoch+=1;position=0;order=None;checkpoint(last)
            selected=torch.load(fs/'best.pt',map_location='cpu',weights_only=True)
            for key,module in modules.items():module.load_state_dict(selected[key+'_state'])
            evaluations={};metrics={}
            for part,array,truth,selections in [('Training_selected',x,y,[rows['Training'][i] for i in ids.tolist()]),
                                               ('Validation',inputs['Validation'],labels['Validation'],rows['Validation'])]:
                metrics[part],evaluations[part]=evaluate(array,truth,selections)
            for key,value in selected['best'].items():
                if key=='weighted_cross_entropy':assert abs(metrics['Validation'][key]-value)<1e-5
                else:assert metrics['Validation'][key]==value
            changes={k:{p:float((v-originals[k][p]).norm()) for p,v in cpu_state(module).items() if v.is_floating_point()} for k,module in modules.items()}
            for k,module in modules.items():assert all(changes[k][p]>0 for p,_ in module.named_parameters())
            check_frozen(True)
            atomic_save(fs/'evaluation.pt',{'data':evaluations,'mean':mean,'std':std,'head_state':cpu_state(head),'fit_spec':spec})
            r={'status':'complete','fit_spec':spec,'subset':subset,'selected_epoch':selected['epoch'],'stopped_epoch':history[-1]['epoch'],
                'updates':updates,'selected_updates':selected['updates'],'metrics':metrics,'history':history,
                'first_gradients':first,'parameter_changes':changes,'all_originals_preserved':True,'Qwen_frozen':True,
                'best_checkpoint':str((fs/'best.pt').relative_to(root)),'best_checkpoint_sha256':file_hash(fs/'best.pt'),
                'evaluation':str((fs/'evaluation.pt').relative_to(root)),'evaluation_sha256':file_hash(fs/'evaluation.pt')}
            write(fo/'results.json',r);print('THREE_BALL_JOINT_FIT_COMPLETE',fit_id,'ValidationBACC',metrics['Validation']['balanced_accuracy'],flush=True)
            del encoder,projector,head,modules,optimizer,selected,evaluations;torch.mps.empty_cache()
        # Freeze all45selectedcheckpoints together before opening any Testing tracking in this study.
        fit_results=[json.loads((out/'fits'/spec['fit_id']/'results.json').read_text()) for spec in schedule]
        testing_lock={'status':'ALL45_VALIDATION_SELECTIONS_FIXED_BEFORE_TESTING','fits':[
            {'fit_id':r['fit_spec']['fit_id'],'checkpoint':r['best_checkpoint'],'sha256':r['best_checkpoint_sha256'],
             'selected_epoch':r['selected_epoch']} for r in fit_results]}
        if (out/'testing_lock.json').exists():assert json.loads((out/'testing_lock.json').read_text())==testing_lock
        else:write(out/'testing_lock.json',testing_lock)
        old_interface=json.loads((root/'configs/activity_v1.json').read_text());_,_,_,prepared=provenance(root,old_interface)
        test_rows,test_counts,test_x,test_hashes,test_quality=load_partition(root,prepared,'Testing',data['observed_offsets'])
        assert not {r['game_id'] for r in test_rows}&{r['game_id'] for values in rows.values() for r in values}
        test_y=torch.tensor([interface['classes'].index(r['kind']) for r in test_rows])
        test_selection={'rows':test_rows,'counts':test_counts,'quality':test_quality,'data_hashes':test_hashes}
        if (out/'Testing_selection.json').exists():assert json.loads((out/'Testing_selection.json').read_text())==test_selection
        else:write(out/'Testing_selection.json',test_selection)
        for r in fit_results:
            spec=r['fit_spec'];fit_id=spec['fit_id'];active_fit=fit_id;method=spec['method'];fo=out/'fits'/fit_id;fs=saved/'fits'/fit_id
            if (fo/'Testing.json').exists():
                done=json.loads((fo/'Testing.json').read_text());assert file_hash(fs/'Testing.pt')==done['evaluation_sha256'];continue
            assert file_hash(root/r['best_checkpoint'])==r['best_checkpoint_sha256']
            st=torch.load(root/r['best_checkpoint'],map_location='cpu',weights_only=True)
            encoder,projector,head,device=models(method,spec['seed']);modules={'encoder':encoder,'head':head}
            if projector is not None:modules['projector']=projector
            for key,module in modules.items():module.load_state_dict(st[key+'_state']);module.requires_grad_(False).eval()
            mean,std=st['mean'].to(device),st['std'].to(device);features=[];logits=[]
            with torch.no_grad():
                for chunk in test_x.split(8):
                    check_deadline(root)
                    f=feature(method,encoder,projector,chunk.to(device));features.append(f.cpu());logits.append(head((f-mean)/std).cpu())
            features=torch.cat(features);logits=torch.cat(logits);pred=logits.argmax(1);metric=score(test_y,pred)
            metric['by_game']={g:score(test_y[mask],pred[mask]) for g in sorted({row['game_id'] for row in test_rows}) for mask in [torch.tensor([row['game_id']==g for row in test_rows])]}
            for key,module in modules.items():
                assert all(torch.equal(v,st[key+'_state'][name]) for name,v in cpu_state(module).items())
                assert all(not p.requires_grad and p.grad is None for p in module.parameters())
            check_frozen()
            atomic_save(fs/'Testing.pt',{'features':features,'logits':logits,'predictions':pred,'labels':test_y,'rows':test_rows,
                'mean':st['mean'],'std':st['std'],'head_state':st['head_state'],'fit_spec':spec})
            write(fo/'Testing.json',{'status':'complete','fit_spec':spec,'Testing':metric,'selected_epoch':r['selected_epoch'],
                'selected_checkpoint_sha256':r['best_checkpoint_sha256'],'optimizer_steps':0,'evaluation_sha256':file_hash(fs/'Testing.pt')})
            write(out/'live.json',{'status':'Testing_inference','fit_id':fit_id,'completed_training_fits':45,
                'completed_Testing_fits':sum((out/'fits'/s['fit_id']/'Testing.json').exists() for s in schedule),'planned_fits':45})
            print('THREE_BALL_JOINT_TESTING_COMPLETE',fit_id,'BACC',metric['balanced_accuracy'],flush=True)
            del encoder,projector,head,modules,st;torch.mps.empty_cache()
        check_frozen(True)
        for p,h in test_hashes.items():assert file_hash(root/p)==h,p
        write(out/'complete.json',{'status':'complete','training_fits':45,'Testing_fits':45,'Testing_used_for_selection':False,
            'Testing_previously_disclosed':True,'original_source_hashes_preserved':True})
        write(out/'live.json',{'status':'complete','training_fits':45,'Testing_fits':45})
        print('THREE_BALL_JOINT_ALL_TRAIN_VALIDATION_TESTING_COMPLETE',flush=True)
    except KeyboardInterrupt:
        write(out/'pause.json',{'status':'paused','fit_id':active_fit,'recovery':'Restore last complete recovery boundary and RNG; discard partial accumulation; unsavedupdatesroll back; --train --resume'})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--train',action='store_true');parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if not (args.train or args.preflight_only):raise SystemExit('Explicit --train or --preflight-only required')
    run(Path(__file__).resolve().parents[2],args.resume,args.preflight_only)
