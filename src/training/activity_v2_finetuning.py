"""Independent supervised V2 adaptation copies, exact recovery, frozen Qwen."""
import argparse
import json
from pathlib import Path
import shutil
import time

import torch
from torch import nn

from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.evaluation.activity_readouts import named_prefix
from src.evaluation.embedding_probe import score
from src.models.activity import PLAYER_NAMES
from src.models.activity_finetuning import load_trainable_encoder,improved
from src.models.language_v2 import load_frozen_v2_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity import provenance
from src.training.activity_no_alignment import training_scaling

CONFIG='configs/activity_v2_finetuning.json'


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def atomic_save(path,value):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def configure(encoder,projector,head,trainable):
    models={'encoder':encoder,'projector':projector,'head':head}
    for name,model in models.items():model.requires_grad_(name in trainable);model.train(name in trainable)
    return {k:v for k,v in models.items() if k in trainable}


def language_features(encoder,projector,llm,tokenizer,x,interface):
    context=encoder(x)['context'];b=len(context)
    projected=projector(context.reshape(b*11,1,96)).reshape(b,11,-1)
    prefix,_=named_prefix(tokenizer,llm,projected,PLAYER_NAMES+['Ball'],interface)
    return llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state[:,-1]


def run(root,resume=False):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());name=cfg['run_name'];refname=cfg['reference_run']
    out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    if (out/'complete.json').exists():raise FileExistsError('Already complete; use saved report')
    if out.exists() and not resume:raise FileExistsError('Preserve partial run; use --resume')
    if not torch.backends.mps.is_available():raise RuntimeError('Host MPS required')
    torch.set_num_threads(2);started=time.perf_counter()
    interface=json.loads((root/'configs/activity_v1.json').read_text())
    _,paths,old_hashes,prepared=provenance(root,interface)
    stage=json.loads((root/'outputs/alignment'/refname/'stage5/results.json').read_text())
    mlp_path=root/stage['checkpoint'];assert file_hash(mlp_path)==stage['checkpoint_sha256']
    previous=json.loads((root/'outputs/classification'/refname/'results.json').read_text())
    reference_path=root/'outputs/checkpoints/classification'/refname/'features.pt'
    assert file_hash(reference_path)==previous['features_sha256'];reference=torch.load(reference_path,map_location='cpu',weights_only=True)
    rows={};counts={};inputs={};labels={};data_hashes={}
    for part in ('Training','Validation'):
        rows[part],counts[part],inputs[part],h,_=load_partition(root,prepared,part,interface['input_offsets']);data_hashes.update(h)
        assert rows[part]==reference['selections'][part]
        labels[part]=torch.tensor([interface['classes'].index(r['kind']) for r in rows[part]])
        assert torch.equal(labels[part],reference['labels'][part])
    assert len(rows['Training'])==565 and len(rows['Validation'])==184
    assert not {r['game_id'] for r in rows['Training']}&{r['game_id'] for r in rows['Validation']}
    source_paths=[CONFIG,'src/training/activity_v2_finetuning.py','src/models/activity_finetuning.py','src/models/movement.py',
        'src/models/language_v2.py','src/models/relationship_language.py','src/models/language.py','src/evaluation/activity_readouts.py',
        'src/data/activity.py','configs/activity_v1.json','configs/activity_finetuning.json',
        str(paths['encoder'].relative_to(root)),str(mlp_path.relative_to(root)),str(reference_path.relative_to(root))]
    source_hashes={p:file_hash(root/p) for p in source_paths};source_hashes.update(data_hashes)
    for key in ('connector','language_config','prepared_manifest','movement_pairs_manifest'):source_hashes[str(paths[key].relative_to(root))]=old_hashes[key]
    if resume:assert source_hashes==json.loads((out/'source_hashes.json').read_text())
    else:
        out.mkdir(parents=True);saved.mkdir(parents=True);write(out/'source_hashes.json',source_hashes)
        for p in source_paths:
            if p.startswith(('src/','configs/')):
                dest=out/'sources'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/p,dest)
    tokenizer,llm,language=load_frozen_v2_language(root,'mps');versions=[p._version for p in llm.parameters()]
    assert language['revision']=='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e' and llm.config.hidden_size==2048
    source_mlp=torch.load(mlp_path,map_location='cpu',weights_only=True)['projector_state']
    def models():
        encoder=load_trainable_encoder(paths['encoder'],'mps')
        projector=IdentifiedObjectProjector(2048,input_dim=96,hidden_dim=512).to('mps');projector.load_state_dict(source_mlp)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42);head=nn.Linear(2048,2);nn.init.normal_(head.weight,std=.01);nn.init.zeros_(head.bias)
        return encoder,projector,head.to('mps')
    def check_llm():
        assert versions==[p._version for p in llm.parameters()]
        assert not llm.training and all(not p.requires_grad and p.grad is None for p in llm.parameters())
    weights=len(labels['Training'])/(2*torch.bincount(labels['Training'],minlength=2).float())
    if (saved/'initial_features.pt').exists():
        initial=torch.load(saved/'initial_features.pt',map_location='cpu',weights_only=True);micro=json.loads((out/'preflight.json').read_text())['microbatch']
    else:
        encoder,projector,head=models();encoder.eval();projector.eval()
        with torch.no_grad():
            initial={part:torch.cat([language_features(encoder,projector,llm,tokenizer,x.to('mps'),interface).cpu() for x in array.split(8)]) for part,array in inputs.items()}
        delta={part:float((f-reference['features']['v2_stage5']['Qwen_last'][part]).abs().max()) for part,f in initial.items()}
        for part,f in initial.items():torch.testing.assert_close(f,reference['features']['v2_stage5']['Qwen_last'][part],atol=2e-3,rtol=2e-3)
        configure(encoder,projector,head,['encoder','projector','head']);original=[cpu_state(m) for m in (encoder,projector,head)]
        micro=cfg['microbatch_size']
        while True:
            try:
                for model in (encoder,projector,head):model.zero_grad(set_to_none=True)
                logits=head(language_features(encoder,projector,llm,tokenizer,inputs['Training'][:micro].to('mps'),interface))
                nn.functional.cross_entropy(logits,labels['Training'][:micro].to('mps')).backward()
                grads={name:{k:float(p.grad.norm()) if p.grad is not None else None for k,p in model.named_parameters()} for name,model in [('encoder',encoder),('projector',projector),('head',head)]}
                assert all(v is not None and v>0 for g in grads.values() for v in g.values());break
            except RuntimeError as error:
                if 'out of memory' not in str(error).lower() or micro==1:raise
                micro=cfg['preflight_oom_fallback_microbatch'];del logits
                for model in (encoder,projector,head):model.zero_grad(set_to_none=True)
                torch.mps.empty_cache()
        assert all(all(torch.equal(v,original[i][k]) for k,v in cpu_state(model).items()) for i,model in enumerate((encoder,projector,head)))
        check_llm();write(out/'preflight.json',{'status':'passed','microbatch':micro,'optimizer_steps':0,'joint_gradient_norms':grads,
            'initial_feature_delta_vs_frozen_cache':delta,'driver_allocated_sample_bytes':torch.mps.driver_allocated_memory(),'weights_unchanged':True})
        atomic_save(saved/'initial_features.pt',initial)
        del encoder,projector,head,logits;torch.mps.empty_cache()
        print('V2_FINE_PREFLIGHT_PASSED microbatch',micro,flush=True)
    cfg['actual_microbatch_size']=micro
    write(out/'protocol.json',{'config':cfg,'counts':counts,'interface':interface,'direct_Ball':True,'normalization':'common initial565Training only; fixed',
        'Qwen_frozen':True,'Testing_accessed':False,'V1_historical_input_difference':'V1fine-tuning used ten named players, current V2 uses eleven objects'})
    mean,std=training_scaling(initial['Training']);completed={}
    for branch in cfg['branches']:
        bo=out/branch;bs=saved/branch
        if (bo/'results.json').exists():completed[branch]=json.loads((bo/'results.json').read_text());continue
        bo.mkdir(exist_ok=True);bs.mkdir(exist_ok=True)
        encoder,projector,head=models();trainable=cfg['trainability'][branch];active=configure(encoder,projector,head,trainable)
        original={name:cpu_state(m) for name,m in [('encoder',encoder),('projector',projector),('head',head)]}
        device='cpu' if branch=='head_only' else 'mps'
        if branch=='head_only':head=head.to('cpu');active={'head':head}
        m=mean.to(device);s=std.to(device);w=weights.to(device)
        rates={'encoder':cfg['encoder_learning_rate'],'projector':cfg['connector_learning_rate'],'head':cfg['head_learning_rate']}
        optimizer=torch.optim.Adam([{'params':model.parameters(),'lr':rates[name]} for name,model in active.items()],foreach=False)
        generator=torch.Generator().manual_seed(42);torch.manual_seed(42)
        epoch=1;position=0;order=None;updates=0;online=0.;best=None;best_epoch=None;meaningful=-1.;bad=0;history=[];first=None
        def feature(x,part=None,index=None):
            if branch=='head_only':return initial[part][index].to(device)
            return language_features(encoder,projector,llm,tokenizer,x.to(device),interface)
        def checkpoint(path):
            atomic_save(path,{'encoder_state':cpu_state(encoder),'projector_state':cpu_state(projector),'head_state':cpu_state(head),
                'optimizer_state':optimizer.state_dict(),'epoch':epoch,'position':position,'order':order,'updates':updates,'online':online,
                'best':best,'best_epoch':best_epoch,'meaningful':meaningful,'bad':bad,'history':history,'first_gradients':first,
                'shuffle_state':generator.get_state(),'cpu_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state(),
                'mean':mean,'std':std,'branch':branch,'config':cfg,'source_hashes':source_hashes})
        last=bs/'last.pt'
        if last.exists():
            if not resume:raise FileExistsError('Partial branch requires resume')
            st=torch.load(last,map_location='cpu',weights_only=True)
            assert st['source_hashes']==source_hashes and st['config']==cfg
            for model,key in [(encoder,'encoder_state'),(projector,'projector_state'),(head,'head_state')]:model.load_state_dict(st[key])
            optimizer.load_state_dict(st['optimizer_state']);generator.set_state(st['shuffle_state']);torch.set_rng_state(st['cpu_rng']);torch.mps.set_rng_state(st['mps_rng'])
            epoch=st['epoch'];position=st['position'];order=st['order'];updates=st['updates'];online=st['online'];best=st['best'];best_epoch=st['best_epoch'];meaningful=st['meaningful'];bad=st['bad'];history=st['history'];first=st['first_gradients']
        else:checkpoint(bs/'initial.pt')
        @torch.no_grad()
        def evaluate(part):
            encoder.eval();projector.eval();head.eval();values=[]
            for start in range(0,len(inputs[part]),8):
                index=slice(start,start+8);values.append(head((feature(inputs[part][index],part,index)-m)/s).cpu())
            logits=torch.cat(values);truth=labels[part];pred=logits.argmax(1);metric=score(truth,pred)
            metric['weighted_cross_entropy']=float(nn.functional.cross_entropy(logits,truth,weight=weights,reduction='sum')/weights[truth].sum())
            metric['by_game']={g:score(truth[mask],pred[mask]) for g in sorted({r['game_id'] for r in rows[part]}) for mask in [torch.tensor([r['game_id']==g for r in rows[part]])]}
            return metric,logits
        print('V2_FINE_BRANCH_START',branch,flush=True)
        while epoch<=cfg['max_epochs'] and bad<cfg['early_stopping_patience']:
            configure(encoder,projector,head,trainable)
            if order is None:order=torch.randperm(len(inputs['Training']),generator=generator);position=0;online=0.
            while position<len(order):
                index=order[position:position+cfg['batch_size']];den=weights[labels['Training'][index]].sum().to(device);optimizer.zero_grad(set_to_none=True);objective=0.
                for offset in range(0,len(index),micro):
                    ids=index[offset:offset+micro];logits=head((feature(inputs['Training'][ids],'Training',ids)-m)/s)
                    loss=nn.functional.cross_entropy(logits,labels['Training'][ids].to(device),weight=w,reduction='sum')/den
                    assert torch.isfinite(loss);loss.backward();objective+=float(loss.detach())
                penalty=cfg['head_l2']*head.weight.square().sum()/2;penalty.backward();objective+=float(penalty.detach())
                for model in active.values():assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False))
                if first is None:
                    first={name:{k:float(p.grad.norm()) if p.grad is not None else None for k,p in model.named_parameters()} for name,model in active.items()}
                    assert all(v is not None and v>0 for group in first.values() for v in group.values())
                optimizer.step();updates+=1;position+=len(index);online+=objective
                if updates%cfg['recovery_every_updates']==0:
                    checkpoint(last);write(bo/'progress.json',{'branch':branch,'epoch':epoch,'updates':updates,'best_epoch':best_epoch,'elapsed_process_seconds':time.perf_counter()-started})
                    print('V2_FINE_UPDATE',branch,epoch,updates,flush=True)
            metric,_=evaluate('Validation');check_llm()
            if improved(metric,best):best=metric;best_epoch=epoch;checkpoint(bs/'best.pt')
            if metric['balanced_accuracy']>meaningful+cfg['min_delta_balanced_accuracy']:meaningful=metric['balanced_accuracy'];bad=0
            else:bad+=1
            history.append({'epoch':epoch,'updates':updates,'training_online_objective':online/71,'Validation':metric,'best_epoch':best_epoch,'patience_used':bad})
            write(bo/'history.json',history);print('V2_FINE_EPOCH',branch,epoch,'Val',metric['balanced_accuracy'],'best',best_epoch,'patience',bad,flush=True)
            epoch+=1;position=0;order=None;checkpoint(last)
        selected=torch.load(bs/'best.pt',map_location='cpu',weights_only=True)
        for model,key in [(encoder,'encoder_state'),(projector,'projector_state'),(head,'head_state')]:model.load_state_dict(selected[key])
        metrics={};predictions={};features={}
        for part in ('Training','Validation'):
            metrics[part],logits=evaluate(part);predictions[part]=logits.argmax(1)
            with torch.no_grad():features[part]=torch.cat([feature(inputs[part][i:i+8],part,slice(i,i+8)).cpu() for i in range(0,len(inputs[part]),8)])
        for key,val in selected['best'].items():
            if key=='weighted_cross_entropy':assert abs(metrics['Validation'][key]-val)<1e-5
            else:assert metrics['Validation'][key]==val
        changes={name:{k:float((v-original[name][k]).norm()) for k,v in cpu_state(model).items() if v.is_floating_point()}
            for name,model in [('encoder',encoder),('projector',projector),('head',head)]}
        for name,model in [('encoder',encoder),('projector',projector),('head',head)]:
            if name not in trainable:
                assert all(torch.equal(v,original[name][k]) for k,v in cpu_state(model).items())
                assert all(not p.requires_grad and p.grad is None for p in model.parameters())
            else:assert all(changes[name][k]>0 for k,_ in model.named_parameters())
        check_llm()
        for p,h in source_hashes.items():assert file_hash(root/p)==h,p
        atomic_save(bs/'evaluation.pt',{'features':features,'labels':labels,'predictions':predictions,'selections':rows,'mean':mean,'std':std,'head_state':cpu_state(head)})
        result={'status':'complete','branch':branch,'config':cfg,'trainable':trainable,'counts':counts,'results':metrics,'history':history,
            'selected_epoch':selected['epoch'],'last_epoch':history[-1]['epoch'],'updates':updates,'selected_updates':selected['updates'],
            'first_gradients':first,'parameter_change_l2':changes,'Qwen_frozen_unchanged':True,'all_original_sources_preserved':True,
            'best_checkpoint_sha256':file_hash(bs/'best.pt'),'evaluation_sha256':file_hash(bs/'evaluation.pt'),'testing_accessed':False,'device':device}
        write(bo/'results.json',result);completed[branch]=result;print('V2_FINE_BRANCH_COMPLETE',branch,json.dumps(metrics['Validation']),flush=True)
        del encoder,projector,head,optimizer,selected;torch.mps.empty_cache()
    check_llm()
    write(out/'complete.json',{'status':'complete','branches':list(completed),'testing_accessed':False,'thinking_enabled':False,'duration_this_process_seconds':time.perf_counter()-started})
    report(root);print('V2_SUPERVISED_FINETUNING_COMPLETE',flush=True)


def report(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    for p,h in json.loads((out/'source_hashes.json').read_text()).items():assert file_hash(root/p)==h,p
    lines=['# V2 supervised activity fine-tuning','',
        'Independent original-encoder/completed-V2-stage5 MLP starts. Qwen3-1.7B frozen, non-thinking, eleven explicitly named objects. '
        'All565Training labels and184Validation scenes. This is a full-label Validation-selected experiment, not the prior140label60.71% comparison.','',
        'Same prior V1 policy: max30epochs,patience8,encoder/MLP LR1e-5,head LR.001,Adam,headL2.01,clip1,effectivebatch8. '
        'Head initialization normal(.01)/bias0 and common initial full-Training scaling are fixed. '
        'Highest Validation BACC selects the checkpoint; ties lower weighted CE. Reused Validation is development data.','',
        '| Branch | What learns | Selected / stopped epoch | Training BACC | Validation BACC | Macro F1 |',
        '|---|---|---|---:|---:|---:|']
    verified=[]
    for branch in cfg['branches']:
        p=out/branch/'results.json'
        if not p.exists():continue
        r=json.loads(p.read_text());bs=saved/branch;assert file_hash(bs/'best.pt')==r['best_checkpoint_sha256'] and file_hash(bs/'evaluation.pt')==r['evaluation_sha256']
        ev=torch.load(bs/'evaluation.pt',map_location='cpu',weights_only=True);best=torch.load(bs/'best.pt',map_location='cpu',weights_only=True)
        selected=None;meaningful=-1.;bad=0
        for row in r['history']:
            if improved(row['Validation'],selected):selected=row['Validation'];chosen=row['epoch']
            if row['Validation']['balanced_accuracy']>meaningful+cfg['min_delta_balanced_accuracy']:meaningful=row['Validation']['balanced_accuracy'];bad=0
            else:bad+=1
            assert row['patience_used']==bad
        assert chosen==r['selected_epoch'] and (bad>=8 or r['last_epoch']==30)
        for part in ('Training','Validation'):
            logits=((ev['features'][part]-ev['mean'])/ev['std'])@ev['head_state']['weight'].T+ev['head_state']['bias'];pred=logits.argmax(1)
            assert torch.equal(pred,ev['predictions'][part]);s=score(ev['labels'][part],pred)
            for key in ('accuracy','balanced_accuracy','macro_f1','recall','confusion_matrix'):assert s[key]==r['results'][part][key]
        lines.append(f"| {branch} | {', '.join(r['trainable'])} | {r['selected_epoch']} / {r['last_epoch']} | {100*r['results']['Training']['balanced_accuracy']:.2f}% | {100*r['results']['Validation']['balanced_accuracy']:.2f}% | {100*r['results']['Validation']['macro_f1']:.2f}% |")
        lines+=[];verified.append(branch)
    lines+=['','## Historical references','',
        'Existing V1 NETS-style encoder+pooled-head fine-tuning:76.18% Validation BACC. It has no alignment MLP/Qwen and is reused rather than retrained. '
        'Existing V1 encoder+head with frozen MLP:64.95%; joint encoder+MLP+head:64.95%. '
        'V1 uses ten-player Qwen input and1024head width, while current V2 has explicit Ball and2048width. '
        'These historical comparisons do not isolate model size. Earlier V1 MLP-only fixed8epoch results have a different schedule.','',
        'One seed, provider picks (includes pick-and-pop) versus handoffs, no other class, event-selected retrospective windows. '
        'Activity fine-tuning may change forecasting/QA behavior; neither preservation is assumed or evaluated. '
        'Each branch starts from original encoder/V2 alignment, never another task-tuned branch. Originals and tomorrow temporal-alignment plan remain untouched. '
        'No Testing, downloads, Qwen updates, thinking or automatic promotion.','']
    (root/'V2_SUPERVISED_FINETUNING_RESULTS.md').write_text('\n'.join(lines));write(out/'verification.json',{'branches_verified':verified,'saved_predictions_metrics_replayed':True,'selection_patience_replayed':True,'all_source_hashes_match':True})
    print('Saved supervised report/replay verified',verified,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parents[2]
    if a.train:run(root,a.resume)
    elif a.report:report(root)
    else:p.error('Use --train or --report')
