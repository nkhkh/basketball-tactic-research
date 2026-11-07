"""Matched frozen-readout classification; no upstream research-model updates."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,fcntl,json,math,shutil,time
import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.models.activity_label_budget import NetsTemporalClassifier,nets_temporal_features
from src.models.activity_finetuning import load_trainable_encoder,improved
from src.models.temporal_team_language import TemporalTeamProjector,scaled_groups
from src.data.temporal_team import temporal_windows,pool_context,UNION
from src.data.activity import load_partition
from src.evaluation.embedding_probe import score
from src.training.activity_label_budget import head_penalty
from src.training.activity_temporal_team_finetuning import atomic_save,cpu_state
from src.training.activity_no_alignment import training_scaling
from src.models.language_v2 import load_frozen_v2_language
from src.evaluation.activity_readouts import named_prefix

CONFIG='configs/activity_three_ball_heads.json'


def write(path,value):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def make_head(method,width,seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);head=NetsTemporalClassifier() if method=='nets_style' else nn.Linear(width,2)
        for layer in head.modules():
            if isinstance(layer,nn.Linear):nn.init.normal_(layer.weight,std=.01);nn.init.zeros_(layer.bias)
    return head


@torch.no_grad()
def evaluate(head,feature,y,rows,mean,std,weights):
    logits=torch.cat([head((chunk-mean)/std) for chunk in feature.split(64)])
    pred=logits.argmax(1);m=score(y,pred)
    m['weighted_cross_entropy']=float(nn.functional.cross_entropy(logits,y,weight=weights,reduction='sum')/weights[y].sum())
    m['by_game']={g:score(y[mask],pred[mask]) for g in sorted({r['game_id'] for r in rows}) for mask in [torch.tensor([r['game_id']==g for r in rows])]}
    return m,{'logits':logits,'predictions':pred,'labels':y,'rows':rows}


def update(head,opt,x,y,weights,cfg):
    opt.zero_grad(set_to_none=True);den=weights[y].sum();objective=0.
    for begin in range(0,len(x),cfg['microbatch']):
        labels=y[begin:begin+cfg['microbatch']]
        loss=nn.functional.cross_entropy(head(x[begin:begin+cfg['microbatch']]),labels,weight=weights,reduction='sum')/den
        assert torch.isfinite(loss);loss.backward();objective+=float(loss.detach())
    penalty=head_penalty(head,cfg['head_l2_all_linear_weights']);penalty.backward();objective+=float(penalty.detach())
    norm=torch.nn.utils.clip_grad_norm_(head.parameters(),cfg['gradient_clip_head'],foreach=False);assert torch.isfinite(norm)
    opt.step();return objective


def load_features(root,cfg,data):
    ref=cfg['reference_study'];cp=root/'outputs/checkpoints/classification'/ref
    cv=cp/'embedding_retention_train_cv';token=cp/'embedding_token_readouts'
    assert json.loads((root/'outputs/classification'/ref/'diagnostics/embedding_token_readouts/verification.json').read_text())['status']=='PASS'
    assert torch.load(cv/'targets.pt',weights_only=True)['rows']==data['rows']
    hashes={};features={}
    def load(path):
        hashes[str(path.relative_to(root))]=file_hash(path);return torch.load(path,map_location='cpu',weights_only=True)
    for model in ['original_alignment']+[f'ours_seed{s}' for s in cfg['seeds']]:
        f=load(token/f'{model}__features.pt')
        key='original' if model=='original_alignment' else model
        features[key]={'previous_single':f['last_input_replay'],'three_ball':f['three_ball_hidden_concat']}
        expected=load(cv/f'{model}__Qwen_last_input.pt')['features']
        for part in ['Training','Validation']:torch.testing.assert_close(f['last_input_replay'][part],expected[part],atol=.002,rtol=.002)
    features['original']['nets_style']=load(cv/'original_alignment__team_ball_pool.pt')['features']
    for seed in cfg['seeds']:
        features[f'nets_seed{seed}']={'nets_style':load(cv/f'nets_seed{seed}__team_ball_pool.pt')['features']}
    for m,methods in features.items():
        for method,parts in methods.items():
            for part,f in parts.items():
                assert f.shape==(len(data['rows'][part]),{'nets_style':864,'previous_single':2048,'three_ball':6144}[method]) and torch.isfinite(f).all() and not f.requires_grad
    return features,hashes


def feature_key(spec):
    return 'original' if spec['scope']=='alignment_only' else f"{'nets' if spec['method']=='nets_style' else 'ours'}_seed{spec['seed']}"


def fit(root,out,saved,spec,subset,feature,data,cfg,lock,resume):
    fo=out/'fits'/spec['fit_id'];fs=saved/'fits'/spec['fit_id'];fo.mkdir(parents=True,exist_ok=True);fs.mkdir(parents=True,exist_ok=True)
    if (fo/'results.json').exists():
        r=json.loads((fo/'results.json').read_text());assert file_hash(fs/'best.pt')==r['best_sha256'];return r
    ids=torch.tensor(subset['indices']);x=feature['Training'][ids];y=data['labels']['Training'][ids];rows=[data['rows']['Training'][i] for i in ids.tolist()]
    mean,std=training_scaling(x);x=(x-mean)/std;weights=len(y)/(2*torch.bincount(y,minlength=2).float());head=make_head(spec['method'],x.shape[1],spec['seed'])
    initial=cpu_state(head);opt=torch.optim.Adam(head.parameters(),lr=cfg['head_learning_rate'],foreach=False);rng=torch.Generator().manual_seed(spec['seed'])
    epoch=1;position=0;order=None;updates=0;history=[];best=None;best_epoch=None;meaningful=-1.;bad=0;online=0.;batches=0
    def state():
        return {'head_state':cpu_state(head),'optimizer_state':opt.state_dict(),'mean':mean,'std':std,'weights':weights,'indices':ids,'epoch':epoch,'position':position,'order':order,'updates':updates,'history':history,'best':best,'best_epoch':best_epoch,'meaningful':meaningful,'bad':bad,'online':online,'batches':batches,'shuffle_state':rng.get_state(),'fit_spec':spec,'execution_lock':lock}
    if (fs/'last.pt').exists():
        assert resume;st=torch.load(fs/'last.pt',weights_only=True);assert st['execution_lock']==lock and st['fit_spec']==spec
        assert torch.equal(ids,st['indices']) and torch.equal(mean,st['mean']) and torch.equal(std,st['std'])
        head.load_state_dict(st['head_state']);opt.load_state_dict(st['optimizer_state']);rng.set_state(st['shuffle_state'])
        epoch,position,order,updates,history,best,best_epoch,meaningful,bad,online,batches=[st[k] for k in ['epoch','position','order','updates','history','best','best_epoch','meaningful','bad','online','batches']]
    else:atomic_save(fs/'initial.pt',state())
    print('THREE_BALL_FIT_START',spec['fit_id'],flush=True)
    while epoch<=cfg['max_epochs'] and bad<cfg['patience']:
        if order is None:order=torch.randperm(len(x),generator=rng);position=0;online=0.;batches=0
        while position<len(x):
            chosen=order[position:position+cfg['batch_size']];online+=update(head,opt,x[chosen],y[chosen],weights,cfg);updates+=1;position+=len(chosen);batches+=1
            if updates%10==0:atomic_save(fs/'last.pt',state())
        metric,_=evaluate(head,feature['Validation'],data['labels']['Validation'],data['rows']['Validation'],mean,std,weights)
        if improved(metric,best):best=metric;best_epoch=epoch;atomic_save(fs/'best.pt',state())
        if metric['balanced_accuracy']>meaningful+cfg['meaningful_BACC_delta']:meaningful=metric['balanced_accuracy'];bad=0
        else:bad+=1
        history.append({'epoch':epoch,'updates':updates,'online_objective':online/batches,'Validation':metric,'best_epoch':best_epoch,'patience_used':bad})
        write(fo/'history.json',history);epoch+=1;position=0;order=None;atomic_save(fs/'last.pt',state())
        write(out/'live.json',{'status':'training','fit':spec,'epoch_completed':epoch-1,'updates':updates,'completed_fits':sum((out/'fits'/r['fit_id']/'results.json').exists() for r in json.loads((out/'schedule.json').read_text())),'planned_fits':54})
    selected=torch.load(fs/'best.pt',weights_only=True);head.load_state_dict(selected['head_state'])
    values={};metrics={}
    for part,f,truth,rr in [('Training_selected',feature['Training'][ids],y,rows),('Validation',feature['Validation'],data['labels']['Validation'],data['rows']['Validation'])]:metrics[part],values[part]=evaluate(head,f,truth,rr,mean,std,weights)
    assert metrics['Validation']==best
    assert any(not torch.equal(initial[k],v) for k,v in head.state_dict().items())
    atomic_save(fs/'evaluation.pt',values)
    r={'fit_spec':spec,'selected_epoch':selected['epoch'],'stopped_epoch':history[-1]['epoch'],'updates':updates,'history':history,'metrics':metrics,'best_checkpoint':str((fs/'best.pt').relative_to(root)),'best_sha256':file_hash(fs/'best.pt'),'evaluation':str((fs/'evaluation.pt').relative_to(root)),'evaluation_sha256':file_hash(fs/'evaluation.pt'),'upstream_updates':0}
    write(fo/'results.json',r);print('THREE_BALL_FIT_COMPLETE',spec['fit_id'],'ValBACC',round(best['balanced_accuracy'],5),flush=True);return r


def testing_features(root,out,saved,cfg,reference,data):
    assert (out/'selection_lock.json').exists()
    if (saved/'Testing_features.pt').exists():return torch.load(saved/'Testing_features.pt',map_location='cpu',weights_only=True)
    manifest=json.loads((root/'data/processed/two_second_v1/manifest.json').read_text())
    rows,counts,inputs,hashes,quality=load_partition(root,manifest,'Testing',list(UNION))
    prior=json.loads((root/'outputs/classification'/cfg['reference_study']/'Testing_selection.json').read_text());assert rows==prior['rows'] and hashes==prior['data_hashes']
    labels=torch.tensor([['picks','handoffs'].index(r['kind']) for r in rows]);assert len(rows)==178
    features={};ref=root/'outputs/checkpoints/classification'/cfg['reference_study']
    encoder_path=root/reference['encoder_path']
    for model in ['original']+[f'nets_seed{s}' for s in cfg['seeds']]:
        encoder=load_trainable_encoder(encoder_path,'cpu').eval().requires_grad_(False)
        if model!='original':encoder.load_state_dict(torch.load(ref/'fits'/f"nets-seed{model.split('seed')[1]}-pct100/best.pt",weights_only=True)['encoder_state'])
        with torch.inference_mode():f=torch.cat([nets_temporal_features(encoder,x) for x in inputs.split(32)])
        features[model]={'nets_style':f}
        if model!='original':torch.testing.assert_close(f,torch.load(ref/'fits'/f"nets-seed{model.split('seed')[1]}-pct100/Testing.pt",weights_only=True)['features'],atol=2e-5,rtol=2e-5)
    tokenizer,llm,llmcfg=load_frozen_v2_language(root,'mps');versions=[p._version for p in llm.parameters()]
    interface=json.loads((root/'outputs/classification'/cfg['reference_study']/'execution_protocol.json').read_text())['interface'];names=[f'{w} {g}' for w in ['Earlier','Middle','Later'] for g in ['Offense','Defense','Ball']]
    replay=[]
    for model in ['original']+[f'ours_seed{s}' for s in cfg['seeds']]:
        encoder=load_trainable_encoder(encoder_path,'cpu').eval().requires_grad_(False)
        if model=='original':state=torch.load(root/reference['alignment_path'],weights_only=True)['projector_state']
        else:
            st=torch.load(ref/'fits'/f"ours-seed{model.split('seed')[1]}-pct100/best.pt",weights_only=True);encoder.load_state_dict(st['encoder_state']);state=st['projector_state']
        projector=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512).eval().requires_grad_(False);projector.load_state_dict(state)
        values={'previous_single':[],'three_ball':[]}
        with torch.inference_mode():
            for start in range(0,len(inputs),4):
                x=inputs[start:start+4];w=temporal_windows(x);b=len(x);ctx=encoder(w.reshape(b*3,10,11,2))['context'].reshape(b,3,11,96)
                projected=projector(scaled_groups(pool_context(ctx).reshape(b,9,96))).to('mps');prefix,positions=named_prefix(tokenizer,llm,projected,names,interface)
                hidden=llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state
                values['previous_single'].append(hidden[:,-1].cpu());values['three_ball'].append(hidden[:,[positions[i] for i in [2,5,8]]].flatten(1).cpu())
                if start%64==0:write(out/'live.json',{'status':'Testing_frozen_feature_extraction','model':model,'completed':min(start+4,178),'total':178});print('THREE_BALL_TEST_FEATURES',model,start,flush=True)
        if model not in features:features[model]={}
        features[model].update({key:torch.cat(v) for key,v in values.items()})
        if model!='original':
            expected=torch.load(ref/'fits'/f"ours-seed{model.split('seed')[1]}-pct100/Testing.pt",weights_only=True)['features'];torch.testing.assert_close(features[model]['previous_single'],expected,atol=.002,rtol=.002);replay.append({'model':model,'max_absolute_delta':float((features[model]['previous_single']-expected).abs().max())})
        assert versions==[p._version for p in llm.parameters()] and all(not p.requires_grad and p.grad is None for p in llm.parameters())
    receipt={'features':features,'labels':labels,'rows':rows,'counts':counts,'quality':quality,'data_hashes':hashes,'previous_readout_replay':replay,'selection_lock_sha256':file_hash(out/'selection_lock.json')}
    atomic_save(saved/'Testing_features.pt',receipt);del llm;torch.mps.empty_cache();return receipt


def run(root,resume=False):
    torch.set_num_threads(2);root=Path(root);cfg=json.loads((root/CONFIG).read_text());name=cfg['run_name'];out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    out.mkdir(parents=True,exist_ok=True);saved.mkdir(parents=True,exist_ok=True)
    guard=(out/'process.lock').open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'complete.json').exists():raise FileExistsError('Completed study preserved')
    if (out/'execution_lock.json').exists() and not resume:raise FileExistsError('Existing run requires --resume')
    tick=time.time();refout=root/'outputs/classification'/cfg['reference_study'];refcp=root/'outputs/checkpoints/classification'/cfg['reference_study']
    reference=json.loads((root/'configs/activity_nets_language_label_budget.json').read_text());prep=json.loads((refout/'preparation.json').read_text())
    assert file_hash(root/prep['data_cache'])==prep['data_cache_sha256'];data=torch.load(root/prep['data_cache'],weights_only=True)
    subsets={r['key']:r for r in json.loads((refout/'subsets.json').read_text())};features,hashes=load_features(root,cfg,data)
    for p in [CONFIG,'src/training/activity_three_ball_heads.py','src/models/activity_label_budget.py','src/models/activity_finetuning.py','src/models/temporal_team_language.py','src/evaluation/activity_readouts.py','src/models/language_v2.py','src/training/activity_label_budget.py','src/training/activity_no_alignment.py',str((refout/'subsets.json').relative_to(root)),prep['data_cache'],reference['encoder_path'],reference['alignment_path']]:hashes[p]=file_hash(root/p)
    for method in ['nets','ours']:
        for seed in cfg['seeds']:
            p=refcp/'fits'/f'{method}-seed{seed}-pct100/best.pt';r=json.loads((refout/'fits'/f'{method}-seed{seed}-pct100/results.json').read_text());assert file_hash(p)==r['best_checkpoint_sha256'];hashes[str(p.relative_to(root))]=r['best_checkpoint_sha256']
    schedule=[]
    for seed in cfg['seeds']:
        for pct in cfg['fractions_percent']:
            for method in cfg['methods']:schedule.append({'scope':'alignment_only','method':method,'seed':seed,'pct':pct,'subset_key':f'seed{seed}-pct{pct:03d}','fit_id':f'alignment_only-{method}-seed{seed}-pct{pct:03d}'})
    for seed in cfg['seeds']:
        for method in cfg['methods']:schedule.append({'scope':'activity_adapted','method':method,'seed':seed,'pct':100,'subset_key':f'seed{seed}-pct100','fit_id':f'activity_adapted-{method}-seed{seed}-pct100'})
    protocol={'config':cfg,'authorized_action':'User requested three-output classification and comparison with NETS and previous model','created_UTC':datetime.now(timezone.utc).isoformat(),'counts':{p:{'scenes':len(data['rows'][p]),'classes':torch.bincount(data['labels'][p],minlength=2).tolist(),'games':sorted({r['game_id'] for r in data['rows'][p]})} for p in ['Training','Validation']},'class_order':['picks','handoffs'],'Testing_authorized_after_all_54_Validation_selections':True,'Testing_disclosure':'Same178Testing scenes previously inspected; development-informed','trainability':'Classifier only, all feature-producing weights fixed; source weights and geometry probe weights not trained here','paired_data':'Same subset IDs across all3methods; original features at every low-label point; adapted features100%only'}
    # Preflight checks no optimizer steps; all feature parameters absent from head optimizer.
    from copy import deepcopy
    checks=[]
    for method in cfg['methods']:
        f=features['original'][method]['Training'];ids=torch.tensor(subsets['seed42-pct005']['indices']);x=f[ids[:8]];y=data['labels']['Training'][ids[:8]];weights=28/(2*torch.bincount(data['labels']['Training'][ids],minlength=2).float());h=make_head(method,f.shape[1],42);h2=deepcopy(h)
        nn.functional.cross_entropy(h(x),y,weight=weights).backward()
        for offset in range(0,len(x),4): (nn.functional.cross_entropy(h2(x[offset:offset+4]),y[offset:offset+4],weight=weights,reduction='sum')/weights[y].sum()).backward()
        for a,b in zip(h.parameters(),h2.parameters()):torch.testing.assert_close(a.grad,b.grad,atol=2e-5,rtol=2e-4)
        checks.append({'method':method,'width':f.shape[1],'weighted_microbatch_gradient_matches_full_batch':True,'upstream_optimizer_parameters':0})
    if not (out/'execution_lock.json').exists():
        write(out/'protocol.json',protocol);write(out/'schedule.json',schedule);write(out/'source_hashes.json',hashes);write(out/'preflight.json',{'status':'PASS','checks':checks,'optimizer_steps':0})
        for p in [CONFIG,'src/training/activity_three_ball_heads.py']:
            d=out/'sources'/p;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/p,d)
        write(out/'execution_lock.json',{p:file_hash(out/p) for p in ['protocol.json','schedule.json','source_hashes.json','preflight.json']})
    else:assert json.loads((out/'source_hashes.json').read_text())==hashes and json.loads((out/'schedule.json').read_text())==schedule
    lock=json.loads((out/'execution_lock.json').read_text())
    for p,h in lock.items():assert file_hash(out/p)==h
    results=[]
    for spec in schedule:results.append(fit(root,out,saved,spec,subsets[spec['subset_key']],features[feature_key(spec)][spec['method']],data,cfg,lock,resume))
    selection=[{'fit':r['fit_spec'],'selected_epoch':r['selected_epoch'],'best_sha256':r['best_sha256'],'checkpoint':r['best_checkpoint']} for r in results]
    if (out/'selection_lock.json').exists():assert json.loads((out/'selection_lock.json').read_text())==selection
    else:write(out/'selection_lock.json',selection)
    tests=testing_features(root,out,saved,cfg,reference,data)
    assert tests['selection_lock_sha256']==file_hash(out/'selection_lock.json')
    for spec,result in zip(schedule,results):
        fs=saved/'fits'/spec['fit_id'];st=torch.load(fs/'best.pt',weights_only=True);head=make_head(spec['method'],st['mean'].numel(),spec['seed']);head.load_state_dict(st['head_state'])
        m,v=evaluate(head,tests['features'][feature_key(spec)][spec['method']],tests['labels'],tests['rows'],st['mean'],st['std'],st['weights']);atomic_save(fs/'Testing.pt',v)
        write(out/'fits'/spec['fit_id']/'Testing.json',{'fit_spec':spec,'Testing':m,'selected_checkpoint_sha256':result['best_sha256'],'prediction_sha256':file_hash(fs/'Testing.pt'),'optimizer_steps':0})
    for p,h in hashes.items():assert file_hash(root/p)==h,p
    write(out/'complete.json',{'status':'complete','fits':54,'Testing_inferences':54,'elapsed_seconds':time.time()-tick,'originals_preserved':True,'upstream_optimizer_steps':0})
    write(out/'live.json',{'status':'complete','fits':54,'Testing_inferences':54})
    print('THREE_BALL_CLASSIFICATION_COMPLETE',round(time.time()-tick,1),'seconds',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--train',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if not args.train:raise SystemExit('Explicit --train required')
    run(Path(__file__).resolve().parents[2],args.resume)
