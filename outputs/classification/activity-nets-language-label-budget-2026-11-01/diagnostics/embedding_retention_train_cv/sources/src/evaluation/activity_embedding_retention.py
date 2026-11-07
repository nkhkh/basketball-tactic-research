"""Frozen-stage geometry recovery diagnostics on Training/Validation only.

Fits analytical ridge readouts, never updates a research model or opens Testing.
"""
from pathlib import Path
import json
import csv
import time
import shutil
import torch
from src.data.movement_pairs import file_hash
from src.data.temporal_team import temporal_windows, pool_context, UNION
from src.models.temporal_team_language import TemporalTeamProjector, scaled_groups
from src.models.activity_finetuning import load_trainable_encoder

NAME = 'activity-nets-language-label-budget-2026-11-01'
ALPHAS = (.01, .1, 1.)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def geometry_targets(x):
    """Permutation-invariant scene targets; no provider activity labels."""
    w=temporal_windows(x).double()  # N,3,10,11,2
    ends=w[:,:,[0,-1]]
    ball=ends[:,:,:,10]
    distances=(ends[:,:,:,:5]-ball[:,:,:,None]).norm(dim=-1)
    values,indices=distances.sort(dim=-1)
    defense=(ends[:,:,:,5:10]-ball[:,:,:,None]).norm(dim=-1).sort(dim=-1).values
    ordered=ends[:,:,:,:5].gather(3,indices[...,None].expand(-1,-1,-1,-1,2))
    pair=(ordered[:,:,:,0]-ordered[:,:,:,1]).norm(dim=-1)
    global_d=torch.stack([(ball-ends[:,:,:,:5].mean(3)).norm(dim=-1),
                          (ball-ends[:,:,:,5:10].mean(3)).norm(dim=-1)],-1)
    full_d=(x[:,:,:5]-x[:,:,10,None]).norm(dim=-1)
    nearest=full_d.argmin(-1)
    window_nearest=(w[:,:,:,:5]-w[:,:,:,10,None]).norm(dim=-1).argmin(-1)
    binary=torch.cat([(nearest[:,1:]!=nearest[:,:-1]).any(1,keepdim=True),
                      (window_nearest[:,:,1:]!=window_nearest[:,:,:-1]).any(2),
                      (nearest[:,0]!=nearest[:,-1])[:,None]],1).double()
    groups={
        'nearest_two_ball_distances_ft':values[:,:,:,:2].flatten(1),
        'other_three_ball_distances_ft':values[:,:,:,2:].flatten(1),
        'nearest_two_defender_ball_distances_ft':defense[:,:,:,:2].flatten(1),
        'two_nearest_attackers_separation_ft':pair.flatten(1),
        'ball_team_centroid_distances_ft':global_d.flatten(1),
        'within_window_nearest_two_distance_change_ft':(values[:,:,1,:2]-values[:,:,0,:2]).flatten(1),
    }
    return groups,binary


def kernels(train, val):
    """Fit all normalization/bandwidth on Training; width-normalized kernels."""
    train=train.double();val=val.double()
    mean=train.mean(0);std=train.std(0,correction=0);std=torch.where(std<1e-6,1.,std)
    a=(train-mean)/std;b=(val-mean)/std
    ka=a@a.T/a.shape[1];kb=b@a.T/a.shape[1]
    d=(ka.diag()[:,None]+ka.diag()[None,:]-2*ka).clamp_min(0)
    dv=((b*b).mean(1)[:,None]+ka.diag()[None,:]-2*kb).clamp_min(0)
    bandwidth=float(d[torch.triu_indices(len(a),len(a),1).unbind()].median())
    bandwidth=max(bandwidth,1e-12)
    eig=torch.linalg.eigvalsh(ka).clamp_min(0);p=eig/eig.sum().clamp_min(1e-12)
    rank=float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum()))
    return {'linear':(ka,kb),'rbf':(torch.exp(-d/(2*bandwidth)),torch.exp(-dv/(2*bandwidth)))}, {'feature_width':a.shape[1],'sample_effective_rank_Training':rank,'rbf_bandwidth_Training_median_squared_distance':bandwidth,'Validation_standardized_RMS':float(b.square().mean().sqrt())},mean,std


def predict_ridge(ktrain,kval,y,alpha):
    ym=y.mean(0);ys=y.std(0,correction=0).clamp_min(1e-6)
    target=(y-ym)/ys
    coefficient=torch.linalg.solve(ktrain+alpha*len(y)*torch.eye(len(y),dtype=y.dtype),target)
    return (kval@coefficient)*ys+ym,coefficient,ym,ys


def auc(y, s):
    pos=s[y==1];neg=s[y==0]
    if len(pos)==0 or len(neg)==0:return None
    return float(((pos[:,None]>neg).double()+.5*(pos[:,None]==neg).double()).mean())


def metrics(y, pred, train_y, groups, binary_names):
    result={};start=0
    for name,width in groups:
        truth=y[:,start:start+width];p=pred[:,start:start+width];baseline=train_y[:,start:start+width].mean(0)
        sse=(p-truth).square().sum(0)
        r2=1-sse/(truth-truth.mean(0)).square().sum(0).clamp_min(1e-12)
        skill=1-sse/(truth-baseline).square().sum(0).clamp_min(1e-12)
        result[name]={'R2_mean':float(r2.mean()),'skill_vs_Training_mean':float(skill.mean()),'MAE_ft':float((p-truth).abs().mean()),'target_dimensions':width}
        start+=width
    for j,name in enumerate(binary_names):
        truth=y[:,start+j];p=pred[:,start+j];hard=p>=.5
        recalls=[float((hard[truth==c]==bool(c)).double().mean()) if (truth==c).any() else None for c in [0,1]]
        result[name]={'balanced_accuracy':sum(recalls)/2 if None not in recalls else None,'ROC_AUC':auc(truth,p),'Brier_raw_score':float((p-truth).square().mean()),'n_negative':int((truth==0).sum()),'n_positive':int((truth==1).sum())}
    return result


def run(root):
    torch.set_num_threads(2);start=time.time();root=Path(root)
    dest=root/'outputs/classification'/NAME/'diagnostics/embedding_retention'
    cache=root/'outputs/checkpoints/classification'/NAME/'embedding_retention'
    if (dest/'complete.json').exists():raise FileExistsError('Preserve completed diagnostic; read saved results')
    dest.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((root/'configs/activity_nets_language_label_budget.json').read_text())
    base=root/'outputs/checkpoints/classification'/NAME;out=root/'outputs/classification'/NAME
    hashes={}
    def checked(path,expected=None):
        path=Path(path);h=file_hash(path)
        if expected:assert h==expected,str(path)
        hashes[str(path.relative_to(root))]=h
        return torch.load(path,map_location='cpu',weights_only=True)
    prep=json.loads((out/'preparation.json').read_text())
    data=checked(root/prep['data_cache'],prep['data_cache_sha256'])
    inputs=data['inputs'];rows=data['rows']
    assert set(inputs)=={'Training','Validation'} and len(inputs['Training'])==565 and len(inputs['Validation'])==184
    assert not {r['game_id'] for r in rows['Training']}&{r['game_id'] for r in rows['Validation']}
    assert data['observed_offsets']==list(UNION)
    gt={p:geometry_targets(x) for p,x in inputs.items()}
    groups=[(k,v.shape[1]) for k,v in gt['Training'][0].items()]
    binary_names=['any_nearest_attacker_change_17points','Earlier_nearest_attacker_change','Middle_nearest_attacker_change','Later_nearest_attacker_change','first_last_nearest_attacker_different']
    targets={p:torch.cat([*g.values(),b],1) for p,(g,b) in gt.items()}
    torch.manual_seed(314159);permutation=torch.randperm(565)
    protocol={'status':'EXPLORATORY_TRAINING_VALIDATION_EMBEDDING_RETENTION','scope':'Original alignment and six100%-budget selected models, frozen copies; no Testing data opened',
        'targets':'Coordinate-derived geometry only, not activity labels or verified possession/contact. Permutation-invariant sorted distances and nearest-identity continuity.',
        'continuous_groups':groups,'binary_targets':binary_names,'Training_count':565,'Validation_count':184,
        'readouts':['closed-form linear kernel ridge','closed-form RBF kernel ridge'],
        'alpha_grid_fixed_before_scores':ALPHAS,'reference_alpha':.1,'regularization':'K+alpha*n*I, width-normalized linear kernel; RBF median Training squared-distance bandwidth',
        'normalization':'Feature and target means/std Training only; no hyperparameter selection. All three fixed strengths reported; alpha.1 is declared reference.',
        'control':'Training target permutation seed314159, same readout and all hyperparameters, Validation targets unchanged',
        'interpretation':'Readout recovery, not a proof of information destruction or causal pooling effect. Different widths/invariance/nonlinearities affect decodability. Both supervised pipelines contain565activity-label training in selected weights; geometry readouts add no activity labels.',
        'Qwen':'Reuse saved last-input hidden features only, no new Qwen forwards. OriginalBTraining cache exact-match validated before originalValidation reuse.',
        'Testing_opened':False,'original_model_optimizer_steps':0,'new_probe_optimizer_steps':0,'probe_fitting':'Analytical linear solves using Training geometry targets only'}
    write(dest/'protocol.json',protocol)
    for file in ['src/evaluation/activity_embedding_retention.py','src/models/activity_label_budget.py','src/models/activity_finetuning.py','src/models/movement.py','src/models/temporal_team_language.py','src/data/temporal_team.py']:
        hashes[file]=file_hash(root/file);p=dest/'sources'/file;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/file,p)
    checked(root/cfg['encoder_path'],cfg['encoder_sha256'])
    mlp_source=checked(root/cfg['alignment_path'],cfg['alignment_sha256'])['projector_state']
    initial=checked(base/'initial_features.pt')
    previous=checked(root/'outputs/checkpoints/classification/activity-v2-temporal-team-finetuning-2026-10-31/B/initial_features.pt')
    assert torch.equal(initial['ours'],previous['Training'])
    results=[];checks=[]
    raw={p:x.flatten(1) for p,x in inputs.items()}
    # Positive control has targets explicitly as features: probe/numerical plumbing, not model evidence.
    positive={p:targets[p].clone() for p in targets}
    def probe(model,stage,features):
        kk,description,mean,std=kernels(features['Training'],features['Validation'])
        row={'model':model,'stage':stage,**description,'readouts':{}}
        saved={'Training_rows':rows['Training'],'Validation_rows':rows['Validation'],'feature_mean':mean,'feature_std':std,'description':description,'predictions':{}}
        for kernel,(ktrain,kval) in kk.items():
            for alpha in ALPHAS:
                for control,y in [('real',targets['Training']),('permuted',targets['Training'][permutation])]:
                    prediction,coef,ym,ys=predict_ridge(ktrain,kval,y,alpha)
                    key=f'{kernel}/alpha{alpha}/{control}'
                    row['readouts'][key]=metrics(targets['Validation'],prediction,targets['Training'],groups,binary_names)
                    saved['predictions'][key]={'Validation_prediction':prediction,'coefficient':coef,'target_mean':ym,'target_std':ys}
        torch.save(saved,cache/f'{model}__{stage}__probe.pt')
        results.append(row);write(dest/'results.partial.json',results)
        m=row['readouts']['rbf/alpha0.1/real']
        print('RETENTION',model,stage,'nearestR2',round(m['nearest_two_ball_distances_ft']['R2_mean'],3),'switchAUC',round(m[binary_names[0]]['ROC_AUC'],3),flush=True)
    probe('coordinate_control','raw_xy_17x11x2',raw)
    probe('plumbing_positive_control','targets_explicitly_present',positive)
    for model in ['original_alignment']+[f'{m}_seed{s}' for m in ['ours','nets'] for s in [42,7,123]]:
        encoder=load_trainable_encoder(root/cfg['encoder_path'],'cpu');encoder.eval();encoder.requires_grad_(False)
        projector=None;ev=None
        if model=='original_alignment':
            state=mlp_source;qwen=previous
        else:
            method,seed=model.split('_seed');fit=f'{method}-seed{seed}-pct100'
            r=json.loads((out/'fits'/fit/'results.json').read_text())
            state_full=checked(root/r['best_checkpoint'],r['best_checkpoint_sha256'])
            assert state_full['indices'].tolist()==list(range(565))
            encoder.load_state_dict(state_full['encoder_state']);state=state_full['projector_state']
            ev=checked(root/r['evaluation'],r['evaluation_sha256'])
            for part,key in [('Training','Training_selected'),('Validation','Validation')]:assert ev['data'][key]['rows']==rows[part]
            qwen={p:ev['data'][k]['features'] for p,k in [('Training','Training_selected'),('Validation','Validation')]} if method=='ours' else None
        if state is not None:
            projector=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512);projector.load_state_dict(state);projector.eval();projector.requires_grad_(False)
        parameter_versions=[p._version for p in encoder.parameters()]
        features={stage:{} for stage in ['individual_lstm','context_before_pool','team_ball_pool']+(['projected_9tokens','Qwen_last_input'] if projector is not None else [])}
        with torch.inference_mode():
            for part,x in inputs.items():
                chunks={s:[] for s in features}
                for block in x.split(32):
                    w=temporal_windows(block);b=len(block);enc=encoder(w.reshape(b*3,10,11,2))
                    context=enc['context'].reshape(b,3,11,96)
                    pooled=scaled_groups(pool_context(context).reshape(b,9,96))
                    chunks['individual_lstm'].append(enc['individual'].reshape(b,-1))
                    chunks['context_before_pool'].append(context.flatten(1))
                    chunks['team_ball_pool'].append(pooled.flatten(1))
                    if projector is not None:chunks['projected_9tokens'].append(projector(pooled).flatten(1))
                for stage in chunks:
                    features[stage][part]=qwen[part] if stage=='Qwen_last_input' else torch.cat(chunks[stage])
            # Existing NETS features provide an independent exact-path replay check.
            if model.startswith('nets'):
                for part,key in [('Training','Training_selected'),('Validation','Validation')]:torch.testing.assert_close(features['team_ball_pool'][part],ev['data'][key]['features'],atol=2e-5,rtol=2e-5)
            if model=='original_alignment':torch.testing.assert_close(features['team_ball_pool']['Training'],initial['nets'],atol=2e-5,rtol=2e-5)
            # Demonstrate invariance of all geometry targets to player permutations.
            perm=torch.tensor([3,0,4,1,2,8,5,9,6,7,10]);a,b=geometry_targets(inputs['Training'][:8,:,perm])
            for key in a:torch.testing.assert_close(a[key],gt['Training'][0][key][:8])
            torch.testing.assert_close(b,gt['Training'][1][:8])
        assert parameter_versions==[p._version for p in encoder.parameters()] and all(p.grad is None for p in encoder.parameters())
        checks.append({'model':model,'model_unchanged':True,'Training_Validation_only':True,'geometry_target_permutation_invariance':True,'saved_NETS_pool_replay':True if model.startswith('nets') or model=='original_alignment' else None})
        for stage,f in features.items():probe(model,stage,f)
        del encoder,projector,features
    write(dest/'results.json',results);write(dest/'source_hashes.json',hashes)
    for path,sha in hashes.items():assert file_hash(root/path)==sha,path
    # Replay metrics from separately serialized probe predictions.
    for row in results:
        saved=torch.load(cache/f"{row['model']}__{row['stage']}__probe.pt",map_location='cpu',weights_only=True)
        for key,v in saved['predictions'].items():assert metrics(targets['Validation'],v['Validation_prediction'],targets['Training'],groups,binary_names)==row['readouts'][key]
    write(dest/'verification.json',{'status':'PASS','checks':checks,'source_hashes_unchanged':True,'all_serialized_probe_predictions_replayed':True,'originalBTraining_Qwen_cache_bit_identical':True,'Testing_opened':False,'Qwen_forwards':0,'original_model_optimizer_steps':0})
    torch.save({'targets':targets,'groups':groups,'binary_names':binary_names,'rows':rows,'Training_target_permutation':permutation},cache/'targets.pt')
    write(dest/'complete.json',{'status':'complete','stages':len(results),'probe_readouts_per_stage':12,'elapsed_seconds':time.time()-start,'verification':'PASS'})
    print('RETENTION_COMPLETE',len(results),'stages',round(time.time()-start,1),'seconds',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
