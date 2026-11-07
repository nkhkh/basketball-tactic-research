"""Training-game-CV follow-up to the fixed-strength frozen embedding review.

The initial fixed-alpha results remain preserved. This follow-up was motivated by
strong regularization sensitivity and the explicit-target plumbing control; it
uses Training-only game folds to choose strength, not Validation or Testing.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,time,shutil
import torch
from src.evaluation.activity_embedding_retention import geometry_targets,kernels,predict_ridge,metrics,write,NAME
from src.data.temporal_team import temporal_windows,pool_context,UNION
from src.models.temporal_team_language import scaled_groups,TemporalTeamProjector
from src.models.activity_finetuning import load_trainable_encoder
from src.data.movement_pairs import file_hash

ALPHAS=(1e-6,1e-5,1e-4,1e-3,1e-2,.1)


def game_cv_predict(train,val,y,folds,groups):
    """Choose alpha per target family by Training held-game standardized MSE."""
    sizes=[n for _,n in groups]+[1]*5
    loss={kernel:torch.zeros(len(ALPHAS),len(sizes),dtype=torch.float64) for kernel in ['linear','rbf']}
    oof={kernel:torch.empty(len(ALPHAS),len(y),y.shape[1],dtype=torch.float64) for kernel in loss}
    for mask in folds:
        kk,_,_,_=kernels(train[~mask],train[mask])
        for kernel,(kt,kv) in kk.items():
            for ai,alpha in enumerate(ALPHAS):
                pred,*_=predict_ridge(kt,kv,y[~mask],alpha)
                oof[kernel][ai,mask]=pred
                err=((pred-y[mask])/y[~mask].std(0,correction=0).clamp_min(1e-6)).square()
                start=0
                for j,n in enumerate(sizes):
                    loss[kernel][ai,j]+=err[:,start:start+n].mean(1).sum()
                    start+=n
    kk,description,mean,std=kernels(train,val)
    torch.manual_seed(314159);permutation=torch.randperm(len(y))
    out={};states={}
    for kernel,(kt,kv) in kk.items():
        best=loss[kernel].argmin(0)
        candidates={};null={};coefficients={}
        for ai in set(best.tolist()):
            candidates[ai],coef,ym,ys=predict_ridge(kt,kv,y,ALPHAS[ai]);coefficients[f'real_{ai}']={'coefficient':coef,'target_mean':ym,'target_std':ys}
            null[ai],coef,ym,ys=predict_ridge(kt,kv,y[permutation],ALPHAS[ai]);coefficients[f'permuted_{ai}']={'coefficient':coef,'target_mean':ym,'target_std':ys}
        pred=torch.empty(len(val),y.shape[1],dtype=torch.float64);control=pred.clone();cvpred=torch.empty_like(y)
        start=0;chosen={}
        names=[n for n,_ in groups]+['any_nearest_attacker_change_17points','Earlier_nearest_attacker_change','Middle_nearest_attacker_change','Later_nearest_attacker_change','first_last_nearest_attacker_different']
        for j,n in enumerate(sizes):
            ai=int(best[j]);pred[:,start:start+n]=candidates[ai][:,start:start+n];control[:,start:start+n]=null[ai][:,start:start+n];cvpred[:,start:start+n]=oof[kernel][ai,:,start:start+n]
            chosen[names[j]]=ALPHAS[ai];start+=n
        out[kernel]={'Validation_prediction':pred,'permuted_Validation_prediction':control,'Training_oof_prediction':cvpred,'selected_alpha':chosen,'Training_CV_standardized_MSE':(loss[kernel]/len(y)).tolist()}
        states[kernel]=coefficients
    return out,description,{'feature_mean':mean,'feature_std':std,'solutions':states}


def run(root):
    torch.set_num_threads(2);tick=time.time();root=Path(root)
    dest=root/'outputs/classification'/NAME/'diagnostics/embedding_retention_train_cv'
    saved=root/'outputs/checkpoints/classification'/NAME/'embedding_retention_train_cv'
    if (dest/'complete.json').exists():raise FileExistsError('Completed review preserved')
    dest.mkdir(parents=True,exist_ok=True);saved.mkdir(parents=True,exist_ok=True)
    prior=root/'outputs/classification'/NAME/'diagnostics/embedding_retention'
    assert json.loads((prior/'verification.json').read_text())['status']=='PASS'
    hashes={};cfg=json.loads((root/'configs/activity_nets_language_label_budget.json').read_text())
    base=root/'outputs/checkpoints/classification'/NAME;out=root/'outputs/classification'/NAME
    def checked(path,expected=None):
        h=file_hash(path)
        if expected:assert h==expected
        hashes[str(path.relative_to(root))]=h
        return torch.load(path,map_location='cpu',weights_only=True)
    prep=json.loads((out/'preparation.json').read_text());data=checked(root/prep['data_cache'],prep['data_cache_sha256'])
    inputs=data['inputs'];rows=data['rows'];assert set(inputs)=={'Training','Validation'}
    assert len(inputs['Training'])==565 and len(inputs['Validation'])==184
    games=sorted({r['game_id'] for r in rows['Training']});assert len(games)==6 and not set(games)&{r['game_id'] for r in rows['Validation']}
    folds=[torch.tensor([r['game_id']==g for r in rows['Training']]) for g in games]
    gt={p:geometry_targets(x) for p,x in inputs.items()};groups=[(k,v.shape[1]) for k,v in gt['Training'][0].items()]
    binary_names=['any_nearest_attacker_change_17points','Earlier_nearest_attacker_change','Middle_nearest_attacker_change','Later_nearest_attacker_change','first_last_nearest_attacker_different']
    targets={p:torch.cat([*a.values(),b],1) for p,(a,b) in gt.items()}
    protocol={'created_UTC':datetime.now(timezone.utc).isoformat(),'status':'EXPLORATORY_FOLLOWUP_TRAINING_GAME_CV','motivation':'Prior fixed-strength probes showed regularization sensitivity and an overly shrunk explicit-target positive control. Prior scores and source preserved; this follow-up not blind to those Validation results.',
        'scope':'Same31frozen stages; original alignment plus six selected100% models. Only565Training and184Validation coordinates; noTestingdata or newQwenforwards.',
        'selection':'Leave-one-Training-game-out6folds. Feature/target scalers and RBF median bandwidth fitted on each fold Training only. Select alpha per target family and kernel using aggregate standardized squared error across held-game scenes. Refit on all565Training. Validation used only for reported recovery, not strength selection.',
        'alphas_predeclared_before_followup':ALPHAS,'ties':'First/smallest alpha','kernels':['linear width-normalized','RBF Training median distance'],
        'folds':[{'held_Training_game':g,'held_count':int(m.sum()),'fit_count':int((~m).sum())} for g,m in zip(games,folds)],
        'groups':groups,'binary_targets':binary_names,'control':'Training targets permuted seed314159, same real-target-CV-selected alpha; not expert contact/possession labels',
        'limits':'Posthoc exploratory ability of readouts, not information-theoretic loss or a causal ablation. CV draws only6Traininggames; reused184Validation remains development data. No activity labels supplied to new probes, but existing adapted checkpoints used565activitylabels.',
        'new_original_model_optimizer_steps':0,'probe_fitting':'Analytical linear solves, no optimizer'}
    write(dest/'protocol.json',protocol)
    for file in ['src/evaluation/activity_embedding_retention_cv.py','src/evaluation/activity_embedding_retention.py','src/data/temporal_team.py','src/models/movement.py','src/models/temporal_team_language.py','src/models/activity_finetuning.py']:
        hashes[file]=file_hash(root/file);p=dest/'sources'/file;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/file,p)
    checked(root/cfg['encoder_path'],cfg['encoder_sha256']);mlp=checked(root/cfg['alignment_path'],cfg['alignment_sha256'])['projector_state']
    initial=checked(base/'initial_features.pt');previous=checked(root/'outputs/checkpoints/classification/activity-v2-temporal-team-finetuning-2026-10-31/B/initial_features.pt');assert torch.equal(initial['ours'],previous['Training'])
    results=[]
    def probe(model,stage,features):
        predictions,desc,solutions=game_cv_predict(features['Training'],features['Validation'],targets['Training'],folds,groups)
        row={'model':model,'stage':stage,**desc,'readouts':{}}
        for kernel,v in predictions.items():
            row['readouts'][kernel]={'selected_alpha':v['selected_alpha'],'Validation':metrics(targets['Validation'],v['Validation_prediction'],targets['Training'],groups,binary_names),'permuted_Validation':metrics(targets['Validation'],v['permuted_Validation_prediction'],targets['Training'],groups,binary_names),'Training_oof':metrics(targets['Training'],v['Training_oof_prediction'],targets['Training'],groups,binary_names),'Training_CV_standardized_MSE':v['Training_CV_standardized_MSE']}
        torch.save({'predictions':predictions,'solutions':solutions,'features':features},saved/f'{model}__{stage}.pt')
        results.append(row);write(dest/'results.partial.json',results)
        r=row['readouts']['linear']['Validation'];print('RETENTION_CV',model,stage,'localR2',round(r['nearest_two_ball_distances_ft']['R2_mean'],3),'switchAUC',round(r[binary_names[0]]['ROC_AUC'],3),flush=True)
    probe('coordinate_control','raw_xy_17x11x2',{p:x.flatten(1) for p,x in inputs.items()})
    probe('plumbing_positive_control','targets_explicitly_present',targets)
    checks=[]
    for model in ['original_alignment']+[f'{m}_seed{s}' for m in ['ours','nets'] for s in [42,7,123]]:
        encoder=load_trainable_encoder(root/cfg['encoder_path'],'cpu');encoder.eval();encoder.requires_grad_(False)
        projector=None;ev=None
        if model=='original_alignment':state=mlp;qwen=previous
        else:
            method,seed=model.split('_seed');fit=f'{method}-seed{seed}-pct100';r=json.loads((out/'fits'/fit/'results.json').read_text())
            bundle=checked(root/r['best_checkpoint'],r['best_checkpoint_sha256']);assert bundle['indices'].tolist()==list(range(565));encoder.load_state_dict(bundle['encoder_state']);state=bundle['projector_state']
            ev=checked(root/r['evaluation'],r['evaluation_sha256'])
            for part,key in [('Training','Training_selected'),('Validation','Validation')]:assert ev['data'][key]['rows']==rows[part]
            qwen={p:ev['data'][k]['features'] for p,k in [('Training','Training_selected'),('Validation','Validation')]} if method=='ours' else None
        if state is not None:
            projector=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512);projector.load_state_dict(state);projector.eval();projector.requires_grad_(False)
        versions=[p._version for p in encoder.parameters()];features={s:{} for s in ['individual_lstm','context_before_pool','team_ball_pool']+(['projected_9tokens','Qwen_last_input'] if projector is not None else [])}
        with torch.inference_mode():
            for part,x in inputs.items():
                chunks={s:[] for s in features}
                for block in x.split(32):
                    w=temporal_windows(block);b=len(block);enc=encoder(w.reshape(b*3,10,11,2));context=enc['context'].reshape(b,3,11,96);pooled=scaled_groups(pool_context(context).reshape(b,9,96))
                    chunks['individual_lstm'].append(enc['individual'].reshape(b,-1));chunks['context_before_pool'].append(context.flatten(1));chunks['team_ball_pool'].append(pooled.flatten(1))
                    if projector is not None:chunks['projected_9tokens'].append(projector(pooled).flatten(1))
                for stage in features:features[stage][part]=qwen[part] if stage=='Qwen_last_input' else torch.cat(chunks[stage])
            if model.startswith('nets'):
                for p,k in [('Training','Training_selected'),('Validation','Validation')]:torch.testing.assert_close(features['team_ball_pool'][p],ev['data'][k]['features'],atol=2e-5,rtol=2e-5)
            if model=='original_alignment':torch.testing.assert_close(features['team_ball_pool']['Training'],initial['nets'],atol=2e-5,rtol=2e-5)
        assert versions==[p._version for p in encoder.parameters()] and all(p.grad is None for p in encoder.parameters())
        checks.append({'model':model,'parameters_unchanged':True,'gradients_absent':True})
        for stage,f in features.items():probe(model,stage,f)
    write(dest/'results.json',results);write(dest/'source_hashes.json',hashes)
    torch.save({'targets':targets,'groups':groups,'binary_names':binary_names,'rows':rows,'folds':folds},saved/'targets.pt')
    for path,sha in hashes.items():assert file_hash(root/path)==sha
    for row in results:
        v=torch.load(saved/f"{row['model']}__{row['stage']}.pt",weights_only=True)
        for kernel,s in v['predictions'].items():
            assert metrics(targets['Validation'],s['Validation_prediction'],targets['Training'],groups,binary_names)==row['readouts'][kernel]['Validation']
            assert metrics(targets['Validation'],s['permuted_Validation_prediction'],targets['Training'],groups,binary_names)==row['readouts'][kernel]['permuted_Validation']
    write(dest/'verification.json',{'status':'PASS','frozen_model_checks':checks,'saved_probe_metric_replay':True,'all_source_hashes_unchanged':True,'initialQwenBTrainingcache_bit_identical':True,'Training_game_fold_disjointness':True,'Testing_opened':False,'Qwen_forwards':0,'model_optimizer_steps':0})
    write(dest/'complete.json',{'status':'complete','stages':len(results),'elapsed_seconds':time.time()-tick,'verification':'PASS'})
    print('RETENTION_CV_COMPLETE',round(time.time()-tick,1),'seconds',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
