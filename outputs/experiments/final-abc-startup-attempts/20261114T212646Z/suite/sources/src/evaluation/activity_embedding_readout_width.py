"""Same-width frozen-readout controls using already extracted Qwen features."""
from pathlib import Path
import json,time,shutil
import torch
from src.evaluation.activity_embedding_retention import NAME,write,metrics
from src.evaluation.activity_embedding_retention_cv import game_cv_predict,ALPHAS
from src.data.movement_pairs import file_hash


def run(root):
    torch.set_num_threads(2);tick=time.time();root=Path(root)
    base=root/'outputs/classification'/NAME/'diagnostics';cp=root/'outputs/checkpoints/classification'/NAME
    assert json.loads((base/'embedding_token_readouts/verification.json').read_text())['status']=='PASS'
    dest=base/'embedding_readout_width';dest.mkdir(parents=True,exist_ok=True);saved=cp/'embedding_readout_width';saved.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():raise FileExistsError('Preserve completed diagnostic')
    d=torch.load(cp/'embedding_retention_train_cv/targets.pt',weights_only=True)
    target,groups,names,folds=[d[k] for k in ['targets','groups','binary_names','folds']]
    protocol={'status':'POSTHOC_DIMENSION_CONTROL','motivation':'ThreeBall/ninevector readouts change width. Followup after seeing earlier scores; no blind confirmation claim.',
        'readouts':['mean_three_ball_hidden_2048','random_project_three_ball_hidden_2048','random_project_nine_hidden_2048','random_project_nine_MLP_inputs_2048'],
        'projection':'One fixed seededGaussian matrix per source width, seed20261101+width, entriesN(0,1/sqrt2048), reused across models/partitions. No projection fitting.',
        'probe':'Same six Training-game-CV ridge readouts, same alpha grid; Validation reporting only','alphas':ALPHAS,'Testing_opened':False,'Qwen_forwards':0,'original_model_optimizer_steps':0,
        'interpretation':'Random projection tests capacity/width alternative, not a proof of equal statistical complexity or causal information retention.'}
    write(dest/'protocol.json',protocol)
    hashes={};results=[];projections={}
    for width in [6144,18432]:
        gen=torch.Generator().manual_seed(20261101+width);projections[width]=torch.randn(width,2048,generator=gen)/(2048**.5)
    for model in ['original_alignment','ours_seed42','ours_seed7','ours_seed123']:
        path=cp/'embedding_token_readouts'/f'{model}__features.pt';hashes[str(path.relative_to(root))]=file_hash(path);f=torch.load(path,weights_only=True)
        p=cp/'embedding_retention_train_cv'/f'{model}__projected_9tokens.pt';hashes[str(p.relative_to(root))]=file_hash(p);mlp=torch.load(p,weights_only=True)['features']
        features={
            'mean_three_ball_hidden_2048':{part:f['three_ball_hidden_concat'][part].reshape(-1,3,2048).mean(1) for part in target},
            'random_project_three_ball_hidden_2048':{part:f['three_ball_hidden_concat'][part]@projections[6144] for part in target},
            'random_project_nine_hidden_2048':{part:f['nine_vector_hidden_concat'][part]@projections[18432] for part in target},
            'random_project_nine_MLP_inputs_2048':{part:mlp[part]@projections[18432] for part in target}}
        for stage,features_part in features.items():
            pred,desc,solutions=game_cv_predict(features_part['Training'],features_part['Validation'],target['Training'],folds,groups)
            row={'model':model,'stage':stage,**desc,'readouts':{}}
            for kernel,v in pred.items():row['readouts'][kernel]={'selected_alpha':v['selected_alpha'],'Validation':metrics(target['Validation'],v['Validation_prediction'],target['Training'],groups,names),'permuted_Validation':metrics(target['Validation'],v['permuted_Validation_prediction'],target['Training'],groups,names),'Training_oof':metrics(target['Training'],v['Training_oof_prediction'],target['Training'],groups,names)}
            torch.save({'predictions':pred,'solutions':solutions},saved/f'{model}__{stage}.pt');results.append(row)
            v=row['readouts']['linear']['Validation'];print('WIDTH_CONTROL',model,stage,round(v['nearest_two_ball_distances_ft']['R2_mean'],3),round(v['any_nearest_attacker_change_17points']['ROC_AUC'],3),flush=True)
    hashes[str(Path(__file__).relative_to(root))]=file_hash(Path(__file__));shutil.copyfile(__file__,dest/'source.py')
    for path,h in hashes.items():assert file_hash(root/path)==h
    for r in results:
        pred=torch.load(saved/f"{r['model']}__{r['stage']}.pt",weights_only=True)['predictions']
        for kernel,v in pred.items():assert metrics(target['Validation'],v['Validation_prediction'],target['Training'],groups,names)==r['readouts'][kernel]['Validation']
    torch.save(projections,saved/'fixed_random_projections.pt')
    write(dest/'source_hashes.json',hashes);write(dest/'results.json',results);write(dest/'verification.json',{'status':'PASS','inputs_unchanged':True,'saved_metrics_replayed':True,'Qwen_forwards':0,'Testing_opened':False,'optimizer_steps':0})
    write(dest/'complete.json',{'status':'complete','readouts':len(results),'elapsed_seconds':time.time()-tick})


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
