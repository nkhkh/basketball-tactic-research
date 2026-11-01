"""Bounded Training/Validation diagnostics from saved V1 classification features."""
import argparse
import json
from pathlib import Path
import time
import torch

from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.training.activity import fit_classifier,predict


def pca(train, other, components):
    mean=train.double().mean(0);std=train.double().std(0,unbiased=False).clamp_min(1e-6)
    x=(train.double()-mean)/std
    _,_,v=torch.linalg.svd(x,full_matrices=False)
    basis=v[:components].T
    return (x@basis).float(),(((other.double()-mean)/std)@basis).float()


def cv_select(features,labels,games,config,base,reduce=False):
    folds=[]
    for game in sorted(set(games)):
        held=torch.tensor([g==game for g in games]);train=~held
        x,va=features[train],features[held]
        if reduce:x,va=pca(x,va,config['pca_components'])
        for l2 in config['regularization_grid']:
            state,history=fit_classifier(x,labels[train],{**base,'l2':l2})
            metric=score(labels[held],predict(state,va).argmax(1))
            folds.append({'held_training_game':game,'l2':l2,'balanced_accuracy':metric['balanced_accuracy'],
                'macro_f1':metric['macro_f1'],'final_max_abs_gradient':history[-1]['max_abs_gradient']})
    means={str(l2):sum(r['balanced_accuracy'] for r in folds if r['l2']==l2)/len(set(games)) for l2 in config['regularization_grid']}
    chosen=max(config['regularization_grid'],key=lambda l2:(means[str(l2)],l2))
    return chosen,{'folds':folds,'equal_game_mean_balanced_accuracy':means,'chosen_l2':chosen,'pca':reduce}


def metric_pair(x,y,va,yva,base,l2,reduce=False,components=32):
    if reduce:x,va=pca(x,va,components)
    state,history=fit_classifier(x,y,{**base,'l2':l2})
    return {'Training':score(y,predict(state,x).argmax(1)),'Validation':score(yva,predict(state,va).argmax(1)),
        'l2':l2,'pca_components':components if reduce else None,
        'final_max_abs_gradient':history[-1]['max_abs_gradient']}


def run(root):
    torch.set_num_threads(8);started=time.perf_counter()
    cfg=json.loads((root/'configs/activity_investigation.json').read_text())
    folder=root/'outputs/classification'/cfg['run_name'];folder.mkdir(exist_ok=True,parents=True)
    path=folder/'saved_feature_diagnostics.json'
    if path.exists():raise FileExistsError(path)
    source=root/'outputs/classification'/cfg['source_run']
    old=json.loads((source/'training_results.json').read_text())
    saved=root/'outputs/checkpoints/classification'/cfg['source_run']
    assert file_hash(saved/'train_features.pt')==old['feature_bundle_sha256']
    data=torch.load(saved/'train_features.pt',map_location='cpu',weights_only=True)
    assert set(data['features']['qwen_v1'])=={'Training','Validation'}
    y,yva=data['labels']['Training'],data['labels']['Validation']
    games=[r['game_id'] for r in data['selections']['Training']]
    representations={k:v for k,v in data['features'].items()}
    representations['qwen_plus_geometry']={p:torch.cat([data['features']['qwen_v1'][p],data['features']['geometry'][p]],dim=1) for p in ('Training','Validation')}
    names=('qwen_v1','movement_nets_pool','geometry','projected_v1_team_sum','qwen_plus_geometry')
    results={}
    for name in names:
        for reduce in ((False,True) if name=='qwen_v1' else (False,)):
            label=name+('_pca32' if reduce else '')
            x,va=representations[name]['Training'],representations[name]['Validation']
            l2,cv=cv_select(x,y,games,cfg,old['config']['classifier'],reduce)
            result=metric_pair(x,y,va,yva,old['config']['classifier'],l2,reduce)
            results[label]={'training_only_cross_validation':cv,'selected_fit':result}
            print(json.dumps({'completed':label,'l2':l2,'validation':result['Validation']['balanced_accuracy']}),flush=True)
    details={}
    for name in ('qwen_v1','movement_nets_pool','geometry'):
        x=data['features'][name]['Training'].double();x=(x-x.mean(0))/x.std(0,unbiased=False).clamp_min(1e-6)
        singular=torch.linalg.svdvals(x);power=singular.square();fraction=power/power.sum()
        effective=float(torch.exp(-(fraction.clamp_min(1e-20)*fraction.clamp_min(1e-20).log()).sum()))
        details[name]={'dimension':x.shape[1],'training_scenes':len(x),'effective_spectral_rank':effective,
            'components_for_90pct_variance':int((fraction.cumsum(0)<.9).sum())+1}
    report={'config':cfg,'results':results,'feature_dimensions_and_training_spectrum':details,
        'testing_accessed':False,'backbone_or_connector_updates':0,'source_train_report_sha256':file_hash(source/'training_results.json'),
        'source_feature_bundle_sha256':file_hash(saved/'train_features.pt'),'duration_seconds':time.perf_counter()-started,
        'source_sha256':file_hash(Path(__file__)),'limits':'Diagnostic model selection uses Training games only; Validation already repeatedly used in project, no independent confirmation or Testing claim. PCA/scaling fitted separately inside each fold. These are linear heads on cached features, not full task-aware tuning.'}
    path.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if not parser.parse_args().run:raise SystemExit('Explicit --run required')
    run(Path(__file__).resolve().parents[2])
