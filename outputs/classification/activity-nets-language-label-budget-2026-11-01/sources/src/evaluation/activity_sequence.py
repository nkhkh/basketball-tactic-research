"""Explicit staged bottleneck probes and reproducible disagreement inspection."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import torch
from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.evaluation.activity_readouts import named_prefix
from src.evaluation.activity_diagnostics import cv_select,pca
from src.evaluation.embedding_probe import score,geometry_features
from src.models.activity import PLAYER_NAMES,project_players
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity import provenance,fit_classifier,predict


def subset_indices(rows,fraction,seed):
    """Nested deterministic subsets within each game/class; no Validation input."""
    groups={}
    for i,r in enumerate(rows):groups.setdefault((r['game_id'],r['kind']),[]).append(i)
    generator=torch.Generator().manual_seed(seed);indices=[]
    for key in sorted(groups):
        members=groups[key];order=torch.randperm(len(members),generator=generator).tolist()
        n=max(1,round(fraction*len(members)))
        indices.extend(members[j] for j in order[:n])
    return torch.tensor(sorted(indices))


def player_pool(x):return torch.cat([x[:,:5].sum(1),x[:,5:10].sum(1)],1)


def no_ball_geometry(x):
    a,d=x[:,:,:5],x[:,:,5:10];ac,dc=a.mean(2),d.mean(2)
    ar=(a-ac[:,:,None]).square().sum(-1).mean(2).sqrt()
    dr=(d-dc[:,:,None]).square().sum(-1).mean(2).sqrt()
    closest=(a[:,:,:,None]-d[:,:,None,:]).norm(dim=-1).flatten(2).min(2).values
    sequence=torch.cat([ac,dc,ar[:,:,None],dr[:,:,None],closest[:,:,None]],-1)
    speed=(x[:,1:,:10]-x[:,:-1,:10]).norm(dim=-1)/.12
    return torch.cat([sequence.flatten(1),speed[:,:,:5].mean((1,2))[:,None],speed[:,:,5:].mean((1,2))[:,None]],1)


def extract(root):
    torch.set_num_threads(8)
    cfg=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text());name=cfg['run_name']
    out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    if out.exists() or saved.exists():raise FileExistsError('Preserve completed/partial runs')
    out.mkdir(parents=True);saved.mkdir(parents=True)
    interface=json.loads((root/'configs/activity_v1.json').read_text())
    _,paths,hashes,prepared=provenance(root,interface)
    encoder=load_frozen_encoder(paths['encoder']);rows={};inputs={};context={};labels={};features={};source_hashes={}
    for partition in cfg['partitions']:
        rows[partition],_,inputs[partition],h,_=load_partition(root,prepared,partition,interface['input_offsets']);source_hashes.update(h)
        labels[partition]=torch.tensor([interface['classes'].index(r['kind']) for r in rows[partition]])
        with torch.no_grad():context[partition]=torch.cat([encoder(b)['context'] for b in inputs[partition].split(64)])
    reference=torch.load(root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt',map_location='cpu',weights_only=True)
    assert rows==reference['selections']
    tokenizer,llm,lcfg=load_frozen_language(root,'mps');versions=[p._version for p in llm.parameters()]
    projector=IdentifiedObjectProjector(llm.config.hidden_size,**lcfg['projector']).to('mps').eval().requires_grad_(False)
    projector.load_state_dict(torch.load(paths['connector'],map_location='cpu',weights_only=True)['projector_state'])
    names=['encoder_player_team_sums','MLP_player_team_sums','Qwen_player_team_sums','Qwen_last','geometry_with_ball','geometry_without_ball']
    features={n:{} for n in names}
    with torch.no_grad():
        for part,c in context.items():
            pools=[];last=[];projected=[]
            for b in c.split(8):
                token=project_players(projector,b.to('mps'));prefix,positions=named_prefix(tokenizer,llm,token,PLAYER_NAMES,interface)
                hidden=llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state
                pools.append(player_pool(hidden[:,positions]).cpu());last.append(hidden[:,-1].cpu());projected.append(player_pool(token).cpu())
            features['encoder_player_team_sums'][part]=player_pool(c[:,:10])
            features['MLP_player_team_sums'][part]=torch.cat(projected)
            features['Qwen_player_team_sums'][part]=torch.cat(pools)
            features['Qwen_last'][part]=torch.cat(last)
            features['geometry_with_ball'][part]=geometry_features(inputs[part])
            features['geometry_without_ball'][part]=no_ball_geometry(inputs[part])
            torch.testing.assert_close(features['Qwen_last'][part],reference['features']['qwen_v1'][part],atol=2e-4,rtol=2e-4)
            print(json.dumps({'extracted':part,'scenes':len(c)}),flush=True)
    assert versions==[p._version for p in llm.parameters()]
    assert all(p.grad is None and not p.requires_grad for p in llm.parameters())
    assert all(file_hash(p)==hashes[k] for k,p in paths.items())
    torch.save({'features':features,'context':context,'inputs':inputs,'labels':labels,'selections':rows,'source_backbone_hashes':hashes,'prepared_hashes':source_hashes},saved/'features.pt')
    (out/'protocol.json').write_text(json.dumps({'config':cfg,'interface':interface,'source_backbone_hashes':hashes,'source_sha256':file_hash(Path(__file__)),'features_sha256':file_hash(saved/'features.pt'),'testing_accessed':False},indent=2)+'\n')


def probe(root):
    torch.set_num_threads(8);cfg=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text())
    out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    if (out/'bottleneck.json').exists():raise FileExistsError('Keep prior probe results')
    data=torch.load(saved/'features.pt',weights_only=True,map_location='cpu')
    base=json.loads((root/'configs/activity_v1.json').read_text())['classifier']
    games=[r['game_id'] for r in data['selections']['Training']];labels=data['labels'];results={};predictions={};states={}
    for name,features in data['features'].items():
        for reduce in [False,True]:
            key=name+('_PCA32' if reduce else '')
            x,va=features['Training'],features['Validation']
            l2,cv=cv_select(x,labels['Training'],games,cfg,base,reduce)
            if reduce:x,va=pca(x,va,cfg['pca_components'])
            state,history=fit_classifier(x,labels['Training'],{**base,'l2':l2})
            prediction={p:predict(state,z).argmax(1) for p,z in [('Training',x),('Validation',va)]}
            metrics={p:score(labels[p],v) for p,v in prediction.items()}
            for p,v in prediction.items():
                metrics[p]['by_game']={g:score(labels[p][mask],v[mask]) for g in sorted({r['game_id'] for r in data['selections'][p]}) for mask in [torch.tensor([r['game_id']==g for r in data['selections'][p]])]}
            results[key]={'dimension':x.shape[1],'l2':l2,'cv':cv,'metrics':metrics,'final_max_abs_gradient':history[-1]['max_abs_gradient']}
            predictions[key]=prediction;states[key]=state
            print(json.dumps({'probe':key,'Validation':metrics['Validation']['balanced_accuracy']}),flush=True)
    torch.save({'predictions':predictions,'states':states,'labels':labels,'selections':data['selections']},saved/'probes.pt')
    report={'results':results,'testing_accessed':False,'features_sha256':file_hash(saved/'features.pt'),'probes_sha256':file_hash(saved/'probes.pt'),'source_sha256':file_hash(Path(__file__)),
        'limits':'Same ten-player team-sum rule excludes direct ball for encoder/MLP/Qwen player probes; ball can enter contextual encoder. Qwen remains causal/order-sensitive. Same Training-game CV and optional fold-fittedPCA32; this compares linear accessibility, not information-theoretic loss or perfectly isolated layer effects.'}
    (out/'bottleneck.json').write_text(json.dumps(report,indent=2)+'\n')


def inspect(root):
    import hashlib
    torch.set_num_threads(8);cfg=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text())
    out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    if (out/'disagreements.json').exists():raise FileExistsError('Preserve inspection')
    data=torch.load(saved/'features.pt',weights_only=True,map_location='cpu');p=torch.load(saved/'probes.pt',weights_only=True,map_location='cpu')
    y=data['labels']['Validation'];pred=p['predictions'];x=data['inputs']['Validation'];rows=data['selections']['Validation']
    geo=pred['geometry_with_ball']['Validation'];qwen=pred['Qwen_last']['Validation']
    groups={'geometry_right_Qwen_wrong':(geo==y)&(qwen!=y),'Qwen_right_geometry_wrong':(geo!=y)&(qwen==y),'both_wrong':(geo!=y)&(qwen!=y),'both_right':(geo==y)&(qwen==y)}
    summaries={};examples=[]
    for name,mask in groups.items():
        values=[]
        for i in mask.nonzero().flatten().tolist():
            sample=x[i];ball=sample[:,10];distance=(sample[:,:5]-ball[:,None]).norm(dim=-1);near=distance.argmin(1)
            pair=torch.cdist(sample[:,:5],sample[:,:5]);pair[:,torch.arange(5),torch.arange(5)]=float('inf')
            rec={'index':i,'window_id':rows[i]['window_id'],'game_id':rows[i]['game_id'],'truth':rows[i]['kind'],'geometry_prediction':int(geo[i]),'Qwen_prediction':int(qwen[i]),
                'nearest_attacker_start':PLAYER_NAMES[int(near[0])],'nearest_attacker_end':PLAYER_NAMES[int(near[-1])],
                'nearest_attacker_switches':int((near[1:]!=near[:-1]).sum()),'ball_path_feet':float((ball[1:]-ball[:-1]).norm(dim=-1).sum()),
                'ball_nearest_attacker_distance_start_end_feet':[float(distance[0].min()),float(distance[-1].min())],
                'minimum_attacker_pair_distance_feet':float(pair.min()),'duration_seconds':1.08,
                'group':name}
            values.append(rec)
        summaries[name]={'count':len(values),'by_class':{k:sum(v['truth']==k for v in values) for k in ['picks','handoffs']},
            'mean_ball_path_feet':sum(v['ball_path_feet'] for v in values)/max(len(values),1),
            'fraction_with_nearest_attacker_switch':sum(v['nearest_attacker_switches']>0 for v in values)/max(len(values),1)}
        for kind in ['picks','handoffs']:
            choices=sorted([v for v in values if v['truth']==kind],key=lambda v:hashlib.sha256(str(v['window_id']).encode()).hexdigest())
            examples.extend(choices[:3])
    os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='basketball-inspect-'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for e in examples:
        sample=x[e['index']];fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
        ax=axes[0]
        for j in range(11):
            color='#2563eb' if j<5 else '#e05b43' if j<10 else '#111827'
            ax.plot(sample[:,j,0],sample[:,j,1],color=color,alpha=.65);ax.scatter(sample[-1,j,0],sample[-1,j,1],color=color,s=20)
            ax.annotate(PLAYER_NAMES[j] if j<10 else 'Ball',sample[-1,j],fontsize=8)
        ax.set(xlim=(-47,0),ylim=(-25,25),xlabel='x (feet), attack toward negative x',ylabel='y (feet)');ax.set_aspect('equal');ax.grid(alpha=.15)
        distances=(sample[:,:5]-sample[:,10,None]).norm(dim=-1)
        for j in range(5):axes[1].plot(torch.arange(10)*.12,distances[:,j],label=PLAYER_NAMES[j])
        axes[1].set(xlabel='Seconds observed',ylabel='Player–ball planar distance (feet)');axes[1].legend(ncol=3,fontsize=8);axes[1].grid(alpha=.15)
        fig.suptitle(f"{e['group']}: provider {e['truth']} | game {e['game_id']}",fontsize=10)
        filename=f"example-{e['index']}.png";fig.savefig(out/filename,dpi=140);plt.close(fig);e['plot']=filename
    report={'summaries':summaries,'examples':examples,'selection':'Up to3perclass/group by window-ID SHA256 order; deterministic, not chosen for visual clarity. Four disjoint agreement groups cover all184Validation scenes.',
        'limits':'Distances/nearest-player switches are coordinate proxies, not verified possession, pass, screen or label-quality judgments. Provider labels not expert truth. Examples are descriptive, not causal tests; no tactics are inferred solely from closeness. No trajectory outside selected history used. No Testing.',
        'testing_accessed':False,'source_sha256':file_hash(Path(__file__)),'probes_sha256':file_hash(saved/'probes.pt')}
    (out/'disagreements.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summaries),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['extract','probe','inspect'],required=True)
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:raise SystemExit('Explicit --run required')
    globals()[args.stage](Path(__file__).resolve().parents[2])
