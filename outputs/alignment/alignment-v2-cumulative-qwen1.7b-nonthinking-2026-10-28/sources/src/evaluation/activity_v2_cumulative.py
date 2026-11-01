"""Matched frozen-head activity comparison for all three completed V2 scopes."""
import json
from pathlib import Path
import statistics
import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.evaluation.activity_readouts import named_prefix
from src.evaluation.activity_sequence import subset_indices
from src.evaluation.embedding_probe import score
from src.models.activity import PLAYER_NAMES
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity_no_alignment import training_scaling


def pooled(x):return torch.cat([x[:,:5].sum(1),x[:,5:10].sum(1),x[:,10]],1)


def run(root,cfg,tokenizer,llm):
    name=cfg['run_name'];out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    if (out/'results.json').exists():return json.loads((out/'results.json').read_text())
    if out.exists() or saved.exists():raise FileExistsError('Preserve partial classification; inspect before retry')
    sequence=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text())
    interface=json.loads((root/'configs/activity_v1.json').read_text())
    diagnosis=root/'outputs/checkpoints/classification'/sequence['run_name']
    source=diagnosis/'features.pt';protocol=json.loads((root/'outputs/classification'/sequence['run_name']/'protocol.json').read_text())
    assert file_hash(source)==protocol['features_sha256']
    data=torch.load(source,map_location='cpu',weights_only=True)
    assert data['source_backbone_hashes']['encoder']==cfg['encoder_sha256']
    for p,h in data['prepared_hashes'].items():assert file_hash(root/p)==h
    reference=torch.load(diagnosis/'frozen_subset_heads.pt',map_location='cpu',weights_only=True)
    v1path=root/cfg['classification']['v1_reference'];v1=json.loads(v1path.read_text());v1hash=file_hash(v1path)
    versions=[p._version for p in llm.parameters()]
    projector=IdentifiedObjectProjector(llm.config.hidden_size,input_dim=96,hidden_dim=512).to('mps').eval().requires_grad_(False)
    features={};hashes={};stage_reports={}
    with torch.no_grad():
        for stage in cfg['classification']['scopes']:
            branch=f'v2_stage{stage}'
            report=json.loads((root/'outputs/alignment'/name/f'stage{stage}/results.json').read_text())
            path=root/report['checkpoint'];hashes[branch]=file_hash(path);assert hashes[branch]==report['checkpoint_sha256']
            state=torch.load(path,map_location='cpu',weights_only=True);projector.load_state_dict(state['projector_state'],strict=True)
            initial={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
            stage_reports[branch]={'stage':stage,'scope':cfg['curriculum'][stage-1]['name'],'checkpoint':report['checkpoint']}
            features[branch]={k:{} for k in ('Qwen_last','before_Qwen_pool','after_Qwen_pool')}
            for part,context in data['context'].items():
                gathered={k:[] for k in features[branch]}
                for start in range(0,len(context),8):
                    batch=context[start:start+8].to('mps');b=len(batch)
                    projected=projector(batch.reshape(b*11,1,96)).reshape(b,11,-1)
                    prefix,positions=named_prefix(tokenizer,llm,projected,PLAYER_NAMES+['Ball'],interface)
                    hidden=llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state
                    gathered['Qwen_last'].append(hidden[:,-1].cpu())
                    gathered['before_Qwen_pool'].append(pooled(projected).cpu())
                    gathered['after_Qwen_pool'].append(pooled(hidden[:,positions]).cpu())
                for mode,values in gathered.items():features[branch][mode][part]=torch.cat(values)
                print('Activity extracted',branch,part,len(context),flush=True)
            assert all(torch.equal(v.cpu(),initial[k]) for k,v in projector.state_dict().items())
    assert versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for model in (llm,projector) for p in model.parameters())
    assert file_hash(root/cfg['encoder_path'])==cfg['encoder_sha256'] and file_hash(v1path)==v1hash
    out.mkdir(parents=True);saved.mkdir(parents=True)
    torch.save({'features':features,'labels':data['labels'],'selections':data['selections'],'checkpoint_sha256':hashes},saved/'features.pt')
    runs=[];states={}
    for seed in (42,7,123):
        ids=subset_indices(data['selections']['Training'],.25,seed);assert len(ids)==140
        old=reference['states'][f'25pct-subset{seed}-aligned'];assert torch.equal(ids,old['indices'])
        truth=data['labels']['Training'][ids];weights=len(ids)/(2*torch.bincount(truth,minlength=2).float())
        for branch,modes in features.items():
            for mode,feature in modes.items():
                mean,std=training_scaling(feature['Training'][ids]);x=(feature['Training'][ids]-mean)/std;val=(feature['Validation']-mean)/std
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(42);head=nn.Linear(x.shape[1],2)
                initial={k:v.detach().clone() for k,v in head.state_dict().items()}
                optimizer=torch.optim.Adam(head.parameters(),lr=sequence['head_learning_rate'],foreach=False)
                generator=torch.Generator().manual_seed(42);orders=[];updates=0
                for epoch in range(8):
                    order=torch.randperm(len(ids),generator=generator);orders.append(order.tolist());assert orders[-1]==old['batch_orders'][epoch]
                    for start in range(0,len(order),sequence['batch_size']):
                        batch=order[start:start+sequence['batch_size']];denominator=weights[truth[batch]].sum();optimizer.zero_grad(set_to_none=True)
                        for offset in range(0,len(batch),sequence['microbatch_size']):
                            chosen=batch[offset:offset+sequence['microbatch_size']]
                            (nn.functional.cross_entropy(head(x[chosen]),truth[chosen],weight=weights,reduction='sum')/denominator).backward()
                        (sequence['head_l2']*head.weight.square().sum()/2).backward()
                        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),sequence['gradient_clip'],foreach=False);assert torch.isfinite(norm)
                        optimizer.step();updates+=1
                assert updates==144
                with torch.no_grad():pred={'Training_selected':head(x).argmax(1),'Validation':head(val).argmax(1)}
                metrics={'Training_selected':score(truth,pred['Training_selected']),'Validation':score(data['labels']['Validation'],pred['Validation'])}
                metrics['Validation']['by_game']={g:score(data['labels']['Validation'][mask],pred['Validation'][mask])
                    for g in sorted({r['game_id'] for r in data['selections']['Validation']})
                    for mask in [torch.tensor([r['game_id']==g for r in data['selections']['Validation']])]}
                key=f'{branch}/{mode}/subset{seed}'
                runs.append({'branch':branch,'mode':mode,'subset_seed':seed,'scenes':140,'updates':updates,'width':x.shape[1],'metrics':metrics})
                states[key]={'state':{k:v.detach().clone() for k,v in head.state_dict().items()},'initial':initial,'indices':ids,
                    'batch_orders':orders,'mean':mean,'std':std,'predictions':pred}
    summary={branch:{mode:{'mean_balanced_accuracy':statistics.mean(values),'subset_sample_sd':statistics.stdev(values),'values':values}
        for mode in features[branch] for values in [[r['metrics']['Validation']['balanced_accuracy'] for r in runs if r['branch']==branch and r['mode']==mode]]}
        for branch in features}
    torch.save({'states':states},saved/'heads.pt')
    report={'status':'complete','runs':runs,'summary':summary,'stages':stage_reports,'source_checkpoint_sha256':hashes,
        'v1_reference':v1,'v1_reference_sha256':v1hash,'scope_matches':{'v2_stage3':'original_v1','v2_stage4':'stage1','v2_stage5':'stage2'},
        'config':sequence,'names_in_order':PLAYER_NAMES+['Ball'],'interface':interface,'all_backbones_frozen_unchanged':True,
        'features_sha256':file_hash(saved/'features.pt'),'heads_sha256':file_hash(saved/'heads.pt'),'context_source_sha256':file_hash(source),
        'implementation_sha256':file_hash(Path(__file__)),'testing_accessed':False,
        'limits':'Three label-subset seeds, one MLP initialization. Reused Validation. Same scene IDs/subsets/order/optimization/init rule, '
        'but1024vs2048 primary widths,3072vs6144 pooled widths and different backbone/projector capacities; not identical heads or a pure model-size causal claim. '
        'All scopes evaluated regardless of QA heuristic; no Validation selection or task-aware MLP adaptation.'}
    assert file_hash(v1path)==v1hash
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ACTIVITY_COMPLETE',json.dumps(summary),flush=True)
    return report
