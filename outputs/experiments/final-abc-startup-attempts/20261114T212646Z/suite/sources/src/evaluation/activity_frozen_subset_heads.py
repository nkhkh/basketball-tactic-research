"""Post-hoc matched head-only subset controls on cached original Qwen features."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from src.data.movement_pairs import file_hash
from src.evaluation.activity_sequence import subset_indices
from src.evaluation.embedding_probe import score
from src.training.activity_no_alignment import training_scaling


def run(root,allow_fit=False):
    if not allow_fit:raise ValueError('Explicit --fit required')
    torch.set_num_threads(2)
    cfg=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text())
    out=root/'outputs/classification'/cfg['run_name'];saved=root/'outputs/checkpoints/classification'/cfg['run_name']
    target=out/'frozen_subset_heads.json';artifact=saved/'frozen_subset_heads.pt'
    if target.exists() or artifact.exists():raise FileExistsError('Preserve controls')
    source=root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt';d=torch.load(source,weights_only=True,map_location='cpu')
    reference=root/'outputs/checkpoints/classification/activity-v1-investigation-2026-10-25/task_adaptation.pt'
    initial=torch.load(reference,weights_only=True,map_location='cpu')['initial_head_state']
    reports=[];states={}
    for fraction in cfg['fractions']:
        for seed in cfg['subset_seeds']:
            ids=subset_indices(d['selections']['Training'],fraction,seed);truth=d['labels']['Training'][ids]
            weights=len(ids)/(2*torch.bincount(truth,minlength=2).float())
            for branch,key in [('aligned','qwen_v1'),('fresh','qwen_random_connector')]:
                feature=d['features'][key];mean,std=training_scaling(feature['Training'][ids])
                x=(feature['Training'][ids]-mean)/std;val=(feature['Validation']-mean)/std
                head=nn.Linear(1024,2);head.load_state_dict(initial,strict=True)
                optimizer=torch.optim.Adam(head.parameters(),lr=cfg['head_learning_rate'],foreach=False)
                generator=torch.Generator().manual_seed(42);orders=[]
                for epoch in range(8):
                    order=torch.randperm(len(ids),generator=generator);orders.append(order.tolist())
                    for start in range(0,len(order),cfg['batch_size']):
                        batch=order[start:start+cfg['batch_size']];denominator=weights[truth[batch]].sum();optimizer.zero_grad(set_to_none=True)
                        for offset in range(0,len(batch),cfg['microbatch_size']):
                            chosen=batch[offset:offset+cfg['microbatch_size']]
                            loss=nn.functional.cross_entropy(head(x[chosen]),truth[chosen],weight=weights,reduction='sum')/denominator;loss.backward()
                        (cfg['head_l2']*head.weight.square().sum()/2).backward()
                        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),cfg['gradient_clip'],foreach=False);assert torch.isfinite(norm)
                        optimizer.step()
                with torch.no_grad():pred={'Training_selected':head(x).argmax(1),'Validation':head(val).argmax(1)}
                metrics={'Training_selected':score(truth,pred['Training_selected']),'Validation':score(d['labels']['Validation'],pred['Validation'])}
                name=f'{int(100*fraction)}pct-subset{seed}-{branch}'
                reports.append({'name':name,'fraction':fraction,'subset_seed':seed,'branch':branch,'metrics':metrics,'scenes':len(ids)})
                states[name]={'head_state':{k:v.detach().clone() for k,v in head.state_dict().items()},'mean':mean,'std':std,'indices':ids,'batch_orders':orders,'predictions':pred}
    torch.save({'states':states,'initial_head_state':initial,'source_feature_sha256':file_hash(source),'reference_initial_head_sha256':file_hash(reference)},artifact)
    result={'status':'complete','runs':reports,'artifact_sha256':file_hash(artifact),'source_sha256':file_hash(Path(__file__)),
        'posthoc':True,'testing_accessed':False,
        'limits':'18CPUfloat32 head-only controls from cached original aligned/fresh Qwen features. Same subsets/initialhead/scaling/batches/eight epochs/headAdam/clipping as GPU MLP+head; only head learns. CPUvsMPS arithmetic can differ slightly. Chosen after seeing overfitting; explanatory control, not independent confirmation. No new backbone inference or weights.'}
    target.write_text(json.dumps(result,indent=2)+'\n');print('Completed18matched head-only subset controls',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--fit',action='store_true');args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.fit)
