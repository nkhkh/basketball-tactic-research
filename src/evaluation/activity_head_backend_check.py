"""Bounded GPU replay of six cached-feature head controls, no backbone inference."""
import json
from pathlib import Path
import torch
from torch import nn
from src.data.movement_pairs import file_hash


def run(root):
    torch.set_num_threads(2)
    cfg=json.loads((root/'configs/activity_diagnosis_sequence.json').read_text());name=cfg['run_name']
    out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    target=out/'frozen_subset_head_backend_check.json'
    if target.exists():raise FileExistsError('Preserve backend control')
    artifact=torch.load(saved/'frozen_subset_heads.pt',weights_only=True,map_location='cpu')
    d=torch.load(root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt',weights_only=True,map_location='cpu')
    results=[]
    for fraction in cfg['fractions']:
        for branch,key in [('aligned','qwen_v1'),('fresh','qwen_random_connector')]:
            name=f'{int(100*fraction)}pct-subset42-{branch}';expected=artifact['states'][name];ids=expected['indices']
            mean,std=expected['mean'].to('mps'),expected['std'].to('mps');truth=d['labels']['Training'][ids].to('mps')
            x=(d['features'][key]['Training'][ids].to('mps')-mean)/std;val=(d['features'][key]['Validation'].to('mps')-mean)/std
            weights=(len(ids)/(2*torch.bincount(truth.cpu(),minlength=2).float())).to('mps')
            head=nn.Linear(1024,2).to('mps');head.load_state_dict(artifact['initial_head_state'],strict=True)
            optimizer=torch.optim.Adam(head.parameters(),lr=cfg['head_learning_rate'],foreach=False)
            for order in expected['batch_orders']:
                order=torch.tensor(order,device='mps')
                for start in range(0,len(order),8):
                    batch=order[start:start+8];denominator=weights[truth[batch]].sum();optimizer.zero_grad(set_to_none=True)
                    for offset in range(0,len(batch),2):
                        select=batch[offset:offset+2]
                        loss=nn.functional.cross_entropy(head(x[select]),truth[select],weight=weights,reduction='sum')/denominator;loss.backward()
                    (cfg['head_l2']*head.weight.square().sum()/2).backward()
                    nn.utils.clip_grad_norm_(head.parameters(),1.,foreach=False);optimizer.step()
            with torch.no_grad():
                pred=head(val).argmax(1).cpu();train=head(x).argmax(1).cpu()
            differences=int((pred!=expected['predictions']['Validation']).sum());train_differences=int((train!=expected['predictions']['Training_selected']).sum())
            max_delta=max(float((v.detach().cpu()-expected['head_state'][k]).abs().max()) for k,v in head.state_dict().items())
            results.append({'name':name,'Validation_prediction_differences':differences,'Training_prediction_differences':train_differences,'max_abs_head_parameter_difference':max_delta})
            print(json.dumps(results[-1]),flush=True)
    result={'checks':results,'source_sha256':file_hash(Path(__file__)),'source_head_artifact_sha256':file_hash(saved/'frozen_subset_heads.pt'),
        'scope':'Six head-only MPS replays, subsetseed42 across3budgets and2initial feature sets, same recorded batches. CPU/MPS roundoff control, not new independent experiments. No new backbone inference, Testing or original weights.'}
    target.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
