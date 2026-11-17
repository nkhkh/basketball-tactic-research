"""Explicit diagnostic readouts for existing alignment facts; no LLM or Testing."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch
from torch import nn

from src.data.alignment_balanced import measured_fact
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import standardize
from src.models.frozen_encoder import load_frozen_encoder


KINDS = ('x_direction','y_direction','separation')


def question_features(rows, features, kind, representation):
    selected = [i for i,r in enumerate(rows) if r['kind']==kind]
    vectors, labels = [],[]
    for i in selected:
        row = rows[i]
        objects = row['objects']
        if representation=='coordinate':
            xy = torch.tensor(row['input_xy'],dtype=torch.float32)
            if kind=='separation':
                vector = (xy[:,objects[0]]-xy[:,objects[1]]).norm(dim=-1)
            else:
                vector = xy[:,objects[0],0 if kind=='x_direction' else 1]
        else:
            vector = features[i,objects].flatten()
        vectors.append(vector)
        labels.append(row['options'].index(row['target']))
    return torch.stack(vectors).double(),torch.tensor(labels),selected


def metrics(y,pred,rows):
    matrix=torch.zeros(3,3,dtype=torch.long)
    for a,b in zip(y.tolist(),pred.tolist()):
        matrix[a,b]+=1
    by_game={}
    for g in sorted({r['game_id'] for r in rows}):
        mask=torch.tensor([r['game_id']==g for r in rows])
        by_game[g]={'correct':int((pred[mask]==y[mask]).sum()),'count':int(mask.sum()),
                    'accuracy':float((pred[mask]==y[mask]).double().mean())}
    return {'correct':int((y==pred).sum()),'count':len(y),'accuracy':float((y==pred).double().mean()),
            'balanced_accuracy':float((matrix.diag()/matrix.sum(1).clamp_min(1)).mean()),
            'confusion_matrix':matrix.tolist(),'by_game':by_game}


def fit_readout(x,y,validation,decoder,config,seed):
    x,validation,mean,std=standardize(x,validation)
    torch.manual_seed(seed)
    if decoder=='linear':
        model=nn.Linear(x.shape[1],3).double()
        nn.init.zeros_(model.weight);nn.init.zeros_(model.bias)
        settings=config['linear']
        optimizer=torch.optim.LBFGS(model.parameters(),max_iter=settings['max_iterations'],
            tolerance_grad=settings['tolerance_grad'],tolerance_change=settings['tolerance_change'],line_search_fn='strong_wolfe')
        evaluations=[]
        def closure():
            optimizer.zero_grad()
            objective=nn.functional.cross_entropy(model(x),y)+settings['l2']*model.weight.square().sum()/2
            objective.backward()
            evaluations.append(objective.item())
            return objective
        optimizer.step(closure)
        objective=closure().item()
        optimization={'objective_evaluations':len(evaluations),'final_objective':objective,
                      'max_abs_gradient':max(p.grad.abs().max().item() for p in model.parameters())}
    else:
        settings=config['mlp']
        model=nn.Sequential(nn.Linear(x.shape[1],settings['hidden_dim']),nn.GELU(),nn.Linear(settings['hidden_dim'],3)).double()
        optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'],foreach=False)
        history=[]
        for epoch in range(settings['epochs']):
            optimizer.zero_grad()
            objective=nn.functional.cross_entropy(model(x),y)
            if not torch.isfinite(objective):
                raise RuntimeError('Nonfinite readout objective')
            objective.backward();optimizer.step()
            if epoch in (0,99,249,settings['epochs']-1):
                history.append({'epoch':epoch+1,'pre_update_loss':objective.item()})
        optimization={'fixed_epochs':settings['epochs'],'history':history}
    model.eval()
    with torch.no_grad():
        train_logits=model(x); val_logits=model(validation)
        train_pred=train_logits.argmax(1);val_pred=val_logits.argmax(1)
    state={'model_state':model.state_dict(),'mean':mean,'std':std,'decoder':decoder,'input_dim':x.shape[1]}
    return train_pred,val_pred,state,optimization


def run(root,allow_probe_training=False):
    if not allow_probe_training:
        raise ValueError('Diagnostic fitting requires explicit opt-in')
    root=Path(root)
    config_path=root/'configs/alignment_diagnostic.json'
    config=json.loads(config_path.read_text())
    out=root/'outputs/alignment'/config['run_name']
    saved=root/'outputs/checkpoints/probes'/config['run_name']
    if out.exists() or saved.exists():
        raise FileExistsError('Do not overwrite diagnostic runs')
    torch.set_num_threads(config['torch_threads'])
    started=time.perf_counter()
    source_dir=root/'outputs/alignment'/config['source_run']
    report_path=source_dir/'results.json'
    source_report=json.loads(report_path.read_text())
    selection_path=source_dir/'selection.json'
    records=json.loads(selection_path.read_text())['records']
    receipt=json.loads((root/'outputs/training/frozen_encoder_manifest.json').read_text())
    encoder_path=root/receipt['artifact_path']
    encoder_hash=file_hash(encoder_path)
    if encoder_hash!=receipt['artifact_sha256'] or encoder_hash!=source_report['encoder_sha256']:
        raise ValueError('Encoder hash mismatch')
    if set(records)!= {'Training','Validation'}:
        raise ValueError('Only Training/Validation are allowed')
    if {r['game_id'] for r in records['Training']} & {r['game_id'] for r in records['Validation']}:
        raise ValueError('Games overlap')
    for partition,rows in records.items():
        if len({r['sample_id'] for r in rows})!=len(rows):
            raise ValueError('Repeated history')
        for r in rows:
            label,evidence=measured_fact(r['input_xy'],r)
            if label!=r['target'] or abs(evidence['change_feet']-r['evidence']['change_feet'])>1e-8 or r['partition']!=partition:
                raise ValueError('Saved facts changed')
        counts=Counter((r['key'],r['target']) for r in rows)
        if len(counts)!=96 or set(counts.values())!={3 if partition=='Training' else 1}:
            raise ValueError('Question/answer balance changed')
    encoder=load_frozen_encoder(encoder_path)
    embeddings={}
    for partition,rows in records.items():
        xy=torch.tensor([r['input_xy'] for r in rows],dtype=torch.float32)
        chunks=[encoder(chunk) for chunk in xy.split(64)]
        embeddings[partition]={name:torch.cat([c[name] for c in chunks]) for name in ('context','individual')}
    cache_path=root/'outputs/checkpoints/alignment'/config['source_run']/'scenes.pt'
    cache=torch.load(cache_path,map_location='cpu',weights_only=True)
    max_delta=max((embeddings[p]['context']-cache['features'][p]).abs().max().item() for p in records)
    if max_delta>1e-5:
        raise ValueError('Recomputed context features differ from alignment inputs')
    del cache
    results,states={},{}
    for representation in config['representations']:
        results[representation]={}
        for kind in KINDS:
            base='context' if representation in ('context','shuffled_context','coordinate') else 'individual'
            arrays={p:question_features(rows,embeddings[p][base],kind,representation) for p,rows in records.items()}
            train_x,y,train_indices=arrays['Training'];val_x,val_y,val_indices=arrays['Validation']
            fit_y=y
            if representation=='shuffled_context':
                fit_y=y[torch.randperm(len(y),generator=torch.Generator().manual_seed(config['seed']))]
            results[representation][kind]={}
            for decoder in ('linear','mlp'):
                tr_pred,va_pred,state,optimization=fit_readout(train_x,fit_y,val_x,decoder,config,config['seed'])
                tr_rows=[records['Training'][i] for i in train_indices];va_rows=[records['Validation'][i] for i in val_indices]
                name=f'{representation}/{kind}/{decoder}'
                states[name]=state
                results[representation][kind][decoder]={
                    'feature_dimension':train_x.shape[1], 'training_against_fit_answers':metrics(fit_y,tr_pred,tr_rows),
                    'validation':metrics(val_y,va_pred,va_rows),'optimization':optimization,
                    'predictions':[{'sample_id':r['sample_id'],'game_id':r['game_id'],'key':r['key'],'target':r['target'],
                                    'prediction':r['options'][int(p)],'correct':int(p)==int(t)} for r,p,t in zip(va_rows,va_pred,val_y)]}
                print(name,'Training',float((tr_pred==fit_y).double().mean()),'Validation',float((va_pred==val_y).double().mean()),flush=True)
    summary=[]
    for representation in config['representations']:
        for decoder in ('linear','mlp'):
            fits=[results[representation][kind][decoder] for kind in KINDS]
            tr_correct=sum(r['training_against_fit_answers']['correct'] for r in fits)
            va_correct=sum(r['validation']['correct'] for r in fits)
            summary.append({'representation':representation,'decoder':decoder,'training_correct':tr_correct,'training_count':288,
                            'training_accuracy':tr_correct/288,'validation_correct':va_correct,'validation_count':96,'validation_accuracy':va_correct/96})
    if encoder_hash!=file_hash(encoder_path) or any(p.requires_grad or p.grad is not None for p in encoder.parameters()):
        raise AssertionError('Frozen encoder changed')
    out.mkdir(parents=True);saved.mkdir(parents=True)
    torch.save({'states':states,'config':config},saved/'readouts.pt')
    report={'config':config,'summary':summary,'results':results,'source_run':config['source_run'],
            'source_report_sha256':file_hash(report_path),'selection_sha256':file_hash(selection_path),
            'source_encoder_sha256':encoder_hash,'cached_context_max_abs_delta':max_delta,
            'encoder_frozen_and_unchanged':True,'llm_loaded':False,'testing_evaluated':False,'tactic_labels_used':0,
            'coordinate_rule_oracle':{'correct':384,'count':384,'meaning':'Deterministic label consistency, not a learned generalization score'},
            'source_sha256':{p:file_hash(root/p) for p in ['src/evaluation/alignment_diagnostic.py','configs/alignment_diagnostic.json']},
            'duration_seconds':time.perf_counter()-started,
            'limits':'Question-aware object selection, separate heads by fact type, small selected Training/Validation subset, one decoder seed. Training-only scaling, fixed fits, no Validation tuning. Coordinate distance sequence is explicitly engineered, not a fair encoder-pretraining benchmark. Negative readout results do not prove information absent. No Qwen or encoder updates.'}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Summary:',json.dumps(summary),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit',action='store_true')
    run(Path(__file__).resolve().parents[2],parser.parse_args().fit)
