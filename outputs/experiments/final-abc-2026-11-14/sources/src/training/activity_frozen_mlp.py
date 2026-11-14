"""Train encoder and activity head through the frozen V1 MLP and frozen Qwen."""
import argparse
import json
from pathlib import Path
import time
import torch
from torch import nn

from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.evaluation.activity_readouts import named_prefix
from src.evaluation.embedding_probe import score
from src.models.activity import PLAYER_NAMES,project_players
from src.models.activity_finetuning import load_trainable_encoder,improved
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity import provenance
from src.training.activity_no_alignment import training_scaling


def run(root,branch,allow_training=False):
    if not allow_training:raise ValueError('Explicit --train required')
    if branch != 'frozen-mlp':raise ValueError('Unknown branch')
    torch.set_num_threads(8);started=time.perf_counter()
    cfg=json.loads((root/'configs/activity_finetuning.json').read_text())
    cfg['initialization']='Original epoch277 encoder and original V1 MLP; fresh seed42 head. Independent of both earlier fine-tuned checkpoints.'
    cfg['scope']='Train encoder and classifier only; V1 MLP and Qwen frozen. Same565Training/184Validation and joint readout.'
    interface=json.loads((root/'configs/activity_v1.json').read_text())
    name=f'activity-finetune-{branch}-2026-10-25'
    out=root/'outputs/classification'/name;saved=root/'outputs/checkpoints/classification'/name
    if out.exists() or saved.exists():raise FileExistsError('Preserve prior experiments')
    manifest,paths,hashes,prepared=provenance(root,interface)
    source_paths=('src/training/activity_frozen_mlp.py','src/models/activity_finetuning.py',
        'src/models/movement.py','src/evaluation/activity_readouts.py','src/models/activity.py','configs/activity_finetuning.json')
    source_hashes={p:file_hash(root/p) for p in source_paths}
    reference=torch.load(root/'outputs/checkpoints/classification/activity-v1-2026-10-25/train_features.pt',map_location='cpu',weights_only=True)
    rows,counts,inputs,quality,prepared_hashes={},{},{},{},{}
    for p in ('Training','Validation'):
        rows[p],counts[p],inputs[p],h,quality[p]=load_partition(root,prepared,p,interface['input_offsets']);prepared_hashes.update(h)
        assert rows[p]==reference['selections'][p]
    assert not {r['game_id'] for r in rows['Training']} & {r['game_id'] for r in rows['Validation']}
    device='cpu' if branch=='nets' else 'mps'
    encoder=load_trainable_encoder(paths['encoder'],device)
    original_encoder={k:v.detach().cpu().clone() for k,v in encoder.state_dict().items()}
    projector=None;llm=None;tokenizer=None;versions=None
    if branch!='nets':
        tokenizer,llm,llm_config=load_frozen_language(root,device)
        versions=[p._version for p in llm.parameters()]
        projector=IdentifiedObjectProjector(llm.config.hidden_size,**llm_config['projector']).to(device)
        projector.load_state_dict(torch.load(paths['connector'],map_location='cpu',weights_only=True)['projector_state'],strict=True)
        projector.requires_grad_(False).eval()
        original_projector={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    dimension=288 if branch=='nets' else 1024
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg['seed']);head=nn.Linear(dimension,2)
        nn.init.normal_(head.weight,std=.01);nn.init.zeros_(head.bias)
    head=head.to(device);initial_head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    x={p:array.to(device) for p,array in inputs.items()}
    labels={p:torch.tensor([interface['classes'].index(r['kind']) for r in rs],device=device) for p,rs in rows.items()}
    weights=(len(rows['Training'])/(2*torch.bincount(labels['Training'].cpu(),minlength=2).float())).to(device)
    def feature(batch):
        encoded=encoder(batch)
        if branch=='nets':return encoded['pooled']
        prefix,_=named_prefix(tokenizer,llm,project_players(projector,encoded['context']),PLAYER_NAMES,interface)
        return llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state[:,-1]
    encoder.eval()
    if projector is not None:projector.eval()
    with torch.no_grad():
        initial_features=torch.cat([feature(b).cpu() for b in x['Training'].split(8)])
    expected=reference['features']['movement_nets_pool' if branch=='nets' else 'qwen_v1']['Training']
    initial_delta=(initial_features-expected).abs().max().item()
    # CPU and MPS implementations may have small floating point differences.
    torch.testing.assert_close(initial_features,expected,atol=2e-3,rtol=2e-3)
    mean,std=training_scaling(initial_features);mean=mean.to(device);std=std.to(device)
    out.mkdir(parents=True);saved.mkdir(parents=True)
    (out/'protocol.json').write_text(json.dumps({'branch':branch,'config':cfg,'interface':interface,'counts':counts,
        'source_hashes':source_hashes,'initial_feature_max_abs_difference_vs_frozen_reference':initial_delta,
        'source_backbone_hashes':hashes},indent=2)+'\n')
    def status(message,**extra):
        value={'branch':branch,'message':message,'elapsed_seconds':time.perf_counter()-started,**extra}
        (out/'progress.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value),flush=True)
    def save(path,epoch,metric):
        torch.save({'format':'labeled_activity_finetuning_v1','branch':branch,'epoch':epoch,
            'encoder_state':{k:v.detach().cpu() for k,v in encoder.state_dict().items()},
            'projector_state':{k:v.detach().cpu() for k,v in projector.state_dict().items()} if projector is not None else None,
            'head_state':{k:v.detach().cpu() for k,v in head.state_dict().items()},'mean':mean.cpu(),'std':std.cpu(),
            'config':cfg,'interface':interface,'source_encoder_metadata':torch.load(paths['encoder'],map_location='cpu',weights_only=True)['metadata'],
            'source_backbone_hashes':hashes,'source_sha256':source_hashes,'validation':metric,'classes':interface['classes']},path)
    save(saved/'initial.pt',0,None)
    parameters=[{'params':encoder.parameters(),'lr':cfg['encoder_learning_rate']},
        {'params':head.parameters(),'lr':cfg['head_learning_rate']}]
    # Frozen MLP is deliberately excluded from the optimizer.
    optimizer=torch.optim.Adam(parameters,foreach=False)
    generator=torch.Generator().manual_seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    best=None;best_epoch=None;meaningful_best=-1.;bad_epochs=0;history=[];updates=0;first_gradients=None
    @torch.no_grad()
    def evaluate(partition):
        encoder.eval();head.eval()
        if projector is not None:projector.eval()
        logits=torch.cat([head((feature(b)-mean)/std).cpu() for b in x[partition].split(8)])
        y=labels[partition].cpu();pred=logits.argmax(1)
        result=score(y,pred)
        result['weighted_cross_entropy']=float(nn.functional.cross_entropy(logits,y,weight=weights.cpu(),reduction='sum')/weights.cpu()[y].sum())
        result['by_game']={g:score(y[mask],pred[mask]) for g in sorted({r['game_id'] for r in rows[partition]})
            for mask in [torch.tensor([r['game_id']==g for r in rows[partition]])]}
        return result,logits
    for epoch in range(1,cfg['max_epochs']+1):
        encoder.train();head.train()
        if projector is not None:projector.eval()
        order=torch.randperm(len(rows['Training']),generator=generator);total=0.
        for start in range(0,len(order),cfg['batch_size']):
            index=order[start:start+cfg['batch_size']].to(device);denominator=weights[labels['Training'][index]].sum()
            optimizer.zero_grad(set_to_none=True);objective=0.
            for offset in range(0,len(index),cfg['microbatch_size']):
                chosen=index[offset:offset+cfg['microbatch_size']]
                logits=head((feature(x['Training'][chosen])-mean)/std)
                loss=nn.functional.cross_entropy(logits,labels['Training'][chosen],weight=weights,reduction='sum')/denominator
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                loss.backward();objective+=float(loss.detach())
            penalty=cfg['head_l2']*head.weight.square().sum()/2;penalty.backward();objective+=float(penalty.detach())
            groups={'encoder':encoder,'head':head}
            # Gradients pass through the MLP's computations, but its parameters stay frozen.
            for group,model in groups.items():
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_each_component'],foreach=False)
                if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
            if first_gradients is None:
                first_gradients={group:{n:p.grad.norm().item() if p.grad is not None else None for n,p in model.named_parameters()} for group,model in groups.items()}
                if not all(v is not None and v>0 for group in first_gradients.values() for v in group.values()):
                    raise RuntimeError('A requested trainable parameter did not receive a gradient')
            optimizer.step();updates+=1;total+=objective
            if branch!='nets' and updates%30==0:status('training updates',epoch=epoch,updates=updates)
        validation,_=evaluate('Validation')
        if improved(validation,best):best=validation;best_epoch=epoch;save(saved/'best.pt',epoch,validation)
        if validation['balanced_accuracy']>meaningful_best+cfg['min_delta_balanced_accuracy']:
            meaningful_best=validation['balanced_accuracy'];bad_epochs=0
        else:bad_epochs+=1
        history.append({'epoch':epoch,'updates':updates,'training_online_objective':total/((len(order)+cfg['batch_size']-1)//cfg['batch_size']),
            'Validation':validation,'best_epoch':best_epoch,'epochs_without_meaningful_improvement':bad_epochs})
        save(saved/'last.pt',epoch,validation)
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        status('epoch completed',epoch=epoch,updates=updates,validation_balanced_accuracy=validation['balanced_accuracy'],best_epoch=best_epoch,patience_used=bad_epochs)
        if bad_epochs>=cfg['early_stopping_patience']:break
    selected=torch.load(saved/'best.pt',map_location='cpu',weights_only=True)
    encoder.load_state_dict(selected['encoder_state'],strict=True);head.load_state_dict(selected['head_state'],strict=True)
    if projector is not None:projector.load_state_dict(selected['projector_state'],strict=True)
    results={};features={};predictions={}
    for p in ('Training','Validation'):
        results[p],logits=evaluate(p);predictions[p]=logits.argmax(1)
        with torch.no_grad():features[p]=torch.cat([feature(b).cpu() for b in x[p].split(8)])
    for key,value in selected['validation'].items():
        if key=='weighted_cross_entropy':assert abs(results['Validation'][key]-value)<1e-5
        else:assert results['Validation'][key]==value
    changes={'encoder':{k:(v.detach().cpu()-original_encoder[k]).norm().item() for k,v in encoder.named_parameters()},
        'head':{k:(v.detach().cpu()-initial_head[k]).norm().item() for k,v in head.state_dict().items()}}
    if projector is not None:
        assert all(torch.equal(v.detach().cpu(),original_projector[k]) for k,v in projector.state_dict().items())
        assert all(not p.requires_grad and p.grad is None for p in projector.parameters())
    assert all(v>0 for group in changes.values() for v in group.values())
    if llm is not None:
        assert versions==[p._version for p in llm.parameters()]
        assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
    assert all(file_hash(p)==hashes[k] for k,p in paths.items())
    torch.save({'features':features,'labels':{p:y.cpu() for p,y in labels.items()},'predictions':predictions,
        'selections':rows,'config':cfg,'selected_checkpoint_sha256':file_hash(saved/'best.pt')},saved/'evaluation.pt')
    report={'status':'completed','branch':branch,'config':cfg,'interface':interface,'counts':counts,'selections':rows,'quality':quality,
        'results':results,'selected_epoch':best_epoch,'last_epoch':epoch,'updates':updates,
        'stop_reason':'early_stopping' if bad_epochs>=cfg['early_stopping_patience'] else 'epoch_cap',
        'history':history,'first_gradient_norms':first_gradients,'selected_parameter_change_l2':changes,
        'original_backbone_artifacts_preserved':True,'Qwen_frozen_unchanged':True,'MLP_frozen_bitwise_unchanged':True,'testing_accessed':False,
        'initial_feature_max_abs_difference_vs_frozen_reference':initial_delta,'source_backbone_hashes':hashes,
        'prepared_file_hashes':prepared_hashes,'source_sha256':source_hashes,'best_checkpoint_sha256':file_hash(saved/'best.pt'),
        'evaluation_artifact_sha256':file_hash(saved/'evaluation.pt'),'duration_seconds':time.perf_counter()-started,
        'trainable_parameter_counts':{'encoder':sum(p.numel() for p in encoder.parameters()),'head':sum(p.numel() for p in head.parameters()),
            'projector':0},
        'limits':'One seed,565Training/184Validation, previously used Validation games now used for checkpoint selection. Not independent confirmation or a faithful paper reproduction. Different readout dimensions/direct ball access/CPUvsMPS; realized training lengths may differ. Original Testing scores do not apply to these checkpoints. No new Testing or generative activity evaluation.'}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n');status('completed',selected_epoch=best_epoch,results=results)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--branch',choices=['frozen-mlp'],required=True);parser.add_argument('--train',action='store_true')
    args=parser.parse_args();run(Path(__file__).resolve().parents[2],args.branch,args.train)
