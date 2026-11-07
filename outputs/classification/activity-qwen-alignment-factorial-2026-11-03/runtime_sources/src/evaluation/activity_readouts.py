"""Frozen Training/Validation readout, ball and order ablations; never Testing."""
import argparse
import json
from pathlib import Path
import time
import torch

from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score
from src.models.activity import PLAYER_NAMES,project_players
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.training.activity import fit_classifier,predict,provenance


def named_prefix(tokenizer,model,projected,names,config):
    if projected.ndim!=3 or projected.shape[1]!=len(names) or len(set(names))!=len(names):
        raise ValueError('Each token requires one distinct object name')
    markers=[f'[[PLAYER_VECTOR_{i}]]' for i in range(len(names))]
    content='\n'.join(f'{name}: {marker}' for name,marker in zip(names,markers))+'\n'+config['instruction']
    prompt=tokenizer.apply_chat_template([{'role':'system','content':config['system']},{'role':'user','content':content}],
        tokenize=False,add_generation_prompt=True,enable_thinking=False)
    pieces=[];positions=[];length=0;rest=prompt
    for i,marker in enumerate(markers):
        before,rest=rest.split(marker,1)
        ids=tokenizer(before,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
        text=model.get_input_embeddings()(ids).expand(projected.shape[0],-1,-1)
        positions.append(length+text.shape[1]);length+=text.shape[1]+1
        pieces.extend([text,projected[:,i:i+1]])
    ids=tokenizer(rest,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    pieces.append(model.get_input_embeddings()(ids).expand(projected.shape[0],-1,-1))
    embeddings=torch.cat(pieces,dim=1)
    return {'inputs_embeds':embeddings,'attention_mask':torch.ones(embeddings.shape[:2],device=model.device,dtype=torch.long)},positions


def run(root):
    torch.set_num_threads(8);started=time.perf_counter()
    investigation=json.loads((root/'configs/activity_investigation.json').read_text())
    config=json.loads((root/'configs/activity_v1.json').read_text())
    out=root/'outputs/classification'/investigation['run_name'];out.mkdir(exist_ok=True,parents=True)
    target=out/'readout_diagnostics.json'
    if target.exists():raise FileExistsError(target)
    saved=root/'outputs/checkpoints/classification'/investigation['run_name'];saved.mkdir(exist_ok=True,parents=True)
    source=root/'outputs/checkpoints/classification'/investigation['source_run']
    cached=torch.load(source/'train_features.pt',map_location='cpu',weights_only=True)
    classifiers=torch.load(source/'classifiers.pt',map_location='cpu',weights_only=True)
    manifest,paths,hashes,prepared=provenance(root,config)
    selections,counts,inputs,quality={},{},{},{}
    for p in ('Training','Validation'):
        selections[p],counts[p],inputs[p],_,quality[p]=load_partition(root,prepared,p,config['input_offsets'])
        assert selections[p]==cached['selections'][p]
    encoder=load_frozen_encoder(paths['encoder'])
    with torch.no_grad():
        context={p:torch.cat([encoder(b)['context'] for b in x.split(64)]) for p,x in inputs.items()}
    del encoder
    tokenizer,llm,llm_cfg=load_frozen_language(root,'mps');versions=[p._version for p in llm.parameters()]
    projector=IdentifiedObjectProjector(llm.config.hidden_size,**llm_cfg['projector']).eval().requires_grad_(False).to('mps')
    projector.load_state_dict(torch.load(paths['connector'],map_location='cpu',weights_only=True)['projector_state'])
    names=investigation['readouts']+['last_reversed_named_order','last_with_ball']
    features={n:{} for n in names};maximum_delta=0.;norms=[];order=[4,3,2,1,0,9,8,7,6,5]
    with torch.inference_mode():
        for p,ctx in context.items():
            values={n:[] for n in names}
            for start in range(0,len(ctx),8):
                batch=ctx[start:start+8].to('mps');projected=project_players(projector,batch)
                prefix,positions=named_prefix(tokenizer,llm,projected,PLAYER_NAMES,config)
                result=llm.model(**prefix,output_hidden_states=True,use_cache=False,return_dict=True)
                last=result.last_hidden_state;states=result.hidden_states
                items={'last_final':last[:,-1],**{f'last_layer{k}':states[k][:,-1] for k in (7,14,21)},
                    'final_mean_player_tokens':last[:,positions].mean(1),
                    'final_team_sums':torch.cat([last[:,positions[:5]].sum(1),last[:,positions[5:]].sum(1)],dim=1),
                    'final_last_player':last[:,positions[-1]],'final_mean_all_tokens':last.mean(1)}
                for name,value in items.items():values[name].append(value.cpu())
                actual=last[:,-1].cpu();original=cached['features']['qwen_v1'][p][start:start+len(batch)]
                torch.testing.assert_close(actual,original,atol=2e-4,rtol=2e-4)
                maximum_delta=max(maximum_delta,(actual-original).abs().max().item())
                norms.extend(projected.norm(dim=-1).flatten().cpu().tolist())
                del result,last,states,items
                prefix,_=named_prefix(tokenizer,llm,projected[:,order],[PLAYER_NAMES[i] for i in order],config)
                values['last_reversed_named_order'].append(llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state[:,-1].cpu())
                ball=projector(batch[:,10:11])
                prefix,_=named_prefix(tokenizer,llm,torch.cat([projected,ball],dim=1),PLAYER_NAMES+['Ball'],config)
                values['last_with_ball'].append(llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state[:,-1].cpu())
                if start%64==0:
                    progress={'phase':'readout_features','partition':p,'completed':min(start+len(batch),len(ctx)),'total':len(ctx),'seconds':time.perf_counter()-started}
                    (out/'progress.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(progress),flush=True)
            for name,parts in values.items():features[name][p]=torch.cat(parts)
    assert versions==[p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for model in (llm,projector) for p in model.parameters())
    assert all(file_hash(path)==hashes[name] for name,path in paths.items())
    labels=cached['labels'];results={}
    for name in names:
        state,history=fit_classifier(features[name]['Training'],labels['Training'],config['classifier'])
        results[name]={'dimension':features[name]['Training'].shape[1],
            **{p:score(labels[p],predict(state,features[name][p]).argmax(1)) for p in ('Training','Validation')},
            'final_max_abs_gradient':history[-1]['max_abs_gradient']}
    original_state=classifiers['classifiers']['qwen_v1']['state'];order_effect={}
    for p in ('Training','Validation'):
        old=predict(original_state,features['last_final'][p]).argmax(1)
        changed=predict(original_state,features['last_reversed_named_order'][p]).argmax(1)
        order_effect[p]={'predictions_changed':int((old!=changed).sum()),'samples':len(old),
            'saved_classifier_on_reversed_order':score(labels[p],changed),'original':score(labels[p],old)}
    token_ids=torch.linspace(0,llm.config.vocab_size-1,2000).long().to('mps')
    with torch.no_grad():text_norms=llm.get_input_embeddings()(token_ids).norm(dim=-1).cpu()
    projected_norms=torch.tensor(norms)
    torch.save({'features':features,'labels':labels,'selections':selections},saved/'readout_features.pt')
    report={'config':investigation,'results':results,'order_effect_using_unchanged_original_classifier':order_effect,
        'original_feature_recompute_max_abs_difference':maximum_delta,'testing_accessed':False,
        'encoder_connector_qwen_frozen_unchanged':True,'baseline_hashes':hashes,
        'projected_token_norm_quantiles':torch.quantile(projected_norms,torch.tensor([0.,.5,.95,1.])).tolist(),
        'vocabulary_token_norm_quantiles':torch.quantile(text_norms,torch.tensor([0.,.5,.95,1.])).tolist(),
        'norm_comparison_causal_claim':False,'duration_seconds':time.perf_counter()-started,
        'source_sha256':file_hash(Path(__file__)),'feature_bundle_sha256':file_hash(saved/'readout_features.pt'),
        'limits':'Post-hoc diagnostic Training/Validation only. All ten readout heads use fixed L2=.01; no selected winner confirmed. Explicit Ball token was not aligned inV1. Reversed order preserves player-name/vector association; activity labels unchanged. No new language alignment or task-aware backbone updates.'}
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'completed':True,'validation':{n:r['Validation']['balanced_accuracy'] for n,r in results.items()}}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if not parser.parse_args().run:raise SystemExit('Explicit --run required')
    run(Path(__file__).resolve().parents[2])
