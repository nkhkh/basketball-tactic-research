"""Explicit frozen-V1 activity classification; Testing is a separate final action."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn

from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import geometry_features, score
from src.models.activity import group_prefix, project_players, qwen_representation
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector


def predict(state, features):
    x = (features.double()-state['mean'])/state['std']
    return x@state['weight'].T+state['bias']


def fit_classifier(features, labels, config):
    """No Validation/Testing argument: fit scaling, weights and coefficients on Training."""
    x = features.double()
    if not torch.isfinite(x).all() or set(labels.tolist()) != {0,1}:
        raise ValueError('Finite features and both Training classes required')
    mean, std = x.mean(0),x.std(0,unbiased=False)
    std = torch.where(std<1e-6,torch.ones_like(std),std)
    x = (x-mean)/std
    layer = nn.Linear(x.shape[1],2,dtype=torch.float64)
    nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
    weights = len(labels)/(2*torch.bincount(labels,minlength=2).double())
    optimizer = torch.optim.LBFGS(layer.parameters(),lr=config['learning_rate'],max_iter=config['max_iterations'],
        tolerance_grad=config['tolerance_grad'],tolerance_change=config['tolerance_change'],line_search_fn=config['line_search'])
    history = []
    def closure():
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(layer(x),labels,weight=weights)+config['l2']*layer.weight.square().sum()/2
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite Training objective')
        loss.backward()
        history.append({'objective_evaluation':len(history)+1,'training_objective':loss.item(),
            'max_abs_gradient':max(p.grad.abs().max().item() for p in layer.parameters())})
        return loss
    initial = float(closure().detach())
    optimizer.step(closure); final = float(closure().detach())
    if final>=initial or history[-1]['max_abs_gradient']>1e-4:
        raise RuntimeError('Training did not converge; do not evaluate Testing')
    state = {'weight':layer.weight.detach().clone(),'bias':layer.bias.detach().clone(),'mean':mean,'std':std,
        'training_class_weights':weights}
    return state,history


def provenance(root, config):
    source = root/'outputs/alignment'/config['alignment_run']
    manifest = json.loads((source/'alignment_v1_manifest.json').read_text())
    paths = {'encoder':root/manifest['encoder_path'],'connector':root/manifest['projector_weights'],
        'prepared_manifest':root/'data/processed/two_second_v1/manifest.json',
        'movement_pairs_manifest':root/'data/processed/nets_movement_v1/manifest.json',
        'language_config':root/'configs/language_model.json','config':root/'configs/activity_v1.json'}
    hashes = {k:file_hash(p) for k,p in paths.items()}
    if hashes['encoder']!=manifest['encoder_sha256'] or hashes['connector']!=manifest['projector_sha256']:
        raise ValueError('Frozen artifact changed')
    receipt = json.loads((root/'outputs/training/frozen_encoder_manifest.json').read_text())
    if receipt['pair_manifest_sha256']!=hashes['movement_pairs_manifest']:
        raise ValueError('Movement data changed')
    prepared = json.loads(paths['prepared_manifest'].read_text())
    pairs = json.loads(paths['movement_pairs_manifest'].read_text())
    if prepared['assignments']!=pairs['assignments']:
        raise ValueError('Group splits changed')
    if pairs['audit_sha256']!=file_hash(root/'outputs/data_inspection/two_second_halfcourt_audit.json') or pairs['split_config_sha256']!=file_hash(root/'configs/data_preparation.json'):
        raise ValueError('Audit/split changed')
    return manifest,paths,hashes,prepared


def extract(root, config, partitions, status):
    manifest,paths,hashes,prepared = provenance(root,config)
    selections, counts, positions, quality, prepared_hashes = {},{},{},{},{}
    for partition in partitions:
        selections[partition],counts[partition],positions[partition],h,quality[partition] = load_partition(root,prepared,partition,config['input_offsets'])
        prepared_hashes.update(h)
    for i,p in enumerate(partitions):
        for q in partitions[i+1:]:
            assert not {r['game_id'] for r in selections[p]} & {r['game_id'] for r in selections[q]}
    previous = json.loads((root/'outputs/training/embedding_probe_v2/report.json').read_text())
    for p in set(partitions)&{'Training','Validation'}:
        assert selections[p] == previous['selections'][p]
    encoder = load_frozen_encoder(paths['encoder'])
    with torch.no_grad():
        encoded = {p:torch.cat([encoder(b)['context'] for b in x.split(64)]) for p,x in positions.items()}
    assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
    del encoder
    features = {name:{} for name in ('qwen_v1','qwen_random_connector','movement_team_sum','movement_nets_pool','projected_v1_team_sum','geometry')}
    for p,c in encoded.items():
        features['movement_team_sum'][p]=torch.cat([c[:,:5].sum(1),c[:,5:10].sum(1)],dim=1)
        features['movement_nets_pool'][p]=torch.cat([features['movement_team_sum'][p],c[:,10]],dim=1)
        features['geometry'][p]=geometry_features(positions[p])
    tokenizer,llm,llm_config = load_frozen_language(root,'mps')
    if llm_config['model_id']!=manifest['llm']['model_id'] or llm_config['revision']!=manifest['llm']['revision']:
        raise ValueError('Qwen differs from V1 dependency')
    projector = IdentifiedObjectProjector(llm.config.hidden_size,**llm_config['projector'])
    projector.load_state_dict(torch.load(paths['connector'],map_location='cpu',weights_only=True)['projector_state'],strict=True)
    projector.eval().requires_grad_(False).to('mps')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config['random_connector_seed'])
        random_projector = IdentifiedObjectProjector(llm.config.hidden_size,**llm_config['projector']).eval().requires_grad_(False).to('mps')
    versions = [p._version for p in llm.parameters()]
    projector_before = {k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    batch_delta = None; example_prompt = None
    with torch.inference_mode():
        for p,context in encoded.items():
            gathered = {name:[] for name in ('qwen_v1','qwen_random_connector','projected_v1_team_sum')}
            for offset in range(0,len(context),config['feature_batch_size']):
                batch = context[offset:offset+config['feature_batch_size']].to('mps')
                projected = project_players(projector,batch)
                hidden,prefix = qwen_representation(tokenizer,llm,projected,config['instruction'],config['system'])
                gathered['qwen_v1'].append(hidden.cpu())
                gathered['projected_v1_team_sum'].append(torch.cat([projected[:,:5].sum(1),projected[:,5:].sum(1)],dim=1).cpu())
                random_hidden,_ = qwen_representation(tokenizer,llm,project_players(random_projector,batch),config['instruction'],config['system'])
                gathered['qwen_random_connector'].append(random_hidden.cpu())
                if batch_delta is None:
                    single,_=qwen_representation(tokenizer,llm,projected[:1],config['instruction'],config['system'])
                    batch_delta=(single.cpu()-hidden[:1].cpu()).abs().max().item()
                    torch.testing.assert_close(single,hidden[:1],atol=2e-4,rtol=2e-4)
                    example_prompt=prefix['text_prompt']
                status('frozen feature extraction',partition=p,completed=min(offset+len(batch),len(context)),total=len(context))
            for name,values in gathered.items():
                features[name][p]=torch.cat(values)
    assert versions == [p._version for p in llm.parameters()]
    for key,value in projector.state_dict().items():
        torch.testing.assert_close(value.cpu(),projector_before[key],atol=0,rtol=0)
    assert all(not p.requires_grad and p.grad is None for model in (llm,projector,random_projector) for p in model.parameters())
    assert all(file_hash(path)==hashes[name] for name,path in paths.items())
    assert all(torch.isfinite(x).all() for values in features.values() for x in values.values())
    assert all(features['qwen_v1'][p].std(0).max()>1e-6 for p in partitions)
    labels={p:torch.tensor([config['classes'].index(r['kind']) for r in rs]) for p,rs in selections.items()}
    evidence={'hashes':hashes,'prepared_files_sha256':prepared_hashes,'quality':quality,'llm':llm_config,
        'all_backbones_frozen_unchanged':True,'single_vs_batch_max_abs_difference':batch_delta,'example_text_template':example_prompt,
        'feature_shapes':{name:{p:list(x.shape) for p,x in values.items()} for name,values in features.items()}}
    return features,labels,selections,counts,evidence


def partition_scores(state, features, labels, rows):
    logits = predict(state,features)
    predictions = logits.argmax(1)
    return {**score(labels,predictions),'by_game':{g:score(labels[mask],predictions[mask]) for g in sorted({r['game_id'] for r in rows})
        for mask in [torch.tensor([r['game_id']==g for r in rows])]}},logits


def run(root, mode):
    torch.set_num_threads(8)
    config = json.loads((root/'configs/activity_v1.json').read_text())
    output = root/'outputs/classification'/config['run_name']
    saved = root/'outputs/checkpoints/classification'/config['run_name']
    if mode=='train':
        if output.exists() or saved.exists():
            raise FileExistsError('Preserve the existing run')
        output.mkdir(parents=True); saved.mkdir(parents=True)
    elif mode=='test':
        if not (output/'training_results.json').exists() or (output/'testing_results.json').exists():
            raise ValueError('Require finished training; Testing may be evaluated once per saved run')
    else:
        raise ValueError('Explicit training or test action required')
    started=time.perf_counter()
    def status(message,**details):
        data={'phase':mode,'message':message,'elapsed_seconds':time.perf_counter()-started,**details}
        (output/'progress.json').write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data),flush=True)
    source_files=('src/training/activity.py','src/models/activity.py','src/data/activity.py','configs/activity_v1.json',
        'src/models/language.py','src/models/relationship_language.py','src/models/frozen_encoder.py','src/models/movement.py','src/evaluation/embedding_probe.py')
    source_hashes={p:file_hash(root/p) for p in source_files}
    old_report=None
    if mode=='test':
        old_report=json.loads((output/'training_results.json').read_text())
        assert source_hashes==old_report['source_sha256']
        assert old_report['classifier_bundle_sha256']==file_hash(saved/'classifiers.pt')
    features,labels,selections,counts,evidence=extract(root,config,('Training','Validation') if mode=='train' else ('Testing',),status)
    torch.save({'features':features,'labels':labels,'selections':selections,'evidence':evidence},saved/(mode+'_features.pt'))
    if mode=='train':
        results,states,histories={}, {}, {}
        variants=[(name,name,False) for name in features]+[('qwen_v1_shuffled_labels','qwen_v1',True)]
        for name,feature_name,shuffle in variants:
            y=labels['Training']
            if shuffle:
                y=y[torch.randperm(len(y),generator=torch.Generator().manual_seed(config['shuffled_label_seed']))]
            state,history=fit_classifier(features[feature_name]['Training'],y,config['classifier'])
            states[name]={'state':state,'feature_name':feature_name,'shuffled_training_labels':shuffle}
            histories[name]=history; results[name]={}
            for p in ('Training','Validation'):
                metric,logits=partition_scores(state,features[feature_name][p],labels[p],selections[p])
                results[name][p]=metric
                states[name].setdefault('saved_predictions',{})[p]=logits.argmax(1)
            results[name]['feature_dimension']=state['mean'].numel()
            results[name]['training_objective_initial']=history[0]['training_objective']
            results[name]['training_objective_final']=history[-1]['training_objective']
            results[name]['max_abs_gradient_final']=history[-1]['max_abs_gradient']
            status('classifier fit completed',variant=name,validation=results[name]['Validation'])
        majority=int(labels['Training'].bincount().argmax())
        results['majority']={p:score(labels[p],torch.full_like(labels[p],majority)) for p in labels}
        torch.save({'classifiers':states,'config':config,'majority_class':majority,'provenance':evidence,'source_sha256':source_hashes},saved/'classifiers.pt')
        restored=torch.load(saved/'classifiers.pt',map_location='cpu',weights_only=True)
        for name,bundle in restored['classifiers'].items():
            actual=predict(bundle['state'],features[bundle['feature_name']]['Validation']).argmax(1)
            assert torch.equal(actual,bundle['saved_predictions']['Validation'])
        report={'status':'training_complete_testing_not_yet_evaluated','config':config,'counts':counts,'selections':selections,
            'results':results,'training_history':histories,'evidence':evidence,'source_sha256':source_hashes,
            'classifier_bundle_sha256':file_hash(saved/'classifiers.pt'),'feature_bundle_sha256':file_hash(saved/'train_features.pt'),
            'labels_used':{'Training_unique':len(labels['Training']),'Validation_unique':len(labels['Validation']),
                'prior_probe_Training_and_Validation_labels_reused':True,'low_label_experiment':False},
            'duration_seconds':time.perf_counter()-started,'testing_evaluated':False,'v2_trained':False,
            'direct_activity_generation_evaluated':False,
            'limits':'Closed provider-family picks/handoffs, retrospective event-centered1.08s histories. One earliest clean event per possession, six Training/two Validation games. Multi-player prompt is a V1 inference extension; ten direct tokens, ball only via movement context. Qwen is causal/order-sensitive; no within-team permutation invariance. Linear heads only trained; fixed Training-only optimizer/scaling, no Validation tuning. Random-connector reference is one seed. Historical movement Testing already exposed; Testing not consulted in this fit.'}
        (output/'training_results.json').write_text(json.dumps(report,indent=2)+'\n')
        (output/'data_readiness.json').write_text(json.dumps({'counts':counts,'quality':evidence['quality'],'selection':config['selection'],'sufficient_for':'Initial two-class feasibility study, not broad/general recognition'},indent=2)+'\n')
    else:
        assert old_report['evidence']['hashes']==evidence['hashes']
        train_val_ids={r['window_id'] for rs in old_report['selections'].values() for r in rs}
        assert not train_val_ids & {r['window_id'] for r in selections['Testing']}
        assert not {r['game_id'] for rs in old_report['selections'].values() for r in rs}&{r['game_id'] for r in selections['Testing']}
        bundle=torch.load(saved/'classifiers.pt',map_location='cpu',weights_only=True)
        results,predictions={},{}
        for name,b in bundle['classifiers'].items():
            results[name],logits=partition_scores(b['state'],features[b['feature_name']]['Testing'],labels['Testing'],selections['Testing'])
            probabilities=logits.softmax(1)
            predictions[name]=[{'window_id':r['window_id'],'event_id':r['event_id'],'game_id':r['game_id'],
                'target':config['classes'][int(y)],'prediction':config['classes'][int(pred)],'probabilities':prob.tolist()}
                for r,y,pred,prob in zip(selections['Testing'],labels['Testing'],logits.argmax(1),probabilities)]
        results['majority']=score(labels['Testing'],torch.full_like(labels['Testing'],bundle['majority_class']))
        assert old_report['classifier_bundle_sha256']==file_hash(saved/'classifiers.pt')
        report={'status':'single_final_testing_evaluation_complete','counts':counts,'selections':selections,'results':results,
            'predictions':predictions,'evidence':evidence,'source_sha256':source_hashes,
            'classifier_bundle_sha256':file_hash(saved/'classifiers.pt'),'feature_bundle_sha256':file_hash(saved/'test_features.pt'),
            'testing_evaluated':True,'optimizer_updates':0,'classifier_refitted':False,'duration_seconds':time.perf_counter()-started}
        (output/'testing_results.json').write_text(json.dumps(report,indent=2)+'\n')
    status('completed',result_file='training_results.json' if mode=='train' else 'testing_results.json')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train',action='store_true');group.add_argument('--evaluate-test',action='store_true')
    args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],'train' if args.train else 'test')
