"""Explicit held-out Testing inference of all16 preselected classifiers; no fitting."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time
import torch
from torch import nn

from src.data.activity import load_partition
from src.data.movement_pairs import file_hash
from src.data.temporal_team import UNION
from src.evaluation.embedding_probe import score
from src.models.activity_finetuning import load_trainable_encoder
from src.models.temporal_team_language import TemporalTeamProjector
from src.models.language_v2 import load_frozen_v2_language
from src.training.activity import provenance
from src.training.activity_temporal_team_finetuning import language_features,cpu_state,atomic_save

SOURCE='activity-v2-temporal-team-finetuning-2026-10-31'
NAME='activity-v2-temporal-team-testing-2026-10-31'


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def prepare(root):
    root=Path(root);base=root/'outputs/classification'/SOURCE;out=root/'outputs/classification'/NAME
    if out.exists():raise FileExistsError('Preserve existing test lock; use --evaluate --resume')
    assert json.loads((base/'completion_verification.json').read_text())['status']=='PASS'
    cfg=json.loads((root/'configs/activity_temporal_team_finetuning.json').read_text())
    entries=[];hashes={}
    for model in cfg['models']:
        for p,h in json.loads((base/model/'source_hashes.json').read_text()).items():assert file_hash(root/p)==h,p
        for branch in cfg['branches']:
            rpath=base/model/branch/'results.json';r=json.loads(rpath.read_text())
            checkpoint=root/'outputs/checkpoints/classification'/SOURCE/model/branch/'best.pt'
            assert file_hash(checkpoint)==r['best_checkpoint_sha256']
            entries.append({'model':model,'branch':branch,'checkpoint':str(checkpoint.relative_to(root)),
                            'checkpoint_sha256':r['best_checkpoint_sha256'],'selected_Validation_epoch':r['selected_epoch'],
                            'Validation':r['results']['Validation']})
            hashes[str(rpath.relative_to(root))]=file_hash(rpath)
            hashes[str(checkpoint.relative_to(root))]=file_hash(checkpoint)
    # This phase locks all models before reading any Testing tracking or labels.
    for p in ['configs/activity_temporal_team_finetuning.json','configs/activity_v1.json','configs/language_model_v2_qwen3_1_7b.json',
              'src/evaluation/activity_temporal_team_testing.py','src/training/activity_temporal_team_finetuning.py',
              'src/data/activity.py','src/data/temporal_team.py','src/models/temporal_team_language.py',
              'src/models/activity_finetuning.py','src/models/movement.py','src/models/language.py',
              'src/models/language_v2.py','src/evaluation/activity_readouts.py','src/evaluation/embedding_probe.py',
              'src/training/activity.py',cfg['encoder_path'],'data/processed/two_second_v1/manifest.json']:
        hashes[p]=file_hash(root/p)
    out.mkdir(parents=True)
    protocol={'status':'LOCKED_BEFORE_TESTING_ACCESS','source_run':SOURCE,'models':entries,'source_hashes':hashes,
              'selection':'Existing best Validation checkpoint for each of16 branches; no Testing selection/refit/calibration',
              'classes':['picks','handoffs'],'prediction':'argmax of two saved-head logits; unchanged saved Training mean/std',
              'batch_size':8,'observed_offsets':list(UNION),'temporal_group_vectors':9,
              'pooling':'contextual offense/defense sums divided by5; separate Ball unchanged',
              'source_model_interface':cfg['temporal_interface'],'primary_metric':'balanced_accuracy',
              'secondary_metrics':['accuracy','macro_f1','per_class_recall','precision','f1','confusion_matrix','per_game'],
              'optimizer_steps':0,'geometry_included':False,'thinking':False,'downloads':False,
              'authorization':'User explicitly requested Testing results for new models and comparison across saved models; geometry comparison deferred',
              'future_use':'Testing now disclosed; future model changes guided by these scores must treat this split as development evidence'}
    write(out/'protocol.json',protocol)
    write(out/'execution_lock.json',{'status':'LOCKED','protocol_sha256':file_hash(out/'protocol.json'),'models':16,'Testing_tracking_opened':False})
    for p in hashes:
        if p.startswith(('src/','configs/')):
            target=out/'sources'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/p,target)
    print('LOCKED16CHECKPOINTS_BEFORE_TESTING_ACCESS',flush=True)


def run(root,resume=False):
    root=Path(root);out=root/'outputs/classification'/NAME;saved=root/'outputs/checkpoints/classification'/NAME
    if (out/'complete.json').exists():raise FileExistsError('Testing evaluation already complete; use saved results')
    protocol=json.loads((out/'protocol.json').read_text())
    assert file_hash(out/'protocol.json')==json.loads((out/'execution_lock.json').read_text())['protocol_sha256']
    for p,h in protocol['source_hashes'].items():assert file_hash(root/p)==h,p
    if saved.exists() and not resume:raise FileExistsError('Partial evaluation; use --resume')
    saved.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    old_interface=json.loads((root/'configs/activity_v1.json').read_text())
    _,paths,_,prepared=provenance(root,old_interface)
    rows,counts,inputs,data_hashes,quality=load_partition(root,prepared,'Testing',protocol['observed_offsets'])
    labels=torch.tensor([protocol['classes'].index(r['kind']) for r in rows])
    base=root/'outputs/classification'/SOURCE
    prior=json.loads((base/'A/selection.json').read_text())['rows']
    assert not {r['game_id'] for r in rows}&{r['game_id'] for part in prior.values() for r in part}
    selection={'partition':'Testing','rows':rows,'counts':counts,'quality':quality,'data_hashes':data_hashes,
               'disjoint_from_Training_Validation_games':True,'same_selection_rule':'Earliest clean event per possession; fixed existing selector'}
    if (out/'selection.json').exists():assert json.loads((out/'selection.json').read_text())==selection
    else:write(out/'selection.json',selection)
    print('TESTING_SCENES',len(rows),'classes',counts['classes'],'games',len(counts['by_game']),flush=True)
    tokenizer,llm,language=load_frozen_v2_language(root,'mps');versions=[p._version for p in llm.parameters()]
    assert language['revision']=='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
    interface={**old_interface,**protocol['source_model_interface']};started=time.perf_counter()
    results=[]
    for entry in protocol['models']:
        model,branch=entry['model'],entry['branch'];key=model+'__'+branch
        result_path=out/(key+'.json');evaluation_path=saved/(key+'.pt');partial=saved/(key+'.partial.pt')
        if result_path.exists():
            r=json.loads(result_path.read_text());assert file_hash(evaluation_path)==r['evaluation_sha256'];results.append(r);continue
        assert file_hash(root/entry['checkpoint'])==entry['checkpoint_sha256']
        state=torch.load(root/entry['checkpoint'],map_location='cpu',weights_only=True)
        assert state['epoch']==entry['selected_Validation_epoch']
        encoder=load_trainable_encoder(paths['encoder'],'mps');encoder.load_state_dict(state['encoder_state']);encoder.requires_grad_(False).eval()
        projector=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512).to('mps');projector.load_state_dict(state['projector_state']);projector.requires_grad_(False).eval()
        head=nn.Linear(2048,2).to('mps');head.load_state_dict(state['head_state']);head.requires_grad_(False).eval()
        mean,std=state['mean'].to('mps'),state['std'].to('mps');assert (std>0).all()
        cached=torch.load(partial,map_location='cpu',weights_only=True) if partial.exists() else None
        features=cached['features'] if cached else torch.empty(0,2048)
        logits=cached['logits'] if cached else torch.empty(0,2)
        if cached:assert cached['checkpoint_sha256']==entry['checkpoint_sha256']
        print('TESTING_START',model,branch,'resume_at',len(features),flush=True)
        for start in range(len(features),len(inputs),protocol['batch_size']):
            with torch.no_grad():
                feature=language_features(encoder,projector,llm,tokenizer,inputs[start:start+8].to('mps'),interface)
                value=head((feature-mean)/std)
            assert torch.isfinite(feature).all() and torch.isfinite(value).all()
            features=torch.cat([features,feature.cpu()]);logits=torch.cat([logits,value.cpu()])
            atomic_save(partial,{'features':features,'logits':logits,'checkpoint_sha256':entry['checkpoint_sha256']})
            write(out/'live.json',{'status':'evaluating','model':model,'branch':branch,'scenes_done':len(features),
                                  'total_scenes':len(inputs),'completed_branches':len(results),'total_branches':16,
                                  'elapsed_seconds':time.perf_counter()-started})
        predictions=logits.argmax(1);metrics=score(labels,predictions)
        metrics['by_game']={g:score(labels[mask],predictions[mask]) for g in sorted({r['game_id'] for r in rows})
                            for mask in [torch.tensor([r['game_id']==g for r in rows])]}
        assert versions==[p._version for p in llm.parameters()]
        for module in (encoder,projector,head,llm):assert not module.training and all(not p.requires_grad and p.grad is None for p in module.parameters())
        for module,key_state in [(encoder,'encoder_state'),(projector,'projector_state'),(head,'head_state')]:
            assert all(torch.equal(v,state[key_state][k]) for k,v in cpu_state(module).items())
        atomic_save(evaluation_path,{'features':features,'logits':logits,'predictions':predictions,'labels':labels,
                                    'mean':state['mean'],'std':state['std'],'head_state':state['head_state'],
                                    'selections':rows,'checkpoint_sha256':entry['checkpoint_sha256']})
        r={'status':'complete','model':model,'branch':branch,'selected_Validation_epoch':entry['selected_Validation_epoch'],
           'checkpoint':entry['checkpoint'],'checkpoint_sha256':entry['checkpoint_sha256'],
           'Validation':entry['Validation'],'Testing':metrics,'optimizer_steps':0,'all_components_frozen_unchanged':True,
           'evaluation':str(evaluation_path.relative_to(root)),'evaluation_sha256':file_hash(evaluation_path)}
        write(result_path,r);results.append(r);print('TESTING_COMPLETE',model,branch,'BACC',metrics['balanced_accuracy'],flush=True)
        del encoder,projector,head,state,feature,value;torch.mps.empty_cache()
    for p,h in {**protocol['source_hashes'],**data_hashes}.items():assert file_hash(root/p)==h,p
    write(out/'results.json',{'status':'complete','branches':results,'counts':counts,'optimizer_steps':0})
    write(out/'complete.json',{'status':'complete','branches':16,'Testing_scenes':len(rows),'optimizer_steps':0,
                               'checkpoints_scalers_and_heads_preserved':True,'geometry_included':False})
    write(out/'live.json',{'status':'complete','branches':16,'Testing_scenes':len(rows)})
    print('ALL16_TESTING_EVALUATIONS_COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--evaluate',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    if args.prepare:prepare(root)
    elif args.evaluate:run(root,args.resume)
    else:raise SystemExit('Explicit --prepare or --evaluate required')
