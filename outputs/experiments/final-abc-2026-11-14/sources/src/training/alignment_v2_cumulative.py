"""Full authorized fresh-MLP1.7B curriculum then frozen-head classification. ThinkingOFF."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import time
import torch
from src.data.alignment_v2_cumulative import all_v2_records,stage_records
from src.data.alignment_ball_extension import target_fact
from src.data.movement_pairs import file_hash
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language_v2 import load_frozen_v2_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.models.ball_language import assemble_extension_prompt
from src.models.single_object_language import collate_prompts
from src.models.alignment_answer_loss import answer_only_nll
from src.models.alignment_generation import generate_prefixes
from src.training.alignment_single_object import training_order
from src.training.alignment_ball_extension import summarize,write_json

CONFIG='configs/alignment_v2_cumulative_1_7b.json'


def save_checkpoint(path,bundle):
    temporary=path.with_suffix('.tmp');torch.save(bundle,temporary);temporary.replace(path)


def run(root,train=False,resume=False):
    if not train:raise ValueError('Explicit --train required')
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());name=cfg['run_name']
    assert cfg['reader_gate_override'] and not cfg['enable_thinking'] and cfg['total_updates']==5700
    base=root/'outputs/alignment'/name;saved=root/'outputs/checkpoints/alignment'/name
    if not torch.backends.mps.is_available():raise RuntimeError('Host MPS required')
    if base.exists() and not resume:raise FileExistsError('Use --resume to continue this exact run; never overwrite')
    if (base/'complete.json').exists():raise FileExistsError('Run already complete')
    if resume and not base.exists():raise FileNotFoundError('No run to resume')
    torch.set_num_threads(2);started=time.perf_counter()
    source_paths=[CONFIG,'configs/language_model_v2_qwen3_1_7b.json','src/training/alignment_v2_cumulative.py',
        'src/data/alignment_v2_cumulative.py','src/data/alignment_ball_extension.py','src/models/ball_language.py',
        'src/models/single_object_language.py','src/models/relationship_language.py','src/models/alignment_answer_loss.py',
        'src/models/alignment_generation.py','src/models/language_v2.py','src/models/frozen_encoder.py','src/models/movement.py',
        'src/training/alignment_single_object.py','src/training/alignment_ball_extension.py',
        'data/processed/nets_movement_v1/manifest.json',cfg['encoder_path'],
        'outputs/checkpoints/alignment/alignment-v1-relationships-2026-10-25/connector.pt','configs/language_model.json',
        'outputs/alignment/alignment-v1-relationships-2026-10-25/selection.json',
        'outputs/alignment/ball-v2-plan-2026-10-27/candidate_selection.json.gz']
    hashes={p:file_hash(root/p) for p in source_paths}
    assert hashes[cfg['encoder_path']]==cfg['encoder_sha256']
    setup=json.loads((root/'outputs/llm_setup/qwen3-1.7b-2026-10-28/setup.json').read_text())
    for p,h in setup['original_hashes_unchanged'].items():assert file_hash(root/p)==h
    pre=json.loads((root/'outputs/alignment/alignment-v2-qwen1.7b-gradient-preflight-2026-10-28/results.json').read_text())
    assert pre['status']=='passed' and pre['revision']==cfg['revision'] and pre['optimizer_steps']==0
    if resume:assert json.loads((base/'source_hashes.json').read_text())==hashes
    else:
        base.mkdir(parents=True);saved.mkdir(parents=True)
        write_json(base/'protocol.json',cfg);write_json(base/'source_hashes.json',hashes)
        for p in source_paths:
            if p.startswith(('src/','configs/')):
                dest=base/'sources'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/p,dest)
    cache=saved/'encoder_features.pt'
    if cache.exists():
        bundle=torch.load(cache,map_location='cpu',weights_only=True);all_records=bundle['records'];features=bundle['features']
        assert all_records==all_v2_records(root)
    else:
        all_records=all_v2_records(root)
        manifest_path=root/'data/processed/nets_movement_v1/manifest.json';manifest=json.loads(manifest_path.read_text())
        receipt=json.loads((root/'outputs/training/frozen_encoder_manifest.json').read_text())
        assert file_hash(manifest_path)==receipt['pair_manifest_sha256']
        audited=0
        for game,part in sorted(manifest['assignments'].items()):
            if part not in all_records:continue
            wanted={r['sample_id']:r for r in all_records[part] if r['game_id']==game}
            with gzip.open(manifest_path.parent/f'{game}.h10.jsonl.gz','rt') as stream:
                for line in stream:
                    raw=json.loads(line)
                    if raw['sample_id'] not in wanted:continue
                    r=wanted.pop(raw['sample_id']);assert raw['input_xy']==r['input_xy']
                    assert target_fact(r,torch.tensor(raw['input_xy'],dtype=torch.float32).tolist())==r['target'];audited+=1
            assert not wanted
        assert audited==3750
        encoder=load_frozen_encoder(root/cfg['encoder_path']);features={}
        for part,rows in all_records.items():
            xy=torch.tensor([r['input_xy'] for r in rows],dtype=torch.float32)
            full=torch.cat([encoder(chunk)['context'] for chunk in xy.split(64)])
            selected=torch.zeros(len(rows),2,96)
            for i,r in enumerate(rows):selected[i,:len(r['objects'])]=full[i,r['objects']]
            features[part]=selected
        assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
        torch.save({'records':all_records,'features':features,'audited':audited,'encoder_sha256':cfg['encoder_sha256']},cache)
        del encoder
    for stage in range(1,6):
        r=stage_records(all_records,stage);spec=cfg['curriculum'][stage-1]
        assert len(r['Training'])==spec['train_qa'] and len(r['Validation'])==spec['validation_qa']
    tokenizer,llm,lconfig=load_frozen_v2_language(root,'mps')
    assert lconfig['revision']==cfg['revision'] and lconfig['dtype']=='float32' and llm.config.hidden_size==2048
    versions=[p._version for p in llm.parameters()]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42);projector=IdentifiedObjectProjector(2048,input_dim=96,hidden_dim=512).to('mps')
    fresh={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    reference=torch.load(root/'outputs/checkpoints/alignment/alignment-v2-qwen1.7b-gradient-preflight-2026-10-28/fresh-initial.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(v,reference['projector_state'][k]) for k,v in fresh.items())
    if not (saved/'fresh-initial.pt').exists():save_checkpoint(saved/'fresh-initial.pt',{'projector_state':fresh,'seed':42,'learned_v1_weights_loaded':False,'llm_revision':cfg['revision'],'optimizer_steps':0})
    features={p:f.to('mps') for p,f in features.items()}
    generation_batch=cfg['evaluation']['generation_batch']
    def frozen_check():
        assert versions==[p._version for p in llm.parameters()]
        assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
        for p,h in hashes.items():assert file_hash(root/p)==h,('Source changed',p)
    total_updates=0
    for stage,spec in enumerate(cfg['curriculum'],1):
        out=base/f'stage{stage}';checkpoint_dir=saved/f'stage{stage}'
        if (out/'results.json').exists():
            complete=json.loads((out/'results.json').read_text());assert file_hash(root/complete['checkpoint'])==complete['checkpoint_sha256']
            state=torch.load(root/complete['checkpoint'],map_location='cpu',weights_only=True)
            projector.load_state_dict(state['projector_state'],strict=True);total_updates+=complete['updates'];continue
        records=stage_records(all_records,stage);epochs=spec['epochs'];batch_size=spec['effective_batch']
        out.mkdir(exist_ok=True);checkpoint_dir.mkdir(exist_ok=True)
        source_checkpoint=saved/'fresh-initial.pt' if stage==1 else saved/f'stage{stage-1}'/f"epoch{cfg['curriculum'][stage-2]['epochs']}.pt"
        source_hash=file_hash(source_checkpoint)
        source_state=torch.load(source_checkpoint,map_location='cpu',weights_only=True)
        projector.load_state_dict(source_state['projector_state'],strict=True)
        initial={k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
        if not (checkpoint_dir/'initial.pt').exists():save_checkpoint(checkpoint_dir/'initial.pt',{'projector_state':initial,'source_sha256':source_hash,'llm_revision':cfg['revision']})
        if not (out/'selection.json').exists():write_json(out/'selection.json',{'records':records,'spec':spec})
        def make(part,row,answer=None,zero=False):
            i=row['scene_index'];f=features[part][i:i+1,:len(row['objects'])]
            if zero:f=torch.zeros_like(f)
            return assemble_extension_prompt(tokenizer,llm,projector(f),row,row['target'] if answer is None else answer)
        @torch.no_grad()
        def evaluate(part='Validation'):
            projector.eval();rows=records[part];choices={};generations={}
            for zero in (False,True):
                selected=list({r['key']:r for r in rows}.values()) if zero else rows
                scores={};texts={};candidates=[(r,a) for r in selected for a in r['options']]
                for start in range(0,len(candidates),4):
                    chunk=candidates[start:start+4];b=collate_prompts([make(part,r,a,zero) for r,a in chunk])
                    sums,counts=answer_only_nll(llm,b);assert torch.isfinite(sums).all()
                    for (r,a),value,count in zip(chunk,sums.cpu().tolist(),counts.cpu().tolist()):
                        scores.setdefault(r['sample_id'],{})[a]={'log_likelihood':-value,'tokens':count}
                for start in range(0,len(selected),generation_batch):
                    chunk=selected[start:start+generation_batch]
                    values=generate_prefixes(llm,tokenizer,[make(part,r,zero=zero) for r in chunk])
                    texts.update({r['sample_id']:value for r,value in zip(chunk,values)})
                if zero:
                    keys={r['key']:scores[r['sample_id']] for r in selected};words={r['key']:texts[r['sample_id']] for r in selected}
                    scores={r['sample_id']:keys[r['key']] for r in rows};texts={r['sample_id']:words[r['key']] for r in rows}
                mode='zero' if zero else 'matched'
                choices[mode]=summarize(rows,[max(scores[r['sample_id']],key=lambda a:scores[r['sample_id']][a]['log_likelihood']) for r in rows])
                choices[mode]['option_scores']=scores
                generations[mode]=summarize(rows,[texts[r['sample_id']].lower().rstrip('.').strip() for r in rows]);generations[mode]['raw_outputs']=texts
                if not zero:
                    choices['contrasting']=summarize(rows,[max(scores[rows[r['swap_index']]['sample_id']],key=lambda a:scores[rows[r['swap_index']]['sample_id']][a]['log_likelihood']) for r in rows])
                    generations['contrasting']=summarize(rows,[texts[rows[r['swap_index']]['sample_id']].lower().rstrip('.').strip() for r in rows])
            frozen_check();torch.mps.empty_cache();return {'choice':choices,'generation':generations}
        if not (out/'preflight.json').exists():
            preflight=[]
            for family in sorted({r['kind'] for r in records['Training']}):
                row=next(r for r in records['Training'] if r['kind']==family);projector.zero_grad(set_to_none=True)
                b=make('Training',row);assert (b['labels'][:,:b['prefix_length']]==-100).all() and int(b['labels'][0,-1])==tokenizer.eos_token_id
                sums,counts=answer_only_nll(llm,collate_prompts([b]));(sums.sum()/counts.sum()).backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in projector.parameters())
                preflight.append({'family':family,'answer_tokens':int(counts.sum()),'gradient_norms':[p.grad.norm().item() for p in projector.parameters()]})
            projector.zero_grad(set_to_none=True)
            assert all(torch.equal(v.cpu(),initial[k]) for k,v in projector.state_dict().items())
            selected=[next(r for r in records['Validation'] if r['kind']==f and r['target']==a)
                for f in sorted({r['kind'] for r in records['Validation']})
                for a in next(r['options'] for r in records['Validation'] if r['kind']==f)]
            with torch.no_grad():
                prompts=[make('Validation',r) for r in selected]
                single=[generate_prefixes(llm,tokenizer,[b])[0] for b in prompts]
                batched=[v for i in range(0,len(prompts),8) for v in generate_prefixes(llm,tokenizer,prompts[i:i+8])]
            equal=single==batched
            if not equal:generation_batch=1
            frozen_check();write_json(out/'preflight.json',{'passed':True,'no_optimizer_steps':True,'checks':preflight,
                'batched_generation_matches_single':equal,'generation_batch':generation_batch,'fresh_initialization':stage==1,'source_sha256':source_hash})
            del b,sums,counts,prompts
            torch.mps.empty_cache()
        else:generation_batch=json.loads((out/'preflight.json').read_text())['generation_batch']
        if (out/'baseline.json').exists():baseline=json.loads((out/'baseline.json').read_text())
        else:
            print('Measuring initial Validation stage',stage,flush=True);baseline=evaluate();write_json(out/'baseline.json',baseline)
            print('Initial',stage,json.dumps(baseline['generation']['matched']['by_family']),flush=True)
        optimizer=torch.optim.AdamW(projector.parameters(),lr=spec['learning_rate'],weight_decay=.01,foreach=False)
        generator=torch.Generator().manual_seed(42)
        history=json.loads((out/'progress.json').read_text()) if (out/'progress.json').exists() else []
        epoch=1;position=0;order=None;updates=0;online_sum=0.;online_tokens=0
        last=checkpoint_dir/'last.pt'
        if last.exists():
            if not resume:raise FileExistsError('Partial stage requires explicit --resume')
            state=torch.load(last,map_location='cpu',weights_only=True)
            projector.load_state_dict(state['projector_state']);optimizer.load_state_dict(state['optimizer_state']);generator.set_state(state['shuffle_state'])
            epoch=state['epoch'];position=state['next_position'];order=state['order'];updates=state['updates'];online_sum=state['online_sum'];online_tokens=state['online_tokens']
        def checkpoint(path):
            save_checkpoint(path,{'projector_state':projector.state_dict(),'optimizer_state':optimizer.state_dict(),'llm_revision':cfg['revision'],
                'stage':stage,'epoch':epoch,'updates':updates,'next_position':position,'order':order,'shuffle_state':generator.get_state(),
                'online_sum':online_sum,'online_tokens':online_tokens,'source_sha256':source_hash,'config':cfg})
        while epoch<=epochs:
            if order is None:
                order=training_order(records['Training'],batch_size,generator);assert sorted(order)==list(range(len(records['Training'])))
                position=0;online_sum=0.;online_tokens=0
            projector.train()
            while position<len(order):
                indices=order[position:position+batch_size];counts_family=Counter(records['Training'][i]['kind'] for i in indices)
                assert set(counts_family.values())=={4 if stage==1 else 2}
                denominator=sum(len(tokenizer(records['Training'][i]['target'],add_special_tokens=False)['input_ids'])+1 for i in indices)
                optimizer.zero_grad(set_to_none=True)
                for i in indices:
                    b=make('Training',records['Training'][i]);sums,counts=answer_only_nll(llm,collate_prompts([b]))
                    assert torch.isfinite(sums).all();(sums.sum()/denominator).backward()
                    online_sum+=float(sums.detach().sum());online_tokens+=int(counts.sum());del b,sums,counts
                norm=torch.nn.utils.clip_grad_norm_(projector.parameters(),1.,foreach=False);assert torch.isfinite(norm)
                optimizer.step();updates+=1;position+=len(indices)
                if updates%25==0:
                    checkpoint(last)
                    write_json(base/'live.json',{'stage':stage,'name':spec['name'],'epoch':epoch,'updates_in_stage':updates,
                        'target_stage_updates':spec['updates'],'total_updates':total_updates+updates,'target_total_updates':5700,
                        'online_training_token_nll':online_sum/online_tokens,'elapsed_process_seconds':time.perf_counter()-started})
                    print(f'V2 stage{stage} epoch{epoch}/{epochs} updates={updates}/{spec["updates"]} total={total_updates+updates}/5700 NLL={online_sum/online_tokens:.5f}',flush=True)
            frozen_check();checkpoint(checkpoint_dir/f'epoch{epoch}.pt');checkpoint(last)
            p=out/f'epoch{epoch}_evaluation.json'
            metrics=json.loads(p.read_text()) if p.exists() else evaluate()
            if not p.exists():write_json(p,metrics)
            stats={'epoch':epoch,'updates':updates,'online_training_token_nll':online_sum/online_tokens,
                'generation':{k:v['by_family'] for k,v in metrics['generation'].items()},'choice':{k:v['by_family'] for k,v in metrics['choice'].items()}}
            if not any(r['epoch']==epoch for r in history):history.append(stats);write_json(out/'progress.json',history)
            print('V2 epoch complete',stage,json.dumps(stats),flush=True)
            epoch+=1;order=None;position=0
        assert updates==spec['updates'];total_updates+=updates
        changes={k:(v.detach().cpu()-initial[k]).norm().item() for k,v in projector.state_dict().items()};assert all(v>0 for v in changes.values())
        final_path=checkpoint_dir/f'epoch{epochs}.pt';state=torch.load(final_path,map_location='cpu',weights_only=True)
        assert all(torch.equal(v.cpu(),state['projector_state'][k]) for k,v in projector.state_dict().items())
        report={'status':'complete','stage':stage,'name':spec['name'],'spec':spec,'baseline':baseline,'final':metrics,'history':history,
            'updates':updates,'cumulative_updates':total_updates,'checkpoint':str(final_path.relative_to(root)),'checkpoint_sha256':file_hash(final_path),
            'source_checkpoint':str(source_checkpoint.relative_to(root)),'source_sha256':source_hash,'parameter_change_l2':changes,
            'all_backbones_frozen_unchanged':True,'learned_v1_weights_loaded':False,'thinking_enabled':False,'testing_accessed':False,
            'checkpoint_rule':'fixed final epoch','generation_batch':generation_batch,'reader_gate_override_by_user':True,
            'limits':'One MLP seed; reused Validation; coordinates may be extrapolated; QA is not activity benefit. Backbone/interface/capacity differ from0.6B.'}
        write_json(out/'results.json',report)
        print('V2_STAGE_COMPLETE',stage,json.dumps(metrics['generation']['matched']['by_family']),flush=True)
    assert total_updates==5700
    projector.zero_grad(set_to_none=True);del projector;torch.mps.empty_cache();frozen_check()
    from src.evaluation.activity_v2_cumulative import run as classify
    classify(root,cfg,tokenizer,llm)
    frozen_check();write_json(base/'complete.json',{'status':'complete','stages':5,'optimizer_updates':5700,'classification_complete':True,
        'thinking_enabled':False,'testing_accessed':False,'duration_this_process_seconds':time.perf_counter()-started})
    print('FULL_V2_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    run(Path(__file__).resolve().parents[2],a.train,a.resume)
