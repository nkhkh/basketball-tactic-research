"""Three fixed mixed temporal/team alignment runs, with exact recovery states."""
import argparse
import fcntl
from src.training.expanded_deadline import check_deadline
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import time
import torch

from src.data.movement_pairs import file_hash
from src.models.temporal_team_language import TemporalTeamProjector,scaled_groups,compile_description,assemble_description
from src.models.language_v2 import load_frozen_v2_language
from src.models.ball_language import assemble_extension_prompt
from src.models.single_object_language import collate_prompts
from src.models.alignment_answer_loss import answer_only_nll
from src.models.alignment_generation import generate_prefixes
from src.evaluation.temporal_team_wording_controlled import evaluate as score_description
from src.evaluation.temporal_team_wording_controlled_report import clause_audit_text
from src.training.alignment_v2_cumulative import save_checkpoint

CONFIG='configs/alignment_expanded5400.json'


def write(path,value):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def new_order(rows,epoch):
    rng=torch.Generator().manual_seed(42+epoch)
    groups=[[i for i,r in enumerate(rows) if r['module']==m] for m in ('G1','G2','G3')]
    assert [len(g) for g in groups]==[1800]*3
    groups=[[g[i] for i in torch.randperm(len(g),generator=rng).tolist()] for g in groups]
    result=[i for start in range(0,1800,2) for group in groups for i in group[start:start+2]]
    assert sorted(result)==list(range(5400))
    return result


def load_data(root,cfg):
    directory=root/cfg['dataset'];manifest=json.loads((directory/'manifest.json').read_text())
    assert json.loads((directory/'verification.json').read_text())['status']=='PASS'
    for path,h in manifest['output_hashes'].items():assert file_hash(directory/path)==h
    assert file_hash(root/manifest['feature_cache'])==manifest['feature_cache_sha256']
    cache=torch.load(root/manifest['feature_cache'],map_location='cpu',weights_only=True)
    index={sid:i for i,sid in enumerate(cache['scene_ids'])}
    rows={};features={}
    for part,n in [('Training',5400),('Validation',750)]:
        with gzip.open(directory/f'budget5400.{part}.jsonl.gz','rt') as stream:rows[part]=[json.loads(line) for line in stream]
        assert len(rows[part])==n and len({r['scene_id'] for r in rows[part]})==n
        assert not {r['scene_id'] for r in rows[part]} & set(manifest['reserved_training_histories'])
        features[part]=scaled_groups(cache['temporal_tokens'][[index[r['scene_id']] for r in rows[part]]])
        assert features[part].shape==(n,9,96) and torch.isfinite(features[part]).all()
    old=torch.load(root/cfg['old_feature_cache'],map_location='cpu',weights_only=True)
    assert len(old['records']['Training'])==3000 and len(old['records']['Validation'])==750
    assert old['encoder_sha256']==cfg['encoder_sha256']
    return rows,features,old,manifest


def run(root,train=False,resume=False):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());name=cfg['run_name']
    out=root/'outputs/alignment'/name;saved=root/'outputs/checkpoints/alignment'/name
    out.mkdir(parents=True,exist_ok=True);saved.mkdir(parents=True,exist_ok=True)
    guard=(out/'process.lock').open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_deadline(root)
    if (out/'complete.json').exists():raise FileExistsError('Already complete')
    if (out/'protocol.json').exists() and not resume:raise FileExistsError('Use --resume for the exact saved protocol')
    assert torch.backends.mps.is_available() and cfg['arms']==['B']
    torch.set_num_threads(2)
    rows,features,old,manifest=load_data(root,cfg)
    source_paths=[CONFIG,'src/training/alignment_expanded5400.py','src/training/expanded_deadline.py','src/training/expanded_study.py','src/evaluation/alignment_expanded5400_audit.py','src/training/activity_expanded5400_joint.py','src/evaluation/activity_expanded5400_report.py','src/models/temporal_team_language.py',
        'src/models/language_v2.py','src/models/ball_language.py','src/models/single_object_language.py',
        'src/models/relationship_language.py','src/models/language.py','src/models/alignment_answer_loss.py',
        'src/models/alignment_generation.py','src/evaluation/temporal_team_wording_controlled.py',
        'src/evaluation/temporal_team_wording_controlled_report.py',
        'configs/language_model_v2_qwen3_1_7b.json',cfg['warm_checkpoint'],cfg['encoder'],cfg['old_feature_cache'],
        manifest['feature_cache'],cfg['dataset']+'/manifest.json']
    source_paths += [cfg['dataset']+'/'+p for p in manifest['output_hashes'] if p.startswith('budget5400')]
    hashes={p:file_hash(root/p) for p in source_paths}
    assert hashes[cfg['warm_checkpoint']]==cfg['warm_sha256'] and hashes[cfg['encoder']]==cfg['encoder_sha256']
    if out.exists() and (out/'source_hashes.json').exists():assert hashes==json.loads((out/'source_hashes.json').read_text())
    else:
        out.mkdir(parents=True,exist_ok=True);saved.mkdir(parents=True,exist_ok=True)
        write(out/'protocol.json',cfg);write(out/'source_hashes.json',hashes)
        for p in source_paths:
            if p.startswith(('src/','configs/')):
                target=out/'sources'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/p,target)
    tokenizer,llm,lc=load_frozen_v2_language(root,'mps')
    assert lc['revision']=='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e' and lc['dtype']=='float32'
    versions=[p._version for p in llm.parameters()]
    torch.manual_seed(42);mlp=TemporalTeamProjector(2048,input_dim=96,hidden_dim=512).to('mps')
    fresh={k:v.detach().cpu().clone() for k,v in mlp.state_dict().items()}
    warm=torch.load(root/cfg['warm_checkpoint'],map_location='cpu',weights_only=True)['projector_state']
    initial_reference=torch.load(root/'outputs/checkpoints/alignment/alignment-v2-qwen1.7b-gradient-preflight-2026-10-28/fresh-initial.pt',map_location='cpu',weights_only=True)['projector_state']
    assert all(torch.equal(v,initial_reference[k]) for k,v in fresh.items())
    plans={part:[compile_description(tokenizer,r['question'],r['answer'],r['module']) for r in values] for part,values in rows.items()}
    token_counts={part:[len(p['target']) for p in values] for part,values in plans.items()}
    old_counts={part:[len(tokenizer(r['target'],add_special_tokens=False)['input_ids'])+1 for r in values] for part,values in old['records'].items()}
    features={p:f.to('mps') for p,f in features.items()};old_features={p:f.to('mps') for p,f in old['features'].items()}
    def make(part,i,individual=False,zero=False,donor=None):
        if individual:
            r=old['records'][part][i];f=old_features[part][r['scene_index']:r['scene_index']+1,:len(r['objects'])]
            return assemble_extension_prompt(tokenizer,llm,mlp(f),r,r['target'])
        f=features[part][i if donor is None else donor].unsqueeze(0)
        if zero:f=torch.zeros_like(f)
        return assemble_description(llm,mlp(f),plans[part][i])
    def frozen_check(hash_check=False):
        assert versions==[p._version for p in llm.parameters()]
        assert all(not p.requires_grad and p.grad is None for p in llm.parameters())
        if hash_check:
            for p,h in hashes.items():assert file_hash(root/p)==h,p
    @torch.no_grad()
    def validation():
        mlp.eval();report={}
        for individual in (False,True):
            values=old['records']['Validation'] if individual else rows['Validation']
            accum={}
            for i,r in enumerate(values):
                check_deadline(root)
                s,n=answer_only_nll(llm,collate_prompts([make('Validation',i,individual)]))
                value=float(s.sum()/n.sum());assert torch.isfinite(s).all()
                key=r['kind'] if individual else r['module']
                accum.setdefault(key,[]).append(value)
            report['old' if individual else 'new']={k:{'questions':len(v),'mean_example_token_nll':sum(v)/len(v)} for k,v in accum.items()}
        mlp.train();return report
    if not (out/'preflight.json').exists():
        tests=[];mlp.load_state_dict(warm);initial={k:v.detach().cpu().clone() for k,v in mlp.state_dict().items()}
        selected=[next(i for i,r in enumerate(rows['Training']) if r['family']==family) for family in sorted({r['family'] for r in rows['Training']})]
        for i in selected:
            check_deadline(root)
            mlp.zero_grad(set_to_none=True);f=features['Training'][i:i+1].detach().requires_grad_(True)
            started=time.perf_counter();b=assemble_description(llm,mlp(f),plans['Training'][i])
            assert (b['labels'][:,:b['prefix_length']]==-100).all() and b['labels'][0,-1]==tokenizer.eos_token_id
            sums,counts=answer_only_nll(llm,collate_prompts([b]));(sums.sum()/counts.sum()).backward();torch.mps.synchronize()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in mlp.parameters())
            vector_norms=f.grad.norm(dim=-1).detach().cpu().flatten().tolist();assert min(vector_norms)>0
            tests.append({'family':rows['Training'][i]['family'],'seconds':time.perf_counter()-started,'prefix_tokens':b['prefix_length'],
                          'answer_tokens':int(counts.sum()),'nine_input_gradient_norms':vector_norms})
            print('PREFLIGHT',tests[-1]['family'],round(tests[-1]['seconds'],2),'seconds',flush=True)
        assert all(torch.equal(v.cpu(),initial[k]) for k,v in mlp.state_dict().items())
        for kind in sorted({r['kind'] for r in old['records']['Training']}):
            i=next(i for i,r in enumerate(old['records']['Training']) if r['kind']==kind)
            mlp.zero_grad(set_to_none=True);s,n=answer_only_nll(llm,collate_prompts([make('Training',i,True)]));(s.sum()/n.sum()).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in mlp.parameters())
        mlp.load_state_dict(fresh);mlp.zero_grad(set_to_none=True)
        i=selected[-1];s,n=answer_only_nll(llm,collate_prompts([make('Training',i)]));(s.sum()/n.sum()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in mlp.parameters())
        assert all(torch.equal(v.cpu(),fresh[k]) for k,v in mlp.state_dict().items());mlp.zero_grad(set_to_none=True)
        # Generation sees only prefixes; target token content must not change outputs.
        ids=[next(i for i,r in enumerate(rows['Training']) if r['module']==m) for m in ('G1','G2','G3')]
        mlp.load_state_dict(warm)
        with torch.no_grad():
            prompts=[make('Training',i) for i in ids]
            singles=[generate_prefixes(llm,tokenizer,[b],max_new_tokens=16)[0] for b in prompts]
            batched=generate_prefixes(llm,tokenizer,prompts,max_new_tokens=16)
        generation_batch=cfg['generation_batch'] if singles==batched else 1
        # Representative real inference timing, with the exact final256-token generation setting.
        validation_times=[]
        with torch.no_grad():
            for individual in (False,True):
                for i in range(6):
                    tick=time.perf_counter();ss,nn=answer_only_nll(llm,collate_prompts([make('Validation',i,individual)]));torch.mps.synchronize()
                    validation_times.append(time.perf_counter()-tick)
            tick=time.perf_counter();generate_prefixes(llm,tokenizer,[make('Training',i) for i in ids],max_new_tokens=256);torch.mps.synchronize()
            generation_seconds=(time.perf_counter()-tick)/len(ids)
        frozen_check(True)
        import statistics
        per_example=statistics.median(t['seconds'] for t in tests)
        write(out/'preflight.json',{'passed':True,'measured_validation_seconds_per_QA':statistics.median(validation_times),'measured_generation_seconds_per_QA':generation_seconds,'optimizer_steps':0,'all_parameters_unchanged':True,'family_checks':tests,
            'old_families_gradient_checked':5,'fresh_gradient_checked':True,'generation_batch':generation_batch,
            'batched_short_generation_matches_single':singles==batched,'sampled_driver_allocated_bytes':torch.mps.driver_allocated_memory(),
            'seconds_per_new_forward_backward_median':per_example,'rough_training_hours_excluding_evaluation':per_example*21600/3600,
            'token_counts':{p:{'min':min(v),'max':max(v),'sum':sum(v)} for p,v in token_counts.items()},
            'runtime_is_estimate_not_continuous_peak_or_guarantee':True})
        del b,s,n,sums,counts,prompts,f
        torch.mps.empty_cache()
    pre=json.loads((out/'preflight.json').read_text());assert pre['passed']
    if not train:
        print('PREFLIGHT COMPLETE; no optimizer steps',flush=True);return
    from src.training.expanded_study import feasibility_gate
    feasibility_gate(root,pre)
    if not (out/'execution_lock.json').exists():
        write(out/'execution_lock.json',{'status':'LOCKED_BEFORE_OPTIMIZER','protocol_sha256':file_hash(out/'protocol.json'),
            'preflight_sha256':file_hash(out/'preflight.json'),'source_hashes_sha256':file_hash(out/'source_hashes.json'),
            'arms':cfg['arms'],'epochs':cfg['epochs'],'total_updates':cfg['total_updates']})
    mlp.zero_grad(set_to_none=True)
    current_arm=None;checkpoint=None;started=time.perf_counter()
    try:
        for arm in cfg['arms']:
            current_arm=arm;ao=out/arm;ad=saved/arm;ao.mkdir(exist_ok=True);ad.mkdir(exist_ok=True)
            if (ao/'complete.json').exists():
                done=json.loads((ao/'complete.json').read_text());assert file_hash(root/done['checkpoint'])==done['checkpoint_sha256'];continue
            mlp.load_state_dict(fresh if arm=='C' else warm)
            optimizer=torch.optim.AdamW(mlp.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],foreach=False)
            epoch=1;position=0;updates=0;loss_sum=0.;examples=0;last=ad/'last.pt'
            if last.exists():
                if not resume:raise FileExistsError('Partial run requires --resume')
                state=torch.load(last,map_location='cpu',weights_only=True)
                mlp.load_state_dict(state['projector_state']);optimizer.load_state_dict(state['optimizer_state'])
                epoch,position,updates=state['epoch'],state['position'],state['updates'];loss_sum,examples=state['loss_sum'],state['examples']
                torch.set_rng_state(state['cpu_rng']);torch.mps.set_rng_state(state['mps_rng'])
                assert state['protocol_sha256']==file_hash(out/'protocol.json')
            else:
                save_checkpoint(ad/'initial.pt',{'projector_state':mlp.state_dict(),'source_sha256':cfg['warm_sha256'] if arm!='C' else 'fresh_seed42','optimizer_steps':0})
            def checkpoint(path):
                save_checkpoint(path,{'projector_state':mlp.state_dict(),'optimizer_state':optimizer.state_dict(),
                    'arm':arm,'epoch':epoch,'position':position,'updates':updates,'loss_sum':loss_sum,'examples':examples,
                    'config':cfg,'protocol_sha256':file_hash(out/'protocol.json'),
                    'cpu_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()})
            if not (ao/'baseline.json').exists():
                print('INITIAL VALIDATION',arm,flush=True);write(ao/'baseline.json',validation())
            while epoch<=cfg['epochs']:
                order=new_order(rows['Training'],epoch)
                replay=torch.randperm(3000,generator=torch.Generator().manual_seed(4242+epoch)).tolist()
                mlp.train()
                while position<5400:
                    check_deadline(root)
                    batch=[(False,i) for i in order[position:position+6]]
                    if arm=='A':batch += [(True,i) for i in replay[position:position+6]]
                    optimizer.zero_grad(set_to_none=True);batch_loss=0.
                    for individual,i in batch:
                        b=make('Training',i,individual);s,n=answer_only_nll(llm,collate_prompts([b]));mean=s.sum()/n.sum()
                        assert torch.isfinite(mean);(mean/len(batch)).backward();batch_loss+=float(mean.detach())
                        del b,s,n,mean
                    norm=torch.nn.utils.clip_grad_norm_(mlp.parameters(),cfg['gradient_clip'],foreach=False);assert torch.isfinite(norm)
                    optimizer.step();updates+=1;position+=6;loss_sum+=batch_loss;examples+=len(batch)
                    if updates%cfg['checkpoint_every_updates']==0:
                        checkpoint(last);frozen_check()
                        live={'status':'training','arm':arm,'epoch':epoch,'updates':updates,'target_updates_per_arm':3600,
                            'completed_arms':[a for a in cfg['arms'] if (out/a/'complete.json').exists()],
                            'mean_online_example_token_nll':loss_sum/examples,'elapsed_this_process_seconds':time.perf_counter()-started}
                        write(out/'live.json',live);print('TEMPORAL_TRAIN',json.dumps(live),flush=True)
                checkpoint(ad/f'epoch{epoch}.pt');checkpoint(last);frozen_check(True)
                ep=ao/f'epoch{epoch}_validation.json'
                if not ep.exists():write(ep,validation())
                print('EPOCH_COMPLETE',arm,epoch,'updates',updates,flush=True)
                epoch+=1;position=0;loss_sum=0.;examples=0;checkpoint(last)
            assert updates==3600
            prediction_path=ao/'final_predictions.json'
            predictions=json.loads(prediction_path.read_text()) if prediction_path.exists() else []
            mlp.eval();batch_size=pre['generation_batch']
            for start in range(len(predictions),750,batch_size):
                check_deadline(root)
                indices=list(range(start,min(start+batch_size,750)))
                with torch.no_grad():
                    texts=generate_prefixes(llm,tokenizer,[make('Validation',i) for i in indices],max_new_tokens=cfg['generation_max_tokens'])
                for i,text in zip(indices,texts):
                    row=rows['Validation'][i];form='short_sentences' if row['module']=='G3' else 'full_sentences'
                    primary=score_description(text,row,form)
                    secondary=score_description(clause_audit_text(text),row,form)
                    predictions.append({'qa_id':row['qa_id'],'module':row['module'],'family':row['family'],
                        'question':row['question'],'target':row['answer'],'answer':text,'primary_score':primary,'secondary_clause_score':secondary})
                write(prediction_path,predictions)
                if len(predictions)%40==0:print('FINAL_GENERATION',arm,len(predictions),'/750',flush=True)
            metrics={m:{'count':len(v),'primary_factual_accuracy':sum(r['primary_score']['all_facts_correct'] for r in v)/len(v),
                'secondary_clause_factual_accuracy':sum(r['secondary_clause_score']['all_facts_correct'] for r in v)/len(v),
                'primary_claim_f1':sum(r['primary_score']['claim_f1'] for r in v)/len(v)}
                for m in ('G1','G2','G3') for v in [[r for r in predictions if r['module']==m]]}
            final=ad/f'epoch{cfg["epochs"]}.pt';frozen_check(True)
            write(ao/'complete.json',{'status':'complete','arm':arm,'updates':updates,'checkpoint':str(final.relative_to(root)),
                'checkpoint_sha256':file_hash(final),'metrics':metrics,'classification_run':False,'testing_opened':False})
            print('ARM_COMPLETE',arm,json.dumps(metrics),flush=True)
        write(out/'complete.json',{'status':'complete','arms':cfg['arms'],'updates':3600,'classification_run':False,'original_hashes_preserved':True})
        write(out/'live.json',{'status':'complete','arms':cfg['arms'],'updates':3600})
    except KeyboardInterrupt:
        # Discard any incomplete accumulation: no optimizer step occurred for that batch.
        # Resume the last atomically saved boundary, discarding incomplete gradients/unsaved steps.
        write(out/'pause.json',{'status':'paused','arm':current_arm,'reason':'SIGINT','resume':'--train --resume','exact_completed_updates_saved':True})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--train',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();run(Path(__file__).resolve().parents[2],args.train,args.resume)
