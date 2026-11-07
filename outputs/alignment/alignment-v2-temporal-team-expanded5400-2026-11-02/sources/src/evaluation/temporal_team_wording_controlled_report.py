"""Saved-only controlled wording replay, paired diagnostics and recommendation."""
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re
import shutil

from src.data.movement_pairs import file_hash
from src.data.temporal_team import FAMILIES, write
from src.evaluation.temporal_team_wording_controlled import (CONFIG, canonical, evaluate,
    load_rows, prompt, question, selection, summary)


def clause_audit_text(answer):
    """Secondary audit only: separate explicit quantity clauses at a comma.

    This changes no words, roles, numbers, labels or window order. It avoids
    mixing the polarity of an x-coordinate with the polarity of team spread.
    It is not used to select a new winner or replace the locked primary scores.
    """
    return re.sub(r',\s+(?=(?:the\s+)?(?:offensive|defensive|offense|defense|ball)\b)',
                  '; ',answer,flags=re.I)


def run(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/alignment'/cfg['run_name']
    assert json.loads((out/'complete.json').read_text())['generations']==1620
    protocol=json.loads((out/'protocol.json').read_text());result=json.loads((out/'results.json').read_text())
    for p,h in protocol['source_hashes'].items():assert file_hash(root/p)==h,p
    amendment=json.loads((out/'scoring_amendment.json').read_text())
    for name,h in amendment['archive_hashes'].items():assert file_hash(out/'scoring-v1-archive'/name)==h
    rows=json.loads((out/'answers.json').read_text());cases=json.loads((out/'cases.json').read_text());by={c['case_id']:c for c in cases}
    assert len(rows)==1620 and len(by)==378
    assert len({(r['case_id'],r['question_form'],r['answer_form'],r['evidence']) for r in rows})==1620
    screen=[r for r in rows if r['stage']=='screen'];confirm=[r for r in rows if r['stage']=='confirmation']
    assert len(screen)==972 and len(confirm)==648
    assert {r['scene_id'] for r in screen}.isdisjoint({r['scene_id'] for r in confirm})
    locked=selection(screen,cfg,protocol)
    assert locked==json.loads((out/'locked_selection.json').read_text())
    assert locked['winners']==result['winners']
    from transformers import AutoTokenizer
    lang=json.loads((root/cfg['model_config']).read_text());tok=AutoTokenizer.from_pretrained(root/lang['local_snapshot'],local_files_only=True)
    for r in rows:
        c=by[r['case_id']];system,user=prompt(c,r['question_form'],r['answer_form'],r['evidence'])
        text=tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert hashlib.sha256(text.encode()).hexdigest()==r['prompt_sha256']
        assert tok.decode(r['generated_token_ids'],skip_special_tokens=True).strip()==r['answer']
        assert r['score']==evaluate(r['answer'],c,r['answer_form'],r['cap_hit'])
        assert r['target']==canonical(c,r['answer_form'])
        if r['stage']=='confirmation':
            assert {'question_form':r['question_form'],'answer_form':r['answer_form']}==locked['winners'][r['module']]
    # All cases copied verbatim from existing Training QA (plus study metadata).
    source=load_rows(root/'outputs/alignment'/cfg['inventory']/'full.Training.jsonl.gz');needed={c['qa_id']:c for c in cases}
    for q in source:
        if q['qa_id'] in needed:assert all(needed[q['qa_id']][k]==v for k,v in q.items())
    budget={q['scene_id'] for q in load_rows(root/'outputs/alignment'/cfg['inventory']/'budget3000.Training.jsonl.gz')}
    assert not budget&{c['scene_id'] for c in cases}
    # Independently recheck raw-interval separation, including old reader sources.
    intervals=defaultdict(list)
    old=root/'outputs/alignment'/cfg['prior_wording']
    for c in json.loads((old/'cases.json').read_text()):
        gid,start,_=c['scene_id'].split(':');intervals[gid].append((int(start),int(start)+50))
    previous=json.loads((root/'outputs/alignment/alignment-v2-temporal-team-preparation-2026-10-29/prior_reader_overlap.json').read_text())
    for p,h in previous['prior_reader_json_sources'].items():
        assert file_hash(root/p)==h
        for sid in set(re.findall(r'\d{6}:\d+:h10',(root/p).read_text())):
            gid,start,_=sid.split(':');intervals[gid].append((int(start),int(start)+27))
    new=defaultdict(list)
    for c in cases:
        assert c['partition']=='Training'
        gid,start,_=c['scene_id'].split(':');start=int(start)
        assert not any(start<=b and start+50>=a for a,b in intervals[gid])
        new[gid].append(start)
    for starts in new.values():
        starts.sort();assert all(b-a>=51 for a,b in zip(starts,starts[1:]))
    for e in cfg['confirmation_evidence']:
        for module in FAMILIES:
            assert summary([r for r in confirm if r['module']==module and r['evidence']==e])==result['confirmation'][e][module]
    # Preserve all original continuations, unaffected by the score correction.
    original=json.loads((out/'scoring-v1-archive/answers.json').read_text());index={(r['case_id'],r['question_form'],r['answer_form'],r['evidence']):r for r in rows}
    for r in original:
        current=index[(r['case_id'],r['question_form'],r['answer_form'],r['evidence'])]
        assert all(current[k]==v for k,v in r.items() if k!='score')
    secondary=[]
    for row in rows:
        text=clause_audit_text(row['answer'])
        secondary.append({**row,'score':evaluate(text,by[row['case_id']],row['answer_form'],row['cap_hit'])})
    secondary_summary={e:{m:summary([r for r in secondary if r['stage']=='confirmation' and r['evidence']==e and r['module']==m])
                          for m in FAMILIES} for e in cfg['confirmation_evidence']}
    secondary_screen_choices=selection([r for r in secondary if r['stage']=='screen'],cfg,protocol)['winners']
    differences=[{'case_id':a['case_id'],'evidence':a['evidence'],'question_form':a['question_form'],
                  'answer_form':a['answer_form'],'stage':a['stage'],'primary_score':a['score'],
                  'clause_audit_score':b['score'],'answer':a['answer']}
                 for a,b in zip(rows,secondary) if a['score']!=b['score']]
    write(out/'secondary_clause_audit.json',{'scope':'POST_HOC structural audit, no winner change; original primary scores preserved',
        'rule':'Comma before explicit offensive/defensive/Ball quantity is treated as a clause separator, with every word unchanged.',
        'confirmation':secondary_summary,'screen_choices_as_robustness_check_only':secondary_screen_choices,
        'screen_choices_match_primary':secondary_screen_choices==locked['winners'],'differences':differences})
    selected={'status':'SCREEN_SELECTED_TEXT_RENDERING_SPECIFICATION_NOT_ALIGNMENT_VALIDATION',
        'module_choices':locked['winners'],'renderer_source':'src.evaluation.temporal_team_wording_controlled.canonical',
        'secondary_clause_audit_screen_choices':secondary_screen_choices,
        'answer_forms_robust_to_clause_audit':all(locked['winners'][m]['answer_form']==secondary_screen_choices[m]['answer_form'] for m in FAMILIES),
        'question_form_robust_by_module':{m:locked['winners'][m]['question_form']==secondary_screen_choices[m]['question_form'] for m in FAMILIES},
        'question_source':'src.evaluation.temporal_team_wording_controlled.question',
        'confirmation':result['confirmation'],'datasets_rewritten':False,'training_launched':False,
        'scope':'Rendering-control choices; richer answer content preserved across all forms. Numerical diagnostics and MLP alignment are separate.',
        'reserved_new_histories':378,'budget3000_unchanged':True}
    write(out/'selected_wording.json',selected)
    lines=['# Controlled QA wording investigation','',
        '**No MLP training. Frozen Qwen1.7B, greedy non-thinking.** The previous wording recommendation is withdrawn. '
        'This study separates question phrasing, answer form and numerical reasoning.','',
        '## Design and interpretation','',
        'Screen:162fresh Training histories,9per family; three answer forms crossed with two question forms on the same facts (972responses). '
        'Basic categories have three examples each per family. Rich cases span multiple temporal patterns. '
        'One combination per module is selected before confirmation. Confirmation:216new Training histories,12per family, '
        'with three paired evidence levels (648responses). Total1620saved continuations from378histories, not1620independent examples.','',
        '**Trend cards deliberately supply the qualitative fact (up/down/steady).** They test rendering, terminology, roles/order and instruction following. '
        'They cannot establish numerical reasoning, movement understanding or embedding alignment. '
        'Signed changes remove subtraction but retain threshold handling. Endpoints require both subtraction and threshold handling. '
        'Only requested quantities are supplied. No reader evidence is permitted in the eventual embedding input.','',
        'Source intervals are outside the fixed3000Training budget and disjoint from recorded earlier reader intervals, screen versus confirmation and each other. '
        'They still come from existing Training games. The378histories remain part of the raw full inventory; '
        'a future full-training export must exclude them if retaining the reader reservation. No Validation or Testing was used.','',
        '## Screen: facts versus requested form','',
        '“Semantic” credits recognized equivalent meanings, including up/down/steady. “Usable” requires all requested facts plus output-form compliance. '
        'Compact categories that simply copy the oracle words can be factually faithful while failing the requested canonical vocabulary. '
        'Exact target text, completion, order and caps are separately recorded.','',
        '| Module | Question | Answer form | Semantic correct /54 | Form compliant /54 | Usable /54 | Claim F1 |',
        '|---|---|---|---:|---:|---:|---:|']
    for module,scores in locked['screen_metrics'].items():
        for pair,m in scores.items():
            q,a=pair.split('__');lines.append(f'| {module} | {q} | {a} | {m["fully_correct"]} | {m["format_compliant"]} | {m["usable_correct"]} | {100*m["family_macro_claim_f1"]:.1f}% |')
    lines+=['','## Screen-selected choices','', '| Module | Question form | Answer form |','|---|---|---|']
    for module,choice in locked['winners'].items():lines.append(f'| {module} | {choice["question_form"]} | {choice["answer_form"]} |')
    lines+=['','Ties use semantic correctness, then claimF1, caps, canonical token cost and declared candidate order. '
            'A selected combination can be a tie-break choice; the entire screen table is retained rather than claiming a unique superior wording.','',
            '## Paired confirmation on the selected choices','',
            '| Evidence | Module | Semantic correct /72 | Usable /72 | Claim F1 | Caps |',
            '|---|---|---:|---:|---:|---:|']
    for e,modules in result['confirmation'].items():
        for module,m in modules.items():lines.append(f'| {e} | {module} | {m["fully_correct"]} | {m["usable_correct"]} | {100*m["family_macro_claim_f1"]:.1f}% | {m["caps"]} |')
    lines+=['','These paired evidence levels distinguish rendering from numerical processing; '
        'the confirmation did not select or retune the wording. They are not the trained MLP’s QA scores.','',
        '## Secondary clause audit (post-hoc, choices unchanged)','',
        'The primary parser can combine two comma-separated quantities into one polarity set. '
        'For example, “defensive centre x increases, defensive spread decreases” is correct for two different quantities, '
        'but the primary parser can mark the spread ambiguous. A secondary audit treats a comma before an explicit '
        'offensive/defensive/Ball subject as a clause separator. It changes no words, facts or window labels. '
        'This is a post-hoc structural correction; it does not replace primary scores, select another winner or constitute fresh confirmation. '
        'Both sets of scores and every changed case are saved.','',
        '| Evidence | Module | Clause-audited semantic correct /72 | Clause-audited usable /72 |',
        '|---|---|---:|---:|']
    for e,modules in secondary_summary.items():
        for module,m in modules.items():lines.append(f'| {e} | {module} | {m["fully_correct"]} | {m["usable_correct"]} |')
    lines+=['',f'The clause-audited screen gives the same module choices as the original screen: {secondary_screen_choices==locked["winners"]}. '
        'This is a robustness check only; original choices remain fixed. '
        'Answer-form choices remain unchanged for all three modules. G1/G2 retain direct questions. '
        'For G3, the clause-audited screen favours explicit-comparison questions with the same short-sentence answer form. '
        'The G3 question-phrasing choice is therefore not robust; only the originally locked direct prompt was confirmed. '
        'Do not promote the alternative as confirmed or call the direct G3 phrasing uniquely best.','',
        'Qualitative inspection of the remaining trend-card G3 rejections found further conservative-parser misses, '
        'including “Ball distance to offensive team centre remains steady”, which expresses unchanged but is missed because of quantity word order. '
        'Two outputs gave the correct Earlier/Middle/Later category sequence without the requested named-quantity sentences. '
        'One inspected Ball-motion answer genuinely changed the later y-trend incorrectly. Another distance answer added an unsupported x/y-coordinate gloss. '
        'These are post-hoc assistant review notes, not a blinded new score. Do not treat every unrecognized description as a factual model error.','',
        '## What this supports','',
        'The working recipe is direct questions with full factual sentences for basic movement/relationships, and shorter named-quantity sentences for ordered temporal descriptions. '
        'Keep the direct temporal prompt as the confirmed reference, with exact G3 question phrasing unresolved. '
        'This is supported as a rendering/instruction-following choice, not as the best proven MLP objective. '
        'Numerical evidence remained much weaker, including when signed changes were supplied. Endpoints did not consistently underperform signed changes, '
        'so the gap cannot be attributed solely to subtraction. Numerical representation, threshold handling and output following remain mixed limitations. '
        'The selected temporal answers had no cap hits on any confirmation evidence level; current numerical temporal errors cannot be dismissed as truncation. '
        'The actual budgeted alignment must test whether the pooled embeddings can convey these qualitative facts.','',
        '## Concrete selected QA examples','']
    for module in FAMILIES:
        c=next(c for c in cases if c['module']==module and c['study_stage']=='confirmation')
        choice=locked['winners'][module]
        lines += [f'**{module}** — {c["family"]}', '',question(c,choice['question_form']), '',
                  '> '+canonical(c,choice['answer_form']),'']
    lines+=['## Scoring amendment and limits','',
        'After448screen responses, the initial scorer omitted the predeclared up/down/steady ontology and wrongly treated those synonymous meanings as unknown. '
        'The run was interrupted before selection/confirmation. Original protocol/code/answers are archived. '
        'The correction separates semantic truth from form compliance; primary selection uses both. '
        'All448prompts and response text/tokens were retained unchanged and rescored consistently; no prompts/cases changed. '
        'The updated scorer/selection was frozen before resuming and before any confirmation. '
        'This is a disclosed exploratory scoring amendment, not blind preregistration. One interrupted batch may contain up to four unretained partial attempts; '
        'the1620figure counts saved complete continuations only.','',
        'The parser remains conservative and may miss unfamiliar paraphrases. Basic answers are scored for the requested category; '
        'rich answers explicitly score roles, quantities, window identity and order. '
        'No confidence or significance claim is made from repeated presentations or within-game correlated histories. '
        'No text-only screen can establish the best MLP objective; a controlled alignment run is still required.','',
        '## Next step','',
        'Review the selected examples and the rendering-versus-numerical confirmation together. '
        'selected_wording.json records the per-module renderer/question choices without rewriting the existing datasets. '
        'Before any optimizer run, create a versioned dataset export with the selected wording, agree sum-vector scaling and loss weighting, '
        'and lock the measured training budget. No alignment, classification fit, thinking, model switch, download, promotion or push followed this investigation.','']
    report=root/'V2_TEMPORAL_TEAM_WORDING_CONTROLLED_RESULTS.md';report.write_text('\n'.join(lines))
    verify={'status':'COMPLETE_VERIFIED_NO_TRAINING','saved_continuations':1620,'unique_histories':378,
        'screen_histories':162,'confirmation_histories':216,'factorial_screen_cells':6,'paired_confirmation_evidence_levels':3,
        'scores_prompts_tokens_replayed':True,'selection_recomputed':True,'source_hashes_match':True,
        'fresh_raw_intervals_verified':True,'budget3000_exclusion_verified':True,'all448_pre_amendment_responses_retained':True,
        'confirmation_not_used_for_choice':True,'optimizer_steps':0,'validation_used':False,'testing_used':False,
        'secondary_clause_audit_posthoc':True,'secondary_screen_choices_match_primary':secondary_screen_choices==locked['winners'],
        'report_sha256':file_hash(report),'selected_wording_sha256':file_hash(out/'selected_wording.json')}
    write(out/'completion_verification.json',verify)
    for name in ['src/evaluation/temporal_team_wording_controlled_report.py','tests/test_temporal_team_wording_controlled.py']:
        dest=out/'sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/name,dest)
    print('Controlled wording independent replay/report complete.',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
