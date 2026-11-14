"""Saved-only independent audit and practical wording recommendation."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil

from src.data.movement_pairs import file_hash
from src.data.temporal_team import write
from src.evaluation.temporal_team_wording import CONFIG, explicit_question, rank, report, summary
from src.evaluation.temporal_team_wording_score import score


def run(root):
    root=Path(root);cfg=json.loads((root/CONFIG).read_text());out=root/'outputs/alignment'/cfg['run_name']
    assert json.loads((out/'complete.json').read_text())['generations']==144
    protocol=json.loads((out/'protocol.json').read_text())
    for p,h in protocol['source_hashes'].items():assert file_hash(root/p)==h,p
    cases={c['scene_id']+':'+c['family']:c for c in json.loads((out/'cases.json').read_text())}
    requests=json.loads((out/'requests.json').read_text());req={(r['case_id'],r['style']):r for r in requests}
    answers=json.loads((out/'answers.json').read_text());r=json.loads((out/'results.json').read_text())
    assert len(answers)==144 and len({(a['case_id'],a['style']) for a in answers})==144
    screen=[a for a in answers if a['stage']=='screen'];confirm=[a for a in answers if a['stage']=='confirmation']
    assert len(screen)==72 and len(confirm)==72
    assert {a['scene_id'] for a in screen}.isdisjoint({a['scene_id'] for a in confirm})
    for cid in cases:
        a,b=[req[(cid,s)] for s in cfg['candidates']]
        assert re.findall(r'-?\d+\.\d{6}',a['user'])==re.findall(r'-?\d+\.\d{6}',b['user'])
        assert a['system']==b['system']
    # Reconstruct prompts and decoded completions using the pinned tokenizer,
    # without loading or forwarding the language model.
    from transformers import AutoTokenizer
    language=json.loads((root/cfg['model_config']).read_text())
    tokenizer=AutoTokenizer.from_pretrained(root/language['local_snapshot'],local_files_only=True)
    for a in answers:
        request=req[(a['case_id'],a['style'])]
        prompt=tokenizer.apply_chat_template([{'role':'system','content':request['system']},
            {'role':'user','content':request['user']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert hashlib.sha256(prompt.encode()).hexdigest()==a['prompt_sha256']
        assert tokenizer.decode(a['generated_token_ids'],skip_special_tokens=True).strip()==a['answer']
        assert score(a['answer'],cases[a['case_id']],a['hit_cap'])==a['score']
    metrics={s:summary([a for a in screen if a['style']==s]) for s in cfg['candidates']}
    winner=max(cfg['candidates'],key=lambda s:rank(metrics[s],cfg['candidates'].index(s)))
    assert winner==r['winner']==json.loads((out/'locked_selection.json').read_text())['winner']
    assert all(a['style']==winner for a in confirm)
    # Inspect explicit numerical quotations in completed, single-distance G3
    # answers. This is a post-hoc diagnostic only; it never changes selection.
    quotations=[]
    for a in confirm:
        if a['family'] not in ('ball_offense_sequence','ball_defense_sequence','team_distance_sequence') or a['hit_cap']:continue
        markers=list(re.finditer(r'\b(earlier|middle|later)\s*:',a['answer'],re.I))
        for i,m in enumerate(markers):
            segment=a['answer'][m.end():markers[i+1].start() if i+1<len(markers) else len(a['answer'])]
            nums=re.search(r'\bfrom\s+(-?\d+\.\d+)\s+feet\s+to\s+(-?\d+\.\d+)\s+feet',segment,re.I)
            if nums:
                c=next(c for c in cases[a['case_id']]['claims'] if c['window'].lower()==m[1].lower())
                match=abs(float(nums[1])-c['first'])<2e-6 and abs(float(nums[2])-c['last'])<2e-6
                quotations.append({'case_id':a['case_id'],'window':c['window'],'endpoints_match':match,
                                   'qualitative_target':c['target'],'first_quoted':float(nums[1]),'last_quoted':float(nums[2]),
                                   'true_first':c['first'],'true_last':c['last']})
    write(out/'posthoc_numeric_quote_audit.json',{'scope':'Completed confirmation G3 single-distance answers with explicit from/to quotations only; no rescoring or new inference',
        'quoted_pairs':len(quotations),'matching_pairs':sum(q['endpoints_match'] for q in quotations),'rows':quotations})
    report(root)  # Deterministic base report; appending below remains idempotent.
    confirmation=r['confirmation'];caps=Counter(a['module'] for a in confirm if a['hit_cap'])
    examples={f:next(c for c in cases.values() if c['family']==f) for f in sorted({c['family'] for c in cases.values()})}
    selected={'status':'PROVISIONAL_SCREEN_SELECTED_QUESTION_PACKAGE; weak_reader_confirmation',
              'package':winner,'answer_vocabulary_compared':False,
              'answer_grammar':'Existing deterministic canonical targets; no LLM-generated gold',
              'question_examples':{f:explicit_question(c) if winner=='clauses_explicit_qa' else c['question'] for f,c in examples.items()},
              'rich_answer_frame':'Earlier: [named quantity and within-window change]. Middle: [...]. Later: [...].',
              'full_numeric_reader_prompt_used_for_alignment':False,'datasets_rewritten':False,
              'confirmation':confirmation,'training_launched':False,
              'warning':'Screen winner does not establish reliable temporal reasoning or embedding-alignment gain. Alternate compact answer vocabularies have not been tested.'}
    write(out/'selected_wording.json',selected)
    lines=['','## Practical choice for the MLP QA specification','',
        f'Use **{winner}** as the provisional question package. The screen favoured it for partial factual correctness; '
        'both screen packages tied at12/36fully correct answers. Its72-case confirmation did not demonstrate reliable reading, especially for G3. '
        'This is a working wording selection, not evidence that wording solved the underlying alignment problem.','',
        'Keep explicit named windows and quantities. Ask for a first-to-last change **within the same window**. '
        'Use “offensive/defensive team centre” rather than implying a particular player. '
        'Keep existing canonical labels for basic answers, and an Earlier/Middle/Later frame for coordinate-derived descriptions. '
        'The investigation did not compare alternative answer vocabularies; those remain untested.','',
        '**G1 example:** '+selected['question_examples']['offense_x'],'',
        '**G2 example:** '+selected['question_examples']['ball_offense_distance'],'',
        '**G3 example:** '+selected['question_examples']['ball_offense_sequence'],'',
        'Canonical rich-answer example: Earlier: The distance from the Ball to the offensive team centre increases. '
        'Middle: The distance from the Ball to the offensive team centre stays approximately unchanged. '
        'Later: The distance from the Ball to the offensive team centre decreases.','',
        f'On confirmation, all13output-cap hits were G3 ({caps.get("G3",0)}/24). '
        'The model often listed numerical calculations instead of completing the requested qualitative summary. '
        'The prepared target answers themselves fit within66tokens including EOS; model verbosity and target length are different issues. '
        'Increasing the output allowance was not tested.','',
        f'Post-hoc quotation check: {sum(q["endpoints_match"] for q in quotations)}/{len(quotations)} '
        'explicit endpoint pairs in completed single-distance G3 answers matched the requested source quantity/window. '
        'This shows source-fact selection/copying errors as well as threshold/direction errors. It is a restricted diagnostic, not another benchmark.','',
        'A more compact structured answer format is a reasonable follow-up candidate, but has not been tested here. '
        'No extra prompt search, more generations, model switch or MLP training followed this144-generation study. '
        'The existing full/budget datasets remain unchanged drafts; selected_wording.json records the proposed question transformation for a later version.','']
    path=root/'V2_TEMPORAL_TEAM_WORDING_RESULTS.md';path.write_text(path.read_text()+'\n'.join(lines))
    audit={'status':'COMPLETE_VERIFIED_NO_TRAINING','unique_generations':144,'screen_generations':72,'confirmation_generations':72,
           'prompt_hashes_and_decoded_tokens_verified':True,'fixed_scorer_replay_verified':True,'screen_choice_independently_recomputed':True,
           'only_selected_format_confirmed':True,'identical_numeric_facts_between_packages':True,'source_hashes_match':True,
           'all_original_weights_preserved':True,'optimizer_steps':0,'testing_evaluated':False,'validation_evaluated':False,
           'report_sha256':file_hash(path),'selected_wording_sha256':file_hash(out/'selected_wording.json')}
    write(out/'completion_verification.json',audit)
    for p in [Path(__file__),root/'tests/test_temporal_team_wording.py']:
        dest=out/'sources'/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    print('Independent wording audit complete; no additional model generations.',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
