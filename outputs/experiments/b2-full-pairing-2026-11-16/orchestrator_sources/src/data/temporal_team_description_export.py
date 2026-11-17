"""Versioned wording-only export. No model forward, tokenizer or optimizer."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import shutil

from src.data.movement_pairs import file_hash
from src.evaluation.temporal_team_wording_controlled import canonical, evaluate

NAME = 'alignment-v2-temporal-team-descriptions-2026-10-29'
INVENTORY = 'outputs/alignment/alignment-v2-temporal-team-inventory-2026-10-29'
STUDY = 'outputs/alignment/alignment-v2-temporal-team-wording-controlled-2026-10-29'


def read_rows(path):
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            yield json.loads(line)


def run(root):
    root = Path(root)
    source, study = root / INVENTORY, root / STUDY
    out = root / 'outputs/alignment' / NAME
    if out.exists():
        raise FileExistsError('Preserve the versioned export; do not overwrite it')
    selection = json.loads((study / 'selected_wording.json').read_text())
    choices = selection['module_choices']
    assert choices == {
        'G1': {'question_form': 'direct', 'answer_form': 'full_sentences'},
        'G2': {'question_form': 'direct', 'answer_form': 'full_sentences'},
        'G3': {'question_form': 'direct', 'answer_form': 'short_sentences'}}
    reserved = set(json.loads((study / 'reservation.json').read_text())['scene_ids'])
    prior_reserved = set(json.loads((source / 'reader_reservation.json').read_text())['scene_ids'])
    assert len(reserved) == 378 and len(prior_reserved) == 108 and not reserved & prior_reserved
    receipt = json.loads((source / 'receipt.json').read_text())
    paths = [source / f'{scope}.{part}.jsonl.gz' for scope in ('full', 'budget3000')
             for part in ('Training', 'Validation')]
    paths += [study / 'selected_wording.json', study / 'reservation.json',
              source / 'reader_reservation.json', source / 'receipt.json',
              root / receipt['feature_cache'], Path(__file__).resolve(),
              root / 'src/evaluation/temporal_team_wording_controlled.py',
              root / 'src/data/temporal_team.py']
    before = {str(p.relative_to(root)): file_hash(p) for p in paths}
    out.mkdir(parents=True)
    counts, examples, removed, output_hashes = {}, {}, {}, {}
    full_ids = {}
    for scope in ('full', 'budget3000'):
        for part in ('Training', 'Validation'):
            name = f'{scope}.{part}.jsonl.gz'
            count = Counter(); scenes = set(); excluded = 0; ids = set()
            with gzip.open(out / name, 'wt') as stream:
                for old in read_rows(source / name):
                    assert old['partition'] == part
                    assert old['scene_id'] not in prior_reserved
                    if old['scene_id'] in reserved:
                        assert part == 'Training' and scope == 'full'
                        excluded += 1
                        continue
                    row = {**old, 'answer': canonical(old, choices[old['module']]['answer_form'])}
                    assert row['question'] == old['question']
                    assert {k:v for k,v in row.items() if k != 'answer'} == {k:v for k,v in old.items() if k != 'answer'}
                    assert row['embedding_input'] == 'temporal_team_9' and row['numeric_facts_in_embedding_input'] is False
                    score = evaluate(row['answer'], row, choices[row['module']]['answer_form'])
                    assert score['all_facts_correct'] and score['format_compliant'], (row['qa_id'], score)
                    assert row['qa_id'] not in ids
                    ids.add(row['qa_id']); scenes.add(row['scene_id']); count[row['module']] += 1
                    examples.setdefault(row['module'] + ':' + row['family'], row)
                    stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            if scope == 'full':
                full_ids[part] = ids
            else:
                assert ids <= full_ids[part]
                expected = 1000 if part == 'Training' else 250
                assert count == Counter({m:expected for m in choices})
                assert len(scenes) == len(ids)
            counts[name] = {'questions':sum(count.values()), 'unique_histories':len(scenes), 'modules':dict(count)}
            removed[name] = excluded
            output_hashes[name] = file_hash(out / name)
            print(name, counts[name], 'excluded', excluded, flush=True)
    assert all(file_hash(root / path) == value for path,value in before.items())
    manifest = {
        'status':'DESCRIPTION_DATASETS_EXPORTED_NO_TRAINING',
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'intended_training_date_local':'2026-10-30', 'timezone':'Asia/Beirut',
        'module_choices':choices, 'g3_exact_question_winner_unresolved':True,
        'counts':counts, 'excluded_qa_by_file':removed,
        'reserved_training_histories':sorted(reserved | prior_reserved),
        'source_hashes':before, 'output_hashes':output_hashes,
        'feature_cache':receipt['feature_cache'], 'feature_cache_sha256':receipt['feature_cache_sha256'],
        'budget_ids_order_and_all_non_answer_fields_preserved':True,
        'all_exported_targets_semantic_and_format_replay_passed':True,
        'input_contract':{'text_fields':['question'], 'supervision_fields':['answer'],
                          'audit_only_never_prompt':['claims','pattern'],
                          'embedding':'temporal_team_9; original cached 9x96 vectors'},
        'full_export_is_inventory_not_locked_sampling_distribution':True,
        'training_schedule_locked':False, 'scaling_applied':False,
        'llm_forwards':0, 'encoder_forwards':0, 'optimizer_steps':0,
        'automatic_execution':False, 'old_individual_qa_modified':False}
    for name,value in [('manifest.json',manifest), ('examples.json',list(examples.values()))]:
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    for path in ('src/data/temporal_team_description_export.py',
                 'src/evaluation/temporal_team_wording_controlled.py','src/data/temporal_team.py'):
        target = out / 'sources' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, target)
    print('EXPORT_COMPLETE; no training', flush=True)


if __name__ == '__main__':
    run(Path(__file__).resolve().parents[2])
