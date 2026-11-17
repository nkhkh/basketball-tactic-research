"""Evaluate the saved connector with thinking/A-B-C; never train or download."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import torch
from transformers import GenerationConfig

from src.data.alignment_text import NAMES
from src.data.movement_pairs import file_hash
from src.models.frozen_encoder import load_frozen_encoder
from src.models.language import load_frozen_language
from src.models.relationship_language import IdentifiedObjectProjector
from src.models.thinking_alignment import LABELS, pair_prefix


def parse_final(tokenizer, tokens):
    """Score only the final answer; never persist intermediate reasoning."""
    eos = tokenizer.eos_token_id
    stopped = eos in tokens
    end = tokens.index(eos) if stopped else len(tokens)
    tokens = tokens[:end]
    close = tokenizer.convert_tokens_to_ids('</think>')
    closed = close in tokens
    start = len(tokens) - tokens[::-1].index(close) if closed else len(tokens)
    text = tokenizer.decode(tokens[start:], skip_special_tokens=True).strip()
    normalized = text.lower().rstrip('.').strip()
    return {'generated': text, 'prediction': normalized.upper() if normalized in ('a', 'b', 'c') else None,
            'thinking_closed': closed, 'hit_token_cap': not stopped,
            'generated_tokens': end + int(stopped)}


def summarize(rows):
    return {'count': len(rows), 'correct': sum(r['correct'] for r in rows),
            'accuracy': sum(r['correct'] for r in rows) / len(rows),
            'completed_finals': sum(bool(r['generated']) for r in rows),
            'valid_letters': sum(r['prediction'] is not None for r in rows),
            'cap_hits': sum(r['hit_token_cap'] for r in rows)}


def run(root, allow_evaluation=False):
    if not allow_evaluation:
        raise ValueError('Explicit --evaluate required; opening the notebook never runs inference')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Host MPS access required')
    torch.set_num_threads(8)
    started = time.perf_counter()
    out = root / 'outputs/alignment/connector-interface-2026-10-25'
    if out.exists():
        raise FileExistsError('Preserve existing results; use a new run name')
    source = root / 'outputs/alignment/alignment-v1-relationships-2026-10-25'
    manifest = json.loads((source / 'alignment_v1_manifest.json').read_text())
    weights = root / manifest['projector_weights']
    encoder_path = root / manifest['encoder_path']
    assert file_hash(weights) == manifest['projector_sha256']
    assert file_hash(encoder_path) == manifest['encoder_sha256']
    cachepath = root / 'outputs/checkpoints/alignment/alignment-v1-relationships-2026-10-25/scenes.pt'
    cache = torch.load(cachepath, map_location='cpu', weights_only=True)
    selection = json.loads((source / 'selection.json').read_text())['records']['Validation']
    assert cache['records']['Validation'] == selection
    rows = [r for r in selection if r['kind'] == 'separation']
    assert len(rows) == len({r['sample_id'] for r in rows}) == 150
    assert Counter(r['target'] for r in rows) == {'closer':50, 'farther':50, 'unchanged':50}
    assert len({r['key'] for r in rows}) == 25
    features = cache['features']['Validation'][[r['scene_index'] for r in rows]].clone()
    encoder = load_frozen_encoder(encoder_path)
    with torch.no_grad():
        xy = torch.tensor([r['input_xy'] for r in rows], dtype=torch.float32)
        full = torch.cat([encoder(chunk)['context'] for chunk in xy.split(32)])
    max_difference = 0.
    for i, row in enumerate(rows):
        expected = full[i, row['objects']]
        torch.testing.assert_close(expected, features[i], atol=1e-5, rtol=1e-5)
        max_difference = max(max_difference, (expected-features[i]).abs().max().item())
        a, d = row['objects']
        change = math.dist(row['input_xy'][-1][a], row['input_xy'][-1][d]) - math.dist(row['input_xy'][0][a], row['input_xy'][0][d])
        target = 'closer' if change < -1 else 'farther' if change > 1 else 'unchanged' if abs(change) <= .5 else None
        assert target == row['target']
    del encoder, full, cache
    old_results = json.loads((source / 'results.json').read_text())
    old = {r['sample_id']:r for r in old_results['generation_after']['matched']['examples'] if r['kind'] == 'separation'}
    assert set(old) == {r['sample_id'] for r in rows}
    assert sum(r['correct'] for r in old.values()) == 63
    protocol = {'scope':'Frozen saved connector; all150 original relationship Validation cases, all25 attacker-defender pairs. No Training or Testing evaluation, optimizer, download or new checkpoint.',
        'interface':'Two separately named projected movement vectors, thinking enabled, A=closer/B=farther/C=unchanged. No numeric coordinates, distances, correct answers or event labels in prompt.',
        'generation':{'max_new_tokens':2048, 'do_sample':True, 'temperature':.6, 'top_p':.95, 'top_k':20, 'batch_size':4, 'seed_rule':'424242+batch starting index'},
        'baseline':'Historical same150 cases, same saved MLP and Qwen: original wording/word answers, thinking disabled, greedy. This is a joint interface/decoding comparison, not thinking-only causal attribution.',
        'scoring':'Exact normalized final letter after closing thinking marker; missing/invalid finals count wrong. Intermediate reasoning discarded.',
        'limitations':'One sampled pass; previously used two Validation games; correlated histories; no improvement in weights or proof of tactical understanding. No embedding-swap/zero controls in this initial interface comparison.'}
    out.mkdir(parents=True)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    tokenizer, llm, llm_config = load_frozen_language(root, 'mps')
    projector = IdentifiedObjectProjector(llm.config.hidden_size, **llm_config['projector']).to('mps')
    projector.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['projector_state'],strict=True)
    projector.eval().requires_grad_(False)
    states = {k:v.detach().cpu().clone() for k,v in projector.state_dict().items()}
    versions = [p._version for p in llm.parameters()]
    generation = GenerationConfig(**{k:v for k,v in protocol['generation'].items() if k not in ('batch_size','seed_rule')},
        min_p=0,use_cache=True,eos_token_id=llm.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    answers = []
    with torch.inference_mode():
        projected = projector(features.to('mps'))
        for index in range(0,len(rows),4):
            batch = rows[index:index+4]
            prefixes = [pair_prefix(tokenizer,llm,projected[index+j:index+j+1],[NAMES[s] for s in row['objects']]) for j,row in enumerate(batch)]
            length = max(p['inputs_embeds'].shape[1] for p in prefixes)
            embeds = torch.zeros(len(batch),length,llm.config.hidden_size,device='mps')
            mask = torch.zeros(len(batch),length,dtype=torch.long,device='mps')
            for j,p in enumerate(prefixes):
                n = p['inputs_embeds'].shape[1]
                embeds[j,-n:] = p['inputs_embeds'][0]
                mask[j,-n:] = 1
            seed = 424242+index
            torch.manual_seed(seed)
            ids = llm.generate(inputs_embeds=embeds,attention_mask=mask,generation_config=generation,use_model_defaults=False)
            for row,tokens,prompt in zip(batch,ids.tolist(),prefixes):
                result = parse_final(tokenizer,tokens)
                result.update(sample_id=row['sample_id'],game_id=row['game_id'],key=row['key'],
                    target=LABELS[row['target']],meaning_target=row['target'],question=prompt['question'],seed=seed,
                    old_generated=old[row['sample_id']]['generated'],old_correct=old[row['sample_id']]['correct'])
                result['correct'] = result['prediction'] == result['target']
                answers.append(result)
            (out/'answers_partial.json').write_text(json.dumps(answers,indent=2)+'\n')
            progress = {'completed':len(answers),'total':150,'correct':sum(r['correct'] for r in answers),'elapsed_seconds':time.perf_counter()-started}
            (out/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
            print(json.dumps(progress),flush=True)
    assert versions == [p._version for p in llm.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in list(llm.parameters())+list(projector.parameters()))
    for key,value in projector.state_dict().items():
        torch.testing.assert_close(value.cpu(),states[key],atol=0,rtol=0)
    assert file_hash(weights) == manifest['projector_sha256'] and file_hash(encoder_path) == manifest['encoder_sha256']
    report = {'protocol':protocol,'model':llm_config,'summary':summarize(answers),'historical_baseline':{'count':150,'correct':63,'accuracy':.42},
        'by_target':{label:summarize([r for r in answers if r['target']==label]) for label in LABELS.values()},
        'by_game':{game:summarize([r for r in answers if r['game_id']==game]) for game in sorted({r['game_id'] for r in answers})},
        'paired_changes':{'old_wrong_new_correct':sum(not r['old_correct'] and r['correct'] for r in answers),
            'old_correct_new_wrong':sum(r['old_correct'] and not r['correct'] for r in answers)},
        'confusion_rows_actual_columns_predicted_ABC_invalid':[[sum(r['target']==a and r['prediction']==b for r in answers) for b in ('A','B','C',None)] for a in ('A','B','C')],
        'predictions':answers,'all_weights_frozen_unchanged':True,'optimizer_updates':0,'testing_evaluated':False,
        'cached_feature_recompute_max_abs_difference':max_difference,'encoder_sha256':manifest['encoder_sha256'],
        'connector_sha256':manifest['projector_sha256'],'scene_cache_sha256':file_hash(cachepath),
        'baseline_results_sha256':file_hash(source/'results.json'),'source_sha256':{p:file_hash(root/p) for p in ('src/evaluation/connector_interface.py','src/models/thinking_alignment.py')},
        'duration_seconds':time.perf_counter()-started}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'completed':True,'summary':report['summary'],'paired_changes':report['paired_changes']},indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate',action='store_true')
    run(Path(__file__).resolve().parents[2],parser.parse_args().evaluate)
