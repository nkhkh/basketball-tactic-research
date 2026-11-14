"""Verify/restate saved frozen-head comparisons; no model inference or fitting."""
from pathlib import Path
import json
import statistics
import torch
from src.data.movement_pairs import file_hash
from src.evaluation.embedding_probe import score


def verify_and_markdown(root, name):
    if (root/'outputs/classification'/(name+'-with-stage2')/'results.json').exists():
        name += '-with-stage2'
    out=root/'outputs/classification'/name
    p=out/'results.json'
    if not p.exists():return []
    result=json.loads(p.read_text())
    saved=root/'outputs/checkpoints/classification'/name
    assert file_hash(saved/'features.pt')==result['features_sha256']
    assert file_hash(saved/'heads.pt')==result['heads_sha256']
    d=torch.load(saved/'features.pt',map_location='cpu',weights_only=True)
    h=torch.load(saved/'heads.pt',map_location='cpu',weights_only=True)['states']
    if 'reuse' in result:
        prior_name=name.removesuffix('-with-stage2')
        prior_out=root/'outputs/classification'/prior_name
        prior_saved=root/'outputs/checkpoints/classification'/prior_name
        assert file_hash(prior_out/'results.json')==result['reuse']['results_sha256']
        assert file_hash(prior_saved/'features.pt')==result['reuse']['features_sha256']
        assert file_hash(prior_saved/'heads.pt')==result['reuse']['heads_sha256']
        prior=json.loads((prior_out/'results.json').read_text())
        assert result['runs'][:len(prior['runs'])]==prior['runs']
        prior_features=torch.load(prior_saved/'features.pt',map_location='cpu',weights_only=True)
        prior_heads=torch.load(prior_saved/'heads.pt',map_location='cpu',weights_only=True)['states']
        for key,old in prior_heads.items():
            current=h[key]
            assert current['batch_orders']==old['batch_orders']
            for field in ('indices','mean','std'):assert torch.equal(current[field],old[field])
            for field in ('state','initial','predictions'):
                assert all(torch.equal(current[field][k],v) for k,v in old[field].items())
        for branch,modes in prior_features['features'].items():
            for mode,partitions in modes.items():
                for part,feature in partitions.items():assert torch.equal(d['features'][branch][mode][part],feature)
    for r in result['runs']:
        key=f"{r['branch']}/{r['mode']}/subset{r['subset_seed']}"
        s=h[key];f=d['features'][r['branch']][r['mode']]
        assert len(s['indices'])==140 and r['updates']==144
        ref=h[f"original_v1/{r['mode']}/subset{r['subset_seed']}"]
        assert torch.equal(s['indices'],ref['indices']) and s['batch_orders']==ref['batch_orders']
        assert all(torch.equal(v,ref['initial'][k]) for k,v in s['initial'].items())
        for part in ('Training_selected','Validation'):
            x=f['Training'][s['indices']] if part=='Training_selected' else f['Validation']
            y=d['labels']['Training'][s['indices']] if part=='Training_selected' else d['labels']['Validation']
            prediction=(((x-s['mean'])/s['std'])@s['state']['weight'].T+s['state']['bias']).argmax(1)
            assert torch.equal(prediction,s['predictions'][part])
            metric=score(y,prediction)
            for field in ('accuracy','balanced_accuracy','macro_f1','recall','confusion_matrix'):
                assert metric[field]==r['metrics'][part][field]
    lines=['## Frozen-head activity comparison', '',
        'Only classifier heads learn here. The encoder, MLP and Qwen are frozen. '
        'All new branches receive A1–A5, D1–D5, then an explicit Ball vector in the same order. '
        'Each uses the exact existing 140-label subsets, seeds 42/7/123, head initialization, '
        'Training-only scaling rule, eight fixed epochs and 144 updates. No Validation model/threshold selection.', '',
        'Training scope: original V1 learned player movement and player–player distance; stage 1 adds Ball x/y QA; '
        'stage 2 additionally adds player–Ball distance QA. Both extension stages retain all earlier questions. '
        'All classification rows below receive the same explicit Ball vector, including original V1.', '',
        '| Primary readout: final Qwen input state | Subset 42 | Subset 7 | Subset 123 | Mean ± subset SD |',
        '|---|---:|---:|---:|---:|']
    for branch,modes in result['summary'].items():
        m=modes['Qwen_last']
        lines.append('| '+branch+' + Ball | '+' | '.join(f'{100*v:.2f}%' for v in m['values'])+
            f" | {100*m['mean_balanced_accuracy']:.2f} ± {100*m['subset_sample_sd']:.2f}% |")
        values=[r['metrics']['Validation']['balanced_accuracy'] for r in result['runs'] if r['branch']==branch and r['mode']=='Qwen_last']
        assert abs(statistics.mean(values)-m['mean_balanced_accuracy'])<1e-12
    lines += ['', '| Existing reference/control on the same label subsets | Mean Validation balanced accuracy |', '|---|---:|']
    historical=[r['metrics']['Validation']['balanced_accuracy'] for r in result['historical_ten_player_reference']]
    lines += [f'| Historical V1, ten players | {100*statistics.mean(historical):.2f}% |']
    for name in sorted({r['name'] for r in result['existing_baselines']}):
        values=[r['metrics']['Validation']['balanced_accuracy'] for r in result['existing_baselines'] if r['name']==name]
        lines.append(f'| {name} | {100*statistics.mean(values):.2f}% |')
    lines += ['', 'The primary readout uses the same exact 1,024-input initial head tensors across branches. '
        'Existing movement+ball and geometry controls retain their earlier fixed fitting procedure; '
        'they share subsets but use a different optimizer from the neural heads.', '',
        '| Before/after Qwen diagnostic (same explicit Ball access) | Before-Qwen pool | After-Qwen pool |',
        '|---|---:|---:|']
    for branch,modes in result['summary'].items():
        lines.append(f"| {branch} | {100*modes['before_Qwen_pool']['mean_balanced_accuracy']:.2f}% | {100*modes['after_Qwen_pool']['mean_balanced_accuracy']:.2f}% |")
    lines += ['', 'Both pooled diagnostics concatenate attacker sum, defender sum and Ball (3,072 inputs), '
        'with the same head initialization rule/seed and fixed fitting procedure. Their heads have more parameters than '
        'the 1,024-input primary head; compare matching readouts. Qwen is causal and order-sensitive; this is feature '
        'accessibility under a fixed readout, not proof that information is destroyed.', '',
        'All saved head predictions/accuracy/recalls/confusions were reconstructed from saved coefficients and features. '
        'Class recalls and per-game results are in the classification results JSON. The three seeds vary label subsets, '
        'not backbone/MLP initialization. This is reused development Validation, not an independent benchmark.', '']
    if result['excluded_unaccepted_stages']:
        lines += ['Unaccepted alignment stages excluded from this comparison: '+', '.join(result['excluded_unaccepted_stages'])+'. Their QA results remain reported above.', '']
    if 'stage2_inclusion' in result:
        lines += ['Stage 2 is included at the user’s explicit request despite its earlier QA heuristic failure. '
            'This directly tests activity performance; it does not change the recorded QA review. '
            'Original V1 and stage-1 features and 18 head fits are reused unchanged. Nine new stage-2 heads '
            '(three readouts × three label subsets) complete the comparison.', '']
    (out/'verification.json').write_text(json.dumps({'saved_prediction_metric_replay_passed':True,'runs':len(result['runs']),
        'original_and_stage1_reused_unchanged':bool('reuse' in result),
        'features_sha256':result['features_sha256'],'heads_sha256':result['heads_sha256'],'no_new_inference_or_fitting':True},indent=2)+'\n')
    return lines
