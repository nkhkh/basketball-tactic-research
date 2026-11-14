from collections import Counter
import json
from pathlib import Path
import torch
from src.evaluation.activity_sequence import subset_indices
from src.models.activity_label_budget import nets_temporal_features,NetsTemporalClassifier
from src.models.activity_finetuning import load_trainable_encoder


def test_nested_paired_counts_cover_games_and_classes():
    root=Path.cwd();out=root/'outputs/classification/activity-nets-language-label-budget-2026-11-01'
    rows=json.loads((out/'selection.json').read_text())['rows']['Training']
    subsets=json.loads((out/'subsets.json').read_text());schedule=json.loads((out/'schedule.json').read_text())
    for seed in (42,7,123):
        previous=set()
        for s in [s for s in subsets if s['seed']==seed]:
            ids=subset_indices(rows,s['fraction'],seed).tolist()
            assert ids==s['indices'] and previous<=set(ids);previous=set(ids)
            assert Counter(rows[i]['kind'] for i in ids)==Counter(s['classes'])
            assert len(s['by_game'])==6
            pair=[r for r in schedule if r['subset_key']==s['key']]
            assert {r['method'] for r in pair}=={'nets','ours'}
            assert pair[0]['Training_count']==pair[1]['Training_count']
            assert all(not r['activity_tuned_start'] for r in pair)
    small=[set(s['indices']) for s in subsets if s['fraction']==.05]
    assert len({tuple(sorted(x)) for x in small})==3


def test_nets_readout_dimension_gradient_and_within_team_permutation():
    torch.set_num_threads(2);torch.manual_seed(1)
    encoder=load_trainable_encoder('outputs/checkpoints/encoders/movement-epoch-277-v1/encoder.pt').eval()
    x=torch.randn(2,17,11,2);f=nets_temporal_features(encoder,x)
    assert f.shape==(2,864)
    perm=[4,2,0,1,3,8,5,9,6,7,10]
    other=nets_temporal_features(encoder,x[:,:,perm])
    torch.testing.assert_close(f,other,atol=3e-5,rtol=3e-5)
    head=NetsTemporalClassifier()
    torch.nn.functional.cross_entropy(head(f),torch.tensor([0,1])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in encoder.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in head.parameters())
