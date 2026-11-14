import torch
from src.evaluation.activity_label_budget_ranking_audit import ranking_metrics


def test_perfect_and_reversed_ranking():
    y=torch.tensor([0,0,1,1]);s=torch.tensor([0.,1.,2.,3.])
    assert ranking_metrics(y,s)['ROC_AUC']==1.
    assert ranking_metrics(y,s)['average_precision']==1.
    assert ranking_metrics(y,-s)['ROC_AUC']==0.


def test_ties_treated_as_groups_and_order_invariant():
    y=torch.tensor([0,1,0,1]);s=torch.zeros(4)
    r=ranking_metrics(y,s)
    assert r['ROC_AUC']==.5 and r['average_precision']==.5
    p=torch.tensor([1,3,0,2]);assert ranking_metrics(y[p],s[p])==r


def test_partial_tie_analytic_result():
    y=torch.tensor([1,0,0]);s=torch.tensor([1.,1.,0.])
    r=ranking_metrics(y,s)
    assert r['ROC_AUC']==.75 and r['average_precision']==.5
