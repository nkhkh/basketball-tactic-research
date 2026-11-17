"""Independent CPU replay of expanded alignment coverage, checkpoints and scoring."""
import json,gzip
from pathlib import Path
from collections import Counter
import torch
from src.data.movement_pairs import file_hash
from src.evaluation.temporal_team_wording_controlled import evaluate
from src.evaluation.temporal_team_wording_controlled_report import clause_audit_text
NAME='alignment-v2-temporal-team-expanded5400-2026-11-02'
def audit(root):
    root=Path(root);out=root/'outputs/alignment'/NAME;saved=root/'outputs/checkpoints/alignment'/NAME/'B'
    cfg=json.loads((out/'protocol.json').read_text());hashes=json.loads((out/'source_hashes.json').read_text())
    for p,h in hashes.items():assert file_hash(root/p)==h,p
    assert json.loads((out/'complete.json').read_text())['updates']==3600
    lock=json.loads((out/'execution_lock.json').read_text())
    for k,p in [('protocol_sha256','protocol.json'),('preflight_sha256','preflight.json'),('source_hashes_sha256','source_hashes.json')]:assert file_hash(out/p)==lock[k]
    with gzip.open(root/cfg['dataset']/'budget5400.Training.jsonl.gz','rt') as f:train=[json.loads(l) for l in f]
    with gzip.open(root/cfg['dataset']/'budget5400.Validation.jsonl.gz','rt') as f:val=[json.loads(l) for l in f]
    assert len(train)==len({r['scene_id'] for r in train})==5400
    assert Counter(r['module'] for r in train)=={'G1':1800,'G2':1800,'G3':1800}
    assert set(Counter(r['family'] for r in train).values())=={300}
    for epoch in range(1,5):
        # Independently reconstruct scheduler, rather than calling Training's function.
        rng=torch.Generator().manual_seed(42+epoch);groups=[]
        for m in ['G1','G2','G3']:
            ids=[i for i,r in enumerate(train) if r['module']==m];groups.append([ids[i] for i in torch.randperm(1800,generator=rng).tolist()])
        order=[i for start in range(0,1800,2) for g in groups for i in g[start:start+2]]
        assert sorted(order)==list(range(5400))
        st=torch.load(saved/f'epoch{epoch}.pt',map_location='cpu',weights_only=True)
        assert st['updates']==900*epoch and st['epoch']==epoch and st['position']==5400
        assert all(int(v['step'])==900*epoch for v in st['optimizer_state']['state'].values())
        assert all(torch.isfinite(v).all() for v in st['projector_state'].values())
        assert st['protocol_sha256']==file_hash(out/'protocol.json') and 'mps_rng' in st and 'cpu_rng' in st
        metrics=json.loads((out/'B'/f'epoch{epoch}_validation.json').read_text())
        assert sum(v['questions'] for v in metrics['new'].values())==750 and sum(v['questions'] for v in metrics['old'].values())==750
    initial=torch.load(saved/'initial.pt',map_location='cpu',weights_only=True)['projector_state']
    warm=torch.load(root/cfg['warm_checkpoint'],map_location='cpu',weights_only=True)['projector_state']
    assert all(torch.equal(v,warm[k]) for k,v in initial.items())
    preds=json.loads((out/'B/final_predictions.json').read_text());assert len(preds)==750
    for r,p in zip(val,preds):
        assert r['qa_id']==p['qa_id'] and r['answer']==p['target']
        form='short_sentences' if r['module']=='G3' else 'full_sentences'
        assert evaluate(p['answer'],r,form)==p['primary_score']
        assert evaluate(clause_audit_text(p['answer']),r,form)==p['secondary_clause_score']
    done=json.loads((out/'B/complete.json').read_text());assert file_hash(root/done['checkpoint'])==done['checkpoint_sha256']
    result={'status':'PASS','epochs':4,'updates':3600,'exposures':21600,'generated_predictions_replayed':750,'old_and_new_validation_per_epoch':750,'source_hashes_preserved':True,'warm_start_verified':True,'optimizer_steps_in_audit':0}
    (out/'completion_verification.json').write_text(json.dumps(result,indent=2)+'\n');print('EXPANDED_ALIGNMENT_AUDIT_PASS',flush=True)
if __name__=='__main__':audit(Path(__file__).resolve().parents[2])
