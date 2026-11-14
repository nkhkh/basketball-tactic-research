"""Saved-only status/report rendering; never starts inference or training."""
import json
from pathlib import Path

NAME='alignment-v2-temporal-team-mixed-2026-10-30'


def render(root):
    out=Path(root)/'outputs/alignment'/NAME
    cfg=json.loads((out/'protocol.json').read_text())
    pre=json.loads((out/'preflight.json').read_text())
    live=json.loads((out/'live.json').read_text()) if (out/'live.json').exists() else {'status':'initial Validation baseline; optimizer progress not yet saved'}
    text='# Temporal/team MLP alignment — three-run comparison\n\n'
    text+='Run: `'+NAME+'`. Latest saved status: **'+live['status']+'**.\n\n'
    if 'arm' in live:
        text+=f"Current arm {live['arm']}, epoch {live.get('epoch','—')}, {live.get('updates',0)}/2,000 saved optimizer updates.\n\n"
    text+='A continues original alignment-only V2 with all old individual questions replayed; B continues the same V2 with new group questions only; C starts a fresh seed42 MLP with new group questions only. G1/G2/G3 are mixed from the first epoch in every arm. Each new question uses all nine scaled team/Ball vectors across the three overlapping windows. D is deferred and has not been launched.\n\n'
    text+='All runs use the frozen original encoder277 and frozen pinned Qwen3-1.7B, non-thinking, float32/eager. MLP96→512→2048 only is trainable. Team sums are divided by five, Ball unchanged, using a fixed participant-count scale. Individual replay retains the original input paths and prompts without scaling. Raw feature caches, source datasets and original checkpoints are preserved.\n\n'
    text+='The locked budget is four epochs, 3,000 new QA once per epoch, 500 updates per epoch, 2,000 updates per arm, and 6,000 updates total. A additionally sees all3,000 old QA once per epoch. Across all arms:36,000 new-question presentations plus12,000 old-question presentations. Effective batch6new (2/module); A adds6old in the same update. Microbatch1. AdamWlr5e-5,wd.01,clip1; independent optimizer per arm. Mean token CE within each answer+EOS, then equal weight per question. A weights new/old halves equally; the same new examples have half the per-update loss coefficient in A versus B/C because of replay normalization. This is a comparison of training recipes, not a pure old-replay cost-neutral causal test. No Validation-based checkpoint selection or QA early-stop gate.\n\n'
    text+=f"All18 new families and all5 old families passed warm-start gradient checks; fresh-start gradients passed. Allnine input vectors receive finite nonzero gradients. Prefix labels masked; answers include EOS. No optimizer updates during preflight. Short batched generation matched individual generation. Sampled driver allocation {pre['sampled_driver_allocated_bytes']/1e9:.2f}GB; this is not continuous peak memory. Estimated training-only duration {pre['rough_training_hours_all_three_excluding_evaluation']:.1f}hours, excluding validation/generation, not a guarantee. Three deterministic CPU checks passed for balanced/exhaustive sampling, scaling/cache preservation, and target masking/vector gradients.\n\n"
    text+='Initial and per-epoch Validation reports contain teacher-forced NLL on all750new plus750old questions, measuring both new learning and individual retention. Final greedy descriptions cover all750new Validation examples at max256tokens, with raw responses saved. Primary fixed-parser and separate comma-clause audit scores are reported; both can miss paraphrases. These scores do not use activity labels. Zero/shuffled-input controls and the collapsed-time control are not run by this protocol, so do not claim demonstrated input dependence or temporal causality from description accuracy alone. Classification has not run and remains the next separate evaluation after alignment. Testing is unopened. No thinking/download/promotion/push.\n\n'
    for arm in cfg['arms']:
        p=out/arm/'complete.json'
        if p.exists():
            r=json.loads(p.read_text());text+=f"**Arm {arm}: complete**, {r['updates']} updates.\n\n"
            text+='| Module | Fixed-parser factual accuracy | Secondary clause accuracy | Claim F1 |\n|---|---:|---:|---:|\n'
            for m,v in r['metrics'].items():text+=f"| {m} | {v['primary_factual_accuracy']:.2%} | {v['secondary_clause_factual_accuracy']:.2%} | {v['primary_claim_f1']:.2%} |\n"
            text+='\n'
        else:text+=f'Arm {arm}: no completed result yet.\n\n'
    text+='Recovery: `.venv/bin/python -m src.training.alignment_temporal_team --train --resume`, only after verifying the existing process ended. Source/protocol hashes must match; never start a duplicate process. Recovery checkpoints include optimizer moments and exact epoch/position counters; deterministic new/replay orders reconstruct from the recorded seeds. SIGINT discards incomplete gradient accumulation and saves the last completed update. Completed arms are skipped.\n'
    return text


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    (root/'V2_TEMPORAL_TEAM_TRAINING_RESULTS.md').write_text(render(root))
