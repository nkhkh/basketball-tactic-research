# Supervised V2 complete — 29 October

User returned and resumed joint from update20. Host session65876 exited0; all four branches and the independent saved-only audit are complete. Joint selected epoch1, stopped9,639updates, Validation BACC62.35%. Head-only68.96% remains highest. See V2_SUPERVISED_FINETUNING_RESULTS.md and notebook54. Pause receipt status=complete. No training needs resuming. The original pause backup remains preserved.

The guide below records the historical pause and recovery procedure; do not restart this completed study.

# Supervised V2 paused — joint resumes next session

The user requested stopping. Session76048 exited130; host inspection confirms both training and its idle-sleep guard ended. No automatic continuation is scheduled.

Completed branches (full565Training labels,184Validation):

| Branch | Selected / stopped epoch | Validation BACC |
|---|---|---:|
| Head only | 5 /13 |68.96%|
| MLP + head |1 /9|66.25%|
| Encoder + head, MLP frozen |5 /13|67.83%|

Joint encoder+MLP+head had started just before the stop request. Its saved recovery is epoch1,20updates,next position160/565, with no completed Validation. Uncheckpointed work after that save is not claimed as retained.

- Checkpoint: outputs/checkpoints/classification/activity-v2-supervised-finetuning-2026-10-28/joint/last.pt
- Immutable backup: samefolder/paused-joint-epoch1-update20.pt
- Both SHA256:353beb57ba06b9b44357d3b6ba9d589515257f5b04fd96526480f27ed39341e9
- Authoritative receipt: outputs/classification/activity-v2-supervised-finetuning-2026-10-28/pause.json

Encoder/MLP/head values and Adam moments are finite; all optimizer counters20. CPU/MPS RNG, shuffle state and exact epoch order/position verified. All recorded original/source/config/data hashes match. Initial frozen-feature cache hash is recorded. The first3branches' selected checkpoints and saved predictions/metrics were verified.

## Resume only when requested

1. Verify pause receipt, checkpoint+backup hashes, initial-feature-cache hash, and every path in the recorded source_hashes.json. Do not edit hashed training/config/dependency sources.
2. Record the user's new resume instruction, set pause.json status to resumed and preserve the historical pause fields/backup.
3. Run on host GPU:

```sh
caffeinate -i .venv/bin/python -m src.training.activity_v2_finetuning --train --resume
```

The runner skips completed branches and restores joint encoder/MLP/head,Adam,order/next position,CPU/MPS RNG and patience/history. Continue at update20, not a fresh start. Qwen1.7B stays frozen; full565labels,original30epoch cap/patience8 policy remains authorized. Do not silently substitute the140label protocol.

After completion, main driver produces its basic report. Then run the saved-only independent audit and learning curves:

```sh
MPLCONFIGDIR=/private/tmp/codex-v2-supervised-mpl .venv/bin/python -m src.evaluation.activity_v2_supervised_report
```

Update pause receipt to complete, project notes and notebook54, verify saved metrics/checkpoints, and export the read-only notebook. A fresh full resume must never overwrite completed artifacts or change the source-hash guard.

Tomorrow's temporal/team alignment remains separate and has not started. Its originalencoder/alignment-onlyMLP starts remain unchanged; these all-label task-tuned copies are not substitutes. No Testing, downloads, thinking, promotion or push.
