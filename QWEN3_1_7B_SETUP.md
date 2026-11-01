# Qwen3-1.7B setup complete — 28 October 2026

**Later update, 28 October:** reader/gradient preflights and a bounded reader review are complete. The tested short-answer reader failed the heuristic; user chose reader review before training. No optimizer steps occurred. See `V2_READER_PREFLIGHT.md`; setup receipts below remain historical.

Qwen/Qwen3-1.7B is installed separately and verified to load on the host Apple GPU. V1's Qwen3-0.6B configuration, encoder and original MLP remain unchanged; their recorded hashes passed preservation checks.

| Setup item | Verified value |
|---|---|
| Model | Qwen/Qwen3-1.7B |
| Pinned revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Parameters | 1,720,574,976 |
| Hidden width | 2,048 |
| Loaded precision / attention | float32 / eager |
| Device | mps:0 |
| State | eval mode, every parameter frozen |
| Configuration | `configs/language_model_v2_qwen3_1_7b.json` |
| Receipt | `outputs/llm_setup/qwen3-1.7b-2026-10-28/setup.json` |

Source: [official pinned repository](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e).
Local snapshot: `outputs/checkpoints/llm/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

All downloaded files have recorded SHA256 values. Both weight shards matched their Hugging Face size/SHA256 metadata. Thinking/non-thinking official chat templates tokenized successfully, without running the model forward or generating answers.

## Loading later

```python
from pathlib import Path
from src.models.language_v2 import load_frozen_v2_language

tokenizer, model, config = load_frozen_v2_language(Path.cwd(), device="mps")
```

The loader reads this separate configuration and local files only; it never downloads. Use the host GPU environment, as with V1. The V1 loader and `configs/language_model.json` remain unchanged.

## Stopped at the requested boundary

Zero forward passes, generated answers, reader-screening cases or optimizer steps. No projection MLP was initialized, no gradients were computed, and no Training/Validation/Testing evaluation was run. No persistent model service is left running. This is setup verification, not a performance comparison or proof that alignment gradients fit in memory.

The next work remains the bounded Training-only text-reader screen from `V2_TRAINING_PLAN.md`, when the user resumes. Final model/interface/precision selection and actual input-gradient memory feasibility remain pending. V2 will initialize a fresh MLP for the 2,048-wide output; learned V1 MLP weights will not be reused.

## Transfer recovery

Initial session40892 stopped cleanly (exit130) after the Xet transfer stalled. Transport flags were moved before Hub/Transformers imports; session1683 resumed the same pinned files through HTTP and completed successfully (exit0,565.70s). One HTTP read timeout resumed automatically. Integrity checks passed after completion; no partial file is treated as a complete weight shard.
