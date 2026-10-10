# Dataset readiness check

Audit performed: 10 October 2026. Script: `scripts/audit_dataset.py`. Detailed measurements: `outputs/data_inspection/dataset_audit.json`.

## Verified results

- All 64 imported files still match their recorded sizes and SHA-256 checksums.
- All ten compressed tracking files were read completely, including gzip integrity checks on reaching the end of each stream.
- Total tracking frames: 1,472,932.
- Frames containing exactly five unique players per team and finite 3D coordinates for all players and the ball: 829,704. This checks structural completeness, not physical accuracy or whether play is live.
- All 1,520 pick events and 417 handoff events have a matching tracking frame with the correct period, complete coordinates, and their two named offensive participants present.

| Event family | Raw events | Complete 125-frame windows with stable ten-player identity set |
| --- | ---: | ---: |
| Picks | 1,520 | 1,496 |
| Handoffs | 417 | 407 |

The window criterion uses 62 frames before and after each event center, with consecutive frame IDs, the same period, finite positions, and the same ten player IDs throughout. Twenty-four pick windows and ten handoff windows do not meet that completeness criterion. They can be excluded from an initial pilot or handled through a documented missing-data policy.

## Meaning for the project

Relevant trajectories, player identities, tactical event records, and event-to-tracking references exist and can be read together. This supports an initial basketball trajectory-learning and labeling experiment. The checks do not demonstrate label accuracy, model learnability, or generalization.

The window counts are not final training counts: windows may overlap, some events combine tactics, and class mapping is still a methodological choice. Picks represent the provider's broader on-ball-screen family. An other category must be constructed from an explicit sampling policy rather than assumed to be a supplied complete label set.

Paired natural-language descriptions for each trajectory window are not supplied as ready-to-use alignment targets. We would construct those if the selected methodology needs them. Model-ready tensors, preprocessing, training/validation/test partitions, and models have not been built.

The research idea and methodology remain open to revision. No blocking structural issue was found for the initial pick/handoff exploration.
