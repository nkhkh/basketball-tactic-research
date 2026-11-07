import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="Movement learning — data, code and training results")


@app.cell
def _():
    import marimo as mo
    import json
    from pathlib import Path
    import sys

    trial_root = Path(mo.notebook_dir()).parent
    if str(trial_root) not in sys.path:
        sys.path.insert(0, str(trial_root))
    from src.data.movement_pairs import prepare_movement_pairs, load_pair, file_hash

    return Path, file_hash, json, load_pair, mo, prepare_movement_pairs, trial_root


@app.cell
def _(mo):
    mo.md("""
    # Basketball movement learning: data, code and training results

    **This notebook explains our data and model and displays completed training results.
    Opening it never starts training.**
    **New to AI? Start with section 11**, which explains terms and code from the
    beginning, then section 14 for worked LSTM/Transformer examples. Section 12
    shows the full run's results, section 13 shows Validation paths/role errors,
    and section 15 compares seed repeats and the longer continuation.
    **Section 19 is our current research progress and interpretation log:** it
    summarizes what we completed, what we can claim, and the proposed next step.
    Section 20 works through one complete real scene with all eleven object
    embeddings, individual/relationship QA pairs and a whole-scene text target.
    Its worked training view then shows draft concise targets, actual token IDs,
    answer masking and an annotated training step that is displayed but not run.
    Section 21 explains the local LLM setup and offers an explicitly gated,
    text-only preview. It does not start alignment training.
    Section 22 displays the saved quick projector-training pilot; opening it never trains.
    Section 23 shows the larger balanced factual-alignment experiment and contrasting-scene controls.
    Section 24 diagnoses whether simple readouts can recover the same facts directly from frozen embeddings.
    Section 25 displays the focused single-player x-direction alignment experiment.
    Section 26 extends it to joint x/y alignment and checks x retention on the exact original cases.
    Section 27 adds two-player separation and evaluates our first three-task alignment-v1 candidate.
    Section 10 preserves the earlier short pilot. Section 8 is deliberately an
    **untrained model preview** to inspect shapes; it does not load the trained checkpoint.
    `research.py` remains our exploration notebook. Sections 1–6 explain how we
    build examples and calculate their answers. In the editor, click **Run all** once; selections then refresh
    dependent cells automatically. Expensive preparation has its own button.

    Our task follows **NETS sections 3.1 and 4.1**:

    `past x/y positions → LSTM + Transformer → predicted future x/y velocities`

    The input is what the model sees. The target is the correct future movement
    used to calculate its error. Targets never become input features. No pick or
    handoff labels are needed for this movement task.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 1. What we take from NETS, and what we adapt

    | Choice | Paper / our implementation |
    |---|---|
    | Objects | Ten players and ball; x/y only |
    | Tracking rate | Both sources are 25 fps: one raw snapshot every 0.04 s |
    | Downsampling | Keep every third raw snapshot: 0.12 s between samples |
    | History length L | 10 sampled positions, as in NETS |
    | Future length H | 10, 20 or 40 sampled velocity steps: 1.2, 2.4 or 4.8 s after the last input |
    | First trial | H = 10, the shortest horizon tested in the paper |
    | Input spacing | Start the next history 30 raw frames later: 1.2 s, with no shared input samples |
    | Possession filter | Discard provider possessions whose endpoint span is under 3 s |
    | Spatial filter | All ten players in the attacking half throughout history AND future |

    **Timing detail:** the paper calls ten positions a 1.2-second segment. Ten
    positions have nine gaps, so their actual first-to-last span is **1.08 s**.
    The stride is 1.2 s. Ten future velocity steps extend **1.2 s beyond the last
    input**, so one H=10 pair spans **2.28 s from its first input to final target**.

    We use SkillCorner's ten ACB games, rather than the paper's NBA dataset.
    Provider possession boundaries replace shot-clock-reset segmentation. Valid
    runs additionally enforce complete tracking, stable IDs and no raw frame gaps.
    Sampling is anchored at each run's start, not a release-wide downsampling phase.
    Provider possession metadata supplies roles and basket direction. Detected and
    extrapolated positions are accepted. The ball is required but may cross midcourt.
    These are disclosed adaptations: this is **NETS-style preparation**, not a full
    reproduction. The previous 51-snapshot viewer remains unchanged.

    Reference: [NETS paper](https://arxiv.org/abs/2209.00451), sections 3.1 and 4.1.
    Source specification: the imported SkillCorner `docs/data_dictionary/tracking_data.md`.
    """)
    return


@app.cell
def _(mo):
    pair_prepare_button = mo.ui.run_button(label="Prepare / rebuild history–future pairs — all ten games")
    mo.vstack([mo.md("""
    ## 2. Build once, then load saved examples

    The reusable function in `src/data/movement_pairs.py` reads our saved valid-run
    audit, selects complete history+future intervals, checks every raw snapshot,
    rotates all positions together toward negative x, and calculates targets.
    It saves each game's examples under `data/processed/nets_movement_v1/`.

    **Opening this notebook does not repeat the all-game preparation.** Use the
    button only to rebuild intentionally. It reads the saved split configuration
    in `configs/data_preparation.json`, rather than the other notebook's unsaved
    preview controls. No source files are modified or downloaded.
    """), pair_prepare_button])
    return (pair_prepare_button,)


@app.cell
def _(file_hash, json, mo, pair_prepare_button, prepare_movement_pairs, trial_root):
    pair_manifest_path = trial_root / "data/processed/nets_movement_v1/manifest.json"
    if pair_prepare_button.value:
        with mo.status.spinner(title="Checking complete history and future tracking…"):
            prepare_movement_pairs(trial_root)
    mo.stop(not pair_manifest_path.exists(), mo.md("No saved pairs yet. Use Prepare above."))
    pair_manifest = json.loads(pair_manifest_path.read_text())
    _same_inputs = (pair_manifest["audit_sha256"] == file_hash(trial_root / "outputs/data_inspection/two_second_halfcourt_audit.json")
                    and pair_manifest["split_config_sha256"] == file_hash(trial_root / "configs/data_preparation.json"))
    mo.stop(not _same_inputs, mo.md("The saved audit or split configuration changed. Rebuild pairs before using them."))
    mo.vstack([mo.md("""
    ## 3. How many complete training pairs survived?

    These counts require the future targets as well as the input. They differ from
    our older two-second movement-window counts. Longer futures leave fewer valid
    examples near missing tracking, substitutions and possession boundaries.

    Training games learn weights; validation games guide model choices; testing
    games are reserved for final evaluation. This saved 6/2/2 allocation remains
    provisional until we freeze our experimental protocol.
    """), mo.ui.table([
        {"Future steps H": int(h), "Future seconds": int(h) * .12,
         "Training": c["Training"], "Validation": c["Validation"], "Testing": c["Testing"],
         "Total": sum(c.values())}
        for h, c in pair_manifest["totals"].items()
    ], selection=None), mo.ui.table([
        {"Future steps H": h,
         "Complete-history starts": sum(g["horizons"][str(h)].get("history_candidates", 0) for g in pair_manifest["games"]),
         "Excluded: possession <3 s": sum(g["horizons"][str(h)].get("excluded_possession_under_3s", 0) for g in pair_manifest["games"]),
         "Excluded: not enough valid future": sum(g["horizons"][str(h)].get("excluded_insufficient_valid_future", 0) for g in pair_manifest["games"])}
        for h in [10, 20, 40]
    ], selection=None), mo.md("""
    Complete-history starts are counted within the saved audited runs. Raw tracking
    already rejected by that audit is not counted again in this exclusion table.

    **Overlap rule:** input histories are spaced without shared input snapshots.
    A future target can overlap another example's input; longer target sequences
    can overlap each other. All overlapping history AND target frames stay in their
    game's single partition. The whole-game assignment prevents cross-partition
    source overlap. Repeated teams/players across games are still possible.

    The three horizons reuse movements. Their counts must not be added as unique
    independent examples. Sampling does not consult tactic annotation centers.
    """)])
    return pair_manifest, pair_manifest_path


@app.cell
def _(mo):
    trial_horizon = mo.ui.dropdown({"10 steps · 1.2 seconds": 10, "20 steps · 2.4 seconds": 20, "40 steps · 4.8 seconds": 40},
                                   value="10 steps · 1.2 seconds", label="Future horizon")
    trial_partition = mo.ui.dropdown(["Training", "Validation", "Testing"], value="Training", label="Partition")
    mo.vstack([mo.md("## 4. Inspect one prepared example"), mo.hstack([trial_horizon, trial_partition])])
    return trial_horizon, trial_partition


@app.cell
def _(mo, pair_manifest, trial_horizon, trial_partition):
    _games = [g for g in pair_manifest["games"] if g["partition"] == trial_partition.value and g["horizons"][str(trial_horizon.value)].get("exported_pairs", 0)]
    _options = {f"{g['game_id']}: {g['home']} vs {g['away']}": g["game_id"] for g in _games}
    mo.stop(not _options, mo.md("No examples for this selection."))
    trial_game = mo.ui.dropdown(_options, value=next(iter(_options)), label="Game")
    trial_game
    return (trial_game,)


@app.cell
def _(mo, pair_manifest, trial_game, trial_horizon):
    trial_indices = sorted([s for s in pair_manifest["samples"] if s["game_id"] == trial_game.value and s["horizon"] == trial_horizon.value], key=lambda s: s["start_frame"])
    trial_example = mo.ui.slider(start=0, stop=len(trial_indices) - 1, step=1, value=0,
                                 label=f"Example index (0 to {len(trial_indices) - 1})", show_value=True)
    trial_example
    return trial_example, trial_indices


@app.cell
def _(load_pair, mo, trial_example, trial_indices, trial_root):
    trial_index = trial_indices[trial_example.value]
    trial_pair = load_pair(trial_root, trial_index)
    _h = trial_index["horizon"]
    mo.md(f"""
    **Sample:** `{trial_index['sample_id']}` · **Partition:** {trial_index['partition']}

    | Array | Shape | Meaning |
    |---|---|---|
    | `input_xy` | `[10, 11, 2]` | Ten past x/y positions of eleven objects; model input |
    | `target_velocity` | `[{_h}, 11, 2]` | Actual future vx/vy in ft/s; training answer |
    | `future_xy` | `[{_h}, 11, 2]` | Actual future positions for plotting/checking; not model input |

    Time is the first axis, object is the second, x/y is the last. For example,
    `input_xy[0][0]` is the first attacker's position at the first input time.
    Slot 0–4: attackers; 5–9: defenders; 10: ball. Player IDs are stable within
    this example. IDs and tactic labels are not numeric position features.

    **Period:** {trial_index['period']} · **Possession:** `{trial_index['possession_id']}`
    · **Rotation multiplier:** {trial_index['xy_rotation_multiplier']:+d}

    **Source frames:** input {trial_index['start_frame']} → {trial_index['last_input_frame']},
    future {trial_index['first_future_frame']} → {trial_index['end_frame']}, every third frame.
    All intermediate raw frames were also checked. Extrapolated positions:
    {trial_pair['raw_extrapolated_positions']:,}/{trial_pair['raw_object_positions']:,}
    across the full raw interval. Velocity targets are computed from these accepted
    coordinates; tracking noise can therefore affect them. No smoothing was applied.
    """)
    return trial_index, trial_pair


@app.cell
def _(mo, trial_pair):
    _options = {f"Slot {i} · {role}" + (f" · ID {trial_pair['player_ids'][i]}" if i < 10 else ""): i
                for i, role in enumerate(trial_pair["roles"])}
    trial_object = mo.ui.dropdown(_options, value=next(iter(_options)), label="Object to follow")
    trial_object
    return (trial_object,)


@app.cell
def _(mo, trial_index, trial_object, trial_pair):
    _o = trial_object.value
    _past = [t[_o] for t in trial_pair["input_xy"]]
    _future = [t[_o] for t in trial_pair["future_xy"]]
    _all = _past + _future
    _half_x = max(50, max(abs(p[0]) for p in _all) + 3)
    _half_y = max(25, max(abs(p[1]) for p in _all) + 3)
    _scale = min(630 / (2 * _half_x), 250 / (2 * _half_y))
    _sx = lambda x: 350 + x * _scale
    _sy = lambda y: 150 - y * _scale
    _poly = lambda points: " ".join(f"{_sx(p[0]):.2f},{_sy(p[1]):.2f}" for p in points)
    _svg = f'<svg viewBox="0 0 700 320" role="img" aria-label="Selected object past positions and true future path" style="width:100%;background:#fafcff;border:1px solid #dce3ed;border-radius:8px">'
    for _x in range(-40, 41, 10):
        _svg += f'<line x1="{_sx(_x)}" y1="{_sy(-25)}" x2="{_sx(_x)}" y2="{_sy(25)}" stroke="#dce3ed"/><text x="{_sx(_x)}" y="{_sy(-25)+17}" text-anchor="middle" font-size="10">{_x}</text>'
    _svg += f'<polyline points="{_poly(_past)}" fill="none" stroke="#2563eb" stroke-width="3"/>'
    _svg += f'<polyline points="{_poly([_past[-1]] + _future)}" fill="none" stroke="#d97706" stroke-width="3" stroke-dasharray="6 4"/>'
    for _points, _color in [(_past, "#2563eb"), (_future, "#d97706")]:
        for _p in _points:
            _svg += f'<circle cx="{_sx(_p[0])}" cy="{_sy(_p[1])}" r="3" fill="{_color}"/>'
    _svg += f'<circle cx="{_sx(_past[-1][0])}" cy="{_sy(_past[-1][1])}" r="6" fill="white" stroke="#172338" stroke-width="2"/>'
    _svg += '<text x="25" y="22" font-size="13">Attack ← negative x · coordinates in feet</text></svg>'
    _rows = []
    for _t, _xy in enumerate(_all):
        _is_future = _t >= 10
        _v = trial_pair["target_velocity"][_t - 10][_o] if _is_future else None
        _rows.append({"Phase": "Future target" if _is_future else "Past input",
                      "Time from last input (s)": round((_t - 9) * .12, 2),
                      "Raw frame": trial_index["start_frame"] + 3 * _t,
                      "x (ft)": round(_xy[0], 4), "y (ft)": round(_xy[1], 4),
                      "Target vx (ft/s)": round(_v[0], 4) if _v else None,
                      "Target vy (ft/s)": round(_v[1], 4) if _v else None,
                      "Detected": trial_pair["sampled_detection"][_t][_o]})
    mo.vstack([mo.md("""
    ## 5. Separate what the model sees from what it must predict

    **Blue:** past positions supplied to the model. **Orange dashed:** actual
    future path, shown here to understand the answer. These are tracking data,
    not model predictions. The outlined dot is the last input position at t=0.
    Each dot is 0.12 seconds apart. Follow the chosen object in the table below.
    """), mo.Html(_svg), mo.ui.table(_rows, selection=None, page_size=50)])
    return


@app.cell
def _(mo, trial_object, trial_pair):
    _o = trial_object.value
    _last = trial_pair["input_xy"][-1][_o]
    _next = trial_pair["future_xy"][0][_o]
    _v = trial_pair["target_velocity"][0][_o]
    _reconstructed = [[p[0], p[1]] for p in trial_pair["input_xy"][-1]]
    _max_error = 0.0
    for _step, _velocities in enumerate(trial_pair["target_velocity"]):
        for _obj, _velocity in enumerate(_velocities):
            for _axis in range(2):
                _reconstructed[_obj][_axis] += _velocity[_axis] * .12
                _max_error = max(_max_error, abs(_reconstructed[_obj][_axis] - trial_pair["future_xy"][_step][_obj][_axis]))
    mo.md(f"""
    ## 6. Calculate the first target yourself

    Last input position: **({_last[0]:.4f}, {_last[1]:.4f}) ft**.
    First future position, 0.12 s later: **({_next[0]:.4f}, {_next[1]:.4f}) ft**.

    `vx = (next_x − last_x) / 0.12` = **{_v[0]:.4f} ft/s**

    `vy = (next_y − last_y) / 0.12` = **{_v[1]:.4f} ft/s**

    For each later target, subtract the immediately preceding sampled position,
    not always the last input position. This produces stepwise velocity vectors.
    We do not use SkillCorner's scalar `speed` as the target: it lacks x/y direction.
    The same rotation is applied to history and future before calculating velocities.

    **Consistency check:** integrating all target velocities from the last input
    reconstructs every future position. Maximum absolute coordinate difference for
    this example: **{_max_error:.2e} ft** (floating-point roundoff).
    """)
    return


@app.cell
def _(mo):
    tensor_button = mo.ui.run_button(label="Convert this example to PyTorch tensors")
    mo.vstack([mo.md("""
    ## 7. Convert an example into PyTorch tensors

    The saved arrays are plain numerical data. PyTorch will represent them as
    **tensors**—arrays used by the neural network. One example has input shape
    `[10, 11, 2]` and target shape `[H, 11, 2]`. A batch of B examples adds a first
    axis: `[B, 10, 11, 2]` and `[B, H, 11, 2]`.

    PyTorch is now installed in the project environment. This button converts the
    selected example; it does not train on it. Section 8 introduces the data loader
    and model code. Training utilities are prepared separately and are not called
    by opening this notebook or changing exploration selectors.
    """), tensor_button])
    return (tensor_button,)


@app.cell
def _(mo, tensor_button, trial_pair):
    import importlib.util as _module_util
    mo.stop(_module_util.find_spec("torch") is None,
            mo.md("PyTorch is unavailable in this interpreter. Start marimo using the project's `.venv/bin/marimo`."))
    mo.stop(not tensor_button.value, mo.md("Use the button to inspect tensor shapes; no training will run."))
    import torch as _torch
    _x = _torch.tensor(trial_pair["input_xy"], dtype=_torch.float32)
    _y = _torch.tensor(trial_pair["target_velocity"], dtype=_torch.float32)
    mo.md(f"Input tensor: `{list(_x.shape)}` · target tensor: `{list(_y.shape)}` · dtype: `{_x.dtype}` · device: `{_x.device}`. No weights were trained.")
    return


@app.cell
def _(json, mo, trial_root):
    import torch as trial_torch
    trial_model_config = json.loads((trial_root / "configs/movement_model.json").read_text())
    model_setup_button = mo.ui.run_button(label="Load training batch and inspect untrained model — no weight updates")
    mo.vstack([mo.md(f"""
    ## 8. Connect the prepared data to the model

    **Installed PyTorch:** `{trial_torch.__version__}`. Trial device: **CPU**.
    Saved model configuration: `configs/movement_model.json`.

    `saved pairs → Dataset → DataLoader → LSTM → roles → Transformer → velocity heads`

    **Dataset** (`src/data/torch_dataset.py`) loads only the requested saved
    partition and horizon, checks provenance and shapes, and holds compact float32
    inputs/targets in memory. IDs remain traceability metadata; the model receives
    only the input tensor. **DataLoader** groups examples into batches of
    {trial_model_config['batch_size']}; only training order is shuffled.

    **Model** (`src/models/movement.py`) reshapes a batch of eleven histories into
    individual sequences. One shared LSTM encodes each history into
    {trial_model_config['model']['lstm_hidden']} numbers. We join a three-value role
    indicator to each embedding, project to {trial_model_config['model']['model_dim']}
    values, then pass the eleven objects together through the Transformer.
    Separate attacker/defender/ball heads predict future vx/vy; players of the same
    role share their head. `encode()` exposes individual, interaction-aware and
    team-pooled embeddings for later use. These are **untrained embeddings** now.

    This small CPU trial uses {trial_model_config['model']['transformer_layers']}
    Transformer layers and {trial_model_config['model']['attention_heads']} attention
    heads, rather than the paper's larger setup. The role projection and standard
    PyTorch Transformer block are implementation adaptations; not a NETS reproduction.

    The button below always uses the saved **Training** partition with
    **H={trial_model_config['horizon']}**, regardless of section 4's inspection
    selectors. It builds a random model, predicts one batch, and calculates MSE.
    It uses `no_grad()` and **never calls backward or optimizer.step**.
    """), model_setup_button])
    return model_setup_button, trial_model_config, trial_torch


@app.cell
def _(mo, model_setup_button, trial_model_config, trial_root, trial_torch):
    mo.stop(not model_setup_button.value, mo.md("Press Load training batch above to inspect model dimensions. No weight updates will occur."))
    from src.data.torch_dataset import MovementDataset as _MovementDataset, make_loader as _make_loader
    from src.models.movement import MovementModel as _MovementModel
    with mo.status.spinner(title="Loading cached training pairs into tensors…"):
        _dataset = _MovementDataset(trial_root, "Training", trial_model_config["horizon"])
        _loader = _make_loader(_dataset, trial_model_config["batch_size"], trial_model_config["seed"])
        _batch = next(iter(_loader))
    with trial_torch.random.fork_rng(devices=[]):
        trial_torch.manual_seed(trial_model_config["seed"])
        _model = _MovementModel(horizon=trial_model_config["horizon"], **trial_model_config["model"])
    _model.eval()
    with trial_torch.no_grad():
        _embeddings = _model.encode(_batch["input"])
        _prediction = _model(_batch["input"])
        _loss = trial_torch.nn.functional.mse_loss(_prediction, _batch["target"]).item()
    mo.vstack([mo.ui.table([
        {"Stage": "Batch of past positions", "Shape": str(list(_batch["input"].shape))},
        {"Stage": "Individual LSTM embeddings", "Shape": str(list(_embeddings["individual"].shape))},
        {"Stage": "Interaction-aware Transformer embeddings", "Shape": str(list(_embeddings["context"].shape))},
        {"Stage": "Team-pooled representation", "Shape": str(list(_embeddings["pooled"].shape))},
        {"Stage": "Predicted future velocities", "Shape": str(list(_prediction.shape))},
        {"Stage": "Actual target velocities", "Shape": str(list(_batch["target"].shape))},
    ], selection=None), mo.md(f"""
    Loaded **{len(_dataset):,} training examples**. Model parameters:
    **{sum(p.numel() for p in _model.parameters()):,}**.
    One-batch untrained velocity MSE: **{_loss:.4f} (ft/s)²**.
    This verifies the wiring, not learned performance. Weight updates: **zero**.

    Example source IDs in this batch: `{', '.join(_batch['sample_id'][:3])}`.
    Future targets are passed to the loss calculation, never to the model.
    """)])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 9. What happens during training

    `src/training/movement.py` contains `run_epoch()` and `train_movement()`.
    A training epoch loops through batches, predicts velocities, calculates mean
    squared error, calls `loss.backward()`, clips gradients and performs an Adam
    optimizer update. Validation uses no gradients or weight updates.

    The entry point refuses to run unless `allow_weight_updates=True` is explicitly
    supplied. **No cell here calls it.** Opening this notebook never restarts
    training. Weight updates and checkpoint selection use Training/Validation only;
    the full run has a separately authorized final Testing evaluation after selection.
    Run outputs include the exact config, data
    manifest hash, epoch losses and the checkpoint with lowest validation MSE.

    An **epoch** is one pass through all training examples. The config currently
    records a five-epoch pilot, not a claim that five epochs are sufficient.
    The first pilot was completed on 22 October 2026; results appear below.
    That short pilot is preserved below. **Section 11 explains all the terms and
    code for beginners; section 12 displays the longer run and final evaluation.**
    Read **FIRST_TRAINING.md** and **PYTORCH_GUIDE.md** for the earlier setup.
    Activity classification and language alignment remain subsequent work.
    """)
    return


@app.cell
def _(json, mo, trial_root):
    _report_path = trial_root / "outputs/training/first_training_2026_10_22.json"
    mo.stop(not _report_path.exists(), mo.md("No saved first-training report is available locally."))
    _report = json.loads(_report_path.read_text())
    _results = _report["results"]
    _smoke = _report["smoke_step"]
    _initial = _results["initial_validation"]["model"]
    _best = _results["best_validation"]["model"]
    _baseline = _results["best_validation"]["constant_velocity"]
    mo.vstack([mo.md(f"""
    ## 10. Our first completed training — 22 October 2026

    This section reads a saved report; **it does not run training**.
    The single real Training-batch update changed the LSTM, Transformer and heads.
    Same-batch evaluation MSE: **{_smoke['before_eval_mse']:.4f} → {_smoke['after_eval_mse']:.4f}**.
    That diagnostic model was discarded; full training began from fresh weights.

    The full small model trained for **{_results['completed_epochs']} epochs** on
    **{_report['run']['training_samples']:,}** examples, with
    **{_report['run']['validation_samples']:,}** Validation examples.
    Best checkpoint: **epoch {_results['best_epoch']}**.
    Epoch loop plus final evaluation took **{_results['training_seconds']:.1f} seconds**
    on CPU (data loading and initial checks excluded). Testing games were not evaluated.
    """), mo.ui.table(_report["history"], selection=None),
    mo.ui.table([
        {"Validation method": name, **metrics}
        for name, metrics in [("Untrained model", _initial),
                              ("Trained model — best checkpoint", _best),
                              ("Constant last observed velocity", _baseline)]
    ], selection=None), mo.md("""
    **Lower is better.** Velocity MSE averages squared vx/vy errors in (ft/s)².
    ADE is average future position distance in feet; FDE is the distance at the
    final future step, 1.2 s after the last input. Positions are reconstructed by
    accumulating predicted velocities from the last input, with 0.12 s per step.
    All metrics average across all eleven objects and Validation examples.

    The model learned: validation error fell relative to random weights. It
    slightly beats constant velocity on velocity MSE, but **constant velocity
    still predicts positions better on ADE and FDE**. This is a first trained
    movement encoder, not evidence of superior trajectory forecasting or tactic
    recognition. Five epochs do not establish convergence; losses are still falling.
    The split remains a provisional six/two/two whole-game split.

    Saved checkpoint: `outputs/checkpoints/movement/first-training-2026-10-22/best.pt`.
    Read **FIRST_TRAINING.md** for the code, interpretation and reproduction command.
    """)])
    return


@app.cell
def _(mo, trial_root):
    mo.md((trial_root / "TRAINING_WALKTHROUGH.md").read_text())
    return


@app.cell
def _(mo):
    full_refresh = mo.ui.run_button(label="Refresh saved full-run results — does not start training")
    mo.vstack([mo.md("## 12. Full movement training and final evaluation\n\nThis section reads saved files. Refreshing never updates weights or repeats Testing evaluation."), full_refresh])
    return (full_refresh,)


@app.cell
def _(full_refresh, json, mo, trial_root):
    _refresh_requested = full_refresh.value
    _compact = trial_root / "outputs/training/full_training_2026_10_22.json"
    _run_path = trial_root / "outputs/checkpoints/movement/full-training-2026-10-22"
    if _compact.exists():
        _saved = json.loads(_compact.read_text())
        _history, _run = _saved["history"], _saved["run"]
        _result = _saved["results"]
    else:
        mo.stop(not (_run_path / "history.json").exists(), mo.md("The full run has not yet written its first epoch."))
        _history = json.loads((_run_path / "history.json").read_text())
        _run = json.loads((_run_path / "run.json").read_text())
        _result = json.loads((_run_path / "results.json").read_text()) if (_run_path / "results.json").exists() else None

    # A plot of saved numbers: no model inference or training happens here.
    _values = [r[k] for r in _history for k in ("training_velocity_mse", "validation_velocity_mse")]
    _low, _high = min(_values) * .95, max(_values) * 1.05
    _span = max(_high - _low, 1e-6)
    _lines = []
    for _key, _color in [("training_velocity_mse", "#2563eb"), ("validation_velocity_mse", "#dc2626")]:
        _points = " ".join(f"{65 + i * 660 / max(len(_history)-1, 1):.2f},{270 - (r[_key]-_low)*225/_span:.2f}" for i, r in enumerate(_history))
        _lines.append(f'<polyline points="{_points}" fill="none" stroke="{_color}" stroke-width="2"/>')
    _plot = mo.Html(f'''<svg viewBox="0 0 780 330" role="img" aria-label="Training and validation velocity error by epoch" style="width:100%;background:white;color:#111">
      <text x="65" y="22" font-size="15" fill="#111">Velocity MSE (ft/s)² — lower is better</text>
      <path d="M65 40V270H725" fill="none" stroke="#555"/>
      <text x="12" y="50" font-size="12" fill="#111">{_high:.2f}</text><text x="12" y="273" font-size="12" fill="#111">{_low:.2f}</text>
      {''.join(_lines)}
      <text x="65" y="291" font-size="12" fill="#111">Epoch 1</text><text x="640" y="291" font-size="12" fill="#111">Epoch {len(_history)}</text>
      <text x="65" y="316" font-size="13" fill="#2563eb">Blue: Training</text><text x="245" y="316" font-size="13" fill="#dc2626">Red: Validation</text></svg>''')
    _overview = mo.md(f"""
    **Data:** {_run['training_samples']:,} Training examples / {_run['validation_samples']:,}
    Validation examples; H={_run['config']['horizon']}. Each epoch uses all Training examples.
    **Completed epochs:** {len(_history)}. **Maximum allowed:** {_run['config']['epochs']}.
    **Architecture:** shared LSTM + role indicators + Transformer + future-velocity heads,
    trained jointly. **No tactic labels or language model are used.**

    The plot's horizontal axis is epoch number; its vertical axis is prediction
    error. A falling red line means improvement on separate Validation games.
    The bottom table shows exact losses, learning rates and times. See section 11
    for what these terms mean. This is the full run, separate from the five-epoch pilot.
    """)
    _panels = [_overview, _plot]
    if _result is None:
        _panels.append(mo.md("**Run is still in progress.** Use Refresh above to reread saved progress. Testing results appear only after training and checkpoint selection are finished."))
    else:
        _reason = ("Validation stopped improving enough for 15 epochs (early stopping)."
                   if _result["stopping_reason"] == "validation_early_stopping"
                   else "The predefined maximum epoch count was reached. This does not establish a validation plateau or global convergence.")
        _panels.append(mo.md(f"""
        **Run completed.** {_reason}
        **Selected checkpoint:** epoch {_result['best_epoch']} (lowest Validation velocity MSE).
        **Training updates:** {_result['optimizer_updates']:,}.
        **Elapsed epoch loop/final Validation evaluation:** {_result['training_seconds']/60:.2f} minutes
        (initial loading/checks and final Testing time are excluded).

        Testing evaluated: **{_result['testing_evaluated']}**. Testing was opened only
        after training/stopping/selection; no Testing examples updated weights.
        After seeing these results, Testing must be treated as an exposed benchmark
        in future experiments, not reused as if it had never been inspected.
        """))
        for _partition, _measurements in [("Validation", _result["best_validation"]),
                                         ("Testing", _result.get("final_testing", {}))]:
            if _measurements:
                _m, _b = _measurements["model"], _measurements["constant_velocity"]
                _panels.append(mo.md(f"""
                ### {_partition}: trained model versus baseline

                | Error — lower is better | Trained model | Baseline |
                |---|---:|---:|
                | Velocity MSE, (ft/s)² | {_m['velocity_mse']:.4f} | {_b['velocity_mse']:.4f} |
                | Average position error, feet | {_m['ade_feet']:.4f} | {_b['ade_feet']:.4f} |
                | Final position error, feet | {_m['fde_feet']:.4f} | {_b['fde_feet']:.4f} |
                """))
        _panels.append(mo.md("""
        All three metrics are errors, so lower is better. Compare the two methods
        within the same partition. The baseline repeats each object's last
        observed velocity. Metrics average across all eleven objects, not across
        independent games; these are single-run descriptive scores, not uncertainty
        intervals or evidence of tactic-classification accuracy. Read **FULL_TRAINING.md**
        for the measured interpretation and saved checkpoint location.
        """))
    _panels.append(mo.ui.table(_history, selection=None))
    mo.vstack(_panels)
    return


@app.cell
def _(json, mo, trial_root):
    _path = trial_root / "outputs/training/validation_diagnostics/report.json"
    mo.stop(not _path.exists(), mo.md("Validation diagnostics have not been saved yet."))
    validation_diagnostics = json.loads(_path.read_text())
    _panels = [mo.md("""
    ## 13. What does the trained model predict well?

    **These are Validation results for the original seed-42 checkpoint, epoch 198.**
    We have not rerun Testing. Every comparison uses the same saved examples and
    future interval. Lower errors are better. Model and baseline both use past
    positions only; the baseline repeats each object's last observed velocity.
    """)]
    for _role, _label in [("all", "All eleven objects"), ("attackers", "Five attackers"),
                          ("defenders", "Five defenders"), ("ball", "Ball")]:
        _m = validation_diagnostics["model"][_role]
        _b = validation_diagnostics["constant_velocity"][_role]
        _panels.append(mo.md(f"""
        ### {_label}

        | Error | Model | Baseline |
        |---|---:|---:|
        | Velocity MSE, (ft/s)² | {_m['velocity_mse']:.4f} | {_b['velocity_mse']:.4f} |
        | Average position error, feet | {_m['ade_feet']:.4f} | {_b['ade_feet']:.4f} |
        | Final position error, feet | {_m['fde_feet']:.4f} | {_b['fde_feet']:.4f} |
        """))
    _panels.append(mo.md("""
    The model improves all three metrics for each role group. Ball errors are
    larger than player errors; the previous all-object average hid this difference.
    The report also confirms improvements on both individual Validation games.
    Attacker-only metrics are closer to the *definition* of NETS's trajectory
    comparison, but our Validation data/split differ from its NBA test data.
    These numbers do not demonstrate that our model beats NETS.

    **Inspect actual paths below.** We selected windows at the 10th, 50th and
    90th percentiles of all-object average position error. A percentile orders
    windows by error; 50th means roughly half have lower error and half higher.
    Within each selected window we show attacker slot 0, defender slot 5 and
    the ball. This is a disclosed example-selection rule, not nine random plays
    or the distribution of every player's errors. Some individual paths can be
    worse than the baseline even when aggregate metrics improve.
    """))
    _options = {f"{int(e['quantile']*100)}th-percentile window · {role} · {e['sample_id']}": path
                for e in validation_diagnostics["examples"] for role, path in e["plots"].items()}
    diagnostic_plot = mo.ui.dropdown(_options, value=next(iter(_options)), label="Validation trajectory to inspect")
    _panels.append(diagnostic_plot)
    mo.vstack(_panels)
    return diagnostic_plot, validation_diagnostics


@app.cell
def _(diagnostic_plot, mo, trial_root):
    mo.vstack([mo.image(src=str(trial_root / diagnostic_plot.value)), mo.md("""
    **Blue:** observed past. **Black:** actual recorded future. **Green dashed:**
    model forecast. **Orange dotted:** constant-velocity forecast. The open blue
    circle is the last observation, where all forecasts start; crosses mark the
    end 1.2 seconds later. Axes are normalized court coordinates in feet, shown
    at equal x/y scale and zoomed to this object's paths. This is a tracking plot,
    not a camera image. The model never receives the black future line as input.
    """)])
    return


@app.cell
def _(mo, validation_diagnostics):
    _lesson = validation_diagnostics["encoder_lesson"]
    _history_rows = [{"Time before final input (s)": round((i-9)*.12, 2),
                      "Attacker x (feet)": round(xy[0], 4), "Attacker y (feet)": round(xy[1], 4)}
                     for i, xy in enumerate(_lesson["input_history_xy"])]
    _lstm_values = ", ".join(f"{v:.4f}" for v in _lesson["individual_embedding_first_eight"])
    _context_values = ", ".join(f"{v:.4f}" for v in _lesson["context_embedding_first_eight"])
    mo.vstack([mo.md(f"""
    ## 14. What exactly did our LSTM and Transformer produce?

    These are **actual saved outputs from our trained seed-42 model** on the
    median-error Validation example `{_lesson['sample_id']}`. They are separate
    from section 8's random-model preview. No model is trained by reading this section.

    ### Example A — LSTM: summarize one object's movement through time

    Follow attacker slot 0. Its observed x changes from about -40.60 to -42.04 feet,
    and y from -23.49 to -22.68 feet. The ten positions below, in chronological
    order, are the only information this object's shared LSTM receives. It does
    not see defenders or future positions in this step.
    """), mo.ui.table(_history_rows, selection=None, page_size=10), mo.md(f"""
    The LSTM reads one x/y pair at a time, updating an internal memory after each.
    `_, (hidden, _) = self.lstm(histories)` runs that operation; `hidden[-1]`
    keeps its final hidden state. The LSTM also maintains a separate internal cell
    memory; we use the final hidden state as the embedding and discard the cell
    memory after this independent history. The result for this attacker is **64 numbers**.
    The first eight actual values are:

    `[{_lstm_values}, …]`

    This is an **individual embedding**, a learned numerical summary, not 64
    future coordinates or 64 tactic names. We cannot label individual entries
    as "speed", "screen" or "handoff" without additional evidence.

    **Controlled illustration:** replace this attacker's entire past history with
    ten copies of its last position. The last position stays exactly the same,
    but the earlier movement disappears. Its 64-value LSTM embedding changes by
    **{_lesson['stationary_history_individual_change_norm']:.6f}** in vector distance.
    This shows that the representation depends on history, not just the endpoint.
    It does not measure tactic understanding. Both the real and artificial inputs
    were passed through the same frozen trained model in evaluation mode.

    ### Example B — Transformer: put that movement in the other players' context

    We repeat the LSTM operation for all eleven objects, yielding
    `{_lesson['individual_shape']}` = one example × eleven objects × 64 features.
    We append each object's attacker/defender/ball indicator, map 67 features to
    96, and let two Transformer layers combine information across the eleven objects:

    `context = self.transformer(self.role_projection(torch.cat([individual, roles], dim=-1)))`

    Now each object has 96 **context features**, including information combined
    from other object histories. This attacker's first eight values become:

    `[{_context_values}, …]`

    **Controlled illustration:** keep this attacker's history identical, but move
    the nearest defender (slot {_lesson['shifted_defender_slot']}) by +3 feet in y
    throughout its observed history. This is an artificial input change, not a
    second recorded play. The attacker's own LSTM embedding changes by
    **{_lesson['other_player_shift_individual_change_norm']:.6f}**—zero, because its
    input did not change. Its Transformer embedding changes by
    **{_lesson['other_player_shift_context_change_norm']:.6f}**, and its predicted
    velocity sequence changes by **{_lesson['other_player_shift_forecast_change_norm']:.6f}**.

    Here "change" is Euclidean vector distance (a norm), not a percentage or
    accuracy score. The context-feature distance has no court-distance unit;
    the forecast distance combines velocity components. The values have different
    dimensions, so their magnitudes are not directly comparable.
    The result demonstrates cross-object dependence through our trained Transformer;
    it does not identify a specific attention head as a defender tracker, prove
    a causal basketball relationship, or establish improved tactical reasoning.

    ### What we have at this point

    | Produced by the trained model | Shape for one example | Purpose |
    |---|---|---|
    | Individual LSTM embeddings | `[1,11,64]` | Summarize each object's observed history |
    | Transformer context embeddings | `[1,11,96]` | Represent each object together with the scene |
    | Team-pooled embedding | `[1,288]` | Sum attackers, sum defenders, append ball features |
    | Predicted future velocities | `[1,10,11,2]` | Provide the movement-prediction training task |

    Attention heads inside the Transformer combine object information; prediction
    heads are the final networks that output velocities. They are different uses
    of the word "head".

    We trained these weights **together** by penalizing errors in future velocities.
    Heads turn context features into ten vx/vy predictions per object. The
    288-value pooled vector is available for later work, but it is not itself
    a sentence or a tactic label. A projector would be a trainable mapping into
    a language model's input space; alignment would train that connection using
    paired movement/language information. We have not yet trained a projector to an LLM,
    aligned numerical features with language, or trained an activity classifier
    at this movement-pretraining stage. Section 17 below now adds a separate
    diagnostic classifier on fixed features.
    The next design decision is whether language alignment uses the eleven object
    embeddings, the pooled group embedding, or another representation. It is
    not automatically solved by having the right number of vector dimensions.
    """)])
    return


@app.cell
def _(mo):
    followup_refresh = mo.ui.run_button(label="Refresh Validation follow-up results — no training")
    mo.vstack([mo.md("## 15. Seed repeats and the longer Validation-only run"), followup_refresh])
    return (followup_refresh,)


@app.cell
def _(followup_refresh, json, mo, trial_root):
    _refresh_requested = followup_refresh.value
    _path = trial_root / "outputs/training/validation_followup.json"
    if not _path.exists():
        _progress = []
        for _label, _name in [("Seed 7", "validation-seed-7-2026-10-22"),
                               ("Seed 123", "validation-seed-123-2026-10-22"),
                               ("Longer seed 42", "validation-extension-seed-42-2026-10-22")]:
            _folder = trial_root / "outputs/checkpoints/movement" / _name
            try:
                _history = json.loads((_folder / "history.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                _history = []
            _progress.append({"Run": _label, "Epoch": _history[-1]["epoch"] if _history else "Not yet saved",
                              "Best MSE": round(min(r["validation_velocity_mse"] for r in _history), 4) if _history else "—",
                              "State": "Complete" if (_folder / "results.json").exists() else "In progress / queued"})
        mo.stop(True, mo.vstack([mo.md("Follow-up training is underway. Refresh rereads saved progress only; it never starts training or repeats Testing. The final three-seed summary will replace this progress table when all runs finish."),
                                mo.ui.table(_progress, selection=None)]))
    _summary = json.loads(_path.read_text())
    _panels = [mo.md(_summary["notebook_explanation"]), mo.ui.table(_summary["seed_rows"], selection=None),
               mo.image(src=str(trial_root / _summary["seed_curve"])),
               mo.md(_summary["extension_explanation"]), mo.ui.table(_summary["extension_rows"], selection=None),
               mo.image(src=str(trial_root / _summary["extension_curve"]))]
    mo.vstack(_panels)
    return


@app.cell
def _(json, mo, trial_root):
    _encoder_manifest_path = trial_root / "outputs/training/frozen_encoder_manifest.json"
    mo.stop(not _encoder_manifest_path.exists(), mo.md("The frozen encoder has not been exported yet."))
    _encoder_receipt = json.loads(_encoder_manifest_path.read_text())
    mo.vstack([
        mo.md("## 16. Our saved frozen encoder — epoch 277\n\nThis section reads documentation and the saved export receipt. It does not train, export again, or evaluate Testing."),
        mo.md((trial_root / "FROZEN_ENCODER.md").read_text()),
        mo.md(f"**Saved artifact verified:** epoch {_encoder_receipt['selected_epoch']}; "
              f"{_encoder_receipt['parameter_count']:,} frozen parameters. "
              f"Exact source-feature match: {_encoder_receipt['verification']['outputs_identical_to_source']}.\n\n"
              f"Artifact SHA-256: `{_encoder_receipt['artifact_sha256']}`")
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _probe_path = trial_root / "outputs/training/embedding_probe_v2/report.json"
    mo.stop(not _probe_path.exists(), mo.md("The embedding probe has not completed yet."))
    probe_report = json.loads(_probe_path.read_text())
    _names = {"trained": "Trained epoch-277 embeddings", "geometry": "Simple coordinate features",
              "random_42": "Untrained encoder — seed 42", "random_7": "Untrained encoder — seed 7",
              "random_123": "Untrained encoder — seed 123", "shuffled_42": "Shuffled Training labels — seed 42",
              "shuffled_7": "Shuffled Training labels — seed 7", "shuffled_123": "Shuffled Training labels — seed 123",
              "majority": "Always predict pick"}
    _rows = [{"Features / control": _label,
              "Balanced accuracy (%)": round(100 * probe_report["results"][_key]["validation"]["balanced_accuracy"], 1),
              "Macro F1 (%)": round(100 * probe_report["results"][_key]["validation"]["macro_f1"], 1)}
             for _key, _label in _names.items()]
    _game_rows = [{"Validation game": _g,
                   "Trained embedding balanced accuracy (%)": round(100 * _v["balanced_accuracy"], 1),
                   "Coordinate features balanced accuracy (%)": round(100 * probe_report["results"]["geometry"]["by_game"][_g]["balanced_accuracy"], 1)}
                  for _g, _v in probe_report["results"]["trained"]["by_game"].items()]
    mo.vstack([
        mo.md("""## 17. Do our embeddings contain useful activity information?

        **We built and ran a small pick-versus-handoff classifier on frozen features.**
        This is called a **linear probe**: it learns weighted sums of the features
        to predict the class. Only that small classifier changes; our saved
        movement encoder stays fixed. The runs use 565 labeled Training events
        and 184 Validation events, with one selected event per possession.
        No Testing games are evaluated here. Opening this section never trains.

        **Final finding:** trained pooled embeddings score 70.3% balanced accuracy,
        within the untrained encoders' 70.2–73.3% range. Simple coordinate features
        score 78.8%. These data carry label information, but we have not demonstrated
        a tactic-classification benefit from movement pretraining.

        **Balanced accuracy** averages how often we correctly recognize each class,
        giving picks and handoffs equal importance. Always guessing pick scores
        73.4% ordinary accuracy but only 50% balanced accuracy. **Macro F1** averages
        each class's F1, which combines precision (how trustworthy its predictions
        are) and recall (how many real examples of that class it finds).
        """),
        mo.ui.table(_rows, selection=None),
        mo.md("""### What mistakes does the trained-embedding classifier make?

        | Actual class | Predicted pick | Predicted handoff |
        |---|---:|---:|
        | Pick | 110 | 25 |
        | Handoff | 20 | 29 |

        It recognizes 29 of 49 handoffs. Twenty are missed, while 25 picks are
        incorrectly called handoffs. Training balanced accuracy is 94.7%, compared
        with 70.3% on Validation: fitting known examples is easier than generalizing.
        The Validation-game breakdown below also shows substantial variation.
        """),
        mo.ui.table(_game_rows, selection=None),
        mo.md("""### What does this say about data quality?

        The selected coordinates are complete and finite; all ten players satisfy
        the attacking-half rule, and ball coordinates exist. We excluded saved
        combined/cross-family windows. Coordinate features predict the labels,
        suggesting useful information is present. This does not independently
        verify the provider's annotations or prove the embeddings understand tactics.

        Our current representation and short observation interval deserve further
        investigation. Team-sum pooling may lose local interaction details, but
        this result alone does not establish the cause. We should keep this honest
        baseline before deciding whether to alter the representation or try language.
        """),
        mo.accordion({"Read the full beginner explanation, extraction rules, code flow and controls":
                      mo.md((trial_root / "EMBEDDING_PROBE.md").read_text())})
    ])
    return (probe_report,)


@app.cell
def _(mo, probe_report):
    _inspection_options = {f"Game {_e['query']['game_id']} · {_e['query']['kind']} · event {_e['query']['event_id']}": _e["plot"]
                           for _e in probe_report["inspection_examples"]}
    probe_inspection_selector = mo.ui.dropdown(_inspection_options, value=next(iter(_inspection_options)),
                                               label="Validation scene to inspect")
    mo.vstack([mo.md("""## 18. Inspect similar embeddings through their actual trajectories

    Pick a scene below. The left plot is the Validation query; the next three
    are its nearest Training neighbors. Top row: trained embeddings. Bottom row:
    untrained seed-42 embeddings. These four query scenes were selected by event
    time, not by whether their results looked good.

    **Blue:** attackers. **Red:** defenders. **Black:** ball. A circle marks the
    first position and a cross the last. All paths contain ten observed positions
    spanning 1.08 seconds. These are observed paths, not predicted futures.

    Look for similar court arrangements and movement, then check whether event
    labels also match. Similar embeddings may reflect similar locations without
    distinguishing the local interaction that separates a pick and a handoff.
    Changing this selector reads saved figures; it never runs training.
    """), probe_inspection_selector])
    return (probe_inspection_selector,)


@app.cell
def _(mo, probe_inspection_selector, trial_root):
    mo.image(src=str(trial_root / "outputs/training/embedding_probe_v2" / probe_inspection_selector.value))
    return


@app.cell
def _(mo):
    mo.md("""
    ## 19. Research progress log — what we did and what it means

    **Updated 22 October 2026.** Our research idea and methodology are still
    evolving. This section records our current interpretation; it does not
    start training, repeat evaluation or implement the next stage.

    ### Work completed

    | Step | What we did | Why we did it |
    |---|---|---|
    | Data preparation | Imported ten basketball games; selected complete, stable-player windows; normalized attack direction; separated whole games into Training, Validation and Testing | Give the model consistent coordinates and prevent shared games between partitions |
    | Movement training | Jointly trained an LSTM, Transformer and velocity-prediction heads on 9,324 Training examples | Learn features useful for predicting future movement without using tactic labels |
    | Validation checks | Inspected player/ball errors and predicted paths; repeated the 200-epoch protocol with three seeds | Check forecasting behavior and repeatability on our split |
    | Longer run | Continued seed 42 with a disclosed legacy warm restart; selected epoch 277 by lowest Validation velocity MSE | Keep our best observed forecasting checkpoint |
    | Frozen export | Saved the LSTM, role projection and Transformer; verified identical features after loading | Preserve the learned encoder for subsequent experiments |
    | Representation inspection | Retrieved Training neighbors for Validation embeddings and visualized observed paths | See what similar embeddings correspond to on the court |
    | Diagnostic classification | Trained small classifiers on fixed features, with untrained, coordinate and shuffled-label controls | Test whether picks and handoffs are already distinguishable from our representation |

    The original run evaluated Testing once. The seed repeats, longer run,
    encoder export and probe did not evaluate Testing again. Original Testing
    scores belong to epoch 198, not the saved epoch-277 encoder. The probe used
    565 Training tactic labels and 184 Validation labels; that supervision is
    recorded and must be counted in later research reporting.

    ### Two abilities that must be distinguished

    **Movement prediction:** our selected model beats the constant-velocity
    baseline, which assumes objects keep their latest speed and direction.

    | Epoch-277 Validation measure | Our model | Constant velocity |
    |---|---:|---:|
    | Average position error across the future (ADE) | 1.131 feet | 1.666 feet |
    | Position error after 1.2 seconds (FDE) | 2.510 feet | 3.795 feet |

    These improvements support the claim that the encoder captures information
    useful for forecasting movement. The full forecasting model uses each
    object's Transformer features; the later team-sum pooled vector is a separate
    way of combining those features. Forecasting success does not establish
    that pooling preserves every detail or that tactics are easy to read from it.

    **Activity recognition:** the frozen pooled-feature probe achieved 70.3%
    balanced accuracy, compared with 70.2–73.3% for untrained encoders and 78.8%
    for calculated coordinate features. We therefore did not demonstrate a
    classification advantage from movement pretraining in this particular test.
    That does not erase the forecasting result or establish that pretraining
    cannot help a different downstream training procedure.

    ### Why this is not the same experiment as NETS

    Our probe keeps the encoder fixed and trains only a small linear classifier.
    NETS transfers movement-pretrained weights and then **fine-tunes the model
    using activity labels**: the encoder can change to distinguish activities.
    Its reported downstream improvement concerns that training procedure.

    NETS section 7 also describes indistinct activity clusters after movement
    pretraining alone, with clearer separation after classification fine-tuning.
    It does not establish that a frozen forecasting encoder must already make
    picks and handoffs linearly separable. Dataset, model, label and metric
    differences also prevent a direct comparison of our classification scores.
    See [NETS sections 6–7 and Figure 6](https://arxiv.org/pdf/2209.00451).

    We have not tested pretrained-versus-random **encoder fine-tuning** for
    classification. That is an optional additional experiment, not a prerequisite
    for investigating our language-informed research idea. The probe's negative
    transfer finding should remain in the record; it is not a reason to claim
    the data are unusable or to keep tuning until we obtain a favorable result.

    ### Current supported research statement

    > Movement pretraining produced representations that support short-term
    > trajectory prediction beyond a constant-velocity baseline. A frozen-feature
    > probe found activity-related information, but did not demonstrate a
    > classification advantage over untrained encoder features.

    "Captures movement information" means information useful for that measured
    task. It does not mean every trajectory detail is preserved, each embedding
    number has a named basketball meaning, or activity recognition has succeeded.

    ### Proposed next stage: connecting movement to language

    **We have sufficient evidence to try language alignment as an exploratory
    experiment. Reproducing NETS or demonstrating classification transfer first
    is not required.** Alignment remains proposed; this notebook section does
    not implement or start it.

    Our proposed flow is:

    `observed positions → frozen movement encoder → trainable projector → frozen language model`

    A **projector** is a small learned mapping from movement features into vectors
    the language model can use. We would pair observed trajectories with factual
    descriptions calculated from those same observed coordinates, excluding future
    positions and tactic-label metadata. For example: "The distance between
    attacker A and attacker B decreases during this window."

    The proposed alignment task trains that connector to help the language model
    predict the paired descriptions, initially keeping both existing models fixed.
    The choice of pooled versus object-level features, description rules, language
    model and hardware remains open. Alignment has **not** been implemented or run.

    Later we must compare activity recognition with and without language under
    matched label budgets and evaluation conditions. Accurate descriptions or a
    lower alignment loss alone would not prove improved label efficiency.
    Our next discussion can focus on a few factual trajectory–description examples
    before choosing the alignment setup. No further NETS reproduction or
    classification training has been scheduled by this progress log.
    """)
    return


@app.cell
def _(file_hash, json, load_pair, mo, pair_manifest, trial_root):
    import torch as _alignment_torch
    from src.models.frozen_encoder import load_frozen_encoder as _load_alignment_encoder

    # A fixed Training example, independent of the earlier browsing controls.
    # Selection uses no event label, participant annotation or prediction score.
    _index = next(_s for _s in pair_manifest["samples"]
                  if _s["partition"] == "Training" and _s["horizon"] == 10)
    _record = load_pair(trial_root, _index)
    _xy = _alignment_torch.tensor(_record["input_xy"], dtype=_alignment_torch.float32)
    _receipt = json.loads((trial_root / "outputs/training/frozen_encoder_manifest.json").read_text())
    _encoder_path = trial_root / _receipt["artifact_path"]
    if file_hash(_encoder_path) != _receipt["artifact_sha256"]:
        raise ValueError("Saved encoder differs from its recorded export")
    if file_hash(trial_root / "data/processed/nets_movement_v1/manifest.json") != _receipt["pair_manifest_sha256"]:
        raise ValueError("Movement manifest differs from the saved encoder's source")
    _encoder = _load_alignment_encoder(_encoder_path)
    # Inference only: no optimizer, backward call, target velocities or weight update.
    _features = _encoder(_xy.unsqueeze(0))["context"][0]
    _names = [f"A{_i+1}" for _i in range(5)] + [f"D{_i+1}" for _i in range(5)] + ["Ball"]
    _dt, _span = .12, 9 * .12
    _displacement = _xy[-1] - _xy[0]
    _path_length = (_xy[1:] - _xy[:-1]).norm(dim=-1).sum(0)
    _roles = ["attacker"] * 5 + ["defender"] * 5 + ["ball"]
    _movement_questions, _movement_rows = [], []
    for _i, _name in enumerate(_names):
        _evidence = {"start_xy_feet": _xy[0,_i].tolist(), "end_xy_feet": _xy[-1,_i].tolist(),
                     "net_dx_feet": _displacement[_i,0].item(), "net_dy_feet": _displacement[_i,1].item(),
                     "path_length_feet": _path_length[_i].item(),
                     "average_path_speed_ft_s": (_path_length[_i]/_span).item(), "duration_seconds": _span}
        _answer = (f"Over {_span:.2f} seconds, {_name} moved from "
                   f"({_xy[0,_i,0].item():.2f}, {_xy[0,_i,1].item():.2f}) to "
                   f"({_xy[-1,_i,0].item():.2f}, {_xy[-1,_i,1].item():.2f}) feet. "
                   f"Its net x change was {_displacement[_i,0].item():+.2f} feet and net y change was "
                   f"{_displacement[_i,1].item():+.2f} feet. Its sampled path length was "
                   f"{_path_length[_i].item():.2f} feet and average path speed was "
                   f"{(_path_length[_i]/_span).item():.2f} feet per second.")
        _movement_questions.append({"kind": "object_movement", "objects": [_name],
            "question": f"Describe {_name}'s observed movement and average path speed.",
            "answer": _answer, "evidence": _evidence})
        _movement_rows.append({"Object": _name, "Role": _roles[_i],
            "Start x/y (ft)": f"{_xy[0,_i,0].item():.2f}, {_xy[0,_i,1].item():.2f}",
            "End x/y (ft)": f"{_xy[-1,_i,0].item():.2f}, {_xy[-1,_i,1].item():.2f}",
            "Net dx (ft)": round(_evidence["net_dx_feet"], 2),
            "Net dy (ft)": round(_evidence["net_dy_feet"], 2),
            "Path (ft)": round(_evidence["path_length_feet"], 2),
            "Average path speed (ft/s)": round(_evidence["average_path_speed_ft_s"], 2)})

    # All unordered pairs, including every player's relationship with the ball.
    # Names always refer to the same slots in xy and the context matrix.
    _relationship_questions, _relationship_rows = [], []
    for _i in range(11):
        for _j in range(_i + 1, 11):
            _distance = (_xy[:,_i] - _xy[:,_j]).norm(dim=-1)
            _family = ("player–ball" if _j == 10 else "attacker–defender" if _i < 5 <= _j
                       else "attacker–attacker" if _j < 5 else "defender–defender")
            _answer = (f"The planar separation between {_names[_i]} and {_names[_j]} was "
                       f"{_distance[0].item():.2f} feet at 0.00 seconds, {_distance[4].item():.2f} feet "
                       f"at 0.48 seconds, and {_distance[-1].item():.2f} feet at {_span:.2f} seconds. "
                       f"The net change was {(_distance[-1]-_distance[0]).item():+.2f} feet. "
                       f"Across the ten sampled positions, separation ranged from "
                       f"{_distance.min().item():.2f} to {_distance.max().item():.2f} feet.")
            _question = f"How did the separation between {_names[_i]} and {_names[_j]} change during the observed window?"
            _relationship_questions.append({"kind": "pair_relationship", "family": _family,
                "objects": [_names[_i],_names[_j]], "question": _question, "answer": _answer,
                "evidence": {"times_seconds": [round(_t*_dt,2) for _t in range(10)],
                    "sampled_distances_feet": _distance.tolist(),
                    "net_change_feet": (_distance[-1]-_distance[0]).item(),
                    "sampled_min_feet": _distance.min().item(), "sampled_max_feet": _distance.max().item()}})
            _relationship_rows.append({"Objects": f"{_names[_i]} ↔ {_names[_j]}", "Family": _family,
                "Start (ft)": round(_distance[0].item(),2), "At 0.48 s (ft)": round(_distance[4].item(),2),
                "End (ft)": round(_distance[-1].item(),2),
                "Net change (ft)": round((_distance[-1]-_distance[0]).item(),2)})

    _summary_lines = [f"Observed duration: {_span:.2f} seconds; attack is normalized toward negative x."]
    for _i, _name in enumerate(_names):
        _summary_lines.append(f"{_name} ({_roles[_i]}): net displacement "
            f"({_displacement[_i,0].item():+.2f}, {_displacement[_i,1].item():+.2f}) feet, "
            f"sampled path {_path_length[_i].item():.2f} feet, average path speed "
            f"{(_path_length[_i]/_span).item():.2f} feet per second.")
    _ball_to_players = (_xy[:,:10] - _xy[:,10:11]).norm(dim=-1)
    _nearest_start = int(_ball_to_players[0].argmin())
    _nearest_end = int(_ball_to_players[-1].argmin())
    _summary_lines.append(f"The nearest player to the ball at the first observation was {_names[_nearest_start]} "
        f"({_ball_to_players[0,_nearest_start].item():.2f} feet); at the final observation it was "
        f"{_names[_nearest_end]} ({_ball_to_players[-1,_nearest_end].item():.2f} feet). "
        "These distances do not establish possession.")
    _summary_question = {"kind": "whole_scene", "objects": _names,
        "question": "Summarize the observed movements of A1–A5, D1–D5 and the ball, including the ball's nearest player at the start and end.",
        "answer": "\n".join(_summary_lines),
        "evidence": {"object_movement_evidence": {_q["objects"][0]:_q["evidence"] for _q in _movement_questions},
                     "nearest_player_to_ball_start": _names[_nearest_start],
                     "nearest_player_to_ball_end": _names[_nearest_end],
                     "sampled_ball_to_player_distances_feet": _ball_to_players.tolist()}}
    _questions = _movement_questions + _relationship_questions + [_summary_question]
    alignment_example = {
        "status": "Complete single-scene proposal; no projector or language model trained",
        "source": {"sample_id": _index["sample_id"], "game_id": _index["game_id"], "partition": "Training",
                   "period": _index["period"], "first_observed_frame": _index["start_frame"],
                   "last_observed_frame": _index["last_input_frame"],
                   "selection": "First saved Training H10 history; no tactic-label-based selection"},
        "encoder_epoch": _receipt["selected_epoch"], "encoder_sha256": _receipt["artifact_sha256"],
        "input_shape": list(_xy.shape), "context_shape": list(_features.shape),
        "sample_interval_seconds": _dt, "first_to_last_span_seconds": _span,
        "object_names": _names, "observed_xy_feet": _xy.tolist(), "context_embeddings": _features.tolist(),
        "input_binding": [{"object_name":_name, "role":_roles[_i], "context_row":_i,
                           "input_coordinate_slot":_i} for _i,_name in enumerate(_names)],
        "qa_counts": {"object_movement":11, "pair_relationship":55, "whole_scene":1, "total":67},
        "qa_pairs": _questions,
        "training_note": "Each QA uses the same full identified eleven-vector scene plus its question. Answer is the target. Measurements are audit evidence, not prompt hints. 67 QA examples share one movement and are not independent scenes."
    }
    _embedding_rows = [{"Object / proposed marker": _name, "Role": _roles[_i], "Matrix row (zero-based)":_i,
                        "Vector length":96, "First six actual context features":
                        ", ".join(f"{_v:.4f}" for _v in _features[_i,:6].tolist()) + ", …"}
                       for _i,_name in enumerate(_names)]
    _coordinate_rows = [{"Object":_name, "Role":_roles[_i], "Time (s)":round(_t*_dt,2),
                         "Raw frame":_index["start_frame"]+3*_t,
                         "x (ft)":round(_xy[_t,_i,0].item(),3), "y (ft)":round(_xy[_t,_i,1].item(),3)}
                        for _i,_name in enumerate(_names) for _t in range(10)]
    _prefix = "\n".join(f"{_name}: [projector(context[{_i}]), a vector with the LLM input dimension]"
                          for _i,_name in enumerate(_names))
    _panels = [mo.md(f"""## 20. A complete scene: A1–A5, D1–D5 and the ball

    **Real observed data and real frozen embeddings; proposed text targets calculated
    from coordinates. These answers are not language-model predictions.**

    **Source:** `{_index['sample_id']}`, Training game {_index['game_id']}, period
    {_index['period']}, observed frames {_index['start_frame']}–{_index['last_input_frame']}.
    Ten samples at 0.12-second spacing span **1.08 seconds first to last**. Selection
    uses no tactic labels. Only `input_xy` contributes to features and targets;
    future positions/velocities and earlier notebook browsing choices are not used.
    The frozen encoder performs inference only; no training occurs.

    ### A. All eleven objects in the same observation window

    A1–A5 = five attackers; D1–D5 = five defenders; Ball = ball. Names refer to
    fixed slots throughout this window. They do not designate the same person
    across different windows. Original player IDs are not numerical model inputs.
    Coordinates and distances below are in feet, with attack toward negative x.
    All eleven objects use exactly the same ten timestamps.
    """), mo.ui.table(_movement_rows,selection=None,page_size=11),
        mo.accordion({"All 110 observed object/time positions (11 objects × 10 times)":
                       mo.ui.table(_coordinate_rows,selection=None,page_size=20)}),
        mo.md("""### B. One named embedding per object — all eleven are model inputs

        `[1,10,11,2] positions → frozen LSTM + Transformer → [1,11,96] context features`

        Row 0 corresponds to A1, row 1 to A2, through row 10 for Ball. Each vector
        summarizes that object's history with scene context, not just its endpoint.
        This is the actual eleven-vector output; the six-value previews below are
        readable excerpts. All 96 values per object are in the complete record.
        These are learned, unitless features, not coordinates or named words.
        """), mo.ui.table(_embedding_rows,selection=None,page_size=11),
        mo.md("""### C. How the full scene would enter the language model

        A shared trainable projector would map **every** object vector from 96
        features to the language model's input dimension. Explicit text markers
        bind A1, A2, …, D5 and Ball to the corresponding projected vectors. The
        proposed order below is identical for every question about this window:
        """), mo.md("```text\n"+_prefix+"\nQuestion: [one question about this scene]\n```"),
        mo.md("""These placeholders stand for continuous numerical vectors inserted
        into the model's input embeddings; we would not print the vector numbers
        as text. Markers such as A1 are text tokens, so eleven object vectors do
        not mean the entire prompt has only eleven tokens. No projector or language
        model is instantiated here; this is the proposed interface.

        **Even a question about A3 receives the complete eleven-object prefix.**
        A whole-scene question uses that same prefix and asks about everyone.
        Targets and audit measurements are kept outside the input question.

        ### D. Eleven individual movement question–answer pairs

        The same calculation is applied to every attacker, every defender and the
        ball. Each row below is an actual proposed QA record, not an A1-only rule.
        """), mo.ui.table([{"Object":_q["objects"][0],"Question":_q["question"],"Target answer":_q["answer"]}
                            for _q in _movement_questions],selection=None,page_size=11),
        mo.md("""### E. Relationships across the whole scene

        Eleven objects have `11 × 10 / 2 = 55` unique unordered pairs:
        **10 attacker–attacker, 10 defender–defender, 25 attacker–defender and
        10 player–ball pairs.** We calculate all of them, without using event
        participants or guessing who is screening or defending whom. Positive net
        change means farther apart at the end; negative means closer. It does
        not assert a monotonic change between endpoints.
        """), mo.ui.table(_relationship_rows,selection=None,page_size=15),
        mo.accordion({"All 55 relationship questions and target answers":
            mo.ui.table([{"Objects":" ↔ ".join(_q["objects"]),"Family":_q["family"],
                          "Question":_q["question"],"Target answer":_q["answer"]}
                         for _q in _relationship_questions],selection=None,page_size=10)}),
        mo.md("""### F. One target describing all eleven objects together

        An alternative to a focused question is a **whole-scene question**. The
        target below explicitly covers A1–A5, D1–D5 and Ball, using the same scene
        embeddings. This is a complete factual target for inspection, not our
        final choice of caption length or a generated tactical interpretation.
        """), mo.md("**Question:** "+_summary_question["question"]),
        mo.md("**Target answer:**\n\n"+"\n\n".join(_summary_lines)),
        mo.md("""### G. What one saved scene–text record contains

        **One scene, eleven vectors, 67 proposed question–answer records**:
        11 movement questions + 55 relationship questions + 1 whole-scene question.
        All records reference the same observed window and named vector layout.
        They are multiple learning tasks about one movement, not 67 independent
        scenes. We would keep all derived questions in their source game's split.

        This exhaustive expansion demonstrates coverage. It does not commit us
        to training on all 67 questions per window: relationship questions could
        dominate, so future sampling should balance object and question families.
        There is no alignment collection or training run yet. Exact numerical
        recovery from the frozen features is also not established by these targets.

        ### H. Calculations and limits

        `context = encoder(input_xy.unsqueeze(0))["context"][0]` obtains all eleven
        96-value vectors; `unsqueeze(0)` adds the one-example batch dimension.
        Python loops apply the same formulas to every object and every pair:

        - Net displacement = final observed position − first observed position.
        - Sampled path length = sum of consecutive observed position distances.
        - Average path speed = sampled path length / 1.08 seconds.
        - Pair distance = square root of `(x_i-x_j)² + (y_i-y_j)²` at each sample.
        - Nearest player to the ball = minimum planar player–ball distance at that timestamp.

        These are planar x/y calculations. Sampled path length is not a measurement
        of unobserved motion between samples. Speed is calculated from the observed
        positions, not copied from provider speed. Distance bounds apply only to
        sampled positions. Nearest players are not inferred ball holders or assigned
        defenders; tied minima use the first slot. No tactic label or intention is
        inferred. Rounded values are for display, not a claim of tracking accuracy.
        No "near" or "stationary" thresholds have been introduced.

        Full evidence below lets us audit every answer. The code performs frozen
        inference and elementary calculations only: no optimizer, `backward()`,
        weight update, future-target use, LLM call or Testing evaluation.
        """), mo.accordion({"Complete record: all coordinates, all 11 × 96 features, slot bindings, all 67 QA pairs and evidence":
                             mo.json(alignment_example)})]
    mo.vstack(_panels)
    return (alignment_example,)


@app.cell
def _(alignment_example, json, mo, trial_root):
    import math as _training_math
    from transformers import AutoTokenizer as _TrainingTokenizer

    _language_config = json.loads((trial_root / "configs/language_model.json").read_text())
    _snapshot = trial_root / _language_config["local_snapshot"]
    _tokenizer = _TrainingTokenizer.from_pretrained(_snapshot, local_files_only=True, trust_remote_code=False)
    _model_config = json.loads((_snapshot / "config.json").read_text())
    _dimension = _model_config["hidden_size"]
    _xy = alignment_example["observed_xy_feet"]
    _names = alignment_example["object_names"]
    _source = alignment_example["source"]
    _tolerance = .5  # Draft endpoint-distance wording tolerance; not calibrated/finalized.
    _delta_x = _xy[-1][0][0] - _xy[0][0][0]
    _delta_y = _xy[-1][0][1] - _xy[0][0][1]
    _length = sum(_training_math.dist(_xy[t][0], _xy[t-1][0]) for t in range(1,10))
    _dominance = 1.5  # Draft criterion for "mainly" in the individual example.
    if _delta_x < -_tolerance and abs(_delta_x) >= _dominance * abs(_delta_y):
        _movement_answer = f"A1 moved mainly toward the attacking end, traveling about {round(_length)} feet."
    else:
        _movement_answer = f"A1's net displacement was ({_delta_x:.1f}, {_delta_y:.1f}) feet, with a sampled path of about {round(_length)} feet."
    _draft_records = [{"kind": "individual_movement", "objects": ["A1"],
        "question": "Describe A1's main movement direction and approximate distance traveled.",
        "target_text": _movement_answer,
        "evidence": {"net_dx_feet":_delta_x,"net_dy_feet":_delta_y,"sampled_path_feet":_length,
                     "average_path_speed_ft_s":_length/1.08},
        "rule": "For this draft, call negative-x movement mainly toward the attacking end when dx < -0.5 ft and |dx| ≥ 1.5 × |dy|. Round sampled path length to the nearest whole foot. This is direction along the court, not distance to the hoop."}]
    _distance_calculation_rows = []
    for _other in [5,10]:  # D1 and Ball: anonymous fixed slots, not annotated event participants.
        _distance = [_training_math.dist(_frame[0], _frame[_other]) for _frame in _xy]
        _change = _distance[-1] - _distance[0]
        _subject = "A1 and D1" if _other == 5 else "A1 and the ball"
        if _change > _tolerance:
            _relationship_answer = f"{_subject} were farther apart at the end of the window than at the start."
            _decision = "farther apart at the end"
        elif _change < -_tolerance:
            _relationship_answer = f"{_subject} were closer at the end of the window than at the start."
            _decision = "closer at the end"
        else:
            _relationship_answer = f"The separation between {_subject} was roughly unchanged from start to end."
            _decision = "roughly unchanged from start to end"
        _draft_records.append({"kind":"relationship","objects":["A1",_names[_other]],
            "question":f"How did the separation between A1 and {_names[_other]} change from the start to the end of the observed window?",
            "target_text":_relationship_answer,
            "evidence":{"times_seconds":[round(t*.12,2) for t in range(10)],
                        "sampled_separation_feet":_distance,"net_change_feet":_change,
                        "draft_tolerance_feet":_tolerance,"decision":_decision},
            "rule":"Compare final minus initial planar separation: above +0.5 ft → farther apart at the end; below -0.5 ft → closer at the end; otherwise roughly unchanged from start to end. This rule does not assert monotonic behavior."})
        for _t in range(10):
            _distance_calculation_rows.append({"Pair":f"A1 ↔ {_names[_other]}","Time (s)":round(_t*.12,2),
                "A1 x (ft)":round(_xy[_t][0][0],3),"A1 y (ft)":round(_xy[_t][0][1],3),
                "Other x (ft)":round(_xy[_t][_other][0],3),"Other y (ft)":round(_xy[_t][_other][1],3),
                "Calculated distance (ft)":round(_distance[_t],3)})
    for _r in _draft_records:
        _r["scene_reference"] = _source["sample_id"]
        _r["partition"] = "Training"
        _r["context_reference"] = "alignment_example.context_embeddings (all eleven rows)"
        _r["draft_not_approved_training_policy"] = True

    # Work through the familiar A1–Ball record using the real local tokenizer only.
    # No LLM weights or projector are loaded and no embeddings are projected here.
    _selected = _draft_records[2]
    _system = "Describe only the observed movement facts requested. A1 through A5 are attackers; D1 through D5 are defenders; Ball denotes the ball. Names identify objects within this window."
    _markers = [f"[[MOVEMENT_SLOT_{i}]]" for i in range(11)]
    _scene_text = "\n".join(f"{n}: {m}" for n,m in zip(_names,_markers))
    _prompt = _tokenizer.apply_chat_template(
        [{"role":"system","content":_system},
         {"role":"user","content":_scene_text+"\nQuestion: "+_selected["question"]}],
        tokenize=False,add_generation_prompt=True,enable_thinking=False)
    _remainder, _token_rows, _positions = _prompt, [], []
    for _i,_marker in enumerate(_markers):
        _before,_remainder = _remainder.split(_marker,1)
        for _id in _tokenizer(_before,add_special_tokens=False)["input_ids"]:
            _token_rows.append({"Input position":len(_token_rows),"Input kind":"Text prefix",
                "Input content":repr(_tokenizer.decode([_id])),"Text token ID":_id,"Loss label":-100})
        _positions.append(len(_token_rows))
        _token_rows.append({"Input position":len(_token_rows),"Input kind":"Movement vector",
            "Input content":f"projector(context[{_i}]) = {_names[_i]} vector, length {_dimension}",
            "Text token ID":None,"Loss label":-100})
    for _id in _tokenizer(_remainder,add_special_tokens=False)["input_ids"]:
        _token_rows.append({"Input position":len(_token_rows),"Input kind":"Text prefix",
            "Input content":repr(_tokenizer.decode([_id])),"Text token ID":_id,"Loss label":-100})
    _prefix_length = len(_token_rows)
    _answer_ids = _tokenizer(_selected["target_text"],add_special_tokens=False)["input_ids"] + [_tokenizer.eos_token_id]
    for _id in _answer_ids:
        _token_rows.append({"Input position":len(_token_rows),"Input kind":"Target answer / EOS",
            "Input content":repr(_tokenizer.decode([_id])),"Text token ID":_id,"Loss label":_id})
    _ball_evidence = _selected["evidence"]
    _first = _ball_evidence["sampled_separation_feet"][0]
    _last = _ball_evidence["sampled_separation_feet"][-1]
    _prefix_display = "\n".join(f"{n}: [projector(context[{i}]): {_dimension} numerical values]" for i,n in enumerate(_names))
    alignment_training_example = {"status":"Explanatory draft, no training or projected vectors computed",
        "source":_source,"context_shape":[1,11,96],"proposed_projected_shape":[1,11,_dimension],
        "draft_policy":{"endpoint_tolerance_feet":_tolerance,"individual_axis_dominance_ratio":_dominance,
                        "status":"Illustration only; not fitted to tracking error or approved for collection generation"},
        "draft_qa_records":_draft_records,"selected_record":_selected,
        "batch_specification":{"inputs_embeds_shape":[1,len(_token_rows),_dimension],
            "attention_mask":[[1]*len(_token_rows)],"labels":[[r["Loss label"] for r in _token_rows]],
            "prefix_length":_prefix_length,"supervised_answer_tokens":len(_answer_ids),
            "object_vector_positions":dict(zip(_names,_positions)),
            "note":"Real tokenizer/layout/mask. Movement projection is a placeholder until a projector is used; no trained translator exists."}}
    _step_code = '''# Illustrative future training step — DISPLAYED ONLY, NOT EXECUTED
encoder.requires_grad_(False).eval()
llm.requires_grad_(False).eval()
projector.train()
optimizer = torch.optim.AdamW(projector.parameters(), lr=chosen_learning_rate)

features = encoder(history_tensor)["context"].to(llm.device)  # [1,11,96]
optimizer.zero_grad()
projected = projector(features)  # [1,11,1024], requires gradients
batch = assemble_movement_prompt(tokenizer, llm, projected, question, target_text)

# Keep this LLM forward OUTSIDE torch.no_grad(): the projector needs gradients.
result = llm(inputs_embeds=batch["inputs_embeds"],
             attention_mask=batch["attention_mask"],
             labels=batch["labels"], use_cache=False)
loss = result.loss        # answer-only next-token cross-entropy
loss.backward()          # computes projector gradients through the frozen LLM
optimizer.step()         # would update ONLY the projector
'''
    mo.vstack([
        mo.md("""### I. Worked training example: observations → short text → model input → loss

        The earlier tables demonstrate everything we can calculate. This view
        shows **how a proposed actual training example would be formed**, using
        the same real Training scene and all eleven separate object embeddings.
        It computes draft text and uses the cached tokenizer to show real token
        IDs. It does **not** load the LLM, project movement vectors, run a loss,
        backpropagate or update weights. The training code below is displayed only.

        #### 1. Three concise draft records about one shared scene

        One individual question and two relationship questions illustrate our
        proposed emphasis. This is not a finalized sampling ratio or collection.
        Each record uses **all eleven** context vectors, not just the named pair.
        The whole-scene caption above remains an alternative, not a required target
        for this first focused-QA method.
        """),
        mo.ui.table([{"Task":r["kind"],"Objects":", ".join(r["objects"]),
                      "Question":r["question"],"Short target text":r["target_text"]} for r in _draft_records],selection=None),
        mo.md(f"""#### 2. How we turn the A1–Ball measurements into words

        At each sampled time, calculate planar distance:

        `d(t) = sqrt((x_A1(t) - x_Ball(t))² + (y_A1(t) - y_Ball(t))²)`.

        At the start, positions are A1 = **({_xy[0][0][0]:.3f}, {_xy[0][0][1]:.3f})**
        and Ball = **({_xy[0][10][0]:.3f}, {_xy[0][10][1]:.3f})** feet, giving
        **d(0) = {_first:.3f} feet**. At the end, A1 =
        **({_xy[-1][0][0]:.3f}, {_xy[-1][0][1]:.3f})** and Ball =
        **({_xy[-1][10][0]:.3f}, {_xy[-1][10][1]:.3f})**, giving
        **d(1.08) = {_last:.3f} feet**.

        Net change = final − initial = **{_last:.3f} − {_first:.3f} = {_last-_first:+.3f} feet**.

        For this illustration, a change above **+0.5 feet** maps to "farther
        apart at the end"; below **−0.5** maps to "closer at the end"; otherwise
        "roughly unchanged from start to end." This tolerance is **provisional**,
        not a measured tracking-error bound or an agreed preprocessing rule.

        **Calculated target:** {_selected['target_text']}

        This describes endpoints. We do not say "continuously separated" or
        infer possession, a handoff or a screen. A temporal description such as
        "approached, then separated" would require additional reviewed rules.
        """),
        mo.accordion({"All observed coordinates and calculated distances for the two relationship examples":
                       mo.ui.table(_distance_calculation_rows,selection=None,page_size=20),
                       "Individual and relationship rules with full numerical evidence":mo.json(_draft_records)}),
        mo.md(f"""The individual example uses `dx = x_last − x_first = {_delta_x:+.3f}`
        and `dy = y_last − y_first = {_delta_y:+.3f}` feet. Its sampled path length
        is the sum of the nine consecutive position distances:
        **{_length:.3f} feet**, displayed as "about {round(_length)} feet."
        Negative x is our normalized attacking direction. The draft "mainly"
        wording requires `|dx| ≥ 1.5 × |dy|`; this threshold is also not calibrated.
        No original trajectory detail is rounded before feature extraction.

        #### 3. What we store versus what the LLM receives

        | Stored field | Purpose | Fed as a text hint to the LLM? |
        |---|---|---|
        | Source sample/game/frame references | Traceability and game-level split | No |
        | Eleven contextual vectors and their A1–Ball bindings | Movement input | Yes, as projected numerical vectors plus markers |
        | Question | Specifies which observed fact to describe | Yes |
        | Target text | Supervised answer | Target; preceding answer tokens are used during training |
        | Coordinates, measurements and wording rules | Audit how the target was calculated | No |
        | Tactic label or event participants | Not used in this example | No |

        **Source:** `{_source['sample_id']}` in Training. Here is the complete
        semantic layout for the selected record. Brackets denote numerical
        vectors, not literal vector numbers printed as text:
        """),
        mo.md("```text\nSYSTEM: "+_system+"\nUSER:\n"+_prefix_display+"\nQuestion: "+_selected["question"]+
              "\nASSISTANT TARGET:\n"+_selected["target_text"]+"\n[end-of-answer]\n```"),
        mo.md(f"""#### 4. Actual token layout and answer mask

        The cached Qwen tokenizer builds the official chat wrapper with thinking
        disabled. Marker text such as A1 is tokenized normally; each movement
        placeholder becomes one projected vector of length **{_dimension}**.

        | Proposed batch field | Shape / value |
        |---|---|
        | Encoder context features | `[1,11,96]` |
        | Projected scene vectors | `[1,11,{_dimension}]` |
        | Combined `inputs_embeds` | `[1,{len(_token_rows)},{_dimension}]` |
        | `attention_mask` | `[1,{len(_token_rows)}]`, all ones here because there is no padding |
        | `labels` | `[1,{len(_token_rows)}]`: first {_prefix_length} values are `-100`; remaining {len(_answer_ids)} are target token IDs |

        **`-100` means ignore that position when calculating the answer loss.**
        It does not hide the prefix from attention: the LLM still reads every
        object vector and the question. Nonnegative labels are the token IDs we
        want it to predict, including the final end-of-answer token.

        At position {_prefix_length}, the first answer token is predicted by the
        preceding position's output. The causal-LM implementation handles this
        one-position shift internally. Later answer tokens can use earlier
        correct answer tokens during training (**teacher forcing**), but the
        causal mask prevents looking at future answer tokens. During generation,
        we provide only the scene/question prefix and generate the answer.
        """),
        mo.ui.table([r for r in _token_rows if r["Input kind"]=="Movement vector" or r["Input kind"]=="Target answer / EOS"],selection=None,page_size=20),
        mo.accordion({"Every real text token ID, projected-vector position and loss label":
                       mo.ui.table(_token_rows,selection=None,page_size=25),
                       "Complete proposed records and batch specification":mo.json(alignment_training_example)}),
        mo.md("""#### 5. What a future training step would change

        **Cross-entropy loss** measures how much probability the model assigns
        to the correct next answer tokens: `loss = mean(-log P(correct next token))`
        over supervised positions. Lower loss alone would not prove the model
        uses the scene; later checks must remove or shuffle movement inputs.

        | Component | State during proposed alignment |
        |---|---|
        | Saved LSTM + Transformer encoder | Frozen; no weight updates |
        | Shared projector `96 → 512 → 1024` | Trainable; this is the connection we aim to learn |
        | Qwen3-0.6B language model | Frozen weights, but gradients pass through its computations |

        `backward()` calculates how the loss depends on projector weights.
        `optimizer.step()` would change those weights. Neither is called by
        this example; the following is an annotated sketch, not an executed cell:
        """),mo.md("```python\n"+_step_code+"\n```"),
        mo.md("""We still need to agree on wording rules, question sampling and
        evaluation before generating a full alignment collection. All QA records
        from this scene belong to the same source-game split. Three records about
        one scene do not become three independent movements. No LLM loss or
        accuracy is measured by this display, and no new model weights are saved.
        """)
    ])
    return (alignment_training_example,)


@app.cell
def _(json, mo, trial_root):
    _llm_report_path = trial_root / "outputs/llm/setup_verification.json"
    mo.stop(not _llm_report_path.exists(), mo.md("Local LLM setup checks have not completed yet."))
    _llm_report = json.loads(_llm_report_path.read_text())
    _llm_rows = [{"Check": "Model", "Result": _llm_report["model_id"]},
                 {"Check": "Device / precision", "Result": _llm_report["device"] + " / " + _llm_report["dtype"]},
                 {"Check": "LLM input vector size", "Result": str(_llm_report["llm_input_dimension"])},
                 {"Check": "Eleven movement vectors after projector", "Result": str(_llm_report["projected_shape"])},
                 {"Check": "Token-ID versus embedding-input maximum logit difference", "Result": str(_llm_report["input_ids_vs_embeddings_max_logit_difference"])},
                 {"Check": "LLM frozen", "Result": str(_llm_report["llm_all_parameters_frozen"])},
                 {"Check": "Movement encoder frozen", "Result": str(_llm_report["movement_encoder_frozen"])},
                 {"Check": "Projector optimizer updates", "Result": str(_llm_report["optimizer_updates"])},
                 {"Check": "Alignment trained", "Result": str(_llm_report["alignment_trained"])}]
    _text_rows = [{"Question": _r["question"], "Actual response": _r["answer"],
                   "Simple text check passed": _r["simple_text_check_passed"]}
                  for _r in _llm_report.get("basic_text_checks", [])]
    mo.vstack([
        mo.md("""## 21. Our local LLM and access to its embedding inputs

        **Qwen3-0.6B is downloaded and checked locally.** The table reads saved
        results; this cell does not load a language model or train anything.

        We verified text generation, ordinary-token/direct-embedding equivalence,
        and one forward/backward pass through the frozen LLM to a **random,
        disposable projector**. All eleven projected object vectors and every
        projector parameter received finite, nonzero gradients. This confirms
        the technical connection, not that movement vectors already mean anything
        to the LLM. No optimizer was created, no weights were updated and no
        alignment connector was trained or saved.
        """), mo.ui.table(_llm_rows, selection=None),
        mo.md("**Actual text-only preview from setup:** " + _llm_report["generation"]["answer"]),
        mo.md("""### Small-model response limitations

        We keep the actual basic checks below, including a failed arithmetic
        wording. The spelled-out version worked. CPU/GPU and token/vector
        diagnostics agreed on the failure, so a compatible interface does not
        guarantee accurate language output. These few substring checks are not a
        model-quality benchmark. This small backbone is an integration candidate;
        larger-model choice and alignment quality remain research decisions.

        In a later check suggested by the user, **"What is 2 + 2? Answer only
        with the sum of the numbers."** returned **"The sum of 2 + 2 is 4."**
        The original prompt still returned `2` with the same model and greedy
        settings. The new wording fixes this arithmetic example but not the
        answer-only format; it does not establish reliable arithmetic generally.
        """), mo.ui.table(_text_rows, selection=None),
        mo.accordion({"Beginner guide: packages, embedding space, projector, freezing, masking and limits":
                      mo.md((trial_root / "LLM_GUIDE.md").read_text()),
                      "Full saved verification report (includes timing, memory and file hashes)": mo.json(_llm_report)})
    ])
    return


@app.cell
def _(mo):
    llm_preview_question = mo.ui.text(value="Explain in one short sentence what a trajectory is.",
                                     label="Text-only question (the LLM does not receive tracking data here)", full_width=True)
    llm_preview_device = mo.ui.dropdown({"Apple GPU (MPS)": "mps", "CPU (explicit fallback)": "cpu"},
                                       value="Apple GPU (MPS)", label="Device")
    llm_preview_run = mo.ui.run_button(label="Run text-only LLM preview — no training")
    mo.vstack([mo.md("""### Optional live text-only preview

    Clicking the button loads the cached model and generates at most 48 new tokens.
    It does not download weights, receive movement features or train a connector.
    Generation can take several seconds and uses memory. Model memory is released
    after the preview. The saved setup results above do not require this button.

    **Each request is standalone:** previous questions/answers are not included.
    The LLM is loaded only for a clicked request, then its reference and unused
    GPU cache are released. Framework/driver memory may not disappear immediately.
    The marimo server/kernel remains running independently; it is not a persistent
    LLM service. No automatic startup service was installed.
    """), llm_preview_question, mo.hstack([llm_preview_device, llm_preview_run])])
    return llm_preview_question, llm_preview_device, llm_preview_run


@app.cell
def _(llm_preview_device, llm_preview_question, llm_preview_run, mo, trial_root):
    mo.stop(not llm_preview_run.value, mo.md("Click the preview button above to run local text inference. No training is performed."))
    import gc as _llm_gc
    import torch as _llm_torch
    from src.models.language import generate_preview as _llm_generate, load_frozen_language as _llm_load

    _preview_model = None
    try:
        _preview_tokenizer, _preview_model, _preview_config = _llm_load(trial_root, llm_preview_device.value)
        _preview_result = _llm_generate(_preview_tokenizer, _preview_model, llm_preview_question.value, 48)
        _preview_output = mo.vstack([mo.md("**LLM response (text-only):** " + _preview_result["answer"]),
                                     mo.json(_preview_result)])
    except (RuntimeError, ValueError, OSError) as _preview_error:
        _preview_output = mo.md("**Preview could not run:** " + str(_preview_error))
    finally:
        del _preview_model
        _llm_gc.collect()
        if _llm_torch.backends.mps.is_available():
            _llm_torch.mps.empty_cache()
    _preview_output
    return


@app.cell
def _(json, mo, trial_root):
    _pilot_path = trial_root / "outputs/alignment/alignment-pilot-2026-10-24/results.json"
    mo.stop(not _pilot_path.exists(), mo.md("## 22. Quick language-alignment pilot\nSaved results are not available yet. Opening this section never trains."))
    _pilot = json.loads(_pilot_path.read_text())
    _scores = []
    for _condition in _pilot["baseline"]:
        _before = _pilot["baseline"][_condition]["answer_token_nll"]
        _after = _pilot["final"][_condition]["answer_token_nll"]
        _scores.append({"Condition": _condition, "Before loss": round(_before, 4),
                        "After loss": round(_after, 4), "Reduction %": round(100*(1-_after/_before), 1)})
    _examples = [{"Partition": _a["partition"], "Question": _a["question"],
                  "Calculated target": _a["target"], "Before training": _b["generated"],
                  "After training": _a["generated"]}
                 for _b, _a in zip(_pilot["before_examples"], _pilot["after_examples"])]
    mo.vstack([
        mo.md("""## 22. Quick language-alignment pilot — actual saved training

        **What learned?** Only the projector: a shared neural network converting each
        96-number movement vector into a 1,024-number Qwen input vector. All eleven
        objects remain separate. The movement encoder and Qwen parameters stayed frozen.

        **What did we feed it?** Twelve Training histories, two from each of six games,
        with three calculated questions each: individual movement, opponent separation,
        and player–ball separation. Eight Validation histories came from two different
        games. Every answer uses observed positions only. This tiny pilot uses draft
        wording rules, not tactic labels or future coordinates.

        **What does an epoch mean here?** One pass through all 36 Training questions.
        Three epochs made 108 optimizer updates. Each update: project eleven vectors,
        assemble the question, calculate answer-token loss, backpropagate through frozen
        Qwen, and adjust only the projector with AdamW. Frozen weights still permit
        gradients to travel backward to the projector. See section 20.I for the token
        mask and section 11 for gradients and optimizers.

        **What is loss?** Answer-token negative log likelihood (NLL): how surprising
        the correct next answer token is under the model. Lower is better. It includes
        the end-of-answer token. During this measurement, earlier correct answer words
        are supplied (teacher forcing); a low loss does not guarantee a correct answer
        generated from scratch.

        **Why the controls?** Swapped replaces each Validation scene with another scene;
        zero replaces its movement features with zeros. Questions and targets stay the
        same. If these perform similarly to matched scenes, template learning remains
        a possible explanation. These controls assess dependence on movement inputs,
        not tactic recognition. The checkpoint is the final predefined third epoch;
        Validation did not choose its stopping point. Testing was not used.
        """),
        mo.ui.table(_scores, selection=None),
        mo.md("**Before/after generated answers:** six fixed illustrations from the first selected history in each partition. These are not a representative accuracy estimate. The correct answer is never included in their generation prefix."),
        mo.ui.table(_examples, selection=None),
        mo.accordion({
            "Results, interpretation and how to read the code": mo.md((trial_root / "ALIGNMENT_PILOT.md").read_text()),
            "Epoch losses": mo.json(_pilot["history"]),
            "Evidence of actual parameter updates": mo.json({"updates": _pilot["optimizer_updates"], "first_gradient_norm": _pilot["first_projector_gradient_norm"], "parameter_change_L2": _pilot["projector_parameter_change_l2"], "backbones_frozen_and_unchanged": _pilot["backbones_frozen_and_unchanged"], "checkpoint": _pilot["checkpoint"]}),
            "Full report, selected windows and calculated QA": mo.json(_pilot)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _balanced_path = trial_root / "outputs/alignment/alignment-balanced-2026-10-24/results.json"
    mo.stop(not _balanced_path.exists(), mo.md("## 23. Larger balanced alignment pilot\nThe run has not saved final results yet. This section never starts training."))
    _balanced = json.loads(_balanced_path.read_text())
    _balanced_scores = []
    for _condition in _balanced["baseline"]:
        _b = _balanced["baseline"][_condition]
        _a = _balanced["final"][_condition]
        _balanced_scores.append({"Condition": _condition,
            "Initial loss": round(_b["answer_token_nll"],4), "Final loss": round(_a["answer_token_nll"],4),
            "Initial option accuracy %": round(100*_b["choice_accuracy"],1) if "choice_accuracy" in _b else "Not measured",
            "Final option accuracy %": round(100*_a["choice_accuracy"],1)})
    _balanced_generation = [{"Input": "Initial matched", "Strict generation accuracy %": round(100*_balanced["generation_before"]["strict_answer_accuracy"],1)}]
    _balanced_generation.extend({"Input": "Final "+_c, "Strict generation accuracy %": round(100*_v["strict_answer_accuracy"],1)} for _c,_v in _balanced["generation_after"].items())
    _balanced_examples = [{"Question": _a["question"], "Measured target": _a["target"],
                          "Before": _b["generated"], "After correct scene": _a["generated"],
                          "After swapped scene": _s["generated"], "Evidence": str(_a["evidence"])}
                         for _b,_a,_s in zip(_balanced["generation_before"]["examples"],
                            _balanced["generation_after"]["matched"]["examples"],_balanced["generation_after"]["swapped"]["examples"])]
    mo.vstack([
        mo.md("""## 23. Larger balanced pilot — does the correct movement matter?

        **Why a new experiment?** Section22 showed real optimization but no clear
        dependence on the correct scene. Here we remove the answer imbalance and
        ask for short factual words. This is a simpler controlled-vocabulary test,
        not a direct numerical comparison to section22's prose-answer task.

        **Data:** 288 distinct Training histories and96 distinct Validation histories,
        in separate six/two games. There are32 questions: x/y net direction for all11
        objects plus10 attacker–defender/ball separation questions. Every question
        has equal counts of its three answers. The model still receives all11 vectors.
        Positions generate the target answers; their calculations are never input hints.

        **A concrete example:** if A1 starts at x=-15 and ends at x=-18 ft, its net
        change is -3 ft. Because attack is toward negative x, the x-question's answer
        is `toward`. For a pair, if separation changes from8 to5 ft, the answer is
        `closer`. Small absolute changes ≤0.5ft are `unchanged`; changes beyond1ft
        determine direction. Intermediate cases are excluded. These are provisional
        descriptive margins, not verified tracking uncertainty or tactical labels.

        **Training:** fresh projector, eight fixed epochs,288 questions per epoch,
        2,304 optimizer updates. Only the96→512→1024 projector learns; epoch277
        encoder and Qwen remain frozen. The final eighth epoch is saved without
        Validation-based model selection. Testing is not used.

        **How to read the results:** lower loss is better. Option accuracy ranks
        the three permitted answers by their complete answer+EOS likelihood;
        question-only guessing is33.3% because each question is balanced.
        Free-generation accuracy checks whether the model independently writes the
        exact answer word (allowing capitalization/terminal period). It is stricter
        and includes compliance with the requested format.

        **Swapped input** uses a scene whose known answer to the SAME question is
        different, keeping the original target. Matched beating swapped suggests
        useful dependence on correct content. Zero input is an additional artificial
        control. These are development diagnostics, not proof of open-ended
        translation, basketball understanding or classification improvements.
        """),
        mo.md("**Completed result:** Training option accuracy reached **74.0%**, but separate-game Validation reached **34.4%**, near the **33.3% constant-answer baseline** (initial projector: **36.5%**). Contrasting scenes scored **30.2%**. Actual fitting occurred, but this run did **not** demonstrate useful held-out factual translation. Validation loss was lowest at epoch3 and rose later as Training loss fell, consistent with overfitting."),
        mo.ui.table(_balanced_scores, selection=None),
        mo.image(trial_root / "outputs/alignment/alignment-balanced-2026-10-24/learning_and_controls.png") if (trial_root / "outputs/alignment/alignment-balanced-2026-10-24/learning_and_controls.png").exists() else mo.md(""),
        mo.ui.table(_balanced_generation, selection=None),
        mo.accordion({
            "Interpretation, coordinate formulas and code walkthrough": mo.md((trial_root/"ALIGNMENT_BALANCED.md").read_text()),
            "All96 Validation answers before/after — including mistakes": mo.ui.table(_balanced_examples, selection=None),
            "Epoch history": mo.json(_balanced["history"]),
            "Accuracy by fact type and Validation game": mo.json({c:{k:v for k,v in r.items() if k in ("by_kind","by_game")} for c,r in _balanced["final"].items()}),
            "Parameter changes and saved checkpoint": mo.json({"updates":_balanced["optimizer_updates"], "parameter_changes":_balanced["projector_parameter_change_l2"], "frozen_checks_passed":_balanced["backbones_frozen_and_unchanged"], "checkpoint":_balanced["checkpoint"]}),
            "Full saved report": mo.json(_balanced)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _fact_folder = trial_root / "outputs/alignment/alignment-fact-diagnostic-2026-10-24"
    mo.stop(not (_fact_folder / "results.json").exists(), mo.md("## 24. Can a simple decoder read the same movement facts?\nNo saved diagnostic yet. Opening this cell never fits a model."))
    _fact_report = json.loads((_fact_folder / "results.json").read_text())
    _fact_controls = json.loads((_fact_folder / "controls.json").read_text())
    _fact_scores = [{"Representation":r["representation"], "Decoder":r["decoder"],
                     "Training correct":str(r["training_correct"])+" / 288", "Training accuracy %":round(100*r["training_accuracy"],1),
                     "Validation correct":str(r["validation_correct"])+" / 96", "Validation accuracy %":round(100*r["validation_accuracy"],1)}
                    for r in _fact_report["summary"]]
    _fact_swaps = [{"Representation":r["representation"],"Decoder":r["decoder"],
                    "Correct scene %":round(100*r["matched_accuracy"],1),"Contrasting scene %":round(100*r["swapped_accuracy"],1)}
                   for r in _fact_controls["controls"]]
    _fact_alignment = json.loads((trial_root / "outputs/alignment/alignment-balanced-2026-10-24/results.json").read_text())
    _fact_llm_answers = {r["sample_id"]:r for r in _fact_alignment["generation_after"]["matched"]["examples"]}
    _fact_direct_answers = {r["sample_id"]:r for _k in _fact_report["results"]["context"].values() for r in _k["linear"]["predictions"]}
    _fact_comparison = [{"History":r["sample_id"],"Question":r["question"],"Calculated answer":r["target"],
                         "Direct linear decoder":_fact_direct_answers[r["sample_id"]]["prediction"],
                         "Projector + Qwen":r["generated"],"Measured coordinate change (ft)":round(r["evidence"]["change_feet"],3)}
                        for r in _fact_llm_answers.values()]
    mo.vstack([
        mo.md("""## 24. Diagnostic: can we read movement facts without Qwen?

        **Yes, some facts are accessible.** A direct linear decoder recovered
        **57/96 Validation answers (59.4%)** from the Transformer object embeddings.
        The small nonlinear decoder recovered **55/96 (57.3%)**. The balanced
        constant-answer baseline is33.3%; the shuffled-answer linear control scored26.0%.
        This supports accessible information about these specific movements.

        **What did we temporarily remove?** Qwen and the language projector. Instead:
        **frozen movement embedding → small supervised readout → one of three answers**.
        This diagnostic is beside our SensorLLM-inspired pipeline, not a replacement
        and not a required stage from that paper. The movement encoder was not retrained.

        **What is a decoder here?** A small classifier that learns to read a feature
        vector. The linear version computes three weighted scores directly. The MLP
        version adds a32-unit hidden layer and GELU so it can learn nonlinear patterns.
        Neither writes prose. Separate readouts handle x direction,y direction and
        pair separation; each selects only the queried object(s). This explicit
        object binding is easier than asking Qwen to identify the relevant vectors
        among all11. Therefore the comparison does not isolate the projector as the
        only problem.

        **Same data:** all288 Training and96 Validation histories/questions/answers,
        with the exact earlier game split. All384 calculated targets rechecked;
        recomputed context features match Qwen's original inputs exactly. Scaling
        uses Training statistics only. Validation answers never enter fitting or
        stopping. No Testing, LLM loading or backbone updates.

        **How to interpret it:** embeddings contain some decodable facts, while our
        current projector/Qwen interface reached only34.4%. The readout is still
        imperfect and fits Training much better than Validation. Engineered coordinate
        sequences are easier (small MLP95.8%) and are a task-specific control, not a
        fair encoder-pretraining benchmark. No random-encoder advantage is tested here.
        """),
        mo.ui.table(_fact_scores,selection=None),
        mo.md("""**Does the correct scene matter?** The context linear decoder drops
        from59.4% to14.6% when given a different scene with a different known answer
        to the SAME question, while scoring against the original answer. This is
        expected if it follows the substituted content;14.6% is not accuracy against
        the donor scene's own truth. The shuffled-answer control does not show that
        useful matched-scene pattern. Controls below reuse saved donor predictions,
        with no extra fitting or inference.

        **Recommended next step, not yet run:** simplify language alignment to one
        queried object and one fact family, check Validation content sensitivity,
        then add the remaining object bindings and relationships. These results
        give us a reason to investigate alignment rather than assume no information
        exists in the movement embeddings. They do not prove a sole cause or broader
        semantic/tactical understanding.
        """),
        mo.ui.table(_fact_swaps,selection=None),
        mo.accordion({
            "Full explanation, calculations, code and limitations":mo.md((trial_root / "ALIGNMENT_DIAGNOSTIC.md").read_text()),
            "All96 answers: direct decoder versus Qwen — including mistakes":mo.ui.table(_fact_comparison,selection=None),
            "Per-family/per-game scores, convergence and provenance":mo.json(_fact_report),
            "Contrasting-scene derivation":mo.json(_fact_controls)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _single_folder = trial_root / "outputs/alignment/alignment-single-object-x-2026-10-24"
    mo.stop(not (_single_folder / "results.json").exists(), mo.md("## 25. Focused one-player x-direction alignment\nFinal results have not been saved yet. Opening this section never trains."))
    _single = json.loads((_single_folder / "results.json").read_text())
    _single_scores = []
    for _c,_b in _single["baseline"].items():
        _a = _single["final"][_c]
        _single_scores.append({"Condition":_c,"Initial loss":round(_b["answer_token_nll"],4),"Final loss":round(_a["answer_token_nll"],4),
            "Initial option accuracy %":round(100*_b["choice_accuracy"],1) if "choice_accuracy" in _b else "Not measured",
            "Final option accuracy %":round(100*_a["choice_accuracy"],1)})
    _single_refs = [{"Reference":_name,"Training accuracy %":round(100*_r["training_against_fit_answers"]["accuracy"],1),
                     "Validation accuracy %":round(100*_r["validation"]["accuracy"],1),"Contrasting Validation %":round(100*_r["contrasting_validation"]["accuracy"],1)}
                    for _name,_r in _single["direct_readouts"].items()]
    _single_gen_scores = [{"Input":_c,"Initial generated accuracy %":round(100*_single["generation_before"][_c]["accuracy"],1),
                           "Final generated accuracy %":round(100*_single["generation_after"][_c]["accuracy"],1)} for _c in ("matched","swapped")]
    _single_direct = _single["direct_readouts"]["linear"]["predictions"]
    _single_options = ["toward","away","unchanged"]
    _single_examples = [{"History":_a["sample_id"],"Player":_a["key"].split(":")[1],"True answer":_a["target"],
                         "Net x change (ft)":round(_a["evidence"]["change_feet"],3),"Direct linear decoder":_single_options[_single_direct[_i]],
                         "Qwen before":_b["generated"],"Qwen after":_a["generated"],"Qwen contrasting scene":_s["generated"]}
                        for _i,(_b,_a,_s) in enumerate(zip(_single["generation_before"]["matched"]["examples"],
                            _single["generation_after"]["matched"]["examples"],_single["generation_after"]["swapped"]["examples"]))]
    _single_per_player = []
    for _player in [f"{_role}{_n}" for _role in ("A","D") for _n in range(1,6)]:
        _pr = [_r for _r in _single["final"]["Validation"]["predictions"] if _r["key"] == "x:"+_player]
        _gr = [_r for _r in _single_examples if _r["Player"] == _player]
        _single_per_player.append({"Player":_player,"Validation histories":len(_pr),
            "Qwen option accuracy %":round(100*sum(_r["correct"] for _r in _pr)/len(_pr),1),
            "Qwen generated accuracy %":round(100*sum(_r["Qwen after"].lower().strip().rstrip(".").strip()==_r["True answer"] for _r in _gr)/len(_gr),1),
            "Direct linear accuracy %":round(100*sum(_r["Direct linear decoder"]==_r["True answer"] for _r in _gr)/len(_gr),1)})
    _single_first = json.loads((_single_folder / "selection.json").read_text())["records"]["Training"][0]
    _single_slot = _single_first["objects"][0]
    _single_x = [{"Time (s)":round(.12*_t,2),"Observed x (ft)":round(_p[_single_slot][0],3)} for _t,_p in enumerate(_single_first["input_xy"])]
    mo.vstack([
        mo.md("""## 25. Focused alignment: one player, one fact family

        **What changed?** Qwen now receives one 96-value context vector, projected
        into its 1,024-value input space, with the player's name and an x-direction
        question. It no longer has to choose the relevant vector among eleven.
        The frozen movement encoder still processes the full scene first; its
        selected context vector includes scene information.

        **What stays fixed?** Epoch277 movement encoder and pinned Qwen stay frozen.
        Only a fresh shared projector learns. Ten player slots are used, one per
        example; no ball questions, y questions or relationship questions here.
        Target words are `toward`, `away`, `unchanged`. Attack is negative x.

        **Data and calculation:**600 distinct Training histories (20 per player per
        answer),150 Validation histories (5 per player per answer),six/two separate
        games. Net x=end-start. Below −1 ft means toward;above +1 ft means away;
        absolute change ≤ 0.5 ft means unchanged. Intermediate cases are excluded.
        This describes net x only, not standing still. Coordinates calculate the
        training answer but are NEVER supplied to Qwen as text/input hints.

        **Training:**six fixed epochs, batches of 4, 900 AdamW updates total. An epoch
        sees all 600 examples; an update sees four. Prefix and padding labels-100
        contribute no direct loss; only answer tokens+EOS do. No Validation model
        selection or Testing use. The final epoch is saved even if an earlier
        Validation loss was lower. Direct readouts below use the same selected
        vectors/examples with Training-only scaling.

        **Read the outcome carefully:** compare final accuracy with its initial
        value,33.3% constant-answer baseline, contrasting scene accuracy and the
        direct decoder. Generated accuracy checks independently written answers;
        option accuracy ranks the three possible complete answers. Changes versus
        previous sections also involve data volume, task and batch size, so this
        is not a causal ablation of object binding alone.
        """),
        mo.md("**Completed result:** Qwen improved from **50/150 (33.3%)** to **93/150 (62.0%)** correct Validation answers. Independent generation also scored **62.0%**. Contrasting scene option accuracy was **21.3%**, and zero inputs **33.3%**. This supports a limited input-dependent net-x-direction mapping; it does not establish rich descriptions or relationships. The direct linear decoder still scored higher at **72.7%**."),
        mo.ui.table(_single_scores,selection=None),
        mo.image(_single_folder / "learning_and_controls.png") if (_single_folder / "learning_and_controls.png").exists() else mo.md(""),
        mo.md("**Independent generated answers — all 150 Validation histories:**"),
        mo.ui.table(_single_gen_scores,selection=None),
        mo.md("**Direct decoder references on these exact same examples:**"),
        mo.ui.table(_single_refs,selection=None),
        mo.accordion({
            "Actual Training example: observed x values and calculated target":mo.vstack([
                mo.md("History `"+_single_first["sample_id"]+"`, player **"+_single_first["key"].split(":")[1]+"**. Net x change **"+str(round(_single_first["evidence"]["change_feet"],3))+"ft**, calculated answer **"+_single_first["target"]+"**. The prompt receives only this player's projected context vector and question, not the numbers below."),
                mo.ui.table(_single_x,selection=None),mo.md(_single_first["question"])]),
            "Interpretation, data selection and code walkthrough":mo.md((trial_root / "ALIGNMENT_SINGLE_OBJECT.md").read_text()),
            "All150 answers: direct decoder, Qwen before/after and contrasting scene":mo.ui.table(_single_examples,selection=None),
            "Per-player Validation accuracy (15 histories each)":mo.ui.table(_single_per_player,selection=None),
            "Epoch history":mo.json(_single["history"]),
            "Complete scores, frozen checks and provenance":mo.json(_single)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _xy_folder = trial_root / "outputs/alignment/alignment-single-object-xy-2026-10-24"
    mo.stop(not (_xy_folder / "results.json").exists(),mo.md("## 26. Incremental x-and-y alignment\nThe final report has not been saved yet. Opening this section never trains."))
    _xy = json.loads((_xy_folder / "results.json").read_text())
    _xy_scores = []
    for _axis in ("x_direction","y_direction"):
        for _condition in ("Validation","Validation_swapped","Validation_zero"):
            _b = _xy["baseline"][_condition]["by_axis"][_axis]
            _a = _xy["final"][_condition]["by_axis"][_axis]
            _xy_scores.append({"Axis":_axis,"Input":_condition,"Before correct":str(_b["correct"])+" / "+str(_b["count"]),
                               "Before accuracy %":round(100*_b["accuracy"],1),"After correct":str(_a["correct"])+" / "+str(_a["count"]),"After accuracy %":round(100*_a["accuracy"],1)})
    _xy_generated_scores = [{"Axis":_axis,"Input":_input,
        "Before generated accuracy %":round(100*_xy["generation_before"][_input]["by_axis"][_axis]["accuracy"],1),
        "After generated accuracy %":round(100*_xy["generation_after"][_input]["by_axis"][_axis]["accuracy"],1)}
        for _axis in ("x_direction","y_direction") for _input in ("matched","swapped")]
    _xy_references = [{"Axis":_axis,"Reference":_name,
                      "Training accuracy %":round(100*_ref["training_against_fit_answers"]["accuracy"],1),
                      "Validation accuracy %":round(100*_ref["validation"]["accuracy"],1),
                      "Contrasting accuracy %":round(100*_ref["contrasting_validation"]["accuracy"],1)}
                     for _axis,_refs in _xy["direct_readouts"].items() for _name,_ref in _refs.items()]
    _xy_examples = [{"History":_a["sample_id"],"Player/axis":_a["key"],"Calculated answer":_a["target"],
                     "Net coordinate change (ft)":round(_a["evidence"]["change_feet"],3),"Before joint training":_b["generated"],
                     "After joint training":_a["generated"],"After contrasting input":_s["generated"]}
                    for _b,_a,_s in zip(_xy["generation_before"]["matched"]["examples"],_xy["generation_after"]["matched"]["examples"],_xy["generation_after"]["swapped"]["examples"])]
    _xy_game_scores = []
    for _axis in ("x_direction","y_direction"):
        for _game in sorted({_r["game_id"] for _r in _xy["final"]["Validation"]["predictions"]}):
            _bp = [_r for _r in _xy["baseline"]["Validation"]["predictions"] if _r["kind"] == _axis and _r["game_id"] == _game]
            _ap = [_r for _r in _xy["final"]["Validation"]["predictions"] if _r["kind"] == _axis and _r["game_id"] == _game]
            _xy_game_scores.append({"Axis":_axis,"Game":_game,"Validation histories":len(_ap),
                "Qwen before %":round(100*sum(_r["correct"] for _r in _bp)/len(_bp),1),
                "Qwen after %":round(100*sum(_r["correct"] for _r in _ap)/len(_ap),1),
                "Direct linear %":round(100*_xy["direct_readouts"][_axis]["linear"]["validation"]["by_game"][_game]["accuracy"],1)})
    _xy_format = []
    _xy_invalid = []
    for _phase,_result in [("Before",_xy["generation_before"]),("After",_xy["generation_after"])]:
        for _axis,_allowed in [("x_direction",{"toward","away","unchanged"}),("y_direction",{"negative","positive","unchanged"})]:
            _answers = [_r for _r in _result["matched"]["examples"] if _r["kind"] == _axis]
            _bad = [_r for _r in _answers if _r["generated"].lower().strip().rstrip(".").strip() not in _allowed]
            _xy_format.append({"Phase":_phase,"Axis":_axis,"Answers":len(_answers),"Within requested vocabulary":len(_answers)-len(_bad),"Outside vocabulary":len(_bad)})
            _xy_invalid.extend({"Phase":_phase,"Axis":_axis,"History":_r["sample_id"],"Target":_r["target"],"Generated":_r["generated"]} for _r in _bad)
    _xy_x_before = _xy["baseline"]["Validation"]["by_axis"]["x_direction"]["accuracy"]
    _xy_x_after = _xy["final"]["Validation"]["by_axis"]["x_direction"]["accuracy"]
    _xy_y_before = _xy["baseline"]["Validation"]["by_axis"]["y_direction"]["accuracy"]
    _xy_y_after = _xy["final"]["Validation"]["by_axis"]["y_direction"]["accuracy"]
    mo.vstack([
        mo.md("""## 26. Incremental step: one player, x AND y direction

        **Research purpose:** extend our first restricted language mapping to a
        second individual movement fact while checking the original capability.
        This remains basic alignment development, before relationships or tactical
        classification. Qwen receives one selected player's context vector and
        the axis-specific question; the encoder still sees the full scene.

        **What trains?** Start from the saved x-only projector weights. Use a fresh
        AdamW optimizer, learning rate 0.00005 (half the previous rate), and four
        fixed joint epochs. This is a warm start for a new objective, not an exact
        resume of the old optimizer. The encoder and Qwen remain frozen.

        **What data?** Replay the exact 600 x Training and 150 x Validation records.
        Add 600 new y Training and 150 new y Validation histories; none repeats an
        x history. Each player/axis/answer has 20 Training and 5 Validation cases.
        The same six/two games remain separate. Each batch has two x and two y
        questions: 1,200 examples/epoch, 300 updates/epoch, 1,200 total updates.
        The final fourth epoch is saved without Validation selection. No Testing.

        **Answer calculations:** net coordinate change = final minus initial.
        X decreases beyond 1 foot → `toward`; x increases beyond 1 foot → `away`.
        Y decreases beyond 1 foot → `negative`; y increases beyond 1 foot → `positive`.
        Absolute change at most 0.5 feet → `unchanged`. Intermediate changes are
        excluded. For example, y=2→5 ft gives positive; y=5→2 gives negative.
        These describe net change, not every intermediate direction or intent.
        Coordinates generate targets but are never input hints for Qwen.

        **How to assess progress:** read each axis separately. The x before/after
        comparison uses the identical cases and prompts, so it measures retention
        on this selected set. A combined improvement must not hide an x decline.
        Constant answers score 33.3% for EACH player/axis question. Contrasting
        inputs substitute a different-answer scene under the SAME player/axis
        prompt. Their scores remain against the original target.
        """),
        mo.md(f"**Measured option accuracy:** x **{100*_xy_x_before:.1f}% → {100*_xy_x_after:.1f}%**; y **{100*_xy_y_before:.1f}% → {100*_xy_y_after:.1f}%**. Read the interpretation below before drawing a broader conclusion."),
        mo.md("**Completed result:** the shared projector gained y accuracy (**34.0% → 57.3%**) while x accuracy on the exact old cases rose **62.0% → 65.3%**. Contrasting input option scores were **14.7% x / 23.3% y**; zero inputs **33.3%** each. All final outputs used the permitted words. Aggregate x improved, but 17 previously correct x answers became wrong while 22 errors were corrected; retention does not mean every answer stayed correct. This remains limited endpoint-direction alignment, not general language understanding or relationships."),
        mo.ui.table(_xy_scores,selection=None),
        mo.image(_xy_folder / "learning_and_controls.png") if (_xy_folder / "learning_and_controls.png").exists() else mo.md(""),
        mo.md("**Independently generated answers:** all 150 Validation cases per axis, with the same word-matching rule as section25."),
        mo.ui.table(_xy_generated_scores,selection=None),
        mo.md("**Wording versus factual errors:** the table below checks whether answers use the permitted words at all. A permitted but incorrect direction is a factual class error. Outputs outside the vocabulary need inspection; strict scoring alone cannot distinguish a valid paraphrase from a wrong-axis or unrelated answer."),
        mo.ui.table(_xy_format,selection=None),
        mo.md("**Fixed direct decoder references:** the same selected context vectors, with separate x/y readouts and Training-only scaling."),
        mo.ui.table(_xy_references,selection=None),
        mo.accordion({
            "Interpretation, methodology and code explanation":mo.md((trial_root / "ALIGNMENT_XY.md").read_text()),
            "All300 answers, including mistakes":mo.ui.table(_xy_examples,selection=None),
            "Outputs outside the requested vocabulary":mo.json(_xy_invalid),
            "Per-axis and per-game Validation accuracy":mo.ui.table(_xy_game_scores,selection=None),
            "Per-axis epoch losses":mo.json(_xy["history"]),
            "Warm-start provenance, frozen checks and full report":mo.json(_xy)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _v1_folder = trial_root / "outputs/alignment/alignment-v1-relationships-2026-10-25"
    mo.stop(not (_v1_folder / "results.json").exists(),mo.md("## 27. Alignment-v1 candidate: directions and relationships\nTraining/evaluation has not saved its final report yet. Opening this section never trains."))
    _v1 = json.loads((_v1_folder / "results.json").read_text())
    _v1_tasks = ("x_direction","y_direction","separation")
    _v1_scores = []
    for _task in _v1_tasks:
        for _condition in ("Validation","Validation_swapped","Validation_zero"):
            _b = _v1["baseline"][_condition]["by_axis"][_task]
            _a = _v1["final"][_condition]["by_axis"][_task]
            _v1_scores.append({"Task":_task,"Input":_condition,
                "Before correct":str(_b["correct"])+" / "+str(_b["count"]),"Before accuracy %":round(100*_b["accuracy"],1),
                "After correct":str(_a["correct"])+" / "+str(_a["count"]),"After accuracy %":round(100*_a["accuracy"],1)})
    _v1_generated = [{"Task":_task,"Input":_input,
        "Before generated accuracy %":round(100*_v1["generation_before"][_input]["by_axis"][_task]["accuracy"],1),
        "After generated accuracy %":round(100*_v1["generation_after"][_input]["by_axis"][_task]["accuracy"],1)}
        for _task in _v1_tasks for _input in ("matched","swapped")]
    _v1_refs = [{"Task":_task,"Reference":_name,"Training %":round(100*_ref["training_against_fit_answers"]["accuracy"],1),
        "Validation %":round(100*_ref["validation"]["accuracy"],1),"Contrast %":round(100*_ref["contrasting_validation"]["accuracy"],1)}
        for _task,_refs in _v1["direct_readouts"].items() for _name,_ref in _refs.items()]
    _v1_examples = [{"History":_a["sample_id"],"Query":_a["key"],"Task":_a["kind"],"Calculated target":_a["target"],
        "Measured endpoint change (ft)":round(_a["evidence"]["change_feet"],3),"Before":_b["generated"],
        "After":_a["generated"],"Contrasting input":_c["generated"]}
        for _b,_a,_c in zip(_v1["generation_before"]["matched"]["examples"],_v1["generation_after"]["matched"]["examples"],_v1["generation_after"]["swapped"]["examples"])]
    _v1_formats = []
    _v1_invalid = []
    _v1_retention = []
    for _task,_allowed in [("x_direction",{"toward","away","unchanged"}),("y_direction",{"negative","positive","unchanged"}),("separation",{"closer","farther","unchanged"})]:
        _before = [_r for _r in _v1["generation_before"]["matched"]["examples"] if _r["kind"] == _task]
        _after = [_r for _r in _v1["generation_after"]["matched"]["examples"] if _r["kind"] == _task]
        _v1_retention.append({"Task":_task,"Stayed correct":sum(_b["correct"] and _a["correct"] for _b,_a in zip(_before,_after)),
            "Previously correct became wrong":sum(_b["correct"] and not _a["correct"] for _b,_a in zip(_before,_after)),
            "Previously wrong became correct":sum(not _b["correct"] and _a["correct"] for _b,_a in zip(_before,_after))})
        for _phase,_answers in [("Before",_before),("After",_after)]:
            _bad = [_r for _r in _answers if _r["generated"].lower().strip().rstrip(".").strip() not in _allowed]
            _v1_formats.append({"Task":_task,"Phase":_phase,"Answers":len(_answers),"Outside requested vocabulary":len(_bad)})
            _v1_invalid.extend({"Task":_task,"Phase":_phase,"History":_r["sample_id"],"Target":_r["target"],"Generated":_r["generated"]} for _r in _bad)
    _v1_game_scores = []
    for _task in _v1_tasks:
        for _game in sorted({_r["game_id"] for _r in _v1["final"]["Validation"]["predictions"]}):
            _ps = [_r for _r in _v1["final"]["Validation"]["predictions"] if _r["kind"] == _task and _r["game_id"] == _game]
            _v1_game_scores.append({"Task":_task,"Game":_game,"Cases":len(_ps),"After correct":sum(_r["correct"] for _r in _ps),
                                   "Accuracy %":round(100*sum(_r["correct"] for _r in _ps)/len(_ps),1)})
    _v1_example = json.loads((_v1_folder / "example.json").read_text()) if (_v1_folder / "example.json").exists() else {}
    _v1_manifest = json.loads((_v1_folder / "alignment_v1_manifest.json").read_text()) if (_v1_folder / "alignment_v1_manifest.json").exists() else {}
    _v1_details = json.loads((_v1_folder / "evaluation_details.json").read_text()) if (_v1_folder / "evaluation_details.json").exists() else {}
    _v1_trace = [{"Time (s)":_t,"First player x/y":str(_xy[0]),"Second player x/y":str(_xy[1]),"Distance (ft)":round(_d,3)}
                 for _t,_xy,_d in zip(_v1_example.get("time_seconds",[]),_v1_example.get("input_xy_query_objects",[]),_v1_example.get("sampled_pair_distances_feet",[]))]
    mo.vstack([
        mo.md("""## 27. First alignment-v1 candidate: individual direction + relationship

        **Research purpose:** test a defined first connector covering x direction,
        y direction and pair separation. This extends alignment toward player
        interactions; it is not yet tactical classification or proof of label efficiency.
        Read each task below, including failures, rather than judging the combined score.

        **Relationship example:** if the recorded A1–D1 planar distance changes
        from 12 to 7 feet, the target is `closer`; 7→12 gives `farther`; 8→8.2 gives
        `unchanged`. A change beyond 1 foot gives direction; absolute change ≤ 0.5 ft
        gives unchanged. Intermediate cases are excluded. This concerns endpoints,
        not every intermediate movement, possession or a defensive assignment.

        **What enters Qwen?** For a relationship question:
        `A1: [project(A1 context)]`, `D1: [project(D1 context)]`, then the question.
        The same MLP projects both 96-value vectors separately into 1,024-value
        tokens. There is no pooling. For x/y, the original one-vector prompt stays
        unchanged. Raw positions/distances calculate targets but are never hints
        in the LLM input. The full eleven-object scene is still encoded upstream.

        **Training:** warm-start the saved x/y projector; fresh AdamW, learning rate 0.00005,
        four fixed epochs, batch size 6 with 2 x + 2 y + 2 relationship questions,1,200 updates.
        Only the shared projector changes;the movement encoder and Qwen stay frozen.
        New 600/150 relationship histories plus exact 1,200/300 direction replay give
        1,800 Training/450 Validation histories. All 25 attacker–defender combinations,
        8 Training/2 Validation examples per pair/answer. Separate six/two games;
        no Testing, tactic labels, ball questions or same-team pair questions.

        **How to read it:** constant answers score 33.3% for each question. Option
        accuracy ranks all three complete answers;generated accuracy checks the
        independently written word. Contrasting input substitutes a same-question
        scene with a different true answer and is scored against the ORIGINAL
        target. Zero is an additional artificial control. Direct decoder references
        show how accessible these same facts are through simpler interfaces.
        Retention tables include individual answers lost as well as errors corrected.
        """),
        mo.md("**Completed outcome (generated answers): x 65.3% → 64.7%, y 57.3% → 70.0%, separation 34.0% → 42.0%.** The relationship task remains weak and below the direct nonlinear reference (54.7%). All final outputs use permitted words, so remaining errors are factual categories, not rejected paraphrases. The first training/evaluation cycle is complete and an evaluated v1 candidate is saved; this is not a validated completed alignment system. X fell by one correct answer overall, with individual answers both lost and corrected."),
        mo.ui.table(_v1_scores,selection=None),
        mo.image(_v1_folder / "learning_and_controls.png") if (_v1_folder / "learning_and_controls.png").exists() else mo.md(""),
        mo.md("**Independent generated answers — all 450 Validation cases:**"),
        mo.ui.table(_v1_generated,selection=None),
        mo.md("**Same-example direct references** (relationship features concatenate the two vectors for the classifier; the LLM keeps them separate):"),
        mo.ui.table(_v1_refs,selection=None),
        mo.accordion({
            "Interpretation, methodology and code walkthrough":mo.md((trial_root / "ALIGNMENT_V1.md").read_text()),
            "Actual Training relationship example: coordinates, distances and two context vectors":mo.vstack([mo.ui.table(_v1_trace,selection=None),mo.json(_v1_example)]),
            "Exported connector manifest":mo.json(_v1_manifest),
            "Class confusion matrices and paired changes":mo.json(_v1_details),
            "All 450 before/after/contrasting answers, including mistakes":mo.ui.table(_v1_examples,selection=None),
            "Retention: which answers changed":mo.ui.table(_v1_retention,selection=None),
            "Wording compliance":mo.ui.table(_v1_formats,selection=None),
            "Outputs outside the requested vocabulary":mo.json(_v1_invalid),
            "Per-task and per-game scores":mo.ui.table(_v1_game_scores,selection=None),
            "Epoch loss history":mo.json(_v1["history"]),
            "Full report and source provenance":mo.json(_v1)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _ri_folder = trial_root / "outputs/alignment/alignment-v1-relationships-2026-10-25/investigation"
    mo.stop(not (_ri_folder / "report.json").exists(), mo.md("## 28. Relationship investigation\nNo saved investigation yet. Opening this section never trains."))
    _ri = json.loads((_ri_folder / "report.json").read_text())
    _ri_tables = {}
    for _field, _groups in _ri["groups"].items():
        _ri_tables[_field] = [{"Group":_g["group"], "True class":_g.get("target", "all"),
            "Cases":_g["count"], "Qwen correct":_g["qwen_correct"], "Direct MLP correct":_g["mlp_correct"],
            "Qwen %":round(100*_g["qwen_accuracy"],1) if _g["count"] else None,
            "Direct MLP %":round(100*_g["mlp_accuracy"],1) if _g["count"] else None,
            "Class mix":str(_g["targets"])} for _g in _groups]
    _ri_cases = [{"History":_r["sample_id"], "Game":_r["game_id"], "Pair":_r["pair"],
        "Start distance ft":round(_r["start_feet"],3), "End distance ft":round(_r["end_feet"],3),
        "Net change ft":round(_r["change_feet"],3), "Target":_r["target"], "Qwen":_r["qwen"],
        "Direct MLP":_r["mlp"], "Outcome":_r["outcome"], "Question":_r["question"]} for _r in _ri["cases"]]
    mo.vstack([
        mo.md("""## 28. What is weak about the relationship alignment?

        **This section investigates saved predictions; it does not train or load any model.**
        We compare Qwen with the already-trained direct MLP on the same 150 histories.
        The direct MLP predicts a category from the two frozen vectors without going
        through Qwen. Comparing their errors helps us locate difficulties, but does
        not identify a sole cause.

        **What does relationship mean here?** All 25 attacker–defender combinations,
        A1–A5 × D1–D5. These are local slots, not assigned matchups. Only endpoint
        distance change is asked: closer / farther / unchanged. No teammate, ball,
        marking or screen question is trained yet. All 750 Training/Validation
        relationship targets were independently recalculated and agreed.

        **Main findings:** Qwen gets 63/150 correct (42%); direct MLP 82/150 (54.7%).
        Farther is weakest: 16/50 versus 33/50. There are 42 cases where the direct
        MLP succeeds and Qwen fails, 23 with the opposite pattern, and 45 where both
        fail. All generated answers use permitted words: errors are factual categories.

        **Question-design caution:** unchanged refers to the start and end only.
        Twelve of 50 unchanged cases have intermediate distance variation exceeding
        1 foot. Also, 97/150 pairs start more than 12 feet apart: this is general
        pair geometry, not automatically a close tactical interaction. Those are
        scope choices, not discovered calculation bugs. We have not tested whether
        rewording the prompt improves answers.
        """),
        mo.md("**Actual question example:** " + _ri["question_template"]),
        mo.md("**By true answer:** farther errors are substantial even for steadily increasing distances."),
        mo.ui.table(_ri_tables["target"],selection=None),
        mo.md("**How the two interfaces differ on individual cases:**"),
        mo.ui.table(_ri_tables["outcome"],selection=None),
        mo.md("**Paths and measured distances:** first stored case under each stated selection rule. Some rules select the same history; repeated panels are not additional examples. Open circle = start, square = end."),
        mo.image(_ri_folder / "paths.png"),
        mo.accordion({
            "Full findings, calculations, question design and proposed next step":mo.md((trial_root / "RELATIONSHIP_INVESTIGATION.md").read_text()),
            "All 150 answers and exact questions":mo.ui.table(_ri_cases,selection=None),
            "Every pair: only six Validation cases each":mo.ui.table(_ri_tables["pair"],selection=None),
            "By attacker slot":mo.ui.table(_ri_tables["attacker"],selection=None),
            "By defender slot":mo.ui.table(_ri_tables["defender"],selection=None),
            "By game":mo.ui.table(_ri_tables["game_id"],selection=None),
            "Initial pair distance (class mix differs)":mo.ui.table(_ri_tables["start_distance_bin"],selection=None),
            "Absolute net change":mo.ui.table(_ri_tables["absolute_change_bin"],selection=None),
            "Distance-change groups separated by true class":mo.ui.table(_ri_tables["absolute_change_bin_by_target"],selection=None),
            "Initial-distance groups separated by true class":mo.ui.table(_ri_tables["start_distance_bin_by_target"],selection=None),
            "Reversals separated by true class":mo.ui.table(_ri_tables["path_pattern_by_target"],selection=None),
            "Correct and wrong answers across distance changes":mo.image(_ri_folder / "distance_errors.png"),
            "Raw evidence, coordinates, selection rules and source hashes":mo.json(_ri)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _qt_folder = trial_root / "outputs/alignment/qwen-relationship-text-2026-10-25"
    mo.stop(not (_qt_folder / "results.json").exists(), mo.md("## 29. Can frozen Qwen answer when distances are ordinary text?\nNo completed report yet. Opening this cell never runs Qwen or trains."))
    _qt = json.loads((_qt_folder / "results.json").read_text())
    _qt_controls = json.loads((_qt_folder / "execution_controls.json").read_text()) if (_qt_folder / "execution_controls.json").exists() else {}
    _qt_summary = []
    for _condition, _metric in _qt["metrics"].items():
        _qt_summary.append({"Text condition":_condition,"Correct":_metric["correct"],"Cases":_metric["count"],
            "Accuracy %":round(100*_metric["accuracy"],1), "Outside answer vocabulary":_metric["invalid_outputs"],
            "Closer correct /50":_metric["by_class"]["closer"]["correct"],
            "Farther correct /50":_metric["by_class"]["farther"]["correct"],
            "Unchanged correct /50":_metric["by_class"]["unchanged"]["correct"]})
    _qt_rows = [{"History/example":_r["sample_id"],"Source":_r["partition"],"Pair":_r["pair"],
        "Condition":_r["condition"],"Starting ft":_r["start_text"],"Ending ft":_r["end_text"],
        "Target":_r["target"],"Qwen wrote":_r["generated"],"Correct":_r["correct"],"Full prompt":_r["prompt"]}
        for _r in _qt["predictions"]]
    mo.vstack([
        mo.md("""## 29. Can Qwen do the task when distances are ordinary text?

        **Purpose:** check the frozen language model separately from our movement
        encoder and connector. Qwen now reads starting and ending distances as
        ordinary text. Neither movement embeddings nor the trained MLP are loaded.
        No optimizer, gradients or weight updates are used.

        **Selection before inference:** first two stored Training examples per
        player-pair/answer, giving 25 × 3 × 2 = 150 histories, with 50 cases per
        answer. The same cases appear under three predeclared conditions: original
        question, simpler question with the same definitions, and original question
        with end-minus-start change supplied. These are repeated views of 150
        histories, not 450 independent examples. Three illustrative examples,
        including 20.17→27.04 feet, are reported separately. No Validation or Testing
        example is selected/evaluated; the source selection file also contains
        Validation records but only its Training list is used by this test.

        **How to interpret it:** successful text answers mean Qwen can handle these
        words/numbers under explicit evidence. They do not establish that Qwen can
        recover distances from projected embeddings, or that a different prompt
        will fix the trained connector. This Training sanity check is not directly
        comparable with the connector's Validation accuracy.
        """),
        mo.ui.table(_qt_summary,selection=None),
        mo.md("**Measured outcome:** original wording 50/150 = 33.3%; simpler wording 49/150 = 32.7%; supplying the calculated change 50/150 = 33.3%. The original question mostly produces unchanged regardless of evidence. Qwen therefore struggles with the explicit text task under our current non-thinking generation setup. Individual CPU/GPU and token/embedding checks reproduced the illustrative answers. This does not prove the connector is correct or identify the cause of every alignment error."),
        mo.md((trial_root / "QWEN_RELATIONSHIP_TEXT_TEST.md").read_text()) if (trial_root / "QWEN_RELATIONSHIP_TEXT_TEST.md").exists() else mo.md("Interpretation documentation pending."),
        mo.md("**Illustrative cases, excluded from the 150-example accuracy:**"),
        mo.ui.table([_r for _r in _qt_rows if _r["Source"]!="Training"],selection=None),
        mo.accordion({
            "Every actual answer and full prompt":mo.ui.table(_qt_rows,selection=None),
            "Incorrect answers":mo.ui.table([_r for _r in _qt_rows if not _r["Correct"]],selection=None),
            "Post-hoc CPU/GPU, individual token/embedding and simple-word controls":mo.json(_qt_controls),
            "Settings, provenance, class scores and full report":mo.json(_qt)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _rm_base = trial_root / "outputs/alignment/qwen-reader-modes-2026-10-25"
    mo.stop(not (_rm_base / "small/results.json").exists(), mo.md("## 30. Thinking mode and a conditional larger reader\nThe bounded text-only check has not saved its completed report yet. This notebook does not run it automatically."))
    _rm_reports = {"Current 0.6B":json.loads((_rm_base / "small/results.json").read_text())}
    if (_rm_base / "larger/results.json").exists():
        _rm_reports["Larger 1.7B"] = json.loads((_rm_base / "larger/results.json").read_text())
    _rm_scores = []
    _rm_examples = []
    _rm_wrong = []
    for _label, _report in _rm_reports.items():
        for _mode, _metric in _report["metrics"].items():
            _preds = [_r for _r in _report["predictions"] if _r["mode"]==_mode and _r["partition"]=="Training"]
            _rm_scores.append({"Model":_label,"Generation mode":_mode,"Correct /150":_metric["correct"],
                "Accuracy %":round(100*_metric["accuracy"],1),"Closer correct /50":_metric["by_class"]["closer"]["correct"],
                "Farther correct /50":_metric["by_class"]["farther"]["correct"],
                "Unchanged correct /50":_metric["by_class"]["unchanged"]["correct"],
                "Token-cap hits":sum(_r["hit_token_cap"] for _r in _preds),
                "Outside requested words (includes missing finals)":_metric["invalid_outputs"]})
        for _r in _report["predictions"]:
            _display = {"Model":_label,"Mode":_r["mode"],"History/example":_r["sample_id"],
                "Source":_r["partition"],"Pair":_r["pair"],"Target":_r["target"],"Final answer":_r["generated"],
                "Correct":_r["correct"],"Token cap reached":_r["hit_token_cap"],"Generated tokens":_r["generated_tokens"],"Prompt":_r["prompt"]}
            _rm_examples.append(_display)
            if not _r["correct"]:
                _rm_wrong.append(_display)
    mo.vstack([
        mo.md("""## 30. Can decoding settings, thinking mode or a larger Qwen help?

        **Same task and same evidence:** reuse the exact original-question text
        from section29 for all150 Training histories, plus three separate illustrative
        cases. No movement encoder, connector or tactical classifier is trained.

        **Thinking mode** permits Qwen to produce intermediate computation before
        its final answer. Only the final answer after the closing thinking marker
        is scored. Intermediate reasoning text is not displayed or saved. A missing
        final answer counts as wrong, not a guessed category from intermediate text.

        **Generation settings:** Qwen's official guidance recommends sampling and
        warns against greedy decoding for thinking. Non-thinking uses temperature
        0.7/top-p0.8; thinking uses 0.6/0.95; both top-k20. Sampling means answers can
        vary, so the fixed seed and batch order are recorded. These two modes change
        both the thinking switch and recommended sampling settings; this is not an
        isolated causal test of thinking alone.

        **Budget and conditional rule:** maximum512 generated tokens in thinking
        mode,16 without thinking; report cap hits. This is a cheap bounded check,
        not a maximum-capability benchmark. A heuristic sanity gate is90% overall
        and80% per class. Only if the small-model modes fail that gate do we check
        one larger1.7B model. A gate pass is not proof of general reliability or
        successful embedding alignment. The original model config/checkpoints stay
        preserved; a candidate reader gets a separate config.
        """),
        mo.ui.table(_rm_scores,selection=None),
        mo.md((trial_root / "QWEN_READER_MODES.md").read_text()) if (trial_root / "QWEN_READER_MODES.md").exists() else mo.md("Full interpretation is being finalized."),
        mo.md("**Illustrative examples, outside the150-case score:**"),
        mo.ui.table([_r for _r in _rm_examples if _r["Source"]!="Training"],selection=None),
        mo.accordion({
            "All final answers and exact questions":mo.ui.table(_rm_examples,selection=None),
            "Wrong or incomplete answers":mo.ui.table(_rm_wrong,selection=None),
            "Model revisions, generation settings, hashes and full reports":mo.json(_rm_reports)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _li_folder = trial_root / "outputs/alignment/qwen-llm-investigation-2026-10-25"
    mo.stop(not (_li_folder / "results.json").exists(), mo.md("## 31. Small-Qwen-only investigation\nThe authorized investigation has not saved its final report yet. Opening this section does not run inference or training."))
    _li = json.loads((_li_folder / ("clean_results.json" if (_li_folder / "clean_results.json").exists() else "results.json")).read_text())
    _li_table = []
    for _phase in ("skills_non_thinking","skills_thinking"):
        for _task,_metric in _li["summary"].get(_phase,{}).items():
            _li_table.append({"Phase":_phase,"Skill/question format":_task,"Trials":_metric["count"],
                "Correct":_metric["correct"],"Accuracy %":round(100*_metric["accuracy"],1),
                "Final answers":_metric["final_answers"],"Token cap hits":_metric["cap_hits"]})
    _li_controls = { _name:json.loads((_li_folder / _name).read_text()) for _name in
        ("instruction_controls.json","precision_controls.json","weight_integrity.json") if (_li_folder / _name).exists()}
    _li_analysis = json.loads((_li_folder / "analysis.json").read_text()) if (_li_folder / "analysis.json").exists() else {}
    _li_neutral = json.loads((_li_folder / "neutral_budget_followup/results.json").read_text()) if (_li_folder / "neutral_budget_followup/results.json").exists() else {}
    _li_neutral_scores = [{"A/B/C follow-up":_phase,"Correct":_metric["correct"],"Cases":_metric["count"],
        "Accuracy %":round(100*_metric["accuracy"],1),"Token cap hits":_metric["cap_hits"]}
        for _phase,_metric in [("Same24cases,2048tokens",_li_neutral.get("screen")),("Fresh30Trainingcases",_li_neutral.get("confirmation"))] if _metric]
    _li_answers = [{"Phase":_r["phase"],"Task":_r["task"],"History":_r["sample_id"],"Target":_r["target"],
        "Final answer":_r["generated"],"Correct":_r["correct"],"Token cap hit":_r["hit_token_cap"],
        "Generated tokens":_r["generated_tokens"],"Exact question":_r["prompt"]} for _r in _li["predictions"]]
    mo.vstack([
        mo.md("""## 31. Investigating the small language model itself

        **Scope:** frozen Qwen3-0.6B only. No encoder, connector, tactical labels,
        larger-model download or weight updates. These are explicit-text checks
        using Training examples and synthetic instructions, not alignment scores.

        **Decompose the question:** copy a number; copy an answer word; compare
        numbers; identify increase/decrease; map distance-change vocabulary to
        closer/farther; apply a supplied signed change; answer the original question;
        try shorter wording, neutral A/B/C labels and three examples. Each skill
        has24 trials. Some word-only controls repeat just three unique prompts
        with different draws; these are not24 independent semantic examples.

        **Thinking:** repeat families whose non-thinking accuracy is below90%,
        with512 tokens. The90% threshold is a screening heuristic, not a statistical
        reliability guarantee. A missing final answer counts as unsuccessful; only
        text after the closing thinking marker is scored. Intermediate reasoning
        is not saved. Copy-number scoring accepts numerically equal spellings but
        counts changed/rounded values separately under exact-value scoring.

        **Budget:** replay original batches containing the47 previously capped
        Training cases, keeping prompt/order/seed and increasing only the maximum
        to2048. Compare the first512-token hash to verify the same generated prefix.
        Report the47 capped cases separately; other replayed batch members are
        computational controls, not new independent evidence.

        **Implementation controls:** additional CPU tests hold execution settings
        fixed while changing system instructions, option order, precision or
        attention backend. Local weight integrity and loaded-tensor equality are
        checked. These controls rule out specific explanations, not every possible
        implementation issue. Current controls are post-hoc development analysis.
        """),
        mo.md("**Completed finding:** original-question text success is47/150 without thinking,75/150 with512 thinking tokens, and114/150 after extending the47 unfinished cases to2048. The separate A/B/C configuration reaches22/24 on screening and28/30 on fresh Training confirmation. These are reader checks, not new alignment scores. No model weights changed. The results do not establish that a larger checkpoint is necessary."),
        mo.ui.table(_li_table,selection=None),
        mo.md((trial_root / "QWEN_LLM_INVESTIGATION.md").read_text()) if (trial_root / "QWEN_LLM_INVESTIGATION.md").exists() else mo.md("Interpretation is being finalized."),
        mo.md("**Previously unfinished cases with a larger output budget:**"),
        mo.json(_li["capped_case_extension"]),
        mo.md("**Post-hoc follow-up of A/B/C wording:** A means closer, B farther and C unchanged. These are answer labels, not player slots. Its seven completed512-token answers were correct, while17cases were unfinished. The separate2048-token check tests this promising interface; a fresh30-case confirmation is conditional on passing its screening rule. Selected-subset success alone is not promoted as reliable performance.") if _li_neutral else mo.md(""),
        mo.ui.table(_li_neutral_scores,selection=None) if _li_neutral_scores else mo.md(""),
        mo.accordion({
            "All final answers and questions":mo.ui.table(_li_answers,selection=None),
            "System instructions, answer order, precision, loading and integrity checks":mo.json(_li_controls),
            "Synthesized evidence, matched-mode comparison and budget analysis":mo.json(_li_analysis),
            "A/B/C budget follow-up and conditional confirmation":mo.json(_li_neutral),
            "Protocol, matched generation scores, confirmation and full report":mo.json(_li)
        })
    ])
    return


@app.cell
def _(json, mo, trial_root):
    _ci_folder = trial_root / "outputs/alignment/connector-interface-2026-10-25"
    _ci_doc = trial_root / "CONNECTOR_INTERFACE_TEST.md"
    _ci_parts = [mo.md("""## 32. Can the better Qwen interface help our existing MLP?

    **This section reads saved files only.** It never loads Qwen, generates
    answers or trains. Our movement encoder, connector and language model keep
    their existing weights. We change the question format and how Qwen responds.

    **Embedding:** a learned numerical representation of movement. A1 and D1
    each have a separate vector; we do not give Qwen their measured distances.
    **Inference:** using the saved models to answer a question, with no learning.
    **Token budget:** maximum length of the generated response, including thinking.
    **Accuracy:** correct final answers divided by evaluated questions. A missing
    final answer counts as wrong. Thinking content is neither displayed nor scored.

    **Same-case comparison:** old word-answer interface versus new thinking/A-B-C
    interface on the same relationship examples. The plan was150 cases; the user
    stopped the run after28 because early results were poor. A=closer, B=farther,
    C=unchanged. Multiple settings change together, so this tests the combined
    interface rather than establishing which individual setting caused a change.
    """)]
    if (_ci_folder / "results.json").exists():
        _ci = json.loads((_ci_folder / "results.json").read_text())
        _ci_summary = _ci["summary"]
        _ci_base = _ci["historical_baseline"]
        _ci_count = _ci_summary["count"]
        _ci_parts.extend([
            mo.md("**Stopped at the user's request: 28/150 cases evaluated; 122 not evaluated. No training followed.**") if _ci.get("status")=="stopped_by_user_after_partial_evaluation" else mo.md("Completed inference-only comparison."),
            mo.ui.table([
                {"Interface":"Previous on SAME completed cases: word answer, thinking off, greedy", "Correct":_ci_base["correct"], "Questions":_ci_base["count"], "Accuracy %":round(100*_ci_base["accuracy"],1)},
                {"Interface":"Candidate: A/B/C, thinking on, sampling,2048 tokens", "Correct":_ci_summary["correct"], "Questions":_ci_count, "Accuracy %":round(100*_ci_summary["accuracy"],1)}
            ],selection=None),
            mo.md(f"**Change on the same cases:** {100*(_ci_summary['accuracy']-_ci_base['accuracy']):+.1f} percentage points. Final answers: {_ci_summary['completed_finals']}/{_ci_count}; valid letters: {_ci_summary['valid_letters']}/{_ci_count}; output-budget hits: {_ci_summary['cap_hits']}/{_ci_count}. Frozen inference only; optimizer updates: zero."),
            mo.ui.table([{"Meaning":{"A":"closer","B":"farther","C":"unchanged"}[_label], **_metric} for _label,_metric in _ci["by_target"].items()],selection=None),
            mo.md("**Interpretation:** not good enough to adopt as a drop-in replacement. On the partial28 cases, the new interface gets8correct versus15with the old interface;24answers are C and4are B. All28final answers are valid and uncapped. This is an ordered subset covering5of25pairs, stopped after poor results—not a full150-case estimate or proof that future connector training cannot help. The earlier text-only28/30 result remains separate. No Training or Testing evaluation, retraining or new model download occurred."),
            mo.accordion({"Final answers, old/new outcomes and questions":mo.ui.table(_ci["predictions"],selection=None),
                "Paired improvements/regressions, game scores and provenance":mo.json({k:v for k,v in _ci.items() if k!="predictions"})})
        ])
    elif (_ci_folder / "progress.json").exists():
        _ci_parts.extend([mo.md("The explicitly launched inference run is in progress; these are partial counts, not a final result."),mo.json(json.loads((_ci_folder / "progress.json").read_text()))])
    else:
        _ci_parts.append(mo.md("Final results have not been saved. This section does not start the run."))
    if _ci_doc.exists():
        _ci_parts.append(mo.md(_ci_doc.read_text()))
    mo.vstack(_ci_parts)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 33. Return to our final research questions: V1 first, optional V2 later

    **Status: proposed research sequence, not an experiment running now.**
    Our final goal is group-activity recognition. Answering movement questions
    helps us study alignment, but better answers do not automatically establish
    better activity recognition. V1's training cycle is finished; its downstream
    benefit has not been established.

    **Recommended order:** preserve V1 → evaluate the two final tasks with
    baselines → use those results to decide whether to train V2. V2 may later
    adapt the MLP to the new thinking/A-B-C interface. It has not been trained
    and is not queued. The failed interface-only test did not test V2 training.

    **Question 1: direct LLM prediction.** Give the model movement vectors and
    ask which group activity is occurring. Define whether it gets only class
    definitions, labeled examples in its prompt, or supervised activity training;
    these are different experiments. Do not provide the correct activity or
    provider event metadata. Our current trained prompt uses one or two named
    vectors, so a group-input format must be explicitly designed and documented.
    Providing all ten/eleven tokens would be an interface extension, not a format
    V1 has already learned. Window duration must also suit the chosen activities.

    **Question 2: classification from LLM representations.** Extract numerical
    hidden representations produced inside frozen Qwen, then train a small
    classifier with activity labels. These hidden states are different from the
    MLP's projected input vectors. Compare with matched classifiers using movement
    features, projected features without Qwen, and simple coordinate features.
    Keep named role vectors separate through alignment; specify their downstream
    representation rather than silently introducing team pooling.

    **Fair comparison:** use the same eligible scenes and activity-label budgets,
    game-grouped evaluation, Training-only fitting, and balanced scores/confusion
    matrices. Record earlier probe labels already consumed. Use Validation for
    development; do not repeatedly use Testing to choose the method. If V2 is
    later trained, evaluate it under the same declared downstream protocol and
    disclose any interface changes.

    **What would support our research?** An improvement on the final activity
    task over matched controls. Good classification and good direct inference
    are separate findings. A V1 failure is also useful evidence about this version;
    it does not prove all language-alignment approaches fail.

    Opening this section performs no inference, feature extraction or training.
    """)
    return


@app.cell
def _(json, mo, trial_root):
    _ac_folder = trial_root / "outputs/classification/activity-v1-2026-10-25"
    _ac_parts = [mo.md("""## 34. First V1 activity classifier: from prepared labels to predictions

    **Opening this section only reads saved reports. It never trains, generates
    text or evaluates Testing.** This is the first completed-pipeline candidate
    for classification using language representations, separate from direct LLM
    activity generation. V2 is not trained.

    The label is supplied to a small classifier's loss, separately from the Qwen
    input. Qwen sees ten named player embeddings and the same fixed instruction
    for every scene. It produces a 1,024-value hidden representation; it does not
    need to write an answer. Only the final linear classifier learns.
    """)]
    if (_ac_folder / "training_results.json").exists():
        _ac_train = json.loads((_ac_folder / "training_results.json").read_text())
        _ac_test = json.loads((_ac_folder / "testing_results.json").read_text()) if (_ac_folder / "testing_results.json").exists() else None
        _ac_counts = [{"Partition":_p,"Scenes":_m["selected"],"Picks":_m["classes"]["picks"],"Handoffs":_m["classes"]["handoffs"],"Games":len(_m["by_game"])}
            for _report in [_ac_train]+([_ac_test] if _ac_test else []) for _p,_m in _report["counts"].items()]
        _ac_scores = []
        for _name,_result in _ac_train["results"].items():
            _row = {"Representation/control":_name,"Training balanced accuracy %":round(100*_result["Training"]["balanced_accuracy"],1),
                "Validation balanced accuracy %":round(100*_result["Validation"]["balanced_accuracy"],1),"Validation macro F1 %":round(100*_result["Validation"]["macro_f1"],1)}
            if _ac_test:
                _row.update({"Testing balanced accuracy %":round(100*_ac_test["results"][_name]["balanced_accuracy"],1),
                    "Testing macro F1 %":round(100*_ac_test["results"][_name]["macro_f1"],1)})
            _ac_scores.append(_row)
        _ac_parts.extend([mo.ui.table(_ac_counts,selection=None),mo.md("**All 565 Training labels were used.** Training and Validation scenes reuse the earlier probe selection; this is not a low-label experiment. The six/two/two games stay separate. Picks includes the provider's pick-and-pop family; this is a closed two-class task with no background class."),
            mo.ui.table(_ac_scores,selection=None),mo.md("**Balanced accuracy** averages pick recall and handoff recall. **MacroF1** averages class F1 scores. The majority control has 50% balanced accuracy even when its ordinary accuracy is high. Do not compare Testing to Validation as if they contained the same scenes."),
            mo.md("**Training completed; final Testing evaluation also completed once with fixed saved heads.**") if _ac_test else mo.md("Training/Validation finished. Final Testing results have not yet been saved."),
            mo.image(str(_ac_folder / "summary.png")) if (_ac_folder / "summary.png").exists() else mo.md(""),
            mo.accordion({"Primary V1 confusion matrices and per-game results":mo.json({"Validation":_ac_train["results"]["qwen_v1"]["Validation"],"Testing":_ac_test["results"]["qwen_v1"] if _ac_test else None}),
                "Training objective history (optimizer evaluations, not epochs)":mo.json(_ac_train["training_history"]),
                "Protocol, source hashes, source labels and all Training/Validation outcomes":mo.json(_ac_train),
                "Final Testing predictions and provenance":mo.json(_ac_test) if _ac_test else mo.md("Not saved.")})])
    else:
        _ac_parts.append(mo.md("The explicitly launched classifier run has not saved its final training report yet. This cell does not start it."))
    _ac_doc = trial_root / "ACTIVITY_CLASSIFICATION_V1.md"
    if _ac_doc.exists():
        _ac_parts.append(mo.md(_ac_doc.read_text()))
    mo.vstack(_ac_parts)
    return


@app.cell
def _(json, mo, trial_root):
    _di_folder = trial_root / "outputs/classification/activity-v1-investigation-2026-10-25"
    _di_parts = [mo.md("""## 35. Paper-guided investigation of the V1 classification gap

    **Saved reports only: opening does not train, infer or access Testing.**
    The first run was a frozen-feature classifier. The official SensorLLM task
    stage also trains its projector; NETS fine-tunes its movement network. We
    therefore must distinguish our stricter initial test from their full methods.

    The investigation checks Training-only classifier selection, hidden readouts,
    player ordering, an explicit ball token, one input-scale control and a bounded
    task-adaptation copy. Original V1 and first-run results remain preserved.
    """)]
    if (_di_folder / "saved_feature_diagnostics.json").exists():
        _di_cpu = json.loads((_di_folder / "saved_feature_diagnostics.json").read_text())
        _di_parts.extend([mo.md("**Classifier capacity check:** regularization is chosen using only the six Training games. Held-out Training folds fit their own scaling/PCA. These are development Validation results, not new Testing results."),
            mo.ui.table([{"Feature/control":_n,"Chosen L2":_r["selected_fit"]["l2"],
                "Training balanced accuracy %":round(100*_r["selected_fit"]["Training"]["balanced_accuracy"],1),
                "Validation balanced accuracy %":round(100*_r["selected_fit"]["Validation"]["balanced_accuracy"],1)} for _n,_r in _di_cpu["results"].items()],selection=None)])
    if (_di_folder / "readout_diagnostics.json").exists():
        _di_ro = json.loads((_di_folder / "readout_diagnostics.json").read_text())
        _di_parts.extend([mo.md("**Frozen readout checks:** same original scenes and fixed classifier settings. Alternative readouts and adding an unaligned ball token did not improve the original 64.0% Validation result."),
            mo.ui.table([{"Readout/input":_n,"Dimension":_r["dimension"],"Training balanced accuracy %":round(100*_r["Training"]["balanced_accuracy"],1),
                "Validation balanced accuracy %":round(100*_r["Validation"]["balanced_accuracy"],1)} for _n,_r in _di_ro["results"].items()],selection=None),
            mo.md("**Order matters:** reversing player lines while preserving each name/vector pair changes46/184 Validation predictions. The unchanged classifier falls from64.0% to55.9%. The scene and activity did not change. This is a measured weakness; it does not establish ordering as the sole cause of the gap.")])
    if (_di_folder / "task_adaptation.json").exists():
        _di_task = json.loads((_di_folder / "task_adaptation.json").read_text())
        _di_parts.extend([mo.md("**Task-aware diagnostic:** same fresh head initialization, scenes, batches, scaling and head optimizer. Only one branch updates a COPY of the aligned MLP. Eight fixed epochs; no Validation during updates or checkpoint selection. This is supervised task adaptation, not a completed V2 language-alignment run."),
            mo.ui.table([{"Partition":_p,"Branch":_n,"Balanced accuracy %":round(100*_r["balanced_accuracy"],1),"Macro F1 %":round(100*_r["macro_f1"],1),
                "Confusion: rows actual picks/handoffs":_r["confusion_matrix"]} for _p,_branches in _di_task["results"].items() for _n,_r in _branches.items()],selection=None)])
    elif (_di_folder / "task_progress.json").exists():
        _di_parts.extend([mo.md("The explicitly launched bounded task-adaptation run has not saved its final result yet."),mo.json(json.loads((_di_folder / "task_progress.json").read_text()))])
    if (_di_folder / "scale_control.json").exists():
        _di_scale = json.loads((_di_folder / "scale_control.json").read_text())
        _di_parts.extend([mo.md("**One post-hoc scale control:** its factor uses Training/model statistics, not activity labels or Validation. Continuous vectors do not necessarily need word-like norms; this test checks rather than assumes the consequence."),mo.json(_di_scale)])
    _di_doc = trial_root / "ACTIVITY_V1_INVESTIGATION.md"
    if _di_doc.exists():
        _di_parts.append(mo.md(_di_doc.read_text()))
    mo.vstack(_di_parts)
    return


@app.cell
def _(json, mo, trial_root):
    _ua_folder = trial_root / "outputs/classification/activity-no-alignment-2026-10-25"
    _ua_parts = [mo.md("""## 36. Does prior language alignment help? The task-only control

    **This section reads saved files only.** Both versions use the SAME trained
    LSTM/Transformer and frozen Qwen. The new control skips only MLP language
    alignment, then trains its fresh connector and classifier on activity labels.

    **With alignment:** trained movement encoder → V1 MLP start → Qwen → classifier.
    **Without alignment:** same movement encoder → fresh MLP start → Qwen → classifier.

    Both train the MLP and the same initial random classifier on all565Training
    scenes for8epochs, with the same batch order and optimization settings.
    Each branch fits normalization on its own initial Training features using the
    same rule. We compare final Validation results, without new Testing use.
    This differs from keeping a random connector permanently frozen.
    """)]
    if (_ua_folder / "results.json").exists():
        _ua = json.loads((_ua_folder / "results.json").read_text())
        _ua_rows = []
        for _p in ("Training","Validation"):
            for _name,_m in [("With prior language alignment",_ua["aligned_task_reference"][_p]),("Without prior language alignment",_ua["results"][_p])]:
                _ua_rows.append({"Partition":_p,"Starting point":_name,"Balanced accuracy %":round(100*_m["balanced_accuracy"],1),
                    "Macro F1 %":round(100*_m["macro_f1"],1),"Pick recall %":round(100*_m["recall"][0],1),
                    "Handoff recall %":round(100*_m["recall"][1],1)})
        _ua_delta = 100*(_ua["aligned_task_reference"]["Validation"]["balanced_accuracy"]-_ua["results"]["Validation"]["balanced_accuracy"])
        _ua_parts.extend([mo.ui.table(_ua_rows,selection=None),
            mo.md(f"**Aligned minus task-only Validation balanced accuracy: {_ua_delta:+.2f} percentage points.** This is one initialization and a fixed activity-training budget on previously used development games, not a general significance or convergence result. Direct generated activity answers remain a separate question."),
            mo.accordion({"Per-epoch Training objectives and protocol":mo.json({"history":_ua["history"],"protocol":_ua["protocol"],"training_config":_ua["training_config"]}),
                "Confusion matrices, game scores and paired scene outcomes":mo.json({"results":_ua["results"],"paired_outcomes":_ua["paired_outcomes"]}),
                "Comparison verification":mo.json(json.loads((_ua_folder / "comparison.json").read_text())) if (_ua_folder / "comparison.json").exists() else mo.md("Not saved yet.")})])
    elif (_ua_folder / "progress.json").exists():
        _ua_parts.extend([mo.md("The explicitly launched run is in progress; this cell does not start or resume it."),mo.json(json.loads((_ua_folder / "progress.json").read_text()))])
    else:
        _ua_parts.append(mo.md("Final control results have not been saved."))
    _ua_doc = trial_root / "ALIGNMENT_USEFULNESS_CONTROL.md"
    if _ua_doc.exists():
        _ua_parts.append(mo.md(_ua_doc.read_text()))
    mo.vstack(_ua_parts)
    return


@app.cell
def _(json, mo, trial_root):
    _nf_dir = trial_root / "outputs/classification/activity-finetune-nets-2026-10-25"
    _nf_parts = [mo.md("""## 37. NETS-style labeled-data fine-tuning

    **Saved results only; opening never trains or evaluates Testing.**
    We start from the learned epoch-277 movement encoder, then allow its LSTM,
    role projection and Transformer to learn from activity labels. We sum the
    attackers, separately sum defenders, retain the ball vector and train a
    linear classifier on the resulting 288 values. No connector or Qwen is used.

    This is **fine-tuning**: continue learning from a pretrained starting point
    using a new target (pick/handoff), rather than future movement prediction.
    The original forecasting encoder checkpoint remains preserved.
    """)]
    if (_nf_dir / "results.json").exists():
        _nf = json.loads((_nf_dir / "results.json").read_text())
        _nf_parts.extend([mo.md(f"**Selected epoch {_nf['selected_epoch']}; last epoch {_nf['last_epoch']}; stopping: {_nf['stop_reason']}.** Selection uses Validation balanced accuracy, with lower weighted cross-entropy for exact ties. Patience is 8 epochs without a meaningful improvement; maximum 30 epochs. This differs from earlier fixed eight-epoch diagnostics."),
            mo.ui.table([{"Partition":_p,"Scenes":_m["samples"],"Balanced accuracy %":round(100*_m["balanced_accuracy"],1),
                "Macro F1 %":round(100*_m["macro_f1"],1),"Pick recall %":round(100*_m["recall"][0],1),
                "Handoff recall %":round(100*_m["recall"][1],1)} for _p,_m in _nf["results"].items()],selection=None),
            mo.image(str(_nf_dir / "learning_curve.png")) if (_nf_dir / "learning_curve.png").exists() else mo.md(""),
            mo.accordion({"Confusion matrices and game-level results":mo.json(_nf["results"]),
                "Epoch history and complete provenance":mo.json(_nf)})])
    else:
        _nf_parts.append(mo.md("The explicitly launched NETS-style run has not saved its final report yet."))
    mo.vstack(_nf_parts)
    return


@app.cell
def _(json, mo, trial_root):
    _jf_dir = trial_root / "outputs/classification/activity-finetune-joint-2026-10-25"
    _jf_parts = [mo.md("""## 38. Joint encoder + V1 MLP + classifier fine-tuning

    **Saved reports only; no automatic training, model loading or Testing.**
    Start independently from the ORIGINAL epoch-277 encoder and ORIGINAL V1 MLP,
    not from the NETS-updated encoder. Ten separately named player tokens and the
    fixed scene instruction enter frozen Qwen. Its last input token's hidden
    representation feeds a linear activity classifier.

    The encoder, connector and classifier all learn from activity labels. Qwen's
    weights stay fixed, but gradients pass through its computations to the MLP
    and encoder. A fixed model can pass a learning signal without its own weights
    being updated. This is our joint extension, not an exact SensorLLM reproduction.
    Original V1 and earlier diagnostic checkpoints remain preserved.
    """)]
    if (_jf_dir / "results.json").exists():
        _jf = json.loads((_jf_dir / "results.json").read_text())
        _jf_parts.extend([mo.md(f"**Selected epoch {_jf['selected_epoch']}; last epoch {_jf['last_epoch']}; stopping: {_jf['stop_reason']}.** Same 30-epoch cap / patience 8 policy as the new NETS-style experiment. Realized compute, readout dimensions and explicit ball access differ; this is a method comparison, not a pure LLM ablation."),
            mo.ui.table([{"Partition":_p,"Scenes":_m["samples"],"Balanced accuracy %":round(100*_m["balanced_accuracy"],1),
                "Macro F1 %":round(100*_m["macro_f1"],1),"Pick recall %":round(100*_m["recall"][0],1),
                "Handoff recall %":round(100*_m["recall"][1],1)} for _p,_m in _jf["results"].items()],selection=None),
            mo.image(str(_jf_dir / "learning_curve.png")) if (_jf_dir / "learning_curve.png").exists() else mo.md(""),
            mo.accordion({"Confusion matrices and game-level results":mo.json(_jf["results"]),"Training history, parameter changes and source hashes":mo.json(_jf)})])
    elif (_jf_dir / "progress.json").exists():
        _jf_parts.extend([mo.md("The explicitly launched joint run is in progress. These are saved progress values, not a final result."),mo.json(json.loads((_jf_dir / "progress.json").read_text()))])
    else:
        _jf_parts.append(mo.md("Final results have not been saved; opening this cell does not start the run."))
    _jf_doc = trial_root / "ACTIVITY_FINETUNING.md"
    if _jf_doc.exists():
        _jf_parts.append(mo.md(_jf_doc.read_text()))
    mo.vstack(_jf_parts)
    return


@app.cell
def _(json, mo, trial_root):
    _fm_dir = trial_root / "outputs/classification/activity-finetune-frozen-mlp-2026-10-25"
    _fm_parts = [mo.md("""## 39. Train the encoder and classifier; freeze the V1 MLP and Qwen

    **Read-only saved records. This cell never trains or loads a model.**
    This is the variant you intended: keep the learned translation fixed, and
    let the encoder adapt to activity labels through that fixed language path.
    It starts from original encoder277 and V1, independently of sections37–38.
    """), mo.md((trial_root / "ACTIVITY_FROZEN_MLP.md").read_text())]
    if (_fm_dir / "results.json").exists():
        _fm = json.loads((_fm_dir / "results.json").read_text())
        _fm_parts.extend([mo.md(f"**Selected epoch {_fm['selected_epoch']}; stopped at {_fm['last_epoch']} ({_fm['stop_reason']}).**"),
            mo.ui.table([{"Partition": _p, "Balanced accuracy %":round(100*_r["balanced_accuracy"],2),
                "Macro F1 %":round(100*_r["macro_f1"],2), "Pick recall %":round(100*_r["recall"][0],2),
                "Handoff recall %":round(100*_r["recall"][1],2)} for _p,_r in _fm["results"].items()],selection=None),
            mo.image(str(_fm_dir / "learning_curve.png")) if (_fm_dir / "learning_curve.png").exists() else mo.md(""),
            mo.accordion({"Full saved results, gradients, frozen-weight checks and histories":mo.json(_fm)})])
    elif (_fm_dir / "progress.json").exists():
        _fm_parts.append(mo.json(json.loads((_fm_dir / "progress.json").read_text())))
    mo.vstack(_fm_parts)
    return


@app.cell
def _(json, mo, trial_root):
    _ov_path = trial_root / "outputs/classification/activity-experiment-overview-2026-10-25.json"
    _ov_parts = [mo.md("""## 40. What have all our activity experiments shown?

    **Saved Training/Validation scores only; no new training, inference or Testing.**
    These experiments address pick-versus-handoff classification. Forecasting
    errors and movement-language question accuracy measure different tasks and
    cannot be compared as if they were activity accuracy. Direct generated LLM
    activity prediction has not yet been evaluated.

    Every row uses the same565 Training and184 Validation scenes. Compare within
    a matched group first: optimization, regularization, pooling, ball access
    and checkpoint selection vary across groups. Repeatedly consulted Validation
    results are development evidence, not a final independent benchmark.
    """)]
    if _ov_path.exists():
        _ov = json.loads(_ov_path.read_text())
        for _group in ["Earlier movement probes", "Original baselines", "Matched 8-epoch experiment", "Encoder fine-tuning"]:
            _ov_parts.extend([mo.md("### " + _group),mo.ui.table([
                {"Experiment":_r["experiment"],"What learned":_r["trainable"],
                 "Training balanced accuracy %":round(100*_r["Training"]["balanced_accuracy"],2),
                 "Validation balanced accuracy %":round(100*_r["Validation"]["balanced_accuracy"],2),
                 "Validation handoff recall %":round(100*_r["Validation"]["recall"][1],2),
                 "Protocol":_r["protocol"]} for _r in _ov["rows"] if _r["group"]==_group],selection=None)])
        _ov_parts.append(mo.accordion({"All exploratory readout, scale, regularization and order controls":mo.ui.table([
            {"Experiment":_r["experiment"],"Validation balanced accuracy %":round(100*_r["Validation"]["balanced_accuracy"],2),
             "Protocol":_r["protocol"]} for _r in _ov["rows"] if _r["group"]=="Diagnostics"],selection=None),
            "Sources and complete unrounded metrics":mo.json(_ov)}))
    _ov_doc = trial_root / "ACTIVITY_EXPERIMENT_OVERVIEW.md"
    if _ov_doc.exists():
        _ov_parts.append(mo.md(_ov_doc.read_text()))
    mo.vstack(_ov_parts)
    return


@app.cell
def _(json, mo, trial_root):
    _bp_dir = trial_root / "outputs/classification/activity-diagnosis-sequence-2026-10-25"
    _bp_parts = [mo.md("""## 41. Where does the activity information become less accessible?

    **Saved reports only. No model inference, training, downloads or Testing.**
    The original frozen encoder, V1 MLP and Qwen see the same histories. Sum the
    five attacker vectors and five defender vectors at each stage, then use the
    same Training-game classifier selection. Optional PCA compresses every stage
    to32dimensions, fitted separately inside Training folds.

    A lower linear-probe score means harder-to-recover activity information for
    this classifier. It does not prove that all information was destroyed.
    """)]
    if (_bp_dir / "bottleneck.json").exists():
        _bp = json.loads((_bp_dir / "bottleneck.json").read_text())
        _bp_parts.append(mo.ui.table([{"Representation": _n,"Dimensions":_r["dimension"],"Chosen L2":_r["l2"],
            "Training balanced accuracy %":round(100*_r["metrics"]["Training"]["balanced_accuracy"],2),
            "Validation balanced accuracy %":round(100*_r["metrics"]["Validation"]["balanced_accuracy"],2)}
            for _n,_r in _bp["results"].items()],selection=None))
        if (_bp_dir / "bottleneck.png").exists():
            _bp_parts.append(mo.image(str(_bp_dir / "bottleneck.png")))
        _bp_parts.append(mo.accordion({"Full fold scores, class errors and source hashes":mo.json(_bp)}))
    mo.vstack(_bp_parts)
    return


@app.cell
def _(json, mo, trial_root):
    diagnosis_case_folder = trial_root / "outputs/classification/activity-diagnosis-sequence-2026-10-25"
    _di_path = diagnosis_case_folder / "disagreements.json"
    diagnosis_case_rows = json.loads(_di_path.read_text())["examples"] if _di_path.exists() else []
    diagnosis_case_select = mo.ui.dropdown(options=[str(_e["index"]) for _e in diagnosis_case_rows],
        value=str(diagnosis_case_rows[0]["index"]) if diagnosis_case_rows else None,label="Saved example index")
    mo.vstack([mo.md("""## 42. Inspect geometry/Qwen disagreements

    These24examples were selected deterministically: up to3perclass per agreement
    group, ordered by a hash of window IDs. They are not selected for attractive
    plots. Blue trails are attackers, red defenders, black ball; dots mark the
    final observed position. The right plot gives planar distance to each attacker.

    A change in the nearest attacker is a coordinate proxy, **not confirmed
    possession or a pass**. Provider activity labels are not expert ground truth.
    We cannot declare a label wrong from closeness alone. Browse to inspect
    what is present in the actual1.08second observed history.
    """),diagnosis_case_select])
    return diagnosis_case_folder, diagnosis_case_rows, diagnosis_case_select


@app.cell
def _(diagnosis_case_folder, diagnosis_case_rows, diagnosis_case_select, mo):
    _case = next((_e for _e in diagnosis_case_rows if str(_e["index"])==diagnosis_case_select.value),None)
    mo.vstack([mo.image(str(diagnosis_case_folder / _case["plot"])),mo.json(_case)]) if _case else mo.md("No saved case is selected.")
    return


@app.cell
def _(json, mo, trial_root):
    _le_dir = trial_root / "outputs/classification/activity-diagnosis-sequence-2026-10-25"
    _le_parts = [mo.md("""## 43. Does alignment help when fewer activity labels are available?

    **Read-only. The explicitly launched runs train copies of the MLP and head;
    opening this section never starts training.**

    Compare aligned V1 against a fresh MLP using the SAME selected labels, initial
    head, local batch orders, eight epochs and optimizer. Encoder and Qwen stay
    fixed. Each branch fits scaling on its own SELECTED Training histories only.
    Three nested label-subset seeds vary the examples, not network initialization.

    Nominal10/25/50% subsets contain58/140/281scenes and64/144/288updates after
    eight epochs.100% reuses the existing565scene/568update pair. These are
    fixed-epoch curves, not equal compute or convergence comparisons. Earlier
    full-label project development informed this retrospective diagnostic.
    """)]
    if (_le_dir / "summary.json").exists():
        _le = json.loads((_le_dir / "summary.json").read_text())
        _le_parts.append(mo.ui.table([{"Nominal labels %":100*_r["fraction"],"Scenes":_r["scenes"],
            "Aligned mean Validation BACC %":round(100*_r["branches"]["aligned"]["Validation_mean_balanced_accuracy"],2),
            "Aligned subset SD %":round(100*_r["branches"]["aligned"]["subset_sample_sd"],2) if _r["branches"]["aligned"]["subset_sample_sd"] is not None else "one reused run",
            "Fresh mean Validation BACC %":round(100*_r["branches"]["fresh"]["Validation_mean_balanced_accuracy"],2),
            "Fresh subset SD %":round(100*_r["branches"]["fresh"]["subset_sample_sd"],2) if _r["branches"]["fresh"]["subset_sample_sd"] is not None else "one reused run",
            "Geometry baseline mean %":round(100*_r["baseline_means"]["geometry"],2),
            "Movement baseline mean %":round(100*_r["baseline_means"]["movement_pool_ball"],2)} for _r in _le["label_efficiency"]],selection=None))
        if (_le_dir / "label_efficiency.png").exists():
            _le_parts.append(mo.image(str(_le_dir / "label_efficiency.png")))
        _le_parts.extend([mo.md("""### Post-hoc control: keep the encoder AND MLP frozen

        With scarce labels, does training only the classifier generalize better?
        These controls use the same subset, initial head, scaling rule, batches
        and eight epochs. They were added after observing overfitting. Six CPU/MPS
        replay cases give identical predictions. This differs from section39,
        where the encoder was trainable. No new LLM inference was needed.
        """),mo.ui.table([{"Labels %":100*_r["fraction"],
            "Aligned frozen-MLP head-only mean BACC %":round(100*_r["posthoc_head_only"]["aligned"]["Validation_mean_balanced_accuracy"],2),
            "Fresh frozen-MLP head-only mean BACC %":round(100*_r["posthoc_head_only"]["fresh"]["Validation_mean_balanced_accuracy"],2),
            "Aligned MLP+head mean BACC %":round(100*_r["branches"]["aligned"]["Validation_mean_balanced_accuracy"],2)}
            for _r in _le["label_efficiency"] if "posthoc_head_only" in _r],selection=None)])
        _le_parts.append(mo.accordion({"Full paired subset scores and limits":mo.json(_le)}))
    elif (_le_dir / "label_efficiency/progress.json").exists():
        _le_parts.extend([mo.md("The authorized runs are still in progress. These values are saved progress, not a final conclusion."),mo.json(json.loads((_le_dir / "label_efficiency/progress.json").read_text()))])
    mo.vstack(_le_parts)
    return


@app.cell
def _(mo, trial_root):
    _sq_doc = trial_root / "ACTIVITY_DIAGNOSIS_SEQUENCE.md"
    mo.vstack([mo.md("## 44. Diagnosis: evidence, limitations and the next targeted change"),mo.md(_sq_doc.read_text())]) if _sq_doc.exists() else mo.md("Saved sequence documentation is not present yet.")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 45. Our next step: plan V2 language alignment from V1

    **Decision recorded on 27 October 2026. This section documents the plan;
    it does not launch training. Our methodology is still evolving.**

    Our final research questions remain whether tracking embeddings can support
    direct LLM activity prediction and whether LLM representations improve
    activity classification. Movement-language questions are an intermediate
    teaching task. Direct generated activity recognition remains untested.

    ### Why continue, and why change the alignment?

    V1 has useful features: frozen aligned features beat frozen fresh-MLP
    features in all nine paired reduced-label cases. However, our language route
    still trails the geometry baseline. At 140 labels, keeping V1 frozen and
    training only the classifier averaged **63.42% Validation balanced accuracy**;
    updating the MLP and classifier averaged **54.68%**. This supports preserving
    V1 as a reference and treating scarce-label MLP adaptation cautiously.
    It does not mean all MLP training is harmful: at the earlier full 565-label
    budget, adaptation scored 68.47% versus 64.87% for its matched frozen control.

    In a separate matched-probe procedure, geometry with ball features scored
    **81.19%**, versus **66.64%** without direct ball features. MLP team sums
    scored **71.36%**, versus **62.74%** after Qwen. These findings motivate
    testing explicit ball and temporal relationships, but do not prove either
    missing ball alignment or Qwen is the single cause. Different fitting
    procedures across these comparisons must not be mixed.

    ### Will V2 start from scratch?

    **Our planned first V2 starts from a separate copy of the ORIGINAL saved V1
    MLP parameters.** Parameters are the learned weights and biases. Initializing
    from V1 means continuing from its existing movement-language mapping rather
    than starting with random numbers. Keep the original movement encoder
    (epoch 277) and Qwen3-0.6B frozen initially: only the copied MLP learns.

    Use the original V1 alignment checkpoint, **not** any connector or encoder
    already fine-tuned on pick/handoff activity labels. Preserve the original
    checkpoints so every comparison can be repeated. A randomly initialized V2
    could later test whether V1 initialization helps; it is not the first step.

    Continue teaching existing player movement questions alongside the new
    questions. Reusing old questions is called **replay**: it helps prevent
    **forgetting**, where new training damages previously learned abilities.
    We must measure old-question performance; replay is not a guarantee.
    This training uses coordinate-derived answers, unlike the earlier supervised
    activity adaptation that used scarce pick/handoff labels.

    ### What should the new examples teach?

    Preserve separate named object embeddings rather than immediately pooling
    everyone into one vector. Candidate additions are explicit ball movement,
    player–ball distances, and changes in relationships through the observed
    history. The precise token format and question mixture are still to be agreed.
    An explicit Ball token would use the frozen encoder's ball output through
    the shared MLP; its usefulness must be tested rather than assumed.

    **Illustrative example only, not a measurement from a selected scene:**

    - At the start, ball-to-A2 distance is 2 ft and ball-to-A4 distance is 8 ft.
    - At the end, these distances are 9 ft and 1 ft respectively.
    - Question: “Which of A2 and A4 is nearer to the ball at the start and end?”
    - Target: “A2 at the start; A4 at the end.”

    At each time, planar distance is
    `sqrt((player_x - ball_x)**2 + (player_y - ball_y)**2)`.
    Compare distances to obtain the answer. To claim the nearest of all five
    attackers, calculate all five distances. Near ties need an explicit ambiguity
    rule before dataset generation. A nearest-player change does not establish
    possession, a pass or a handoff. Ball coordinates can be extrapolated; the
    selected Validation ball flags were all extrapolated, so uncertainty matters.

    ### The sequence we will follow, and the reason for each step

    1. **Design a small question set and show complete real Training examples.**
       Display the observed coordinates, calculations, named embeddings, question
       and target answer. Use only the history actually supplied to the encoder;
       do not calculate targets from future frames or activity-label metadata.
       This makes the task inspectable before generating many training pairs.
    2. **Test frozen Qwen with explicit text facts first.** Give it the relevant
       distances or descriptions and the same questions. If it struggles with
       clear text, embedding translation may not fix the task. Success with text
       would make an embedding-interface investigation more informative.
       Agree the answer format and evaluation rules before training.
    3. **Train a bounded V2 copy from V1 if the text checks support the task.**
       Mix old movement questions with new ball/relationship questions, keeping
       encoder and Qwen frozen. Set the mixture, training budget and checkpoint
       selection rule before launching. Fit on Training games and monitor both
       old and new question families on Validation for learning and forgetting.
    4. **Evaluate activity recognition with matched controls.** Compare V1 and V2
       using the same scenes, label subsets and classifier procedure. Include a
       direct movement baseline with the same ball information, so a gain from
       simply adding ball input is not attributed to language alignment. Compare
       representations before and after Qwen. Keep the frozen-V1 head-only
       low-label reference; study player-order augmentation as a separate change.

    Evaluate coordinate facts and answer meaning using predefined rules, not
    only exact wording. Better QA alone is insufficient: V2 must also demonstrate
    downstream value for our activity research question. Reused Validation is
    development evidence; no new Testing evaluation is part of this plan.

    **Handoff to the next chat:** start with step 1: propose the small V2 question
    set and calculate complete examples from real Training histories. Then perform
    the explicit-text sanity check before deciding the training specification.
    No V2 training, model download or direct activity-generation run has started.
    The detailed completed investigation is in section 44 and
    `ACTIVITY_DIAGNOSIS_SEQUENCE.md`.
    """)
    return


@app.cell
def _(json, mo, trial_root):
    _ball_v2_path = trial_root / "outputs/alignment/ball-relationship-basic-2026-10-27/results.json"
    _ball_v2_short_path = trial_root / "outputs/alignment/ball-relationship-likelihood-2026-10-27/results.json"
    _ball_v2_doc = trial_root / "BALL_RELATIONSHIP_V2_PLAN.md"
    mo.stop(not (_ball_v2_path.exists() and _ball_v2_short_path.exists() and _ball_v2_doc.exists()),
            mo.md("## 46. Ball relationship text checks and V2 design\nSaved results are not available yet. This section never starts inference or training."))
    _ball_v2_results = json.loads(_ball_v2_path.read_text())
    _ball_v2_short = json.loads(_ball_v2_short_path.read_text())
    _ball_v2_short_rows = [{"Family": _f, "Non-thinking choice accuracy": _m["accuracy"],
                            "Non-thinking generation accuracy": _ball_v2_short["free_generation"][_f]["accuracy"]}
                           for _f, _m in _ball_v2_short["confirmation"].items()]
    _ball_v2_rows = []
    for _ball_v2_family, _ball_v2_metric in _ball_v2_results["confirmation"].items():
        _ball_v2_rows.append({"Family": _ball_v2_family,
                              "Selected format": _ball_v2_results["winners"][_ball_v2_family],
                              "Fresh Training correct": _ball_v2_metric["correct"],
                              "Questions": _ball_v2_metric["count"],
                              "Thinking accuracy": _ball_v2_metric["accuracy"],
                              "Text gate passed": _ball_v2_results["gate_pass"][_ball_v2_family]})
    mo.vstack([
        mo.md("## 46. Ball relationship text checks and V2 design — 27 October 2026\nFrozen Qwen text checks only; no MLP training, Validation/Testing inference or download. Numerical text is privileged evidence, not an embedding-alignment score. The proposed incremental sequence begins with a bounded interface pilot and keeps V1 unchanged."),
        mo.md("**Original short-answer interface:**"),
        mo.ui.table(_ball_v2_short_rows, selection=None),
        mo.md("**Final basic-task thinking confirmation:**"),
        mo.ui.table(_ball_v2_rows, selection=None),
        mo.accordion({"Complete findings, real examples and proposed training stages": mo.md(_ball_v2_doc.read_text())})
    ])
    return


@app.cell
def _(mo, trial_root):
    _v1_ball_tomorrow = trial_root / "V1_BALL_CONTINUATION_PLAN.md"
    mo.stop(not _v1_ball_tomorrow.exists(), mo.md("## 47. Tomorrow's V1 ball-continuation plan\nThe saved plan is not available. Opening this section never trains."))
    mo.vstack([
        mo.md("## 47. Protocol for 28 October 2026: V1 plus ball QA, original interface\nThis supersedes the thinking-interface training proposal in section 46. A separate original-V1 MLP copy learns with encoder/Qwen frozen and thinking off: all 1,800 old questions plus 600 Ball questions, then all 2,400 plus 600 player–ball questions; four fixed epochs per stage, no separate pilot. Both alignment stages have now completed; section 49 reports the saved results and stage reviews. This section never starts training."),
        mo.md(_v1_ball_tomorrow.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _v2_separate_plan = trial_root / "V2_TRAINING_PLAN.md"
    mo.stop(not _v2_separate_plan.exists(), mo.md("## 48. Separate V2 plan after V1\nThe saved plan is not available. This section never starts work."))
    mo.vstack([
        mo.md("## 48. V2 after V1: selected larger backbone, NEW MLP\nV1 extends its learned MLP. V2 starts an independently initialized MLP for the selected backbone, reuses the frozen original movement encoder, and retains earlier questions throughout its own cumulative curriculum. First select the reader using Training-only text checks; no download or training is started by this section. Current V1 plan in section 47 remains unchanged."),
        mo.md(_v2_separate_plan.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _v1_ball_results = trial_root / "V1_BALL_EXTENSION_RESULTS.md"
    mo.stop(not _v1_ball_results.exists(), mo.md("## 49. V1 Ball extension results\nNo saved report yet. This section never trains."))
    mo.vstack([
        mo.md("## 49. V1 cumulative Ball extension — 28 October 2026\nUser-authorized execution of section 47. This section reads saved reports only; opening it never runs training or evaluation."),
        mo.md("\n".join(_v1_ball_line for _v1_ball_line in _v1_ball_results.read_text().splitlines()
                        if not _v1_ball_line.startswith("![Validation curves]"))),
        mo.accordion({"Saved validation curves": mo.vstack([
            mo.image(_v1_ball_curve)
            for _v1_ball_curve in sorted((trial_root / "outputs/alignment/alignment-v1-ball-old-interface-2026-10-28").glob("stage*/validation_curve.png"))
        ])})
    ])
    return


@app.cell
def _(mo, trial_root):
    _v2_reader_report = trial_root / "V2_READER_PREFLIGHT.md"
    mo.stop(not _v2_reader_report.exists(), mo.md("## 50. V2 reader and gradient preflights\nNo saved review yet. This section never runs models or training."))
    mo.vstack([
        mo.md("## 50. Historical V2 reader review and non-training gradient preflight\nThese checks took zero MLP optimizer steps. The user subsequently authorized the FULL non-thinking curriculum despite the reader limitations; current training results are in section 51. Saved results only."),
        mo.md(_v2_reader_report.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _v2_cumulative_report = trial_root / "V2_INCREMENTAL_RESULTS.md"
    mo.stop(not _v2_cumulative_report.exists(), mo.md("## 51. Full non-thinking V2 curriculum\nNo saved progress yet. This section never starts training."))
    mo.vstack([
        mo.md("## 51. Full V2: fresh MLP, Qwen3-1.7B, all five cumulative stages\nThinking mode is reserved for V3. Exact earlier questions retained throughout; matched classification follows all stages. Saved reports only."),
        mo.md(_v2_cumulative_report.read_text()),
        mo.accordion({"Saved Validation curves": mo.vstack([
            mo.image(_v2_cumulative_curve)
            for _v2_cumulative_curve in sorted((trial_root / "outputs/alignment/alignment-v2-cumulative-qwen1.7b-nonthinking-2026-10-28").glob("stage*/validation_curve.png"))
        ])})
    ])
    return


@app.cell
def _(mo, trial_root):
    _v2_layer_report = trial_root / "V2_LAYER_READOUT_RESULTS.md"
    mo.stop(not _v2_layer_report.exists(), mo.md("## 52. Frozen V2 layer comparison\nNo completed saved result yet. This section never runs models or fits heads."))
    mo.vstack([
        mo.md("## 52. Which Qwen layer represents the activity best?\nThe same completed V2 MLP and inputs, with middle/late/final readouts. Layer choices use Training-game cross-validation. Saved results only; no alignment retraining or thinking."),
        mo.md(_v2_layer_report.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _v2_temporal_plan = trial_root / "V2_TEMPORAL_TEAM_TOMORROW_PLAN.md"
    mo.stop(not _v2_temporal_plan.exists(), mo.md("## 53. Next temporal team experiment\nNo saved plan yet. This section never starts work."))
    mo.vstack([
        mo.md("## 53. Plan for 29 October: temporal team alignment\nConsecutive window embeddings, NETS-style team pooling and richer temporal descriptions. Planning only; no automatic training or evaluation."),
        mo.md(_v2_temporal_plan.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _v2_supervised_report = trial_root / "V2_SUPERVISED_FINETUNING_RESULTS.md"
    mo.stop(not _v2_supervised_report.exists(), mo.md("## 54. V2 supervised activity adaptation\nNo saved result yet. This section never starts training."))
    mo.vstack([
        mo.md("## 54. V2 labeled-data fine-tuning: which components should learn?\nFour independent encoder/MLP/head freezing policies; Qwen fixed. Full565Training labels, Validation-selected checkpoints, separate from the140label experiments and tomorrow's temporal alignment. Saved results only."),
        mo.md("\n".join(_v2_supervised_line for _v2_supervised_line in _v2_supervised_report.read_text().splitlines()
                        if not _v2_supervised_line.startswith("![Validation learning curves]"))),
        mo.image(trial_root / "outputs/classification/activity-v2-supervised-finetuning-2026-10-28/learning_curves.png")
        if (trial_root / "outputs/classification/activity-v2-supervised-finetuning-2026-10-28/learning_curves.png").exists() else mo.md("")
    ])
    return


@app.cell
def _(mo, trial_root):
    _temporal_team_preparation = trial_root / "V2_TEMPORAL_TEAM_PREPARATION.md"
    mo.stop(not _temporal_team_preparation.exists(), mo.md("## 55. Temporal team inputs and questions\nNo saved preparation yet. This section never runs models or training."))
    mo.vstack([
        mo.md("## 55. Three overlapping windows: team pooling and question–answer sets\nFrozen-encoder preparation only. Saved nine-vector representation, coordinate-derived answers and unrun reader cases."),
        mo.md(_temporal_team_preparation.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _team_inventory_report = trial_root / "V2_TEMPORAL_TEAM_DATASETS.md"
    mo.stop(not _team_inventory_report.exists(), mo.md("## 56. Expanded temporal/team datasets\nNo saved inventory yet. This section never generates data or starts models."))
    mo.vstack([
        mo.md("## 56. Full data coverage and a fixed comparison budget\nEvery eligible Training/Validation history, plus a nested3000/750subset. Saved artifacts only; no training or Qwen inference."),
        mo.md(_team_inventory_report.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _team_wording_report = trial_root / "V2_TEMPORAL_TEAM_WORDING_RESULTS.md"
    mo.stop(not _team_wording_report.exists(), mo.md("## 57. Temporal/team QA wording investigation\nNo completed saved reader result yet. This section never calls a model or trains."))
    mo.vstack([
        mo.md("## 57. Which QA wording should the new representation use?\nFrozen non-thinking Qwen1.7B, Training-only screen and confirmation. Saved results; no MLP training."),
        mo.md("**The wording recommendation from this initial investigation was withdrawn.** See section58 for the controlled answer/question comparison and separate numerical diagnostics. This report preserves the original limited investigation."),
        mo.md(_team_wording_report.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _controlled_wording_report = trial_root / "V2_TEMPORAL_TEAM_WORDING_CONTROLLED_RESULTS.md"
    mo.stop(not _controlled_wording_report.exists(), mo.md("## 58. Controlled question and answer wording\nNo completed saved report yet. This section never runs a model or training."))
    mo.vstack([
        mo.md("## 58. Answer form, question phrasing and numerical reasoning\nCrossed wording screen with separate paired evidence checks. Frozen Qwen1.7B; saved results only, no MLP training."),
        mo.md(_controlled_wording_report.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _description_dataset_report = trial_root / "V2_TEMPORAL_TEAM_DESCRIPTION_DATASETS.md"
    mo.stop(not _description_dataset_report.exists(), mo.md("## 59. New description datasets\nNo saved export report yet."))
    mo.vstack([
        mo.md("## 59. Description datasets for the next alignment experiment\nSaved data export only; no training."),
        mo.md(_description_dataset_report.read_text())
    ])
    return


@app.cell
def _(mo, trial_root):
    _temporal_training_protocol = trial_root / "outputs/alignment/alignment-v2-temporal-team-mixed-2026-10-30/protocol.json"
    mo.stop(not _temporal_training_protocol.exists(), mo.md("## 60. Mixed temporal/team alignment\nNo saved training protocol yet."))
    from src.evaluation.temporal_team_training_report import render as _render_temporal_training
    mo.vstack([
        mo.md("## 60. Mixed temporal/team alignment training\nSaved-only status and results. This cell never runs training or inference."),
        mo.md(_render_temporal_training(trial_root))
    ])
    return


@app.cell
def _(mo, trial_root):
    _temporal_activity_dir = trial_root / "outputs/classification/activity-v2-temporal-team-finetuning-2026-10-31"
    mo.stop(not _temporal_activity_dir.exists(), mo.md("## 61. Temporal/team classification\nNo saved run yet."))
    from src.evaluation.activity_temporal_team_report import render as _render_temporal_activity
    mo.vstack([
        mo.md("## 61. Temporal/team supervised classification\nSaved-only progress and results; never runs training/inference."),
        mo.md(_render_temporal_activity(trial_root))
    ])
    return


@app.cell
def _(mo, trial_root):
    _temporal_testing_dir = trial_root / "outputs/classification/activity-v2-temporal-team-testing-2026-10-31"
    mo.stop(not _temporal_testing_dir.exists(), mo.md("## 62. Held-out Testing comparison\nNo authorized Testing result yet."))
    from src.evaluation.activity_temporal_team_testing_report import render as _render_temporal_testing
    mo.vstack([
        mo.md("## 62. Held-out Testing:16 fixed classifiers\nSaved results only; this cell never runs models or fits parameters."),
        mo.md(_render_temporal_testing(trial_root))
    ])
    return


@app.cell
def _(mo, trial_root):
    _label_budget_dir = trial_root / "outputs/classification/activity-nets-language-label-budget-2026-11-01"
    mo.stop(not _label_budget_dir.exists(), mo.md("## 63. NETS-style versus language alignment\nNo prepared study yet."))
    from src.evaluation.activity_label_budget_report import render as _render_label_budget
    mo.vstack([
        mo.md("## 63. Paired Training-label budgets\nSaved-only progress/results. No model inference or fitting is launched by this cell."),
        mo.md(_render_label_budget(trial_root))
    ])
    return


@app.cell
def _(mo, trial_root):
    _label_budget_investigation = trial_root / "NETS_VS_LANGUAGE_RESULTS_INVESTIGATION.md"
    mo.stop(not _label_budget_investigation.exists(), mo.md("## 64. NETS/language result investigation\nNo saved investigation yet."))
    mo.vstack([
        mo.md("## 64. Class trade-offs, seed instability and scene errors\nPost-hoc saved-result diagnostics only; no fitting or model inference."),
        mo.md(_label_budget_investigation.read_text())
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 65. Interactive misclassified-play review

    Open [the running play-review notebook](http://127.0.0.1:2718) for animated
    court replays, budget/model/seed filters and all six paired predictions.
    Source: `notebooks/classification_error_review.py`. Saved results only;
    no model inference or training. Section 64 distinguishes verified checks
    from unresolved explanations.
    """)
    return


@app.cell
def _(mo, trial_root):
    _review_path = trial_root / "EMBEDDING_RELATIONSHIP_REVIEW.md"
    mo.stop(not _review_path.exists(), mo.md("No completed embedding review yet."))
    _diagnostic = trial_root / "outputs/classification/activity-nets-language-label-budget-2026-11-01/diagnostics"
    mo.vstack([
        mo.md("""
        ## 66. Frozen embedding review — completed

        **Pooling is not the main failure point identified by these probes.**
        Precise local geometry is less recoverable from the current final Qwen
        embedding than from its nine input vectors. Keeping the three contextual
        Ball outputs improves distance recovery in the original alignment and
        all three supervised seeds. The middle layer is not a universal winner.

        Across our three seeds, linear distance-recovery R² is **0.080** for the
        current last-input readout, **0.120** for nine Qwen outputs and **0.121**
        for the three Ball outputs. **These are geometry-recovery scores, not
        new pick/handoff accuracies.** Scores remain modest, and alternatives
        have not yet been tested as activity classifiers.

        Models stayed frozen; probes fit only Training geometry. Six Training-game
        folds chose readout strength;184Validation scenes measured recovery.
        Testing was not loaded. Full protocols/results: `EMBEDDING_RELATIONSHIP_REVIEW.md`.
        """),
        mo.image(_diagnostic / "embedding_retention_stages.png"),
        mo.image(_diagnostic / "embedding_token_readouts.png"),
    ])
    return


@app.cell
def _(mo, trial_root):
    import csv as _csv
    _run = trial_root / "outputs/classification/activity-three-ball-classifier-comparison-2026-11-01"
    mo.stop(not (_run / "completion_verification.json").exists(), mo.md("Three-output classification has no completed audit yet."))
    with (_run / "comparison.csv").open() as _stream:
        _rows = list(_csv.DictReader(_stream))
    _table = []
    for _pct in [5, 10, 25, 50, 100]:
        _r = {x["method"]: x for x in _rows if x["scope"] == "alignment_only" and int(x["pct"]) == _pct}
        _table.append({"Training budget": f"{_pct}%", "Training scenes": int(_r["three_ball"]["Training_count"]),
                       **{_name: f"{float(_r[_method]['Testing_BACC_mean'])*100:.2f}%" for _name, _method in [("NETS-style", "nets_style"), ("Previous single", "previous_single"), ("Three Ball", "three_ball")]}})
    mo.vstack([
        mo.md("""
        ## 67. Three Ball outputs: classification completed

        **54 fits and Testing evaluations complete; independent audit passed.**
        This table compares classifier-only training with frozen original upstream
        models, averaged over seeds42/7/123. It uses the same nested Training
        subsets and Validation/Testing scenes for all three methods.

        At full Training data, three Ball outputs reach **85.33% ± 1.33 Testing
        balanced accuracy**, versus **78.03% ± 2.61** for the previous single
        output and **78.60% ± 4.68** for NETS-style. All three full-data seed
        comparisons improve. The advantage over NETS trades lower pick recall
        for higher handoff recall; ordinary accuracy remains higher for NETS.

        These classifier-only baselines differ from the previous jointly adapted
        pipeline comparison (**NETS76.51%, ours78.52% mean Testing BACC**).
        The separate adapted-feature three-Ball refit averages84.63% ±6.46,
        with seed scores88.88/77.19/87.83, so its gain is less consistent.
        No model was promoted. Testing was already inspected development data.
        Full report: `THREE_BALL_CLASSIFICATION_COMPARISON.md`.
        """),
        mo.ui.table(_table, selection=None),
        mo.image(_run / "learning_curves.png"),
    ])
    return


@app.cell
def _(mo, trial_root):
    _joint_dir = trial_root / "outputs/classification/activity-three-ball-joint-label-budget-2026-11-01"
    mo.stop(not (_joint_dir / "schedule.json").exists(), mo.md("Joint three-output comparison is not prepared."))
    from src.evaluation.activity_three_ball_joint_report import render as _joint_three_render
    mo.vstack([
        mo.md("""
        ## 68. Joint fine-tuning: three Ball outputs

        This is the new comparison with encoder and MLP fine-tuning enabled.
        Fifteen independent new fits use the same five Training budgets and
        seeds42/7/123 as the thirty completed NETS/single-output references.
        Qwen remains frozen. The classifier-only results above remain separate.
        This cell reads saved progress; it starts no model or training.
        """),
        mo.md(_joint_three_render(trial_root)),
    ])
    return


if __name__ == "__main__":
    app.run()
