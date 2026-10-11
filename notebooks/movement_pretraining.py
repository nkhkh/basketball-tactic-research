import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="Movement learning — prepare NETS-style examples")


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
    # First movement-learning trial: prepare the examples

    **This notebook prepares data; it does not train an LSTM or Transformer.**
    `research.py` remains our exploration notebook. Here we build the examples
    that a future PyTorch model will receive, understand their numbers, and verify
    their answers. In the editor, click **Run all** once; selections then refresh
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
    mo.vstack([mo.md("## 4. Inspect one example, before writing a model"), mo.hstack([trial_horizon, trial_partition])])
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
    tensor_button = mo.ui.run_button(label="Convert this example to PyTorch tensors (if installed)")
    mo.vstack([mo.md("""
    ## 7. Where PyTorch enters next

    The saved arrays are plain numerical data. PyTorch will represent them as
    **tensors**—arrays used by the neural network. One example has input shape
    `[10, 11, 2]` and target shape `[H, 11, 2]`. A batch of B examples adds a first
    axis: `[B, 10, 11, 2]` and `[B, H, 11, 2]`.

    The code below demonstrates conversion only if PyTorch is already installed;
    this notebook does not install packages. No LSTM, Transformer, optimizer or
    training loop is implemented. A future training cell will require its own
    explicit run button and use Training examples only.
    """), tensor_button])
    return (tensor_button,)


@app.cell
def _(mo, tensor_button, trial_pair):
    import importlib.util as _module_util
    mo.stop(_module_util.find_spec("torch") is None,
            mo.md("**PyTorch is not installed in this environment yet.** Data preparation and inspection work without it. Installing PyTorch and implementing the encoder are the next separate step."))
    mo.stop(not tensor_button.value, mo.md("Use the button to inspect tensor shapes; no training will run."))
    import torch as _torch
    _x = _torch.tensor(trial_pair["input_xy"], dtype=_torch.float32)
    _y = _torch.tensor(trial_pair["target_velocity"], dtype=_torch.float32)
    mo.md(f"Input tensor: `{list(_x.shape)}` · target tensor: `{list(_y.shape)}` · dtype: `{_x.dtype}` · device: `{_x.device}`. No weights were trained.")
    return


if __name__ == "__main__":
    app.run()
