import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full", app_title="Misclassified basketball plays")


@app.cell
def _():
    import marimo as mo
    import json
    import sys
    from pathlib import Path
    root = Path(mo.notebook_dir()).parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import torch
    from src.data.preparation import load_viewer_window
    study = "activity-nets-language-label-budget-2026-11-01"
    manifest = json.loads((root / "data/processed/two_second_v1/manifest.json").read_text())
    _review_dir = root / "outputs/classification" / study / "diagnostics/motion_review"
    review_notes = json.loads((_review_dir / "visual_notes.json").read_text())["notes"] if (_review_dir / "visual_notes.json").exists() else {}
    return json, load_viewer_window, manifest, mo, review_notes, root, study, torch


@app.cell
def _(mo):
    mo.md("""
    # Replay the misclassified plays

    **Play filters: previous jointly adapted study.** The new three-output
    classifier comparison is shown at the bottom of this notebook.
    Saved Testing predictions only: opening this notebook runs no models or training.

    **What we verified:** saved predictions and metrics replay correctly; checkpoint starts,
    data partitions and optimizer recovery passed the audit. Our seed 123 selected a weaker
    training fit and generalized worse on both Testing games. No specific code defect was found.

    **What remains unresolved:** why that seed learned a weaker model, and whether individual
    mistakes reflect missing two-second context, representation limits or ambiguous provider labels.
    These are hypotheses, not established diagnoses.

    **Review completed:** all62plays missed by at least one full-data model were screened using
    ordered snapshots and trails; all19ours42mistakes have written observations below.
    In the five shared pick failures, the ball remains nearest the same attacker throughout;
    both shared handoffs show a nearest-attacker change. This suggests investigating local
    ball–player relationships. It does not establish possession or that pooling caused the errors.
    Full findings: `CLASSIFICATION_MOTION_REVIEW.md`.
    """)
    return


@app.cell
def _(mo):
    budget = mo.ui.dropdown({f"{n}%": n for n in [5, 10, 25, 50, 100]}, value="100%", label="Labeled Training budget")
    method = mo.ui.dropdown({"Our language-aligned model": "ours", "NETS-style baseline": "nets"}, value="Our language-aligned model", label="Model to inspect")
    seed = mo.ui.dropdown({str(n): n for n in [42, 7, 123]}, value="42", label="Seed")
    error_filter = mo.ui.dropdown({
        "Selected model mistakes": "errors",
        "All six models wrong (at selected budget)": "shared",
        "Our seed 42 correct, seed 123 wrong": "regression",
        "Our models all correct, NETS all wrong": "ours_wins",
        "NETS all correct, our models all wrong": "nets_wins",
        "Every Testing play": "all",
    }, value="Selected model mistakes", label="Play filter")
    samples = mo.ui.dropdown({"All 51 prepared frames (2 seconds)": False, "Only the 17 timestamps seen by the models": True}, value="All 51 prepared frames (2 seconds)", label="Replay sampling")
    mo.vstack([mo.hstack([budget, method, seed]), error_filter, samples])
    return budget, error_filter, method, samples, seed


@app.cell
def _(budget, root, study, torch):
    records = {}
    for _method in ["nets", "ours"]:
        for _seed in [42, 7, 123]:
            _path = root / "outputs/checkpoints/classification" / study / "fits" / f"{_method}-seed{_seed}-pct{budget.value:03d}" / "Testing.pt"
            _saved = torch.load(_path, map_location="cpu", weights_only=False)
            records[(_method, _seed)] = {k: _saved[k] for k in ["rows", "labels", "predictions", "logits"]}
    rows = records[("ours", 42)]["rows"]
    for _record in records.values():
        assert _record["rows"] == rows
        assert torch.equal(_record["labels"], records[("ours", 42)]["labels"])
    return records, rows


@app.cell
def _(budget, error_filter, method, mo, records, rows, seed):
    eligible = []
    for _i, _row in enumerate(rows):
        _truth = int(records[("ours", 42)]["labels"][_i])
        _nets = [int(records[("nets", s)]["predictions"][_i]) for s in [42, 7, 123]]
        _ours = [int(records[("ours", s)]["predictions"][_i]) for s in [42, 7, 123]]
        _keep = {
            "errors": int(records[(method.value, seed.value)]["predictions"][_i]) != _truth,
            "shared": all(p != _truth for p in _nets + _ours),
            "regression": _ours[0] == _truth and _ours[2] != _truth,
            "ours_wins": all(p == _truth for p in _ours) and all(p != _truth for p in _nets),
            "nets_wins": all(p == _truth for p in _nets) and all(p != _truth for p in _ours),
            "all": True,
        }[error_filter.value]
        if _keep:
            eligible.append(_i)
    mo.stop(not eligible, mo.md("No plays match this filter. Choose another filter or budget."))
    _options = {f"Window {rows[i]['window_id']} · game {rows[i]['game_id']} · {rows[i]['kind']} · period {rows[i]['period']}": i for i in eligible}
    play = mo.ui.dropdown(_options, value=next(iter(_options)), searchable=True, full_width=True, label=f"{len(eligible)} matching plays / {len(rows)} Testing scenes · {budget.value}% budget")
    play
    return (play,)


@app.cell
def _(budget, json, load_viewer_window, manifest, method, mo, play, records, review_notes, root, rows, samples, seed):
    _i = play.value
    _row = rows[_i]
    _truth = int(records[("ours", 42)]["labels"][_i])
    _names = ["Pick (includes pick-and-pop)", "Handoff"]
    _table = []
    for _m in ["nets", "ours"]:
        for _s in [42, 7, 123]:
            _r = records[(_m, _s)]
            _p = int(_r["predictions"][_i])
            _table.append({"Model": "NETS-style" if _m == "nets" else "Ours", "Seed": _s,
                           "Prediction": _names[_p], "Correct vs provider": "Yes" if _p == _truth else "NO",
                           "Handoff minus pick logit": round(float(_r["logits"][_i, 1] - _r["logits"][_i, 0]), 3)})
    _payload = load_viewer_window(root, manifest, _row)
    if samples.value:
        _payload["frames"] = [_payload["frames"][t] for t in range(0, 49, 3)]
    _html = (root / "notebooks/assets/tracking_viewer.html").read_text().replace("__TRACKING_DATA__", json.dumps(_payload).replace("<", "\\u003c"))
    if samples.value:
        _html = _html.replace("all 51 snapshots", "all 17 observed snapshots")
        _html = _html.replace("},40);", "},120);")
    _selected = int(records[(method.value, seed.value)]["predictions"][_i])
    mo.vstack([
        mo.md(f"""### Provider label: **{_names[_truth]}** · selected model predicts **{_names[_selected]}**
        Game **{_row['game_id']}**, period **{_row['period']}**, window **{_row['window_id']}** · event `{_row['event_id']}`

        Both models saw the same **17 timestamps**, offsets 0, 3, …, 48, in three overlapping windows
        (0–27, 12–39, 21–48). The full replay includes additional frames for visual inspection.
        Blue = offense; red = defense; gold = ball. Press **Play** or drag the frame slider.
        Logit differences show the decision direction, **not calibrated confidence**.
        """),
        mo.md("**Saved motion-review observation (100% model study):** " + review_notes.get(str(_row["window_id"]), "This play was not one of the 19 individually written seed42 error cases. The broader visual screening is documented in CLASSIFICATION_MOTION_REVIEW.md.")),
        mo.ui.table(_table, selection=None),
        mo.iframe(_html, width="100%", height="1100px"),
        mo.md("""**Review questions:** Is a screen or ball transfer visible? Is the decisive action outside
        this two-second window? Does the provider event appear consistent with the visible motion?
        Positions alone may not establish contact or possession. No label has been changed.
        """),
    ])
    return


@app.cell
def _(mo, root):
    _review_path = root / "EMBEDDING_RELATIONSHIP_REVIEW.md"
    mo.stop(not _review_path.exists(), mo.md("No completed embedding review yet."))
    _diagnostic = root / "outputs/classification/activity-nets-language-label-budget-2026-11-01/diagnostics"
    mo.vstack([
        mo.md("""
        ## Frozen embedding review — completed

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
def _(mo, root):
    import csv as _csv
    _run = root / "outputs/classification/activity-three-ball-classifier-comparison-2026-11-01"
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
        ## Three Ball outputs: classification completed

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
def _(mo, root):
    _joint_dir = root / "outputs/classification/activity-three-ball-joint-label-budget-2026-11-01"
    mo.stop(not (_joint_dir / "schedule.json").exists(), mo.md("Joint three-output comparison is not prepared."))
    from src.evaluation.activity_three_ball_joint_report import render as _joint_three_render
    mo.vstack([
        mo.md("""
        ## Joint fine-tuning: three Ball outputs

        This is the new comparison with encoder and MLP fine-tuning enabled.
        Fifteen independent new fits use the same five Training budgets and
        seeds42/7/123 as the thirty completed NETS/single-output references.
        Qwen remains frozen. The classifier-only results above remain separate.
        This cell reads saved progress; it starts no model or training.
        """),
        mo.md(_joint_three_render(root)),
    ])
    return


if __name__ == "__main__":
    app.run()
