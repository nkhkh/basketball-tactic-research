import marimo

__generated_with = "0.25.1"
app = marimo.App(app_title="Basketball paper — audited results")


@app.cell
def _():
    import csv
    import json
    from pathlib import Path
    from statistics import mean, stdev

    import marimo as mo

    root = Path(mo.notebook_dir()).parent / "outputs"
    expanded = root / "experiments/expanded-final-evaluation-2026-11-17"
    historical = root / "classification/activity-qwen-alignment-factorial-2026-11-03"
    robustness = root / "classification/activity-final-abc-2026-11-14/reports"

    def read_csv(path):
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))

    def read_json(path):
        return json.loads(path.read_text())

    assert read_json(expanded / "independent_cpu_audit.json")["status"] == "PASS"
    assert read_json(expanded / "completion_verification.json")["status"] == "PASS"
    assert read_json(historical / "completion_verification.json")["status"] == "PASS"
    for study in (
        "activity-nets-language-label-budget-2026-11-01",
        "activity-three-ball-joint-label-budget-2026-11-01",
        "activity-three-ball-expanded5400-2026-11-02",
        "activity-final-abc-2026-11-14",
    ):
        assert read_json(root / "classification" / study / "completion_verification.json")["status"] == "PASS"

    by_seed = read_csv(expanded / "metrics_by_seed.csv")
    by_game = read_csv(expanded / "metrics_by_game.csv")
    earlier = read_csv(historical / "per_class_comparison.csv")
    sensitivity = read_csv(robustness / "metrics_per_seed.csv")
    qa_paths = {
        "CQ": "alignment-v2-temporal-team-mixed-2026-10-30/B",
        "B": "alignment-final-shuffled-pairing-2026-11-14/B",
        "B2": "alignment-b2-full-pairing-2026-11-16/stage6",
    }
    qa_predictions = {
        key: read_json(root / "alignment" / path / "final_predictions.json")
        for key, path in qa_paths.items()
    }
    methods = dict(zip(
        ("CQ", "NETS", "A", "B", "U", "B2"),
        ("aligned_qwen", "nets", "ordered_noqwen", "shuffled_qwen", "unaligned_qwen", "b2_qwen"),
    ))
    budgets = (140, 565)

    def select(rows, **filters):
        return [row for row in rows if all(row[key] == str(value) for key, value in filters.items())]

    def final_rows(method, budget, mode="joint", panel="expanded261", game=None):
        filters = dict(method=methods[method], Training_count=budget, mode=mode, panel=panel)
        if game is None:
            return select(by_seed, **filters)
        return select(by_game, **filters, game=game)

    def stats(rows, metric):
        assert {int(row["seed"]) for row in rows} == {42, 7, 123} and len(rows) == 3
        values = [100 * float(row[metric]) for row in rows]
        return mean(values), stdev(values)

    def score(rows, metric):
        average, deviation = stats(rows, metric)
        return f"{average:.2f} ({deviation:.2f})"

    return (
        budgets, earlier, final_rows, mean, methods, mo, qa_predictions,
        score, select, sensitivity, stats,
    )


@app.cell
def _(budgets, earlier, final_rows, mean, methods, qa_predictions, score, select, sensitivity):
    metrics = ("macro_f1", "balanced_accuracy", "accuracy")
    aggregate_headers = ["Method", "Macro-F1", "BAcc", "Accuracy"]
    games = ("188630", "191313")
    historical_budgets = (28, 58, 140, 281, 565)
    scenarios = [
        ("Original", "original"),
        ("Start +40 ms", "phase1"), ("Start +80 ms", "phase2"),
        ("Bias σ=0.25 ft", "offset0.25"), ("Bias σ=1.0 ft", "offset1"),
    ]

    def qa_scores(records):
        groups = [[q["primary_score"] for q in records if q["module"] == module]
                  for module in ("G1", "G2", "G3")]
        assert all(len(group) == 250 for group in groups)
        return [f"{100 * mean(q['all_facts_correct'] for q in group):.2f}" for group in groups] + [
            f"{100 * mean(q['claim_f1'] for q in groups[-1]):.2f}"
        ]

    def historical_rows(method, budget):
        return select(earlier, partition="Testing", method=methods[method], Training_count=budget)

    historical_components = (
        ("NETS-style", "nets"),
        ("Aligned Qwen (CQ)", "aligned_qwen"),
        ("Unaligned Qwen", "unaligned_qwen"),
        ("Aligned bypass", "aligned_bypass"),
        ("Unaligned bypass", "unaligned_bypass"),
    )

    def sensitivity_rows(method, condition):
        rows = select(sensitivity, method=methods[method], fraction="1.0", phase="robustness")
        if not condition.startswith("offset"):
            return select(rows, condition=condition)
        per_seed = []
        for seed in (42, 7, 123):
            draws = [r for r in rows if int(r["seed"]) == seed and r["condition"].startswith(condition + "_draw")]
            assert len(draws) == 3, [r["condition"] for r in rows]
            per_seed.append(dict(seed=seed, balanced_accuracy=mean(float(r["balanced_accuracy"]) for r in draws)))
        return per_seed

    tables = {
        4: (["Labels", *aggregate_headers], [
            [str(budget), method, *(score(final_rows(method, budget), metric) for metric in metrics)]
            for budget in budgets for method in methods
        ]),
        5: (["Method", "Class", "Precision", "Recall", "F1"], [
            [method, label, *(score(final_rows(method, 565), f"{prefix}_{metric}")
                                for metric in ("precision", "recall", "f1"))]
            for method in methods for label, prefix in (("Pick", "picks"), ("Handoff", "handoffs"))
        ]),
        6: (["Mode / labels", *aggregate_headers], [
            [f"{mode.title()} / {budget}", method,
             *(score(final_rows(method, budget, mode), metric) for metric in metrics)]
            for mode in ("frozen", "joint") for budget in budgets for method in ("CQ", "B2")
        ]),
        7: (["Condition", "G1 exact", "G2 exact", "G3 exact", "G3 claim F1"], [
            [method, *qa_scores(records)] for method, records in qa_predictions.items()
        ]),
        8: (["Labels", "NETS BAcc", "CQ BAcc", "NETS F1", "CQ F1"], [
            [str(budget), *(score(historical_rows(method, budget), metric)
                            for metric in ("balanced_accuracy", "macro_f1") for method in ("NETS", "CQ"))]
            for budget in historical_budgets
        ]),
        9: (["Game", "Method", "Events", "Macro-F1", "BAcc"], [
            [game, method, final_rows(method, 565, game=game)[0]["samples"],
             *(score(final_rows(method, 565, game=game), metric) for metric in metrics[:2])]
            for method in ("CQ", "NETS", "B2") for game in games
        ]),
        10: (["Observation", "CQ BAcc", "NETS BAcc"], [
            [label, *(score(sensitivity_rows(method, condition), "balanced_accuracy") for method in ("CQ", "NETS"))]
            for label, condition in scenarios
        ]),
        "A4": (["Method", *(str(budget) for budget in historical_budgets)], [
            [label, *(
                " / ".join(score(rows, metric) for metric in metrics[:2])
                for budget in historical_budgets
                if (rows := select(earlier, partition="Testing", method=method, Training_count=budget))
            )]
            for label, method in historical_components
        ]),
    }
    assert all(len(row) == len(tables["A4"][0]) for row in tables["A4"][1])
    return (tables,)


@app.cell
def _(budgets, final_rows, stats):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(3.28, 4.4), layout="constrained")
    axes = figure.subplots(2, 1, sharex=True)
    for axis, metric, label in zip(axes, ("macro_f1", "balanced_accuracy"), ("Macro-F1 (%)", "Balanced accuracy (%)")):
        for method, color, marker, offset in (
            ("CQ", "#1b6b91", "o", -10), ("NETS", "#626262", "s", 0), ("B2", "#a65315", "^", 10),
        ):
            means, deviations = zip(*(stats(final_rows(method, budget), metric) for budget in budgets))
            axis.errorbar([budget + offset for budget in budgets], means, yerr=deviations,
                          color=color, marker=marker, capsize=3, label=method)
        axis.set_ylabel(label, fontsize=9)
        axis.set_ylim(55, 96)
        axis.set_xticks(budgets)
        axis.tick_params(labelsize=8)
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(ncol=3, loc="upper left", fontsize=7, frameon=False)
    axes[-1].set_xlabel("Activity-training labels", fontsize=9)
    return (figure,)


@app.cell
def _(figure, mo, tables):
    import csv as _csv
    import io as _io

    _titles = [
        "Expanded panel — joint comparison", "Expanded panel — class metrics",
        "Expanded panel — pairing and adaptation", "Movement descriptions — validation",
        "Original panel — historical label budgets", "Expanded panel — per game",
        "Original panel — historical sensitivity",
        "Original panel — historical joint component comparison (macro-F1 / balanced accuracy)",
    ]
    _outputs = []
    for _number, _title in zip(tables, _titles):
        _headers, _rows = tables[_number]
        _buffer = _io.StringIO()
        _csv.writer(_buffer).writerows([_headers, *_rows])
        _outputs.append(mo.vstack([
            mo.md(f"### Table {_number}. {_title}"),
            mo.ui.table([dict(zip(_headers, _row)) for _row in _rows], selection=None),
            mo.download(_buffer.getvalue().encode(), filename=f"table-{_number}.csv", label="Download CSV"),
        ]))
    _png = _io.BytesIO()
    figure.savefig(_png, format="png", dpi=300)
    mo.vstack([
        mo.md("# Paper Section 5 — saved results\nScores in percent. Parentheses show sample SD across classifier seeds."),
        mo.md("### Figure 2. Expanded panel — mean and sample SD\nMarkers are offset slightly for legibility."),
        mo.image(_png.getvalue(), alt="Mean macro-F1 and balanced accuracy with sample SD at the two final budgets"),
        mo.download(_png.getvalue(), filename="figure-2.png", label="Download Figure 2"),
        *_outputs,
    ])
    return


if __name__ == "__main__":
    app.run()
