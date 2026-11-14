"""Inspect saved v1 relationship answers only: no fitting, model loading or Testing."""
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


LABELS = ("closer", "farther", "unchanged")


def summarize(rows):
    n = len(rows)
    return {
        "count": n,
        "qwen_correct": sum(r["qwen_correct"] for r in rows),
        "mlp_correct": sum(r["mlp_correct"] for r in rows),
        "qwen_accuracy": sum(r["qwen_correct"] for r in rows) / n if n else None,
        "mlp_accuracy": sum(r["mlp_correct"] for r in rows) / n if n else None,
        "targets": dict(Counter(r["target"] for r in rows)),
    }


def geometry(record):
    a, d = record["objects"]
    distances = [math.dist(frame[a], frame[d]) for frame in record["input_xy"]]
    delta = distances[-1] - distances[0]
    label = "closer" if delta < -1 else "farther" if delta > 1 else "unchanged" if abs(delta) <= .5 else None
    assert label == record["target"], (record["sample_id"], label)
    assert math.isclose(delta, record["evidence"]["change_feet"], abs_tol=1e-8)
    assert math.isclose(distances[0], record["evidence"]["start"], abs_tol=1e-8)
    assert math.isclose(distances[-1], record["evidence"]["end"], abs_tol=1e-8)
    steps = [b-a for a,b in zip(distances, distances[1:])]
    # Variation beyond absolute net change; descriptive geometry, not a new label.
    backtrack = (sum(abs(v) for v in steps) - abs(delta)) / 2
    return distances, delta, backtrack


def main(root):
    folder = root / "outputs/alignment/alignment-v1-relationships-2026-10-25"
    source_names = ("selection.json", "results.json", "readout_reference.json")
    sources = {n: json.loads((folder/n).read_text()) for n in source_names}
    selection, results, references = [sources[n] for n in source_names]
    # Validate every saved relationship target in BOTH permitted partitions.
    checked = Counter()
    profiles = {}
    for partition in ("Training", "Validation"):
        relation_rows = [r for r in selection["records"][partition] if r["kind"] == "separation"]
        profiles[partition] = {"count":len(relation_rows),
            "initial_distance_at_most_6_feet":sum(r["evidence"]["start"]<=6 for r in relation_rows),
            "initial_distance_above_12_feet":sum(r["evidence"]["start"]>12 for r in relation_rows),
            "median_initial_distance_feet":statistics.median(r["evidence"]["start"] for r in relation_rows)}
        for record in selection["records"][partition]:
            if record["kind"] == "separation":
                geometry(record)
                checked[partition] += 1
    rows = [r for r in selection["records"]["Validation"] if r["kind"] == "separation"]
    generated = [r for r in results["generation_after"]["matched"]["examples"] if r["kind"] == "separation"]
    option = [r for r in results["final"]["Validation"]["predictions"] if r["kind"] == "separation"]
    mlp = references["separation"]["mlp"]["predictions"]
    assert len(rows) == len(generated) == len(mlp) == len(option) == 150
    cases = []
    for r, g, m, o in zip(rows, generated, mlp, option):
        assert r["sample_id"] == g["sample_id"] == o["sample_id"]
        assert r["key"] == g["key"] and r["target"] == g["target"]
        distances, delta, backtrack = geometry(r)
        answer = g["generated"].lower().strip().rstrip(".").strip()
        assert answer in LABELS
        qgood, mgood = answer == r["target"], LABELS[m] == r["target"]
        assert qgood == g["correct"]
        near = distances[0]
        proximity = "0–6 ft" if near <= 6 else "6–12 ft" if near <= 12 else "12–24 ft" if near <= 24 else ">24 ft"
        magnitude = "≤0.5 ft (unchanged)" if abs(delta) <= .5 else "1–2 ft" if abs(delta) <= 2 else "2–4 ft" if abs(delta) <= 4 else ">4 ft"
        outcome = "both correct" if qgood and mgood else "MLP only correct" if mgood else "Qwen only correct" if qgood else "both wrong"
        cases.append({"sample_id":r["sample_id"], "game_id":r["game_id"], "pair":r["key"],
            "attacker":r["key"].split(":")[1], "defender":r["key"].split(":")[2],
            "question":r["question"], "target":r["target"], "qwen":answer, "mlp":LABELS[m],
            "qwen_correct":qgood, "mlp_correct":mgood, "outcome":outcome,
            "start_feet":distances[0], "end_feet":distances[-1], "change_feet":delta,
            "distances_feet":distances, "start_distance_bin":proximity, "absolute_change_bin":magnitude,
            "backtracking_feet":backtrack, "sampled_distance_span_feet":max(distances)-min(distances),
            "path_pattern":"backtracking >0.5 ft" if backtrack > .5 else "backtracking ≤0.5 ft",
            "queried_xy":[[frame[i] for i in r["objects"]] for frame in r["input_xy"]],
            "source":r["source"], "option_correct":o["correct"]})
    def grouped(field):
        return [{"group":value, **summarize([r for r in cases if r[field]==value])}
                for value in sorted({r[field] for r in cases})]
    strata = {field:grouped(field) for field in ("target", "pair", "attacker", "defender", "game_id", "start_distance_bin", "absolute_change_bin", "path_pattern", "outcome")}
    # Class-conditioned tables prevent treating a class-mix difference as a cause.
    for field in ("start_distance_bin", "absolute_change_bin", "path_pattern"):
        strata[field+"_by_target"] = [{"group":v,"target":label,**summarize([r for r in cases if r[field]==v and r["target"]==label])}
            for v in sorted({r[field] for r in cases}) for label in LABELS]
    assert summarize(cases)["qwen_correct"] == 63 and summarize(cases)["mlp_correct"] == 82
    mlp_confusion = [[sum(r["target"]==a and r["mlp"]==b for r in cases) for b in LABELS] for a in LABELS]
    assert mlp_confusion == references["separation"]["mlp"]["validation"]["confusion_matrix"]
    # Fixed selection: first stored case in each outcome category, plus first
    # farther→closer error and first unchanged case with >1ft intermediate span.
    rules = [(k, lambda r, key=k: r["outcome"]==key) for k in
             ("both correct", "MLP only correct", "Qwen only correct", "both wrong")]
    rules += [("farther predicted closer", lambda r: r["target"]=="farther" and r["qwen"]=="closer"),
              ("unchanged endpoints, intermediate span >1ft", lambda r: r["target"]=="unchanged" and r["sampled_distance_span_feet"]>1)]
    examples = [{"selection_rule":title, "case":next((r for r in cases if predicate(r)), None)} for title,predicate in rules]
    report = {"scope":"Post-hoc descriptive analysis of saved Validation predictions only; no fitting, model inference, Testing or prompt experiments.",
        "source_sha256":{n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in source_names},
        "target_recheck":dict(checked), "data_profile":profiles,
        "unchanged_cases_with_intermediate_span_above_1_foot":sum(r["target"]=="unchanged" and r["sampled_distance_span_feet"]>1 for r in cases),
        "farther_errors_with_strictly_increasing_sampled_distances":sum(r["target"]=="farther" and not r["qwen_correct"] and all(b>a for a,b in zip(r["distances_feet"],r["distances_feet"][1:])) for r in cases),
        "overall":summarize(cases), "groups":strata,
        "question_template":rows[0]["question"], "examples":examples, "cases":cases,
        "limits":"One seed, two already-used development games; six cases per pair; bins fixed for inspection, not tuned classifiers. Associations do not identify causes. No prompt paraphrase, role-swap, single-token ablation or coordinate-text LLM evaluation was run."}
    output = folder / "investigation"
    output.mkdir(exist_ok=True)
    (output/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    plot(output, cases, examples)
    print(json.dumps({"overall":report["overall"],"groups":strata,"examples":[{"rule":x["selection_rule"],"id":x["case"]["sample_id"] if x["case"] else None} for x in examples]}, indent=2))


def plot(output, cases, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3,4, figsize=(17,12), layout="constrained")
    for idx, example in enumerate(examples):
        ax, dist_ax = axes[idx//2,2*(idx%2):2*(idx%2)+2]
        r = example["case"]
        if r is None:
            ax.text(.1,.5,"No qualifying case");dist_ax.axis("off");continue
        for i, name in enumerate((r["attacker"],r["defender"])):
            points = [frame[i] for frame in r["queried_xy"]]
            ax.plot([p[0] for p in points],[p[1] for p in points],".-",label=name)
            ax.plot(*points[0],"o",mfc="none",ms=10,color=f"C{i}")
            ax.plot(*points[-1],"s",color=f"C{i}")
        ax.set_aspect("equal",adjustable="datalim")
        ax.set_xlabel("x (ft)");ax.set_ylabel("y (ft)");ax.legend(fontsize=8)
        ax.set_title(example["selection_rule"]+"\n"+r["sample_id"],fontsize=9)
        dist_ax.plot([.12*i for i in range(10)],r["distances_feet"],".-",color="C2")
        dist_ax.set_xlabel("Observed time (s)");dist_ax.set_ylabel("Pair distance (ft)")
        dist_ax.set_title(f"Truth: {r['target']} | Qwen: {r['qwen']} | MLP: {r['mlp']}\n{r['start_feet']:.2f} → {r['end_feet']:.2f} ft",fontsize=9)
        dist_ax.grid(alpha=.2)
    fig.suptitle("Saved Validation cases: first qualifying case per declared rule\nOpen circle = start; square = end. Local slots, not defensive assignments.")
    fig.savefig(output/"paths.png",dpi=150);plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax, label in zip(axes,("Qwen","Direct MLP")):
        for correct, color in ((True,"C0"),(False,"C3")):
            rs = [r for r in cases if r["qwen_correct" if label=="Qwen" else "mlp_correct"]==correct]
            ax.scatter([r["start_feet"] for r in rs],[r["change_feet"] for r in rs],c=color,s=24,alpha=.7,label="correct" if correct else "wrong")
        ax.axhline(0,color="gray",lw=.7);ax.set_title(label);ax.set_xlabel("Initial pair distance (ft)");ax.set_ylabel("End minus start distance (ft)");ax.legend()
    fig.suptitle("Same 150 cases; descriptive inspection, no fitting")
    fig.savefig(output/"distance_errors.png",dpi=150);plt.close(fig)


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[2])
