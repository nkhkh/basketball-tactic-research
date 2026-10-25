"""Explicit frozen-Qwen text sanity check; no projector, encoder, fitting or Testing."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import GenerationConfig

from src.models.language import load_frozen_language


LABELS = ("closer", "farther", "unchanged")
CONDITIONS = ("original_question_distances", "simpler_question_distances", "original_question_with_change")
SYSTEM = "Answer the observed basketball movement question using only the requested answer word. Player names identify slots within this window."


def label_for(change):
    return "closer" if change < -1 else "farther" if change > 1 else "unchanged" if abs(change) <= .5 else None


def make_case(row):
    start, end = (f"{row['evidence'][key]:.6f}" for key in ("start", "end"))
    change = Decimal(end) - Decimal(start)
    assert label_for(change) == row["target"], "Displayed rounding changed the target"
    names = row["key"].split(":")[1:]
    return {"sample_id":row["sample_id"], "pair":row["key"], "game_id":row.get("game_id"),
            "partition":row.get("partition", "illustrative"), "target":row["target"],
            "question":row["question"], "names":names, "start_text":start, "end_text":end,
            "change_text":f"{change:+.6f}"}


def prompt_for(case, condition):
    a, d = case["names"]
    evidence = f"Observed planar distance between {a} and {d}: starting distance {case['start_text']} feet; ending distance {case['end_text']} feet."
    if condition == "simpler_question_distances":
        question = ("Did the distance decrease, increase, or stay nearly the same from start to end? "
                    "Reply only closer if it decreased by more than 1 foot, farther if it increased by more than 1 foot, "
                    "or unchanged if it changed by at most 0.5 feet. Answer with one word only.")
    else:
        question = case["question"]
    if condition == "original_question_with_change":
        evidence += f" End minus start distance = {case['change_text']} feet."
    return evidence + "\nQuestion: " + question


def scores(rows):
    by_class = {}
    for label in LABELS:
        rs = [r for r in rows if r["target"] == label]
        by_class[label] = {"count":len(rs), "correct":sum(r["correct"] for r in rs),
                           "accuracy":sum(r["correct"] for r in rs)/len(rs) if rs else None}
    matrix = [[sum(r["target"]==a and r["normalized"]==b for r in rows) for b in LABELS] for a in LABELS]
    return {"count":len(rows), "correct":sum(r["correct"] for r in rows),
            "accuracy":sum(r["correct"] for r in rows)/len(rows), "by_class":by_class,
            "invalid_outputs":sum(r["normalized"] not in LABELS for r in rows), "confusion_matrix":matrix}


def run(root, device):
    start_time = time.perf_counter()
    source = root / "outputs/alignment/alignment-v1-relationships-2026-10-25/selection.json"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    selection = json.loads(source.read_text())
    # Fixed deterministic subset: first two records per pair/answer in Training,
    # selected without looking at any model's correctness. Never inspect Validation.
    counts = Counter(); cases = []
    for row in selection["records"]["Training"]:
        if row["kind"] != "separation":
            continue
        group = (row["key"], row["target"])
        if counts[group] < 2:
            cases.append(make_case(row)); counts[group] += 1
    assert len(cases)==150 and len(counts)==75 and set(counts.values())=={2}
    assert all(c["partition"]=="Training" for c in cases)
    # Exact illustrative numbers requested by the user, plus reversed/unchanged.
    template = cases[0]["question"]
    examples = [make_case({"sample_id":name, "key":"pair:A1:D1", "question":template,
                "target":label, "evidence":{"start":a,"end":b}})
                for name,a,b,label in [("illustrative_farther",20.17,27.04,"farther"),
                                      ("illustrative_closer",27.04,20.17,"closer"),
                                      ("illustrative_unchanged",20.17,20.37,"unchanged")]]
    output = root / "outputs/alignment/qwen-relationship-text-2026-10-25"
    output.mkdir(exist_ok=False)
    print("Loading local pinned Qwen; no network or training...",flush=True)
    tokenizer, model, config = load_frozen_language(root, device)
    versions = [p._version for p in model.parameters()]
    tokenizer.padding_side = "left"
    jobs = [(condition, case) for condition in CONDITIONS for case in cases+examples]
    predictions = []
    generation_config = GenerationConfig(max_new_tokens=8, do_sample=False, use_cache=True,
        eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    with torch.inference_mode():
        for index in range(0,len(jobs),8):
            batch = jobs[index:index+8]
            prompts = [prompt_for(c, condition) for condition,c in batch]
            strings = [tokenizer.apply_chat_template([
                {"role":"system", "content":SYSTEM},{"role":"user", "content":p}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
            tokens = tokenizer(strings, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
            embeddings = model.get_input_embeddings()(tokens["input_ids"])
            generated = model.generate(inputs_embeds=embeddings, attention_mask=tokens["attention_mask"],
                generation_config=generation_config, do_sample=False, use_model_defaults=False)
            for (condition,case),prompt,ids in zip(batch,prompts,generated):
                answer = tokenizer.decode(ids,skip_special_tokens=True).strip()
                normalized = answer.lower().strip().rstrip(".").strip()
                predictions.append({**case,"condition":condition,"prompt":prompt,"generated":answer,
                    "normalized":normalized,"correct":normalized==case["target"],
                    "generated_token_ids":ids.tolist()})
            if index%40==0 or index+8>=len(jobs):
                progress = {"done":len(predictions),"total":len(jobs),"elapsed_seconds":time.perf_counter()-start_time}
                (output/"progress.json").write_text(json.dumps(progress,indent=2)+"\n")
                print(json.dumps(progress),flush=True)
    assert versions == [p._version for p in model.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==source_hash
    summaries = {cond:scores([r for r in predictions if r["condition"]==cond and r["partition"]=="Training"]) for cond in CONDITIONS}
    report = {"protocol":"150 Training histories selected before inference: 25pairs ×3answers ×2; three predeclared text conditions. Three synthetic illustrative cases reported separately.",
        "model_id":config["model_id"],"revision":config["revision"],"device":device,"dtype":config["dtype"],
        "system_prompt":SYSTEM,"conditions":list(CONDITIONS),"source_selection_sha256":source_hash,
        "source_code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sample_counts":dict(Counter(c["target"] for c in cases)),"metrics":summaries,
        "predictions":predictions,"duration_seconds":time.perf_counter()-start_time,
        "llm_frozen_unchanged":True,"optimizer_updates":0,"movement_encoder_loaded":False,
        "projector_loaded":False,"testing_evaluated":False,"validation_evaluated":False,
        "generation":{"do_sample":False,"use_model_defaults":False,"thinking_enabled":False,"max_new_tokens":8,"batch_size":8,"input":"ordinary text via Qwen embedding table; no learned movement tokens"},
        "limits":"Training sanity check, not a held-out alignment score. Text gives exact distances (and computed change in one condition), which are unavailable as hints in embedding alignment. System omits original continuous-vector sentence because there are no vector tokens. No causal localization of all alignment errors or guarantee that another prompt improves the trained connector."}
    (output/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"metrics":summaries,"examples":[r for r in predictions if r["partition"]!="Training"],"seconds":report["duration_seconds"]},indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.device)
