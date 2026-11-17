"""Assemble saved small-Qwen evidence; no inference, fitting or model loading."""
import hashlib
import importlib.metadata
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path


def main(root):
    folder=root/"outputs/alignment/qwen-llm-investigation-2026-10-25"
    names=("results.json","instruction_controls.json","precision_controls.json","weight_integrity.json")
    reports={name:json.loads((folder/name).read_text()) for name in names}
    main_report=reports["results.json"]
    # Original-history rows inherit baseline generation metadata. Rename those
    # fields explicitly rather than presenting old token IDs as new completions.
    cleaned=[]
    for source_row in main_report["predictions"]:
        row=dict(source_row)
        if "normalized" in row:
            row["source_baseline_normalized"]=row.pop("normalized")
        if "generated_token_ids" in row:
            row["source_baseline_generated_token_ids"]=row.pop("generated_token_ids")
        row["normalized"]=row["generated"].lower().strip().rstrip(".").strip()
        assert row["generated"]==source_row["generated"] and row["correct"]==source_row["correct"]
        cleaned.append(row)
    clean_report={**main_report,"predictions":cleaned,"postprocessing":{
        "note":"Inherited baseline normalized/token-ID fields renamed source_baseline_*; current normalized value computed from current generated answer. No answers, correctness, metrics or inference changed. Original results.json retained.",
        "raw_results_sha256":hashlib.sha256((folder/"results.json").read_bytes()).hexdigest()}}
    (folder/"clean_results.json").write_text(json.dumps(clean_report,indent=2)+"\n")
    old=json.loads((root/"outputs/alignment/qwen-reader-modes-2026-10-25/small/results.json").read_text())
    old_rows={r["sample_id"]:r for r in old["predictions"] if r["mode"]=="recommended_thinking" and r["partition"]=="Training"}
    matched=[r for r in main_report["predictions"] if r["phase"]=="matched_non_thinking" and r["partition"]=="Training"]
    assert len(matched)==150 and {r["sample_id"] for r in matched}==set(old_rows)
    paired={"both_correct":0,"thinking_only_correct":0,"non_thinking_only_correct":0,"both_unsuccessful":0}
    for r in matched:
        thinking=old_rows[r["sample_id"]]
        assert r["prompt"]==thinking["prompt"] and r["target"]==thinking["target"]
        key="both_correct" if r["correct"] and thinking["correct"] else "non_thinking_only_correct" if r["correct"] else "thinking_only_correct" if thinking["correct"] else "both_unsuccessful"
        paired[key]+=1
    skills=[]
    for task,metric in main_report["summary"]["skills_non_thinking"].items():
        rs=[r for r in main_report["predictions"] if r["phase"]=="skills_non_thinking" and r["task"]==task]
        other=main_report["summary"].get("skills_thinking",{}).get(task)
        skills.append({"task":task,"trials":metric["count"],"unique_prompt_strings":len({r["prompt"] for r in rs}),
            "non_thinking_correct":metric["correct"],"thinking_correct":other["correct"] if other else None,
            "thinking_trials":other["count"] if other else None,"thinking_cap_hits":other["cap_hits"] if other else None})
    number_copy={}
    for phase in ("skills_non_thinking","skills_thinking"):
        rs=[r for r in main_report["predictions"] if r["phase"]==phase and r["task"]=="copy_number"]
        approximate=0
        for r in rs:
            try:
                approximate+=abs(Decimal(r["generated"].strip().rstrip("."))-Decimal(r["target"]))<=Decimal("0.005")
            except InvalidOperation:
                pass
        number_copy[phase]={"count":len(rs),"exact_numeric_correct":sum(r["correct"] for r in rs),
                           "within_0_005_feet":approximate,"note":"Post-hoc rounding check; primary exact-value score unchanged."}
    extension=[r for r in main_report["predictions"] if r["phase"]=="budget2048_replay" and r["previously_capped"]]
    assert len(extension)==47 and {r["sample_id"] for r in extension}=={key for key,r in old_rows.items() if r["hit_token_cap"]}
    assert not any(r["correct"] or r["generated"] for r in old_rows.values() if r["hit_token_cap"])
    same=sum(r["prefix512_matches_original"] for r in extension)
    budget={**main_report["capped_case_extension"],"prefix_matches":same,
        "incorrect_final_answers":sum(bool(r["generated"]) and not r["correct"] for r in extension),
        "old_whole_set_correct":75,"combined_correct_if_prefixes_match":75+sum(r["correct"] for r in extension) if same==47 else None,
        "combined_count":150,"note":"Combined score retains old noncapped answers and extends only capped cases, not a uniform2048-token rerun of all150."}
    report={"scope":"Saved-result synthesis of small-Qwen-only investigation. No inference here.",
        "matched_modes":{"count":150,"non_thinking_correct":sum(r["correct"] for r in matched),
            "thinking_correct":sum(r["correct"] for r in old_rows.values()),"thinking_caps":sum(r["hit_token_cap"] for r in old_rows.values()),
            "paired":paired,"sampling":"Both .6temperature,.95top_p,top_k20;512max tokens,batch4,identical texts/order/seed rule; thinking template differs."},
        "skills":skills,"number_copy_rounding":number_copy,"budget":budget,
        "system_instruction_scores":reports["instruction_controls.json"]["summary_by_system"],
        "precision_scores":reports["precision_controls.json"]["scores"],
        "loading_checks":reports["precision_controls.json"]["weights_and_loading"],
        "weight_integrity":reports["weight_integrity.json"],
        "confirmation":main_report["confirmation"],
        "neutral_budget_followup":json.loads((folder/"neutral_budget_followup/results.json").read_text()) if (folder/"neutral_budget_followup/results.json").exists() else None,
        "source_sha256":{name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in names},
        "source_code_sha256":{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
            ("src/evaluation/qwen_llm_investigation.py","src/evaluation/qwen_instruction_controls.py",
             "src/evaluation/qwen_precision_controls.py","src/evaluation/qwen_neutral_budget.py",
             "src/evaluation/qwen_llm_report.py","src/models/language.py")},
        "packages":{name:importlib.metadata.version(name) for name in ("torch","transformers","tokenizers","safetensors")},
        "limits":"Training/development/synthetic controls; small task subsets and repeated exact strings; one sampled pass; post-hoc controls. No claim about model size as cause, all possible prompts, pretraining quality, encoder quality or alignment improvement."}
    if report["neutral_budget_followup"]:
        report["source_sha256"]["neutral_budget_followup/results.json"]=hashlib.sha256((folder/"neutral_budget_followup/results.json").read_bytes()).hexdigest()
        report["neutral_budget_followup"]["effective_generation_settings"]={"thinking_enabled":True,"max_new_tokens":2048,
            "temperature":.6,"top_p":.95,"top_k":20,"do_sample":True,"batch_size":4,
            "note":"Per-call override. Original language_model.json defaults remain unchanged for the existing connector."}
    (folder/"analysis.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ("matched_modes","skills","number_copy_rounding","budget")},indent=2))


if __name__=="__main__":
    main(Path(__file__).resolve().parents[2])
