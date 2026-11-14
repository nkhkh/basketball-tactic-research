"""Small post-hoc execution controls after the frozen-Qwen text sanity failure."""
import json
from pathlib import Path
import time
import torch
from transformers import GenerationConfig
from src.models.language import load_frozen_language
from src.evaluation.qwen_relationship_text import SYSTEM


def run(root):
    folder=root/"outputs/alignment/qwen-relationship-text-2026-10-25"
    source=json.loads((folder/"results.json").read_text())
    demos=[r for r in source["predictions"] if r["partition"]=="illustrative" and r["condition"]=="original_question_distances"]
    cases=[{"name":r["sample_id"],"prompt":r["prompt"],"expected":r["target"]} for r in demos]
    cases += [
        {"name":"minimal_decimal_increase","prompt":"A distance changes from 20.17 feet to 27.04 feet. Did it increase or decrease? Answer only increase or decrease.","expected":"increase"},
        {"name":"minimal_decimal_decrease","prompt":"A distance changes from 27.04 feet to 20.17 feet. Did it increase or decrease? Answer only increase or decrease.","expected":"decrease"},
        {"name":"minimal_decimal_relationship","prompt":"Two players start 20.17 feet apart and end 27.04 feet apart. Did they get closer or farther apart? Answer only closer or farther.","expected":"farther"},
        {"name":"minimal_integer_relationship","prompt":"Two players start 20 feet apart and end 27 feet apart. Did they get closer or farther apart? Answer only closer or farther.","expected":"farther"},
        {"name":"explicit_word_mapping","prompt":"The distance between two players increased. Did they get closer or farther apart? Answer only closer or farther.","expected":"farther"},
        {"name":"word_copy","prompt":"Reply with exactly the word farther.","expected":"farther"},
        {"name":"original_two_decimal_distances","prompt":demos[0]["prompt"].replace("20.170000","20.17").replace("27.040000","27.04"),"expected":"farther"},
    ]
    tokenizer,model,cfg=load_frozen_language(root,"mps")
    before=[p._version for p in model.parameters()]
    generation=GenerationConfig(max_new_tokens=16,do_sample=False,use_cache=True,
        eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    rows=[]
    def one(case,device,embedding_input):
        ids=tokenizer.apply_chat_template([{"role":"system","content":SYSTEM},
            {"role":"user","content":case["prompt"]}],tokenize=True,add_generation_prompt=True,
            enable_thinking=False,return_tensors="pt").to(device)
        with torch.inference_mode():
            args={"inputs_embeds":model.get_input_embeddings()(ids)} if embedding_input else {"input_ids":ids}
            output=model.generate(**args,attention_mask=torch.ones_like(ids),do_sample=False,
                use_model_defaults=False,generation_config=generation)
            answer_ids=output[0] if embedding_input else output[0,ids.shape[1]:]
        text=tokenizer.decode(answer_ids,skip_special_tokens=True).strip()
        return {**case,"device":device,"input":"inputs_embeds" if embedding_input else "input_ids",
            "generated":text,"correct":text.lower().strip().rstrip(".").strip()==case["expected"],
            "answer_token_ids":answer_ids.tolist()}
    for case in cases:
        rows.append(one(case,"mps",False))
    # Original illustrative prompts individually through both paths/devices.
    for case in cases[:3]:
        rows.append(one(case,"mps",True))
    model.to("cpu");torch.set_num_threads(8)
    for case in cases[:3]:
        rows.append(one(case,"cpu",False))
    assert before==[p._version for p in model.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    # Disagreement is evidence to report rather than silently exclude.
    agreements=[]
    for case in cases[:3]:
        checks=[r for r in rows if r["name"]==case["name"]]
        batched=next(r for r in demos if r["sample_id"]==case["name"])["generated"]
        agreements.append({"name":case["name"],"earlier_batched_answer":batched,
            "all_individual_paths_match_batched":all(r["generated"]==batched for r in checks)})
    report={"scope":"Post-hoc execution checks, not prompt selection or a new benchmark. Ten prompts, sixteen individual generations; first three repeated across devices/interfaces.",
        "model_id":cfg["model_id"],"revision":cfg["revision"],"thinking_enabled":False,
        "max_new_tokens":16,"system_prompt":SYSTEM,"rows":rows,"path_agreement":agreements,
        "frozen_unchanged":True,"optimizer_updates":0,"testing_evaluated":False}
    (folder/"execution_controls.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    run(Path(__file__).resolve().parents[2])
