"""Post-hoc larger-budget check of the promising A/B/C small-Qwen interface."""
import hashlib
import json
from pathlib import Path
import time
import torch
from transformers import GenerationConfig
from src.models.language import load_frozen_language
from src.evaluation.qwen_relationship_text import SYSTEM,make_case


def metrics(rows):
    return {"count":len(rows),"correct":sum(r["correct"] for r in rows),
        "accuracy":sum(r["correct"] for r in rows)/len(rows),
        "cap_hits":sum(r["hit_token_cap"] for r in rows),
        "by_target":{label:{"count":sum(r["target"]==label for r in rows),
            "correct":sum(r["target"]==label and r["correct"] for r in rows)} for label in ("A","B","C")}}


def passes(result):
    return result["accuracy"]>=.9 and all(r["correct"]/r["count"]>=.8 for r in result["by_target"].values())


def run(root):
    folder=root/"outputs/alignment/qwen-llm-investigation-2026-10-25"
    source=json.loads((folder/"results.json").read_text())
    baseline=[r for r in source["predictions"] if r["phase"]=="skills_thinking" and r["task"]=="neutral_labels"]
    assert len(baseline)==24 and sum(bool(r["generated"]) for r in baseline)==7
    output=folder/"neutral_budget_followup"
    output.mkdir(exist_ok=False)
    protocol={"reason":"Post-hoc follow-up:7/7 completed A/B/C answers correct;17/24 capped at512. This selected-subset result is not evidence of overall reliability.",
        "replay":"Same24prompts,4perbatch,samebatchseeds,thinking .6/.95/top_k20,2048tokens. Verify old capped prefixes match.",
        "conditional_confirmation":"If24case screen reaches90%overall and80%perclass, test30fresh Traininghistories selected by fixed hash (10/class), excluding all previous150text histories. No further prompt search.",
        "scope":"Existing frozen0.6B only; no downloads, training, encoder/projector, Validation or Testing. Final answers only, no intermediate reasoning saved."}
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    tokenizer,model,cfg=load_frozen_language(root,"mps");tokenizer.padding_side="left"
    before=[p._version for p in model.parameters()];start_time=time.perf_counter();predictions=[]
    generation=GenerationConfig(max_new_tokens=2048,do_sample=True,temperature=.6,top_p=.95,top_k=20,min_p=0,
        use_cache=True,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    close=tokenizer.convert_tokens_to_ids("</think>")
    def generate(batch,seed,phase):
        strings=[tokenizer.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":r["prompt"]}],
            tokenize=False,add_generation_prompt=True,enable_thinking=True) for r in batch]
        inputs=tokenizer(strings,add_special_tokens=False,padding=True,return_tensors="pt").to("mps")
        torch.manual_seed(seed)
        with torch.inference_mode():
            generated=model.generate(**inputs,generation_config=generation,use_model_defaults=False)
        for row,ids in zip(batch,generated[:,inputs["input_ids"].shape[1]:]):
            tokens=ids.tolist();end=tokens.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in tokens else len(tokens)
            answer_start=len(tokens)-tokens[::-1].index(close) if close in tokens else 0
            text=tokenizer.decode(tokens[answer_start:end],skip_special_tokens=True).strip() if close in tokens else ""
            r={"phase":phase,"sample_id":row["sample_id"],"prompt":row["prompt"],"target":row["target"],
                "geometry_target":row.get("geometry_target"),"generated":text,"correct":text.lower().strip().rstrip(".").strip()==row["target"].lower(),
                "hit_token_cap":end==len(tokens),"generated_tokens":end+int(end<len(tokens)),"seed":seed}
            if phase=="screen_replay" and row["hit_token_cap"]:
                r["prefix512_matches_original"]=hashlib.sha256(str(tokens[:512]).encode()).hexdigest()==row["completion_sha256"]
            predictions.append(r)
        (output/"answers_partial.json").write_text(json.dumps(predictions,indent=2)+"\n")
        print(json.dumps({"phase":phase,"saved":len(predictions),"seconds":time.perf_counter()-start_time}),flush=True)
    for index in range(0,24,4):
        batch=baseline[index:index+4]
        assert len({r["seed"] for r in batch})==1
        generate(batch,batch[0]["seed"],"screen_replay")
    screen=metrics(predictions);confirmation=None
    if passes(screen):
        selection=json.loads((root/"outputs/alignment/alignment-v1-relationships-2026-10-25/selection.json").read_text())
        old=json.loads((root/"outputs/alignment/qwen-relationship-text-2026-10-25/results.json").read_text())
        used={r["sample_id"] for r in old["predictions"] if r["partition"]=="Training"}
        available=[r for r in selection["records"]["Training"] if r["kind"]=="separation" and r["sample_id"] not in used]
        fresh=[]
        for label in ("closer","farther","unchanged"):
            group=sorted([r for r in available if r["target"]==label],key=lambda r:hashlib.sha256(("neutral-confirmation-v1:"+r["sample_id"]).encode()).hexdigest())[:10]
            for record in group:
                c=make_case(record);a,b=c["start_text"],c["end_text"]
                prompt=f"Starting distance: {a} feet. Ending distance: {b} feet. Output A if end minus start is less than -1 foot; B if greater than +1 foot; C if its absolute value is at most 0.5 feet. Reply only A, B, or C."
                fresh.append({"sample_id":c["sample_id"],"prompt":prompt,"target":{"closer":"A","farther":"B","unchanged":"C"}[label],"geometry_target":label})
        assert len(fresh)==30 and len({r["sample_id"] for r in fresh})==30 and not {r["sample_id"] for r in fresh}&used
        # Interleave categories, preserving the predeclared hash order within each.
        fresh=[fresh[group*10+i] for i in range(10) for group in range(3)]
        for index in range(0,30,4):generate(fresh[index:index+4],92000+index,"fresh_confirmation")
        confirmation=metrics([r for r in predictions if r["phase"]=="fresh_confirmation"])
    assert before==[p._version for p in model.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    report={"protocol":protocol,"model":cfg,"screen":screen,"confirmation":confirmation,"predictions":predictions,
        "prefix_matches":all(r["prefix512_matches_original"] for r in predictions if "prefix512_matches_original" in r),
        "frozen_unchanged":True,"optimizer_updates":0,"testing_evaluated":False,"validation_evaluated":False,
        "duration_seconds":time.perf_counter()-start_time,"source_code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"screen":screen,"confirmation":confirmation,"seconds":report["duration_seconds"]},indent=2),flush=True)


if __name__=="__main__":run(Path(__file__).resolve().parents[2])
