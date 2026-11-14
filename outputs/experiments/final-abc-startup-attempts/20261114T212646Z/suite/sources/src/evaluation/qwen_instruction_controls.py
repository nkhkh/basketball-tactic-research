"""CPU controls for system instructions and option order; small Qwen only."""
import json
from pathlib import Path
import time
import torch
from transformers import GenerationConfig
from src.models.language import load_frozen_language
from src.evaluation.qwen_relationship_text import SYSTEM
from src.evaluation.qwen_llm_investigation import build_skills, correct, summarize


def run(root):
    folder=root/"outputs/alignment/qwen-llm-investigation-2026-10-25"
    old=json.loads((root/"outputs/alignment/qwen-relationship-text-2026-10-25/results.json").read_text())
    rows=[r for r in old["predictions"] if r["condition"]=="original_question_distances" and r["partition"]=="Training"]
    skills=build_skills(rows)
    controls=[r for r in skills if r["task"] in ("original_relationship","relationship_vocabulary","numeric_comparison")]
    # Within these controls, keep device, weights, sampling, batch and seed fixed.
    torch.set_num_threads(8)
    tokenizer,model,cfg=load_frozen_language(root,"cpu")
    tokenizer.padding_side="left"
    versions=[p._version for p in model.parameters()]
    generation=GenerationConfig(max_new_tokens=32,do_sample=True,temperature=.6,top_p=.95,top_k=20,min_p=0,
        use_cache=True,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    answers=[];started=time.perf_counter()
    def generate(jobs,style):
        for index in range(0,len(jobs),4):
            batch=jobs[index:index+4];strings=[]
            for row in batch:
                messages=[]
                if style!="no_system":
                    messages.append({"role":"system","content":SYSTEM if style=="domain_system" else "You are a helpful assistant."})
                messages.append({"role":"user","content":row["prompt"]})
                strings.append(tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False))
            inputs=tokenizer(strings,add_special_tokens=False,padding=True,return_tensors="pt")
            torch.manual_seed(72000+index)
            with torch.inference_mode():
                output=model.generate(**inputs,generation_config=generation,use_model_defaults=False)
            for row,ids in zip(batch,output[:,inputs["input_ids"].shape[1]:]):
                text=tokenizer.decode(ids,skip_special_tokens=True).strip()
                answers.append({**row,"system_style":style,"generated":text,"correct":correct(text,row),
                    "hit_token_cap":tokenizer.eos_token_id not in ids.tolist()})
            (folder/"instruction_controls_partial.json").write_text(json.dumps(answers,indent=2)+"\n")
        print(json.dumps({"system_style":style,"completed":len(jobs),"seconds":time.perf_counter()-started}),flush=True)
    for style in ("domain_system","neutral_system","no_system"):
        generate(controls,style)
    order_jobs=[]
    for order in (("closer","farther","unchanged"),("farther","unchanged","closer"),("unchanged","closer","farther")):
        for row in [r for r in skills if r["task"]=="relationship_vocabulary"]:
            fact={"closer":"decreased","farther":"increased","unchanged":"stayed the same"}[row["target"]]
            question=f"The distance between two players {fact}. Which describes their distance change? Answer only {order[0]}, {order[1]}, or {order[2]}."
            order_jobs.append({**row,"task":"option_order:"+"/".join(order),"prompt":question,"first_option":order[0]})
    generate(order_jobs,"domain_system")
    basic=[("copy_word","Reply with exactly the word farther.","farther"),
        ("capital","What is the capital of France? Answer with only the city name.","Paris"),
        ("addition","What is 2 + 2? Answer with only the number.","4"),
        ("subtraction","What is 5 - 2? Answer with only the number.","3"),
        ("comparison","Is 5 greater than 3? Answer only yes or no.","yes"),
        ("antonym","What is the opposite of hot? Answer with one word.","cold")]
    basic_jobs=[{"sample_id":name,"task":"general:"+name,"prompt":p,"target":t,"answer_type":"word"} for name,p,t in basic]
    generate(basic_jobs,"domain_system");generate(basic_jobs,"neutral_system")
    assert versions==[p._version for p in model.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    report={"model":cfg,"device":"cpu","thinking":False,"frozen_unchanged":True,"optimizer_updates":0,
        "scope":"Post-hoc system/option-order controls. Same CPU execution/seed/batch/settings across system styles; no comparison of CPU-vs-MPS causal effects.",
        "summary_by_system":{style:summarize([r for r in answers if r["system_style"]==style]) for style in ("domain_system","neutral_system","no_system")},
        "predictions":answers,"duration_seconds":time.perf_counter()-started,
        "sampling":{"temperature":.6,"top_p":.95,"top_k":20,"batch_size":4,"seed":"72000+batch_start","max_new_tokens":32},
        "testing_evaluated":False,"validation_evaluated":False}
    (folder/"instruction_controls.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["summary_by_system"],indent=2),flush=True)


if __name__=="__main__":
    run(Path(__file__).resolve().parents[2])
