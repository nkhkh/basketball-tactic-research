"""Bounded text-only reader checks. Frozen inference; never train the connector."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from src.evaluation.qwen_relationship_text import SYSTEM, scores


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, stage, download=False):
    base = root / "outputs/alignment/qwen-reader-modes-2026-10-25"
    base.mkdir(exist_ok=True)
    oldpath = root / "outputs/alignment/qwen-relationship-text-2026-10-25/results.json"
    old = json.loads(oldpath.read_text())
    # Reuse exact saved strings rather than regenerate or round the evidence again.
    rows = [r for r in old["predictions"] if r["condition"]=="original_question_distances"]
    assert len(rows)==153 and sum(r["partition"]=="Training" for r in rows)==150
    os.environ["HF_HOME"] = str(root / "outputs/checkpoints/llm/home")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    if stage=="small":
        cfg=json.loads((root/"configs/language_model.json").read_text())
    else:
        previous=json.loads((base/"small/results.json").read_text())
        # A declared development sanity gate, not a statistically validated standard.
        def passed(result):
            return result["accuracy"]>=.9 and all(v["accuracy"]>=.8 for v in result["by_class"].values())
        if any(passed(m) for m in previous["metrics"].values()):
            raise ValueError("Small-model sanity gate passed; larger model is not needed under this protocol")
        cfgpath=root/"configs/language_reader_candidate.json"
        if not cfgpath.exists():
            if not download:
                raise ValueError("New public model requires explicit --download")
            from huggingface_hub import HfApi, snapshot_download
            model_id="Qwen/Qwen3-1.7B"
            info=HfApi().model_info(model_id,token=False)
            revision=info.sha
            print(f"Downloading public {model_id} pinned at {revision}; original config unchanged",flush=True)
            snapshot=Path(snapshot_download(model_id,revision=revision,token=False,
                cache_dir=root/"outputs/checkpoints/llm/hub",max_workers=2,
                allow_patterns=["config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
                    "vocab.json","merges.txt","*.safetensors","*.safetensors.index.json","README.md","LICENSE"]))
            cfg={"model_id":model_id,"revision":revision,"local_snapshot":str(snapshot.relative_to(root)),
                "dtype":"float32","attention_implementation":"eager","status":"Text-reader candidate only; not used by existing connector",
                "model_card":"https://huggingface.co/Qwen/Qwen3-1.7B"}
            cfgpath.write_text(json.dumps(cfg,indent=2)+"\n")
        cfg=json.loads(cfgpath.read_text())
    output=base/stage
    output.mkdir(exist_ok=False)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS GPU access required for the bounded local test")
    started=time.perf_counter()
    snapshot=root/cfg["local_snapshot"]
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    tokenizer.padding_side="left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False,
        dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False).to("mps")
    versions=[p._version for p in model.parameters()]
    predictions=[]
    modes=[("recommended_non_thinking",False,.7,.8,16), ("recommended_thinking",True,.6,.95,512)]
    # Larger candidate only needs thinking if its efficient non-thinking mode fails.
    for name,thinking,temp,topp,budget in modes:
        if stage=="larger" and thinking:
            prior=scores([r for r in predictions if r["mode"]=="recommended_non_thinking" and r["partition"]=="Training"])
            if prior["accuracy"]>=.9 and all(v["accuracy"]>=.8 for v in prior["by_class"].values()):
                break
        generation=GenerationConfig(max_new_tokens=budget,do_sample=True,temperature=temp,top_p=topp,top_k=20,min_p=0,
            use_cache=True,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
        for index in range(0,len(rows),4):
            batch=rows[index:index+4]
            strings=[tokenizer.apply_chat_template([{"role":"system","content":SYSTEM},
                {"role":"user","content":r["prompt"]}],tokenize=False,add_generation_prompt=True,
                enable_thinking=thinking) for r in batch]
            inputs=tokenizer(strings,add_special_tokens=False,padding=True,return_tensors="pt").to("mps")
            torch.manual_seed(42000+index)
            with torch.inference_mode():
                generated=model.generate(**inputs,generation_config=generation,use_model_defaults=False)
            for row,ids in zip(batch,generated[:,inputs["input_ids"].shape[1]:]):
                ids_list=ids.tolist()
                # Never score a guessed word from intermediate reasoning. Only
                # the final response AFTER the official closing marker is scored.
                close=tokenizer.convert_tokens_to_ids("</think>")
                has_close=close in ids_list
                end=ids_list.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in ids_list else len(ids_list)
                answer_start=(len(ids_list)-1-ids_list[::-1].index(close)+1) if thinking and has_close else 0
                final_ids=ids_list[answer_start:end] if not thinking or has_close else []
                text=tokenizer.decode(final_ids,skip_special_tokens=True).strip()
                normalized=text.lower().strip().rstrip(".").strip()
                predictions.append({"sample_id":row["sample_id"],"partition":row["partition"],"pair":row["pair"],
                    "mode":name,"prompt":row["prompt"],"target":row["target"],"generated":text,
                    "normalized":normalized,"correct":normalized==row["target"],"thinking_closed":has_close,
                    "generated_tokens":end+int(end<len(ids_list)),"hit_token_cap":end==len(ids_list),
                    "final_answer_tokens":len(final_ids),"reasoning_text_saved":False,
                    "completion_sha256":hashlib.sha256(bytes(str(ids_list),"utf-8")).hexdigest()})
            selected=[r for r in predictions if r["mode"]==name and r["partition"]=="Training"]
            progress={"stage":stage,"mode":name,"done":min(index+4,len(rows)),"total":len(rows),
                "correct_so_far":sum(r["correct"] for r in selected),"scored_training":len(selected),
                "cap_hits":sum(r["hit_token_cap"] for r in predictions if r["mode"]==name),
                "elapsed_seconds":time.perf_counter()-started}
            (output/"progress.json").write_text(json.dumps(progress,indent=2)+"\n")
            # Save recoverable final answers after each batch, no hidden reasoning.
            (output/"answers_partial.json").write_text(json.dumps(predictions,indent=2)+"\n")
            if index%16==0 or index+4>=len(rows):
                print(json.dumps(progress),flush=True)
        torch.mps.empty_cache()
    assert versions==[p._version for p in model.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    metrics={mode:scores([r for r in predictions if r["mode"]==mode and r["partition"]=="Training"])
             for mode in sorted({r["mode"] for r in predictions})}
    report={"stage":stage,"model":cfg,"metrics":metrics,"predictions":predictions,
        "source_report_sha256":digest(oldpath),"source_code_sha256":digest(Path(__file__)),
        "model_parameters":sum(p.numel() for p in model.parameters()),"duration_seconds":time.perf_counter()-started,
        "device":"mps","dtype":"float32","frozen_unchanged":True,"optimizer_updates":0,
        "movement_encoder_loaded":False,"projector_loaded":False,"validation_evaluated":False,"testing_evaluated":False,
        "protocol":{"source":"Exact original-question texts for 150 Training histories plus3 separateillustrations",
            "modes":[{"name":n,"thinking":t,"temperature":te,"top_p":tp,"max_new_tokens":b} for n,t,te,tp,b in modes],
            "top_k":20,"min_p":0,"do_sample":True,"batch_size":4,"seed_rule":"42000 + batch start index, reset for each mode",
            "gate":"At least90% overall and80% in eachclass on Training sanityset. Development heuristic,not a validated reliability guarantee.",
            "thinking_score":"Only final text after </think>; missing final answers count wrong; no reasoning content saved.",
            "budget_limit":"512 thinking tokens: cheap bounded test, not a maximum-capability benchmark. Truncation is reported.",
            "guidance":"https://huggingface.co/Qwen/Qwen3-0.6B#best-practices"}}
    (output/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"stage":stage,"metrics":metrics,"seconds":report["duration_seconds"]},indent=2),flush=True)
    del model;gc.collect();torch.mps.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("small","larger"))
    parser.add_argument("--download",action="store_true")
    args=parser.parse_args()
    run(Path(__file__).resolve().parents[2],args.stage,args.download)
