"""Local CPU precision/backend/loading checks. No training or downloads."""
import gc
import hashlib
import json
from pathlib import Path
import time
import torch
from safetensors import safe_open
from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
from src.evaluation.qwen_relationship_text import SYSTEM
from src.evaluation.qwen_llm_investigation import build_skills,correct,summarize


def run(root):
    folder=root/"outputs/alignment/qwen-llm-investigation-2026-10-25"
    config=json.loads((root/"configs/language_model.json").read_text())
    snapshot=root/config["local_snapshot"]
    source=json.loads((root/"outputs/alignment/qwen-relationship-text-2026-10-25/results.json").read_text())
    rows=[r for r in source["predictions"] if r["condition"]=="original_question_distances" and r["partition"]=="Training"]
    jobs=[r for r in build_skills(rows) if r["task"] in ("original_relationship","relationship_vocabulary")]
    basic=json.loads((folder/"instruction_controls.json").read_text())
    jobs += [{k:r[k] for k in ("sample_id","task","prompt","target","answer_type")} for r in basic["predictions"] if r["task"].startswith("general:") and r["system_style"]=="domain_system"]
    assert len(jobs)==54
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    tokenizer.padding_side="left";tokenizer.pad_token=tokenizer.eos_token
    torch.set_num_threads(8);answers=[];loading={};started=time.perf_counter()
    for name,dtype,backend in (("float32_eager",torch.float32,"eager"),("float32_sdpa",torch.float32,"sdpa"),("bfloat16_sdpa",torch.bfloat16,"sdpa")):
        try:
            model,info=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False,
                dtype=dtype,attn_implementation=backend,output_loading_info=True)
            model.eval().requires_grad_(False)
            versions=[p._version for p in model.parameters()]
            loading[name]={"missing_keys":info["missing_keys"],"unexpected_keys":info["unexpected_keys"],
                "mismatched_keys":info["mismatched_keys"],"error_msgs":info["error_msgs"]}
            if name=="float32_eager":
                checked=0
                with safe_open(snapshot/"model.safetensors",framework="pt",device="cpu") as weights:
                    state=model.state_dict()
                    for key in weights.keys():
                        assert key in state,key
                        assert torch.equal(state[key],weights.get_tensor(key).to(state[key].dtype)),key
                        checked+=1
                loading[name]["all_checkpoint_tensors_match_loaded_state"]=True
                loading[name]["checked_tensors"]=checked
                loading[name]["tied_input_output_weights"]=model.get_input_embeddings().weight.data_ptr()==model.get_output_embeddings().weight.data_ptr()
            generation=GenerationConfig(max_new_tokens=32,do_sample=True,temperature=.6,top_p=.95,top_k=20,min_p=0,
                use_cache=True,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
            for index in range(0,len(jobs),4):
                batch=jobs[index:index+4]
                strings=[tokenizer.apply_chat_template([{"role":"system","content":SYSTEM},
                    {"role":"user","content":r["prompt"]}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in batch]
                inputs=tokenizer(strings,add_special_tokens=False,padding=True,return_tensors="pt")
                torch.manual_seed(82000+index)
                with torch.inference_mode():
                    result=model.generate(**inputs,generation_config=generation,use_model_defaults=False)
                for row,ids in zip(batch,result[:,inputs["input_ids"].shape[1]:]):
                    text=tokenizer.decode(ids,skip_special_tokens=True).strip()
                    answers.append({**row,"implementation":name,"generated":text,"correct":correct(text,row),
                        "hit_token_cap":tokenizer.eos_token_id not in ids.tolist()})
            assert versions==[p._version for p in model.parameters()]
            assert all(not p.requires_grad and p.grad is None for p in model.parameters())
            loading[name]["frozen_unchanged"]=True
            del model;gc.collect()
            print(name,"completed",flush=True)
        except (RuntimeError,TypeError) as error:
            loading[name]={"unsupported_or_failed":str(error)}
            print(name,"failed:",type(error).__name__,flush=True)
    report={"model":config,"device":"cpu","thinking":False,"weights_and_loading":loading,
        "scores":{name:summarize([r for r in answers if r["implementation"]==name]) for name in sorted({r["implementation"] for r in answers})},
        "predictions":answers,"optimizer_updates":0,"duration_seconds":time.perf_counter()-started,
        "limits":"Post-hoc checks on54prompts. Same CPU/sampling/seed/template across variants; changed precision/backend may change sampled output. Not proof that all software is correct or model generally incapable."}
    (folder/"precision_controls.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(loading,indent=2),flush=True)


if __name__=="__main__":
    run(Path(__file__).resolve().parents[2])
