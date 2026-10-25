"""Small-Qwen-only task decomposition, matched decoding and budget investigation."""
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
import time

import torch
from transformers import GenerationConfig

from src.models.language import load_frozen_language
from src.evaluation.qwen_relationship_text import SYSTEM


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def balanced(rows, n):
    groups = {label:[r for r in rows if r["target"]==label][:n] for label in ("closer","farther","unchanged")}
    assert all(len(rs)==n for rs in groups.values())
    return [groups[label][i] for i in range(n) for label in groups]


def build_skills(rows, include_controls=True):
    selected=balanced(rows,8)
    movers={label:[r for r in rows if r["target"]==label] for label in ("closer","farther")}
    moving=[movers[label][i] for i in range(12) for label in movers] if include_controls else []
    jobs=[]
    def add(task,row,prompt,target,kind="word"):
        jobs.append({"task":task,"sample_id":row["sample_id"],"prompt":prompt,
                     "target":target,"answer_type":kind,"geometry_target":row["target"]})
    for i,r in enumerate(selected):
        start,end=r["start_text"],r["end_text"]
        point="starting" if i%2==0 else "ending"
        add("copy_number",r,f"Starting distance: {start} feet. Ending distance: {end} feet. Repeat only the {point} distance as a number.",start if point=="starting" else end,"number")
        add("copy_answer_word",r,f"Reply with exactly the word {r['target']}.",r["target"])
        fact={"closer":"decreased","farther":"increased","unchanged":"stayed the same"}[r["target"]]
        add("relationship_vocabulary",r,f"The distance between two players {fact}. Did the players get closer, farther, or remain unchanged in distance? Answer only closer, farther, or unchanged.",r["target"])
        change=f"{Decimal(end)-Decimal(start):+.6f}"
        rule="Reply closer if the change is less than -1 foot, farther if greater than +1 foot, or unchanged if its absolute value is at most 0.5 feet."
        add("signed_change_rule",r,f"The end-minus-start change in distance is {change} feet. {rule} Answer with one word only.",r["target"])
        add("original_relationship",r,r["prompt"],r["target"])
        add("short_relationship",r,f"Distance at start: {start} feet. Distance at end: {end} feet. Use end minus start. {rule} Answer with one word only.",r["target"])
        add("neutral_labels",r,f"Starting distance: {start} feet. Ending distance: {end} feet. Output A if end minus start is less than -1 foot; B if greater than +1 foot; C if its absolute value is at most 0.5 feet. Reply only A, B, or C.",{"closer":"A","farther":"B","unchanged":"C"}[r["target"]])
        demos="Examples using the same rule: start 12, end 7 -> closer; start 7, end 12 -> farther; start 8, end 8.2 -> unchanged.\n"
        add("three_demonstrations",r,demos+r["prompt"],r["target"])
    for r in moving:
        start,end=r["start_text"],r["end_text"]
        add("numeric_comparison",r,f"Starting distance: {start}. Ending distance: {end}. Is the ending distance greater than the starting distance? Answer only yes or no.","yes" if Decimal(end)>Decimal(start) else "no")
        add("increase_decrease",r,f"A distance changes from {start} feet to {end} feet. Did the distance increase or decrease? Answer only increase or decrease.","increase" if Decimal(end)>Decimal(start) else "decrease")
    assert Counter(r["task"] for r in jobs)=={t:24 for t in {r["task"] for r in jobs}}
    return sorted(jobs,key=lambda r:r["task"])


def correct(text,row):
    value=text.lower().strip().rstrip(".").strip()
    if row.get("answer_type")=="number":
        try:
            return Decimal(value)==Decimal(row["target"])
        except InvalidOperation:
            return False
    return value==row["target"].lower()


def summarize(rows):
    groups={}
    for task in sorted({r["task"] for r in rows}):
        rs=[r for r in rows if r["task"]==task]
        finals=[r for r in rs if r["generated"]]
        groups[task]={"count":len(rs),"correct":sum(r["correct"] for r in rs),
            "accuracy":sum(r["correct"] for r in rs)/len(rs),"cap_hits":sum(r["hit_token_cap"] for r in rs),
            "final_answers":len(finals),"output_counts":dict(Counter(r["generated"] for r in rs)),
            "by_target":{v:{"count":sum(r["target"]==v for r in rs),"correct":sum(r["target"]==v and r["correct"] for r in rs)} for v in sorted({r["target"] for r in rs})}}
    return groups


def run(root):
    output=root/"outputs/alignment/qwen-llm-investigation-2026-10-25"
    output.mkdir(exist_ok=False)
    source=root/"outputs/alignment/qwen-relationship-text-2026-10-25/results.json"
    modes_path=root/"outputs/alignment/qwen-reader-modes-2026-10-25/small/results.json"
    source_hash,modes_hash=sha(source),sha(modes_path)
    old=json.loads(source.read_text());modes=json.loads(modes_path.read_text())
    originals=[r for r in old["predictions"] if r["condition"]=="original_question_distances"]
    training=[r for r in originals if r["partition"]=="Training"]
    assert len(training)==150 and len(originals)==153
    skills=build_skills(training)
    protocol={"scope":"Frozen existing0.6B only, no model download, encoder, connector, optimizer, Validation or Testing.",
        "skills":"Ten predefined families ×24 prompts; eight per geometryclass where applicable. Copy/comparison/control questions are not independent trajectories.",
        "matched_modes":"Reuse previous thinking512 and run non-thinking512 with identical .6temperature/.95top_p/top_k20, batch4, same prompts/order/seeds42000+index.",
        "skills_modes":"All240 skillprompts non-thinking32, followed by thinking512 for families whose non-thinking accuracy is below90%. Same .6/.95 sampling. Descriptive screening; one draw.",
        "budget":"Replay each original batch containing a capped Trainingcase with max2048 instead of512, same seed/order. Verify512-token prefixhash for every previously capped case; analyze47capped cases separately. No answer inferred from intermediate text.",
        "confirmation":"If a task-preserving prompt variant passes90%overall and80%perclass on24cases, confirm one best variant on another150Traininghistories (nexttwo/pair/class), no Validation. This is conditional diagnostics, not alignment.",
        "reasoning":"Save final answers, length/status and completion hash only; no intermediate reasoning text or tokens.",
        "source_sha256":{str(source.relative_to(root)):source_hash,str(modes_path.relative_to(root)):modes_hash}}
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    tokenizer,model,cfg=load_frozen_language(root,"mps")
    tokenizer.padding_side="left"
    versions=[p._version for p in model.parameters()]
    started=time.perf_counter();all_answers=[]
    close=tokenizer.convert_tokens_to_ids("</think>")

    def generate(batch,thinking,budget,seed,phase):
        strings=[tokenizer.apply_chat_template([{"role":"system","content":SYSTEM},
            {"role":"user","content":r["prompt"]}],tokenize=False,add_generation_prompt=True,
            enable_thinking=thinking) for r in batch]
        inputs=tokenizer(strings,add_special_tokens=False,padding=True,return_tensors="pt").to("mps")
        torch.manual_seed(seed)
        generation=GenerationConfig(max_new_tokens=budget,do_sample=True,temperature=.6,top_p=.95,top_k=20,min_p=0,
            use_cache=True,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id)
        with torch.inference_mode():
            result=model.generate(**inputs,generation_config=generation,use_model_defaults=False)
        answers=[]
        for row,ids in zip(batch,result[:,inputs["input_ids"].shape[1]:]):
            tokens=ids.tolist();closed=close in tokens
            end=tokens.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in tokens else len(tokens)
            start=(len(tokens)-tokens[::-1].index(close)) if thinking and closed else 0
            text=tokenizer.decode(tokens[start:end],skip_special_tokens=True).strip() if not thinking or closed else ""
            answer={**row,"phase":phase,"thinking":thinking,"max_new_tokens":budget,"seed":seed,
                "generated":text,"correct":correct(text,row),"hit_token_cap":end==len(tokens),
                "thinking_closed":closed,"generated_tokens":end+int(end<len(tokens)),
                "completion_sha256":hashlib.sha256(str(tokens).encode()).hexdigest()}
            if row.get("old_prefix_sha256"):
                answer["prefix512_matches_original"]=hashlib.sha256(str(tokens[:512]).encode()).hexdigest()==row["old_prefix_sha256"]
            answers.append(answer)
        all_answers.extend(answers)
        (output/"answers_partial.json").write_text(json.dumps(all_answers,indent=2)+"\n")
        progress={"phase":phase,"answers_saved":len(all_answers),"elapsed_seconds":time.perf_counter()-started,
            "batch_correct":sum(r["correct"] for r in answers),"batch_count":len(answers)}
        (output/"progress.json").write_text(json.dumps(progress,indent=2)+"\n")
        print(json.dumps(progress),flush=True)
        return answers

    # Match the existing thinking run except for the thinking template switch.
    for index in range(0,len(originals),4):
        batch=[{**r,"task":"original_relationship","answer_type":"word"} for r in originals[index:index+4]]
        generate(batch,False,512,42000+index,"matched_non_thinking")

    for index in range(0,len(skills),4):
        generate(skills[index:index+4],False,32,52000+index,"skills_non_thinking")
    nonthinking=summarize([r for r in all_answers if r["phase"]=="skills_non_thinking"])
    failed_tasks={task for task,metric in nonthinking.items() if metric["accuracy"]<.9}
    for index in range(0,len(skills),4):
        if skills[index]["task"] in failed_tasks:
            generate(skills[index:index+4],True,512,52000+index,"skills_thinking")

    previous_thinking={r["sample_id"]:r for r in modes["predictions"] if r["mode"]=="recommended_thinking"}
    capped_ids={key for key,r in previous_thinking.items() if r["partition"]=="Training" and r["hit_token_cap"]}
    assert len(capped_ids)==47
    for index in range(0,len(originals),4):
        batch=originals[index:index+4]
        if not any(r["sample_id"] in capped_ids for r in batch):
            continue
        generate([{**r,"task":"original_relationship","answer_type":"word",
            "previously_capped":r["sample_id"] in capped_ids,
            "old_prefix_sha256":previous_thinking[r["sample_id"]]["completion_sha256"] if r["sample_id"] in capped_ids else None}
            for r in batch],True,2048,42000+index,"budget2048_replay")

    # Confirm at most one successful task-preserving wording on fresh numerical cases.
    candidates=[task for task in ("original_relationship","short_relationship","neutral_labels","three_demonstrations")
        if nonthinking[task]["accuracy"]>=.9 and all(v["correct"]/v["count"]>=.8 for v in nonthinking[task]["by_target"].values())]
    confirmation=None
    if candidates:
        candidate=max(candidates,key=lambda t:nonthinking[t]["accuracy"])
        selection=json.loads((root/"outputs/alignment/alignment-v1-relationships-2026-10-25/selection.json").read_text())
        from src.evaluation.qwen_relationship_text import make_case,prompt_for
        counts=Counter();fresh=[]
        for row in selection["records"]["Training"]:
            if row["kind"]!="separation":continue
            key=(row["key"],row["target"]);rank=counts[key];counts[key]+=1
            if rank not in (2,3):continue
            c=make_case(row);fresh.append({**c,"prompt":prompt_for(c,"original_question_distances")})
        assert len(fresh)==150 and not {r["sample_id"] for r in fresh}&{r["sample_id"] for r in training}
        # Reuse skill template construction for this candidate, extending selection
        # one balanced block at a time without selecting by model correctness.
        grouped={v:[r for r in fresh if r["target"]==v] for v in ("closer","farther","unchanged")}
        confirmation_jobs=[]
        for block in range(0,50,8):
            chunk=[r for v in grouped for r in grouped[v][block:block+8]]
            if block==48:
                # build_skills needs8/class; pad solely for template creation,
                # then retain only the six fresh IDs in this final short block.
                chunk=[r for v in grouped for r in grouped[v][42:50]]
                allowed={r["sample_id"] for v in grouped for r in grouped[v][48:50]}
            else:allowed={r["sample_id"] for r in chunk}
            confirmation_jobs += [r for r in build_skills(chunk,include_controls=False) if r["task"]==candidate and r["sample_id"] in allowed]
        assert len(confirmation_jobs)==150
        for index in range(0,len(confirmation_jobs),4):
            generate(confirmation_jobs[index:index+4],False,32,62000+index,"fresh_training_confirmation")
        confirmation={"variant":candidate,"scores":summarize([r for r in all_answers if r["phase"]=="fresh_training_confirmation"])}

    assert versions==[p._version for p in model.parameters()]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert sha(source)==source_hash and sha(modes_path)==modes_hash
    summary={phase:summarize([r for r in all_answers if r["phase"]==phase and r.get("partition","Training")=="Training"])
        for phase in sorted({r["phase"] for r in all_answers})}
    budget=[r for r in all_answers if r["phase"]=="budget2048_replay" and r["previously_capped"]]
    assert len(budget)==47
    report={"model":cfg,"protocol":protocol,"summary":summary,"predictions":all_answers,
        "old_thinking_metrics":modes["metrics"]["recommended_thinking"],
        "capped_case_extension":{"count":47,"correct":sum(r["correct"] for r in budget),
            "final_answers":sum(bool(r["generated"]) for r in budget),"still_capped":sum(r["hit_token_cap"] for r in budget),
            "all_prefixes_match":all(r["prefix512_matches_original"] for r in budget)},
        "confirmation":confirmation,"frozen_unchanged":True,"optimizer_updates":0,
        "larger_model_downloaded_or_loaded":False,"testing_evaluated":False,"validation_evaluated":False,
        "source_code_sha256":sha(Path(__file__)),"duration_seconds":time.perf_counter()-started}
    (output/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"summary":summary,"extension":report["capped_case_extension"],"confirmation":confirmation,"seconds":report["duration_seconds"]},indent=2),flush=True)


if __name__=="__main__":
    run(Path(__file__).resolve().parents[2])
