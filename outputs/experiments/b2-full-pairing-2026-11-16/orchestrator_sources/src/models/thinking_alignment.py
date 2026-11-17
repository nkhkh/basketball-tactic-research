"""Named movement tokens, open thinking prefix, and final-answer-only supervision."""
import torch


LABELS = {"closer":"A", "farther":"B", "unchanged":"C"}


def pair_question(names):
    a,d=names
    return (f"Compare the planar distance between {a} and {d} at the end versus the start of the observed movement. "
            "Let change be ending distance minus starting distance. Output A if change is less than -1 foot; "
            "B if greater than +1 foot; C if its absolute value is at most 0.5 feet. Reply only A, B, or C.")


def pair_prefix(tokenizer,model,projected,names):
    if projected.shape!=(1,2,model.config.hidden_size) or names[0] not in [f'A{i}' for i in range(1,6)] or names[1] not in [f'D{i}' for i in range(1,6)]:
        raise ValueError('Expected separately identified attacker and defender vectors')
    markers=('[[ATTACKER_MOVEMENT]]','[[DEFENDER_MOVEMENT]]')
    scene='\n'.join(f'{name}: {marker}' for name,marker in zip(names,markers))
    prompt=tokenizer.apply_chat_template([
        {'role':'system','content':'Answer the observed basketball movement question using only the requested final answer letter. Each continuous movement vector belongs to its named player. Player names identify slots within this window.'},
        {'role':'user','content':scene+'\nQuestion: '+pair_question(names)}],
        tokenize=False,add_generation_prompt=True,enable_thinking=True)
    parts=[];positions=[];length=0;remainder=prompt
    for index,marker in enumerate(markers):
        before,remainder=remainder.split(marker,1)
        ids=tokenizer(before,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
        positions.append(length+ids.shape[1]);parts.extend([model.get_input_embeddings()(ids),projected[:,index:index+1]])
        length+=ids.shape[1]+1
    tail=tokenizer(remainder,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    prefix=torch.cat(parts+[model.get_input_embeddings()(tail)],dim=1)
    return {'inputs_embeds':prefix,'attention_mask':torch.ones(prefix.shape[:2],device=model.device,dtype=torch.long),
            'object_vector_positions':positions,'question':pair_question(names)}


def reasoning_context(tokenizer,tokens,budget=512):
    """Keep self-generated thinking only; discard its answer. Close at the cap."""
    close=tokenizer.convert_tokens_to_ids('</think>')
    ids=list(tokens[:budget])
    if tokenizer.eos_token_id in ids:
        ids=ids[:ids.index(tokenizer.eos_token_id)]
    closed=close in ids
    if closed:
        ids=ids[:ids.index(close)+1]
        tail=tokenizer('\n\n',add_special_tokens=False,return_tensors='pt')['input_ids'][0].tolist()
    else:
        tail=tokenizer('\n</think>\n\n',add_special_tokens=False,return_tensors='pt')['input_ids'][0].tolist()
    return torch.tensor(ids+tail,dtype=torch.long),not closed


def answer_batch(tokenizer,model,prefix,reasoning_ids,answer):
    """Generated reasoning is context, never a supervised target."""
    rids=reasoning_ids.reshape(1,-1).to(model.device)
    reasoning=model.get_input_embeddings()(rids)
    target=tokenizer(answer,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    target=torch.cat([target,torch.tensor([[tokenizer.eos_token_id]],device=model.device)],dim=1)
    full_prefix=torch.cat([prefix['inputs_embeds'],reasoning],dim=1)
    inputs=torch.cat([full_prefix,model.get_input_embeddings()(target)],dim=1)
    labels=torch.full(inputs.shape[:2],-100,dtype=torch.long,device=model.device)
    labels[:,full_prefix.shape[1]:]=target
    return {'inputs_embeds':inputs,'attention_mask':torch.ones_like(labels),'labels':labels,
            'prefix_length':full_prefix.shape[1],'answer_tokens':target.shape[1],
            'object_vector_positions':prefix['object_vector_positions']}
