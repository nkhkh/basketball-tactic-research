"""Multi-player prefix and frozen-LLM feature readout for activity classifiers."""
import torch

PLAYER_NAMES = [f'{role}{i}' for role in ('A','D') for i in range(1,6)]


def group_prefix(tokenizer, model, projected, instruction, system):
    """Ten named movement tokens; no activity label or generated answer in input."""
    if projected.ndim != 3 or projected.shape[1:] != (10,model.config.hidden_size):
        raise ValueError('Expected ten separately projected player tokens')
    markers = [f'[[PLAYER_VECTOR_{i}]]' for i in range(10)]
    content = '\n'.join(f'{name}: {marker}' for name,marker in zip(PLAYER_NAMES,markers))
    content += '\n'+instruction
    prompt = tokenizer.apply_chat_template([{'role':'system','content':system},
        {'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    pieces, positions, length = [], [], 0
    rest = prompt
    batch = projected.shape[0]
    for i,marker in enumerate(markers):
        before,rest = rest.split(marker,1)
        ids = tokenizer(before,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
        text = model.get_input_embeddings()(ids).expand(batch,-1,-1)
        positions.append(length+text.shape[1]); length += text.shape[1]+1
        pieces.extend([text,projected[:,i:i+1]])
    ids = tokenizer(rest,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    pieces.append(model.get_input_embeddings()(ids).expand(batch,-1,-1))
    inputs = torch.cat(pieces,dim=1)
    return {'inputs_embeds':inputs,'attention_mask':torch.ones(inputs.shape[:2],device=model.device,dtype=torch.long),
        'object_vector_positions':positions,'text_prompt':prompt}


def project_players(projector, context):
    """Reuse the exact V1 per-object MLP, without changing its 1/2-object API."""
    batch = context.shape[0]
    return projector(context[:,:10].reshape(batch*10,1,96)).reshape(batch,10,-1)


@torch.no_grad()
def qwen_representation(tokenizer, model, projected, instruction, system):
    prefix = group_prefix(tokenizer,model,projected,instruction,system)
    # Base model avoids computing unused vocabulary logits for every input token.
    hidden = model.model(inputs_embeds=prefix['inputs_embeds'],attention_mask=prefix['attention_mask'],
        use_cache=False,return_dict=True).last_hidden_state
    return hidden[:,-1,:],prefix
