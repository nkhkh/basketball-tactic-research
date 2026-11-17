"""Ball extends named vectors; original player prompt builders remain unchanged."""
import torch
from src.models.single_object_language import assemble_single_prompt
from src.models.relationship_language import assemble_relationship_prompt
from src.data.alignment_text import NAMES


def assemble_ball_prompt(tokenizer, model, projected, names, question, answer):
    if names != ['Ball'] and not (len(names) == 2 and names[0] in NAMES[:10] and names[1] == 'Ball'):
        raise ValueError('Expected Ball or a player followed by Ball')
    if projected.shape != (1, len(names), model.config.hidden_size):
        raise ValueError('Name/vector shape mismatch')
    markers = [f'[[OBJECT_MOVEMENT_{i}]]' for i in range(len(names))]
    scene = '\n'.join(f'{name}: {marker}' for name, marker in zip(names, markers))
    prompt = tokenizer.apply_chat_template([
        {'role':'system', 'content':'Answer the observed basketball movement question using only the requested answer word. Each continuous movement vector belongs to its named object. A1 through A5 are attackers; D1 through D5 are defenders; Ball denotes the ball. Names identify objects within this window.'},
        {'role':'user', 'content':scene+'\nQuestion: '+question}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    embed = model.get_input_embeddings()
    pieces, positions, length = [], [], 0
    remainder = prompt
    for i, marker in enumerate(markers):
        before, remainder = remainder.split(marker, 1)
        ids = tokenizer(before, add_special_tokens=False, return_tensors='pt')['input_ids'].to(model.device)
        positions.append(length+ids.shape[1])
        pieces.extend([embed(ids), projected[:, i:i+1]])
        length += ids.shape[1]+1
    tail = tokenizer(remainder, add_special_tokens=False, return_tensors='pt')['input_ids'].to(model.device)
    prefix = torch.cat(pieces+[embed(tail)], dim=1)
    ids = tokenizer(answer, add_special_tokens=False, return_tensors='pt')['input_ids'].to(model.device)
    ids = torch.cat([ids, torch.tensor([[tokenizer.eos_token_id]], device=model.device)], dim=1)
    inputs = torch.cat([prefix, embed(ids)], dim=1)
    labels = torch.full(inputs.shape[:2], -100, dtype=torch.long, device=model.device)
    labels[:, prefix.shape[1]:] = ids
    return {'inputs_embeds':inputs, 'attention_mask':torch.ones_like(labels), 'labels':labels,
            'prefix_length':prefix.shape[1], 'answer_tokens':ids.shape[1], 'object_vector_positions':positions}


def assemble_extension_prompt(tokenizer, model, projected, row, answer):
    names = [NAMES[i] for i in row['objects']]
    if 10 in row['objects']:
        return assemble_ball_prompt(tokenizer, model, projected, names, row['question'], answer)
    if len(names) == 1:
        return assemble_single_prompt(tokenizer, model, projected, names[0], row['question'], answer)
    return assemble_relationship_prompt(tokenizer, model, projected, names, row['question'], answer)
