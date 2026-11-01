"""Nine named continuous vectors in a non-thinking Qwen description prompt."""
import torch
from src.models.language import MovementProjector


class TemporalTeamProjector(MovementProjector):
    def forward(self, features):
        if features.ndim != 3 or features.shape[-1] != 96 or features.shape[1] not in (1,2,3,9):
            raise ValueError('Expected [batch,1/2/3/9,96]')
        return self.layers(features)


def scaled_groups(features):
    """Fixed participant-count scale: team sums /5; separate Ball unchanged."""
    if features.shape[-2:] != (9,96):
        raise ValueError('Expected nine cached group vectors')
    scale = features.new_tensor([.2,.2,1.] * 3).view(9,1)
    return features * scale


def compile_description(tokenizer, question, answer, module):
    # Only question and fixed task instructions enter prefix. No gold claims/stats.
    names=[f'{window} {group}' for window in ('Earlier','Middle','Later')
           for group in ('Offense','Defense','Ball')]
    markers=[f'[[TEMPORAL_VECTOR_{i}]]' for i in range(9)]
    scene='\n'.join(f'{n}: {m}' for n,m in zip(names,markers))
    system=('Describe observed basketball movement using the named continuous vectors. '
        'Earlier, Middle and Later are overlapping observed windows. Each window has '
        'a contextual offensive team vector, defensive team vector and separate Ball vector. '
        'A team centre is its five-player mean position; spread is RMS distance to that centre. '
        'Each requested within-window change compares that window\'s own last and first observations. '
        'Do not infer possession or activity labels. Answer only the requested movement question.')
    guide=('Use short sentences naming each quantity and its change, in Earlier: ... Middle: ... Later: ... order.'
           if module=='G3' else 'Use a full sentence naming the requested team or Ball quantity and its change.')
    text=tokenizer.apply_chat_template([{'role':'system','content':system},
        {'role':'user','content':scene+'\nQuestion: '+question+'\n'+guide}],
        tokenize=False,add_generation_prompt=True,enable_thinking=False)
    segments=[]
    for marker in markers:
        before,text=text.split(marker,1)
        segments.append(tokenizer(before,add_special_tokens=False)['input_ids'])
    segments.append(tokenizer(text,add_special_tokens=False)['input_ids'])
    target=tokenizer(answer,add_special_tokens=False)['input_ids']+[tokenizer.eos_token_id]
    return {'segments':segments,'target':target,'vector_count':9}


def assemble_description(model, projected, plan):
    if projected.shape!=(1,9,model.config.hidden_size):
        raise ValueError('Expected nine projected vectors')
    embed=model.get_input_embeddings();pieces=[];positions=[];length=0
    for i,segment in enumerate(plan['segments']):
        ids=torch.tensor([segment],dtype=torch.long,device=projected.device)
        pieces.append(embed(ids));length+=len(segment)
        if i<9:
            positions.append(length);pieces.append(projected[:,i:i+1]);length+=1
    prefix=torch.cat(pieces,dim=1)
    target=torch.tensor([plan['target']],dtype=torch.long,device=projected.device)
    inputs=torch.cat([prefix,embed(target)],dim=1)
    labels=torch.full(inputs.shape[:2],-100,dtype=torch.long,device=projected.device)
    labels[:,length:]=target
    return {'inputs_embeds':inputs,'attention_mask':torch.ones_like(labels),'labels':labels,
            'prefix_length':length,'answer_tokens':len(plan['target']),'object_vector_positions':positions}
