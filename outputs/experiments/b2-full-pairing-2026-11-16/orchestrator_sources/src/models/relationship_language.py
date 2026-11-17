"""Two separately identified player vectors; shared projection without pooling."""
import torch
from src.models.language import MovementProjector


class IdentifiedObjectProjector(MovementProjector):
    def forward(self,features):
        if features.ndim!=3 or features.shape[1] not in (1,2) or features.shape[2]!=self.layers[0].in_features:
            raise ValueError('Expected one or two selected 96-value vectors')
        return self.layers(features)


def assemble_relationship_prompt(tokenizer,model,projected,names,question,answer):
    if projected.shape!=(1,2,model.config.hidden_size) or len(names)!=2 or names[0] not in [f'A{i}' for i in range(1,6)] or names[1] not in [f'D{i}' for i in range(1,6)]:
        raise ValueError('Expected one identified attacker and one defender vector')
    markers=['[[ATTACKER_MOVEMENT]]','[[DEFENDER_MOVEMENT]]']
    scene='\n'.join(f'{name}: {marker}' for name,marker in zip(names,markers))
    prompt=tokenizer.apply_chat_template([
        {'role':'system','content':'Answer the observed basketball movement question using only the requested answer word. Each continuous movement vector belongs to its named player. Player names identify slots within this window.'},
        {'role':'user','content':scene+'\nQuestion: '+question}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    embed=model.get_input_embeddings();pieces=[];positions=[];length=0
    remainder=prompt
    for i,marker in enumerate(markers):
        before,remainder=remainder.split(marker,1)
        ids=tokenizer(before,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
        positions.append(length+ids.shape[1])
        pieces.extend([embed(ids),projected[:,i:i+1]])
        length+=ids.shape[1]+1
    tail=tokenizer(remainder,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    prefix=torch.cat(pieces+[embed(tail)],dim=1)
    answer_ids=tokenizer(answer,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    answer_ids=torch.cat([answer_ids,torch.tensor([[tokenizer.eos_token_id]],device=model.device)],dim=1)
    inputs=torch.cat([prefix,embed(answer_ids)],dim=1)
    labels=torch.full(inputs.shape[:2],-100,dtype=torch.long,device=model.device)
    labels[:,prefix.shape[1]:]=answer_ids
    return {'inputs_embeds':inputs,'attention_mask':torch.ones_like(labels),'labels':labels,
            'prefix_length':prefix.shape[1],'answer_tokens':answer_ids.shape[1],'object_vector_positions':positions}
