"""One identified object vector in a frozen-LLM chat prefix."""
import torch
from src.models.language import MovementProjector


class SingleObjectProjector(MovementProjector):
    """Same MLP weights/architecture, one selected context vector per question."""
    def forward(self, features):
        if features.ndim!=3 or features.shape[1:]!=(1,self.layers[0].in_features):
            raise ValueError('Expected [batch,1,96] selected context features')
        return self.layers(features)


def assemble_single_prompt(tokenizer, model, projected, name, question, answer):
    if projected.shape!=(1,1,model.config.hidden_size):
        raise ValueError('Expected one projected player vector')
    if name not in [f'{role}{i}' for role in ('A','D') for i in range(1,6)]:
        raise ValueError('Expected a player name A1–A5 or D1–D5')
    marker='[[SELECTED_PLAYER_MOVEMENT]]'
    prompt=tokenizer.apply_chat_template([
        {'role':'system','content':'Answer the observed basketball movement question using only the requested answer word. The continuous movement vector belongs to the named player. Player names identify slots within this window.'},
        {'role':'user','content':f'{name}: {marker}\nQuestion: {question}'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    before,after=prompt.split(marker)
    ids_before=tokenizer(before,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    ids_after=tokenizer(after,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    embed=model.get_input_embeddings()
    prefix=torch.cat([embed(ids_before),projected,embed(ids_after)],dim=1)
    answer_ids=tokenizer(answer,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    answer_ids=torch.cat([answer_ids,torch.tensor([[tokenizer.eos_token_id]],device=model.device)],dim=1)
    inputs=torch.cat([prefix,embed(answer_ids)],dim=1)
    labels=torch.full(inputs.shape[:2],-100,dtype=torch.long,device=model.device)
    labels[:,prefix.shape[1]:]=answer_ids
    return {'inputs_embeds':inputs,'attention_mask':torch.ones_like(labels),'labels':labels,
            'prefix_length':prefix.shape[1],'answer_tokens':answer_ids.shape[1],
            'object_vector_positions':[ids_before.shape[1]]}


def collate_prompts(batches):
    """Right-pad variable answer lengths; padded tokens have no attention or loss."""
    if not batches:
        raise ValueError('Cannot collate an empty batch')
    size=max(b['inputs_embeds'].shape[1] for b in batches)
    inputs=[]; masks=[]; labels=[]
    for b in batches:
        pad=size-b['inputs_embeds'].shape[1]
        inputs.append(torch.nn.functional.pad(b['inputs_embeds'],(0,0,0,pad)))
        masks.append(torch.nn.functional.pad(b['attention_mask'],(0,pad),value=0))
        labels.append(torch.nn.functional.pad(b['labels'],(0,pad),value=-100))
    return {'inputs_embeds':torch.cat(inputs),'attention_mask':torch.cat(masks),'labels':torch.cat(labels)}


def answer_nll(logits, labels):
    """Unreduced causal CE, per example; includes answer EOS, ignores prefix/pad."""
    losses=torch.nn.functional.cross_entropy(logits[:,:-1].transpose(1,2),labels[:,1:],ignore_index=-100,reduction='none')
    return losses.sum(1),(labels[:,1:]!=-100).sum(1)
