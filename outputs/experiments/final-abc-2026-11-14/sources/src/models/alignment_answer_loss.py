"""Compute exact answer+EOS causal loss without unused prefix vocabulary logits."""
import torch


def answer_only_nll(model,batch):
    hidden=model.model(inputs_embeds=batch['inputs_embeds'],attention_mask=batch['attention_mask'],use_cache=False,return_dict=True).last_hidden_state
    labels=batch['labels'][:,1:]
    mask=labels!=-100
    if not mask.any():raise ValueError('No supervised answer tokens')
    logits=model.lm_head(hidden[:,:-1][mask])
    losses=torch.nn.functional.cross_entropy(logits.float(),labels[mask],reduction='none')
    indices=mask.nonzero()[:,0]
    sums=torch.zeros(hidden.shape[0],device=hidden.device,dtype=losses.dtype).scatter_add(0,indices,losses)
    return sums,mask.sum(1)
