"""Left-padded greedy generation for separately built non-thinking prefixes."""
import torch
from transformers import GenerationConfig


@torch.no_grad()
def generate_prefixes(model,tokenizer,prompts,max_new_tokens=8):
    lengths=[b['prefix_length'] for b in prompts];length=max(lengths)
    values=[];masks=[]
    for b,n in zip(prompts,lengths):
        prefix=b['inputs_embeds'][:,:n]
        values.append(torch.nn.functional.pad(prefix,(0,0,length-n,0)))
        mask=torch.ones((1,n),dtype=torch.long,device=prefix.device)
        masks.append(torch.nn.functional.pad(mask,(length-n,0),value=0))
    output=model.generate(inputs_embeds=torch.cat(values),attention_mask=torch.cat(masks),
        do_sample=False,use_model_defaults=False,logits_to_keep=1,
        generation_config=GenerationConfig(max_new_tokens=max_new_tokens,do_sample=False,use_cache=True,
            eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id))
    return [tokenizer.decode(row,skip_special_tokens=True).strip() for row in output]
