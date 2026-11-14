"""Same nine trajectory vectors, with frozen-Qwen or causal-mean readout."""
import torch
from src.data.temporal_team import temporal_windows,pool_context
from src.models.temporal_team_language import scaled_groups
from src.models.activity_three_ball import three_ball_features

def causal_prefix_readout(projected):
    if projected.ndim!=3 or projected.shape[1:]!=(9,2048):raise ValueError('Expected [batch,9,2048]')
    return torch.cat([projected[:,:end].mean(1) for end in (3,6,9)],dim=1)

def component_features(method,encoder,projector,llm,tokenizer,x,interface):
    if method=='unaligned_qwen':return three_ball_features(encoder,projector,llm,tokenizer,x,interface)
    if method not in ('aligned_bypass','unaligned_bypass'):raise ValueError(method)
    b=len(x);windows=temporal_windows(x)
    context=encoder(windows.reshape(b*3,10,11,2))['context'].reshape(b,3,11,96)
    return causal_prefix_readout(projector(scaled_groups(pool_context(context).reshape(b,9,96))))
