"""Differentiable three-window Ball readout through frozen Qwen."""
from src.data.temporal_team import temporal_windows,pool_context
from src.models.temporal_team_language import scaled_groups
from src.evaluation.activity_readouts import named_prefix


def three_ball_features(encoder,projector,llm,tokenizer,x,interface):
    windows=temporal_windows(x);b=len(x)
    context=encoder(windows.reshape(b*3,10,11,2))['context'].reshape(b,3,11,96)
    projected=projector(scaled_groups(pool_context(context).reshape(b,9,96)))
    names=[f'{w} {g}' for w in ('Earlier','Middle','Later') for g in ('Offense','Defense','Ball')]
    prefix,positions=named_prefix(tokenizer,llm,projected,names,interface)
    hidden=llm.model(**prefix,use_cache=False,return_dict=True).last_hidden_state
    # Keep chronological window identity; each Ball output sees preceding team vectors.
    return hidden[:,[positions[i] for i in (2,5,8)]].flatten(1)
