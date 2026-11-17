"""Final controls: ordered projected vectors versus the frozen Qwen pathway."""
import torch
from torch import nn

from src.data.temporal_team import temporal_windows, pool_context
from src.models.temporal_team_language import scaled_groups


def projected_features(encoder, projector, observed):
    batch = len(observed)
    windows = temporal_windows(observed)
    context = encoder(windows.reshape(batch * 3, 10, 11, 2))['context']
    groups = pool_context(context.reshape(batch, 3, 11, 96)).reshape(batch, 9, 96)
    return projector(scaled_groups(groups))


def features(method, encoder, projector, llm, tokenizer, observed, interface):
    if method == 'ordered_noqwen':
        return projected_features(encoder, projector, observed).flatten(1)
    if method == 'nets':
        from src.models.activity_label_budget import nets_temporal_features
        return nets_temporal_features(encoder, observed)
    if method not in ('aligned_qwen', 'unaligned_qwen', 'shuffled_qwen'):
        raise ValueError(method)
    from src.models.activity_three_ball import three_ball_features
    return three_ball_features(encoder, projector, llm, tokenizer, observed, interface)


def head_for(method, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if method == 'nets':
            from src.models.activity_label_budget import NetsTemporalClassifier
            head = NetsTemporalClassifier()
        else:
            head = nn.Linear(18432 if method == 'ordered_noqwen' else 6144, 2)
        for layer in head.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=.01)
                nn.init.zeros_(layer.bias)
    return head
