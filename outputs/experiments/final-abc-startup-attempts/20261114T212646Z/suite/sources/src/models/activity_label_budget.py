"""Context-matched NETS-style readout for the paired label-budget design."""
from torch import nn
from src.data.temporal_team import temporal_windows,pool_context
from src.models.temporal_team_language import scaled_groups


def nets_temporal_features(encoder,observed):
    b=len(observed);windows=temporal_windows(observed)
    context=encoder(windows.reshape(b*3,10,11,2))['context'].reshape(b,3,11,96)
    return scaled_groups(pool_context(context).reshape(b,9,96)).reshape(b,864)


class NetsTemporalClassifier(nn.Module):
    """Nonlinear task head; full trajectory encoder remains trainable."""
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(864,512),nn.ReLU(),nn.Linear(512,2))

    def forward(self,features):
        return self.layers(features)
