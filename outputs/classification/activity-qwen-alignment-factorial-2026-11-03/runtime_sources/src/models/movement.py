"""Small NETS-style model for a first trial, not a faithful reproduction."""
import torch
from torch import nn


class MovementModel(nn.Module):
    def __init__(self, horizon=10, lstm_hidden=64, model_dim=96,
                 attention_heads=4, transformer_layers=2, dropout=.1):
        super().__init__()
        if horizon not in (10, 20, 40) or model_dim % attention_heads:
            raise ValueError("Unsupported horizon or attention dimensions")
        self.horizon = horizon
        self.lstm = nn.LSTM(input_size=2, hidden_size=lstm_hidden, batch_first=True)
        # Role concatenation follows NETS; this projection adapts dimensions.
        self.role_projection = nn.Linear(lstm_hidden + 3, model_dim)
        roles = torch.tensor([0] * 5 + [1] * 5 + [2])
        self.register_buffer("role_one_hot", nn.functional.one_hot(roles, 3).float())
        layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=attention_heads,
                    dim_feedforward=2 * model_dim, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=transformer_layers,
                                                 enable_nested_tensor=False)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(model_dim, model_dim), nn.ReLU(),
                                                 nn.Linear(model_dim, horizon * 2)) for _ in range(3)])
        # Independently initialize cloned Transformer layers, as PyTorch advises.
        for module in self.modules():
            if isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                nn.init.zeros_(module.in_proj_bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def encode(self, positions):
        if positions.ndim != 4 or positions.shape[1:] != (10, 11, 2):
            raise ValueError("Expected [batch,10,11,2] position histories")
        batch = positions.shape[0]
        histories = positions.permute(0, 2, 1, 3).reshape(batch * 11, 10, 2)
        # No state supplied: each independent object's history begins at zero.
        _, (hidden, _) = self.lstm(histories)
        individual = hidden[-1].reshape(batch, 11, -1)
        roles = self.role_one_hot.unsqueeze(0).expand(batch, -1, -1)
        context = self.transformer(self.role_projection(torch.cat([individual, roles], dim=-1)))
        # NETS-style sum pooling, provided for later classification/alignment.
        pooled = torch.cat([context[:, :5].sum(1), context[:, 5:10].sum(1), context[:, 10]], dim=-1)
        return {"individual": individual, "context": context, "pooled": pooled}

    def forward(self, positions):
        context = self.encode(positions)["context"]
        predictions = torch.cat([self.heads[0](context[:, :5]),
                                 self.heads[1](context[:, 5:10]),
                                 self.heads[2](context[:, 10:11])], dim=1)
        return predictions.reshape(positions.shape[0], 11, self.horizon, 2).permute(0, 2, 1, 3)
