import torch
import torch.nn as nn

class SimpleTransformer(nn.Module):
    def __init__(self, feature_dim, num_heads=2, num_layers=1):
        super(SimpleTransformer, self).__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=feature_dim, nhead=num_heads)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(feature_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.transformer(x)
        x = x.mean(dim=0)
        return self.sigmoid(self.fc(x)).squeeze()

def build_transformer(feature_dim):
    return SimpleTransformer(feature_dim)
