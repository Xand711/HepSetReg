import torch
import torch.nn as nn
import torch.nn.functional as F

class mlp(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()

        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.gelu = nn.GELU()
        self.lin2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = self.gelu(self.lin1(x))
        return self.lin2(x)

def build_mlp(in_dim, out_dim, hidden_layers, start_neurons, widen=False):
    layers = []
    prev_dim = in_dim
    for i in range(hidden_layers):
        if widen:
            hidden_dim = start_neurons // 2**(hidden_layers - i)

        else:
            hidden_dim = start_neurons // 2**i

        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(nn.GELU())
        prev_dim = hidden_dim
    
    layers.append(nn.Linear(prev_dim, out_dim))
    
    return nn.Sequential(*layers)

class AutoEncoder(nn.Module):
    def __init__(self, in_dim, latent_dim, out_dim, hidden_layers, start_neurons):
        super().__init__()

        self.encoder = build_mlp(in_dim, latent_dim, hidden_layers, start_neurons)
        self.decoder = build_mlp(latent_dim, out_dim, hidden_layers, start_neurons, scale_up_neurons=True)

    def forward(self, x):
        z = self.encoder(x)
        reco = self.decoder(z)
        return reco, z

