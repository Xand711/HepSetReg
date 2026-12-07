import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import joblib

from pathlib import Path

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
        self.decoder = build_mlp(latent_dim, out_dim, hidden_layers, start_neurons, widen=True)

    def forward(self, x):
        z = self.encoder(x)
        reco = self.decoder(z)
        return reco, z

class VectorQuantiser(nn.Module):
    def __init__(self, n_codes, latent_dim, beta):
        super().__init__()
        self.n_codes = n_codes
        self.latent_dim = latent_dim
        self.beta = beta

        self.codebook = nn.Embedding(self.n_codes,self.latent_dim)
        self.codebook.weight.data.uniform_(-1.0 / self.n_codes, 1.0 / self.n_codes)

    def forward(self, z):
        # Find the nearest
        dist_matrix = torch.cdist(z, self.codebook.weight)
        nearest_idx = torch.argmin(dist_matrix, dim=1)

        # Closest codebook entry lookup
        z_q = self.codebook(nearest_idx)

        # Compute vq loss
        codebook_loss = F.mse_loss(z_q,z.detach())
        commitment_loss = self.beta * F.mse_loss(z,z_q.detach())
        vq_loss = codebook_loss + commitment_loss
        
        # Straight through estimation
        z_q = z + (z_q - z).detach()

        return z_q, nearest_idx, vq_loss

    def quantise(self, z): # Used to return only codebook index when training classifier
        dist_matrix = torch.cdist(z, self.codebook.weight)
        nearest_idx = torch.argmin(dist_matrix, dim=1)

        return nearest_idx

class VQ_AutoEncoder(nn.Module):
    def __init__(self, in_dim, latent_dim, out_dim, hidden_layers, start_neurons, n_codes, commitment):
        super().__init__()

        self.encoder = build_mlp(in_dim, latent_dim, hidden_layers, start_neurons)
        self.vq = VectorQuantiser(n_codes, latent_dim, commitment)
        self.decoder = build_mlp(latent_dim, out_dim, hidden_layers, start_neurons, widen=True)

    def forward(self, x):
        z = self.encoder(x)
        z_q, idx, vq_loss = self.vq(z)

        return self.decoder(z_q), idx, vq_loss

    def quantise(self, x):
        z = self.encoder(x)

        return self.vq.quantise(z)

    def decode(self, z_q):
        return self.decoder(z_q)

    def get_codebook(self):
        return self.vq.codebook

def save_VQAE_model(model, config, scaler=None, load_scaler = False):
    config_dict = {
        "in_dim": len(config["features"]["target"]), 
        "latent_dim": config["latent_dim"],
        "out_dim": len(config["features"]["target"]), 
        "hidden_layers": config["hidden_layers"], 
        "start_neurons": config["start_neurons"], 
        "n_codes": config["n_codes"], 
        "commitment": config["codebook_commitment"]
    }
    model_dict = {
        "encoder_state_dict": model.encoder.state_dict(),
        "decoder_state_dict": model.decoder.state_dict(),
        "vq_state_dict": model.vq.state_dict()
    }

    model_dir = Path("tb_logs") / "vq_autoencoder" / config["save_title"] / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    torch.save(model_dict,f"{model_dir}/model_dict.pt")
    torch.save(config_dict,f"{model_dir}/config_dict.pt")
    if scaler is not None:
        joblib.dump(scaler, model_dir / "scaler.joblib")

def load_config_dict(save_title):
    model_dir = Path("tb_logs") / "vq_autoencoder" / save_title / "model"
    config_dict = torch.load(f"{model_dir}/config_dict.pt", map_location="cpu", weights_only=False)

    return config_dict

def load_VQAE_model(save_title, device="cpu", load_scaler=False):
    model_dir = Path("tb_logs") / "vq_autoencoder" / save_title / "model"

    config_dict = torch.load(f"{model_dir}/config_dict.pt", map_location="cpu", weights_only=False)
    model = VQ_AutoEncoder(
        config_dict["in_dim"], config_dict["latent_dim"],
        config_dict["out_dim"], config_dict["hidden_layers"],
        config_dict["start_neurons"], config_dict["n_codes"],
        config_dict["commitment"]
        ).to(device)
    
    model_dict = torch.load(f"{model_dir}/model_dict.pt", map_location="cpu", weights_only=True)

    model.encoder.load_state_dict(model_dict["encoder_state_dict"])
    model.decoder.load_state_dict(model_dict["decoder_state_dict"])
    model.vq.load_state_dict(model_dict["vq_state_dict"])

    model.eval()

    scaler = None
    scaler_path = model_dir / "scaler.joblib"
    if load_scaler and scaler_path.exists():
        scaler = joblib.load(scaler_path)
        return model, scaler

    return model
