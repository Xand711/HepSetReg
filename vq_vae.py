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
    '''
    Holds the latent codebook, snaps latent codes to the closest codebook entry
    '''
    def __init__(self, n_codes, latent_dim, beta):
        super().__init__()
        self.n_codes = n_codes
        self.latent_dim = latent_dim
        self.beta = beta

        self.codebook = nn.Embedding(self.n_codes,self.latent_dim)
        self.codebook.weight.data.uniform_(-1.0 / self.n_codes, 1.0 / self.n_codes)

    def forward(self, z):
        # Find the nearest code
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

def load_config_dict(save_title):
    model_dir = Path("tb_logs") / "vq_autoencoder" / save_title / "model"
    config_dict = torch.load(f"{model_dir}/config_dict.pt", map_location="cpu", weights_only=False)

    return config_dict

class ResidualVectorQuantiser(nn.Module):
    def __init__(self, n_residuals, n_codes, latent_dim, beta):
        super().__init__()
        self.n_codes = n_codes
        self.latent_dim = latent_dim
        self.beta = beta

        self.n_residuals = n_residuals

        self.codebooks = nn.ModuleList()
        for _ in range(self.n_residuals):
            codebook = nn.Embedding(self.n_codes, self.latent_dim)
            codebook.weight.data.uniform_(-1.0 / self.n_codes, 1.0 / self.n_codes)
            self.codebooks.append(codebook)
            
    def quantise_residual(self, z, i):
        # Find the nearest code
        dist_matrix = torch.cdist(z, self.codebooks[i].weight)
        nearest_idx = torch.argmin(dist_matrix, dim=1)

        # Closest codebook entry lookup
        z_q = self.codebooks[i](nearest_idx)

        # Calculate residual
        r = z - z_q

        return nearest_idx, z_q, r

    def forward(self, z):
        batch_size = z.shape[0]
        indices = torch.zeros(
            (batch_size, self.n_residuals), dtype=torch.long)
        z_q = torch.zeros_like(z)

        residual = z
        for i in range(self.n_residuals):
            nearest_idx, code, residual = self.quantise_residual(residual, i)
            indices[:, i] = nearest_idx
            z_q += code

        # Compute vq loss
        codebook_loss = F.mse_loss(z_q,z.detach())
        commitment_loss = self.beta * F.mse_loss(z,z_q.detach())
        vq_loss = codebook_loss + commitment_loss
        
        # Straight through estimation
        z_q = z + (z_q - z).detach()

        return z_q, indices, vq_loss

    def quantise(self, z):
        batch_size = z.shape[0]
        indices = torch.zeros(
            (batch_size, self.n_residuals), dtype=torch.long, device=z.device
        )

        residual = z
        for i in range(self.n_residuals):
            nearest_idx, _, residual = self.quantise_residual(residual, i)
            indices[:, i] = nearest_idx

        return indices

class CodebookMonitor(nn.Module):
    def __init__(self, codebook: nn.Embedding, optimiser, min_counts=1):
        super().__init__()
        self.codebook = codebook
        self.optimiser = optimiser
        self.min_counts = min_counts

        self.num_codes = codebook.num_embeddings

        self.register_buffer(
            "code_counts", torch.zeros(self.num_codes, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "live_mask", torch.zeros(self.num_codes, dtype=torch.bool), persistent=False
        )
        self.codebook_usage = 0.0
        self.n_dead = 0

    def forward(self, idx):
        with torch.no_grad():
            flat_idx = idx.reshape(-1).to(device=self.code_counts.device, dtype=torch.long)

            if flat_idx.numel() > 0:
                add_idx, counts = torch.unique(flat_idx, return_counts=True)
                self.code_counts.index_add_(0, add_idx, counts)

            self.live_mask = self.code_counts >= self.min_counts
            self.codebook_usage = self.live_mask.float().mean()

    def reset_counts(self):
        self.code_counts.zero_()
        self.live_mask.fill_(False)
        self.codebook_usage = 0.0
        self.n_dead = 0

    def revive_codes(self, candidate_z, noise_std=1e-3):
        with torch.no_grad():
            dead_indices = torch.nonzero(~self.live_mask, as_tuple=False).squeeze(-1)
            self.n_dead = dead_indices.numel()

            if self.n_dead == 0:
                return 0

            device = self.codebook.weight.device
            dtype = self.codebook.weight.dtype

            if candidate_z is not None and candidate_z.numel() > 0:
                pool = candidate_z.reshape(-1, self.codebook.embedding_dim).to(
                    device=device, dtype=dtype
                )
                n_pool = pool.size(0)
                if n_pool < self.n_dead:
                    sample_idx = torch.randint(0, n_pool, (self.n_dead,), device=device)
                else:
                    sample_idx = torch.randperm(n_pool, device=device)[:self.n_dead]
                new_vectors = pool[sample_idx]
                if noise_std > 0:
                    new_vectors = new_vectors + noise_std * torch.randn_like(new_vectors)
            else:
                scale = 1.0 / self.num_codes
                new_vectors = torch.empty(
                    (self.n_dead, self.codebook.embedding_dim), device=device, dtype=dtype
                ).uniform_(-scale, scale)

            self.codebook.weight.data[dead_indices] = new_vectors

            if self.optimiser is not None and self.codebook.weight in self.optimiser.state:
                state = self.optimiser.state[self.codebook.weight]
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in state:
                        state[key][dead_indices] = 0.0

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

class RVQ_AutoEncoder(nn.Module):
    def __init__(self, in_dim, latent_dim, out_dim, hidden_layers, start_neurons, n_codes, n_residuals, commitment):
        super().__init__()

        self.encoder = build_mlp(in_dim, latent_dim, hidden_layers, start_neurons)
        self.rvq = ResidualVectorQuantiser(n_residuals, n_codes, latent_dim, commitment)
        self.decoder = build_mlp(latent_dim, out_dim, hidden_layers, start_neurons, widen=True)

    def forward(self, x):
        z = self.encoder(x)
        z_q, idx, vq_loss = self.rvq(z)

        return self.decoder(z_q), idx, vq_loss

    def quantise(self, x):
        z = self.encoder(x)

        return self.rvq.quantise(z)

    def decode(self, z_q):
        return self.decoder(z_q)

    def get_codebooks(self):
        return self.rvq.codebooks

def save_RVQAE_model(model, config, scaler=None, load_scaler = False):
    config_dict = {
        "in_dim": len(config["features"]["target"]), 
        "latent_dim": config["latent_dim"],
        "out_dim": len(config["features"]["target"]), 
        "hidden_layers": config["hidden_layers"], 
        "start_neurons": config["start_neurons"], 
        "n_codes": config["n_codes"], 
        "commitment": config["codebook_commitment"],
        "n_residuals": config["n_residuals"]
    }
    model_dict = {
        "encoder_state_dict": model.encoder.state_dict(),
        "decoder_state_dict": model.decoder.state_dict(),
        "vq_state_dict": model.rvq.state_dict()
    }

    model_dir = Path("tb_logs") / "rvq_autoencoder" / config["save_title"] / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    torch.save(model_dict,f"{model_dir}/model_dict.pt")
    torch.save(config_dict,f"{model_dir}/config_dict.pt")
    if scaler is not None:
        joblib.dump(scaler, model_dir / "scaler.joblib")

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

def load_RVQAE_model(save_title, device="cpu", load_scaler=False):
    model_dir = Path("tb_logs") / "rvq_autoencoder" / save_title / "model"

    config_dict = torch.load(f"{model_dir}/config_dict.pt", map_location="cpu", weights_only=False)
    model = RVQ_AutoEncoder(
        config_dict["in_dim"], config_dict["latent_dim"],
        config_dict["out_dim"], config_dict["hidden_layers"],
        config_dict["start_neurons"], config_dict["n_codes"],
        config_dict["n_residuals"], config_dict["commitment"]
        ).to(device)
    
    model_dict = torch.load(f"{model_dir}/model_dict.pt", map_location="cpu", weights_only=True)

    model.encoder.load_state_dict(model_dict["encoder_state_dict"])
    model.decoder.load_state_dict(model_dict["decoder_state_dict"])
    model.rvq.load_state_dict(model_dict["vq_state_dict"])

    model.eval()

    scaler = None
    scaler_path = model_dir / "scaler.joblib"
    if load_scaler and scaler_path.exists():
        scaler = joblib.load(scaler_path)
        return model, scaler

    return model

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
