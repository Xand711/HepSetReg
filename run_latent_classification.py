import sys

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import awkward as ak
import logging
import time
import matplotlib.pyplot as plt
import os

from torch.utils.data import DataLoader
from hepsetreg.datasets.EventDatasetBase import EventDataModule, EventDataset, load_arrays, _identity_collate
from vq_vae import VQ_AutoEncoder, VectorQuantiser, save_VQAE_model, load_VQAE_model, load_config_dict

from hepsetreg.config import load_config

device = "cuda" if torch.cuda.is_available() else "cpu"

def get_gaussian_soft_targets(target_bins, config):
    """
    Converts integer bin indices (0..bins-1) of shape (B,) into Gaussian soft
    target distributions of shape (B, bins), each row summing to 1.
    """
    bin_idx = torch.arange(config["bins"], dtype=torch.float32, device=target_bins.device)  # (bins,)
    diff = bin_idx.unsqueeze(0) - target_bins.float().unsqueeze(1)                          # (B, bins)

    soft_targets = torch.exp(-0.5 * (diff / config["target_deviation"]) ** 2)
    return soft_targets / soft_targets.sum(dim=-1, keepdim=True)

class loss_calc:
    def __init__(self, config):
        self.config = config

        if config["soft_targeting"] == True:
            print("Only cross entropy loss is supported currently")
            sys.exit(1)
            self.method = soft_targeting(self.config)
        else:
            self.method = hard_targeting(self.config)

    def __call__(self,pred,target):
        return self.method(pred,target)

class soft_targeting:
    def __init__(self,config):
        self.config = config
        self.loss = nn.KLDivLoss(reduction='batchmean')
    
    def __call__(self,pred,target):
        log_pred = F.log_softmax(pred, dim=-1)

        soft_targets = get_gaussian_soft_targets(target, self.config)

        return self.loss(log_pred,soft_targets)

class hard_targeting:
    def __init__(self,config):
        self.config = config

        if config["loss"] == "CEL":
            self.loss = nn.CrossEntropyLoss()
        elif config["loss"] == "OLL":
            print("Only cross entropy loss is supported currently")
            sys.exit(1)
            self.loss = OrdinalLogLoss(self.edges).to(device)
        else:
            print("ERROR: No hard loss method selected")
    
    def __call__(self,pred,target):
        return self.loss(pred,target)

class OrdinalLogLoss(nn.Module):
    def __init__(self, edges, alpha: float = 1.0, sigma: float = 1e-7):
        super().__init__()
        bin_centers = 0.5 * (edges[:-1] + edges[1:])
        self.classes = torch.as_tensor(bin_centers)
        self.sigma = sigma

        dist_matrix = torch.abs(self.classes.unsqueeze(1) - self.classes.unsqueeze(0)) ** alpha
        self.register_buffer("dist_matrix", dist_matrix)

    def forward(self, logits, target):
        probs = F.softmax(logits, dim=-1)
        one_minus_prob = torch.clamp(1.0 - probs, min=self.sigma)

        weights = self.dist_matrix[target]

        loss = -torch.sum(torch.log(one_minus_prob) * weights, dim=-1)
        return loss.mean()

def train(config):
    from torch.utils.data import DataLoader
    from hepsetreg.datasets.EventDatasetBase import EventDataset, load_arrays, _identity_collate

    newpath = f"tb_logs/latent_classifier/{config["save_title"]}"
    if not os.path.exists(newpath):
        os.makedirs(newpath)
    
    print(f"Saving to {newpath}")

    features = config["features"]
    
    # Load pre-trained autoencoder
    VQAE, scaler = load_VQAE_model(config["load_title"], device=device, load_scaler=True)
    VQAE_config_dict = load_config_dict(config["load_title"])

    # |------------------------------------Create training loader------------------------------------|
    global_arr, jet_arr, lepton_arr, target_arr = load_arrays(config["train_path"], features)

    train_target_scaled = torch.as_tensor(scaler.transform(target_arr),dtype=torch.float32).to(device)
    train_codes = VQAE.quantise(train_target_scaled).detach().cpu().numpy()

    dataset = EventDataset(
        (global_arr, jet_arr, lepton_arr, train_codes),
        features=features, keep_unscaled_data=True,
    ).to(device)

    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

    # |------------------------------------Create validation loader------------------------------------|
    val_global_arr, val_jet_arr, val_lepton_arr, val_target_arr = load_arrays(config["val_path"], features)

    val_target_scaled = torch.as_tensor(scaler.transform(val_target_arr),dtype=torch.float32).to(device)
    val_codes = VQAE.quantise(val_target_scaled).detach().cpu().numpy()

    val_dataset = EventDataset(
        (val_global_arr, val_jet_arr, val_lepton_arr, val_codes),
        features=features, keep_unscaled_data=True,
    ).to(device)

    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

    # |------------------------------------Create testing loader------------------------------------|
    test_global_arr, test_jet_arr, test_lepton_arr, test_target_arr = load_arrays(config["test_path"], features)

    test_target_scaled = torch.as_tensor(scaler.transform(test_target_arr),dtype=torch.float32).to(device)
    test_codes = VQAE.quantise(test_target_scaled).detach().cpu().numpy()

    test_dataset = EventDataset(
        (test_global_arr, test_jet_arr, test_lepton_arr, test_codes),
        features=features, keep_unscaled_data=True,
    ).to(device)

    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

    from hepsetreg.backbones.backbone import TransformerBackbone
    from hepsetreg.backbones.head import EventClassifier, ClassifierHead

    backbone = TransformerBackbone(
        n_global_features=len(features["global"]),
        n_jet_features=len(features["jet"]),
        n_lepton_features=len(features["lepton"]),
        d_model=config["d_model"], nhead=config["nhead"], num_layers=config["num_layers"],
    )
    head = ClassifierHead(d_model=config["d_model"], output_dim=VQAE_config_dict["n_codes"],)
    model = EventClassifier(backbone, head).to(device)  # batch is already on `device` (dataset.to() above)

    loss_method = loss_calc(config)

    learning_rate = config["learning_rate"]
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate) # Use the WAdam optimiser

    from torch.optim.lr_scheduler import ReduceLROnPlateau
    scheduler = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=10)
    early_stopping = EarlyStopping(patience=config["early_stop_patience"])

    # Run a training loop
    print("Beginning Training Loop")
    print("="*60)

    losses = [] # Keeps track of loss @ every epoch, this is for visualisation purposes
    val_losses = [] # Keeps track of validation loss @ each epoch
    times = [] # Keep track of times

    N_epochs = config["max_epochs"] # Number of epochs we iterate over

    for epoch in range(N_epochs):

        start_time = time.time()
        model.train()
        epoch_train_loss = 0.0

        for batch in loader:
            pred = model(batch)
            train_loss = loss_method(pred,batch["target_unscaled"].squeeze(-1))
        
            optimiser.zero_grad()
            train_loss.backward()
            optimiser.step()
            epoch_train_loss += train_loss.item()
            
        losses.append(epoch_train_loss / len(loader))
    
        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                pred = model(batch)
                val_loss = loss_method(pred,batch["target_unscaled"].squeeze(-1))
                
                epoch_val_loss += val_loss.item()
        val_losses.append(epoch_val_loss / len(val_loader))

        epoch_time = time.time() - start_time
        times.append(epoch_time)

        scheduler.step(val_losses[-1])

        if (epoch + 1) % 10 == 0: # If epoch number + 1 is divisible by 10, print ... Training
            print(f"Epoch {epoch+1}/{N_epochs} | Epoch Time: {epoch_time:.2f}s | Total Time: {np.sum(times):.2f}s | Epoch val loss: {val_loss:.4f} | Val loss improvement: {val_losses[epoch-1] - val_loss}")

        early_stopping(val_losses[-1])
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            print(f'Final Epoch before early stop [{epoch+1}/{N_epochs}], Training Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}')
            break

        torch.cuda.empty_cache()

    plot_loss(losses,val_losses,newpath)

    model.eval()
    codebook = VQAE.get_codebook()

    pred_total = []

    with torch.no_grad():
        for batch in test_loader:
            pred_idx = torch.argmax(model(batch), dim=-1)
            pred_codes = codebook(pred_idx)
            pred_scaled = VQAE.decode(pred_codes).cpu().numpy()
            pred_unscaled = scaler.inverse_transform(pred_scaled)

            pred_total.append(pred_unscaled)
    
    pred_total = np.concatenate(pred_total)

    fig, axes = plt.subplots(2,4, figsize=(20, 10))

    target_names = features['target']
    
    from sklearn.metrics import r2_score

    for i, ax in enumerate(axes.flatten()):
        ax.scatter(test_target_arr[:,i], pred_total[:,i], alpha=0.1, s=1, color='blue')

        # Perfect prediction line
        min_val = min(test_target_arr[:,i].min(), pred_total[:,i].min())
        max_val = max(test_target_arr[:,i].max(), pred_total[:,i].max())

        # R² for this dimension
        r2 = r2_score(test_target_arr[:, i], pred_total[:, i])
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Reconstruction')

        ax.set_xlabel('True')
        ax.set_ylabel('Predicted')
        ax.set_title(f'{target_names[i]}\nR² = {r2:.4f}')
        ax.grid(True, alpha=0.3)
    
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{newpath}/latent_class.png")
    plt.show()
    
def plot_loss(train_loss, val_loss, save_path):

    train_loss = [t.detach().cpu().item() if hasattr(t, 'cpu') else t for t in train_loss]
    val_loss = [t.detach().cpu().item() if hasattr(t, 'cpu') else t for t in val_loss]

    plt.figure(figsize=(6.4, 4.8), dpi=100.0,)

    plt.plot(train_loss, label='Train Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()

    plt.savefig(f"{save_path}/per_dimension_scatter_plot.png")

    plt.close()

class EarlyStopping:
    def __init__(self, patience=15, min_delta=1e-05):
        self.patience = patience        # How many epochs to wait
        self.min_delta = min_delta      # Minimum improvement to count
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss - val_loss > self.min_delta:
            self.best_loss = val_loss
            self.counter = 0  # Reset counter if improvement
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


if __name__ == "__main__":
    if "--train" in sys.argv:
        train(load_config("train"))
    else:
        print("Incorrect usage")
        sys.exit(1)