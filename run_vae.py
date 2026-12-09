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

from vq_vae import VQ_AutoEncoder, VectorQuantiser, save_VQAE_model, load_VQAE_model, CodebookMonitor
from hepsetreg.config import load_config
from run_classification import EarlyStopping

from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from hepsetreg.datasets.EventDatasetBase import EventDataset, load_arrays, _identity_collate

device = "cuda" if torch.cuda.is_available() else "cpu"

def train(config):    

    newpath = f"tb_logs/vq_autoencoder/{config["save_title"]}"
    if not os.path.exists(newpath):
        os.makedirs(newpath)
    
    print(f"Saving to {newpath}")

    features = config["features"]

    # |------------------------------------Create training loader------------------------------------|

    global_arr, jet_arr, lepton_arr, target_arr = load_arrays(config["train_path"], features)

    '''
    dataset = EventDataset(
        (global_arr, jet_arr, lepton_arr, target_arr),
        features=features, keep_unscaled_data=True,
    ).to(device)

    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, collate_fn=_identity_collate)
    '''

    # |------------------------------------Create validation loader------------------------------------|
    val_global_arr, val_jet_arr, val_lepton_arr, val_target_arr = load_arrays(config["val_path"], features)
    '''
    dataset = EventDataset(
        (val_global_arr, val_jet_arr, val_lepton_arr, val_target_arr),
        features=features, keep_unscaled_data=True,
    ).to(device)

    val_loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)
    '''

    # |------------------------------------Create test loader------------------------------------|
    test_global_arr, test_jet_arr, test_lepton_arr, test_target_arr = load_arrays(config["test_path"], features)
    '''
    dataset = EventDataset(
        (test_global_arr, test_jet_arr, test_lepton_arr, test_target_arr),
        features=features, keep_unscaled_data=True,
    ).to(device)
    
    test_loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)
    '''

    scaler_Y = StandardScaler()
    train_y_scaled = torch.as_tensor(scaler_Y.fit_transform(target_arr),dtype=torch.float32).to(device)
    val_y_scaled = torch.as_tensor(scaler_Y.transform(val_target_arr),dtype=torch.float32).to(device)
    test_y_scaled = torch.as_tensor(scaler_Y.transform(test_target_arr),dtype=torch.float32).to(device)

    train_loader = DataLoader(train_y_scaled,batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_y_scaled,batch_size=config["batch_size"], shuffle=False)

    model = VQ_AutoEncoder(
        len(features["target"]), config["latent_dim"],
        len(features["target"]), config["hidden_layers"], 
        config["start_neurons"], config["n_codes"], config["codebook_commitment"]).to(device)

    mse_loss = nn.MSELoss()

    learning_rate = config["learning_rate"]
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    Monitor = CodebookMonitor(
        model.vq.codebook, 
        optimiser,
        min_counts=config["min_code_counts"]
    )

    from torch.optim.lr_scheduler import ReduceLROnPlateau
    scheduler = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=10)
    early_stopping = EarlyStopping(patience=config["early_stop_patience"])

    # Run a training loop
    print("Beginning Training Loop")
    print("="*60)

    losses = [] 
    val_losses = []
    times = []
    
    print_freq = config["print_freq"]

    best_loss = -1.0

    N_epochs = config["max_epochs"]
    min_codebook_usage = config["min_codebook_usage"]

    for epoch in range(N_epochs):
        
        start_time = time.time()
        model.train()
        epoch_train_loss = 0.0

        Monitor.reset_counts()
        latent_pool = []
        revive = False

        for batch in train_loader:
            z = model.encoder(batch)
            z_q, idx, vq_loss = model.vq(z)
            reco = model.decoder(z_q)

            reco_loss = mse_loss(reco, batch)

            total_loss = reco_loss + vq_loss

            optimiser.zero_grad()
            total_loss.backward()
            optimiser.step()
            
            epoch_train_loss += total_loss.item()
            Monitor(idx)

            if sum(t.size(0) for t in latent_pool) < 50_000:
                latent_pool.append(z.detach())
            
        losses.append(epoch_train_loss / len(train_loader))

        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                reco, idx, vq_loss = model(batch)
                reco_loss = mse_loss(reco,batch)

                epoch_val_loss += reco_loss.item() + vq_loss
            
        val_losses.append(epoch_val_loss / len(val_loader))

        if Monitor.codebook_usage < min_codebook_usage:
            revive = True
            Monitor.revive_codes(torch.cat(latent_pool, dim=0))
        
        epoch_time = time.time() - start_time
        times.append(epoch_time)

        scheduler.step(val_losses[-1])

        if val_losses[-1] < best_loss:
            save_VQAE_model(model, config)
            best_loss = val_losses[-1]
        
        elif best_loss < 0:
            save_VQAE_model(model, config, scaler_Y)
            best_loss = val_losses[-1]

        if (epoch + 1) % print_freq == 0: 
            print(f"Epoch {epoch+1}/{N_epochs} | Epoch Time: {epoch_time:.2f}s | Total Time: {np.sum(times):.2f}s | Epoch val loss: {val_losses[-1]:.4f} | Val loss improvement: {val_losses[-2] - val_losses[-1]}")
            print(f"Codebook utilisation: {Monitor.codebook_usage:.4f}")
            print("="*60)
        if revive:
            print(f"Epoch {epoch+1} | {Monitor.n_dead} codes revived")
            print("="*60)

        early_stopping(val_losses[-1])
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            print(f'Final Epoch before early stop [{epoch+1}/{N_epochs}], Training Loss: {losses[-1]:.4f}, Validation Loss: {val_losses[-1]:.4f}')
            break

    plot_loss(losses,val_losses,newpath)

    from scipy.stats import iqr

    target_names = features['target']

    model = load_VQAE_model(config["save_title"], device=device)

    with torch.no_grad():
        reco, _, _ = model(test_y_scaled.to(device))
    pred_all = scaler_Y.inverse_transform(reco.detach().cpu().numpy())
    true_all = np.asarray(test_target_arr)
    
    print(f"{'target':<16}{'kind':<7}{'bias':>10}{'IQR':>10}{'IQR/std':>10}")
    for i, name in enumerate(target_names):
        true, pred = true_all[:, i], pred_all[:, i]
        if np.all(true > 0):
            r, kind = pred / true, "ratio"
            norm = iqr(r)                      
        else:
            r, kind = pred - true, "diff"
            norm = iqr(r) / true.std()         
        print(f"{name:<16}{kind:<7}{np.median(r):>10.4f}{iqr(r):>10.4f}{norm:>10.4f}")
    
    print("AE test MSE:", torch.mean((reco - test_y_scaled) ** 2).item())
    print("AE per-target MSE:", np.round(((reco - test_y_scaled) ** 2).mean(0).cpu().numpy(), 3))

    train_y_scaled = train_y_scaled.detach().cpu().numpy()
    val_y_scaled = val_y_scaled.detach().cpu().numpy()

    from sklearn.decomposition import PCA
    pca = PCA(n_components=config["latent_dim"]).fit(train_y_scaled)
    print("cumulative explained variance:", np.round(np.cumsum(pca.explained_variance_ratio_), 3))
    pca_reco = pca.inverse_transform(pca.transform(val_y_scaled))
    print("PCA val MSE:", np.mean((pca_reco - val_y_scaled) ** 2))

    fig, axes = plt.subplots(2,4, figsize=(20, 10))
    
    from sklearn.metrics import r2_score

    for i, ax in enumerate(axes.flatten()):
        ax.scatter(true_all[:,i], pred_all[:,i], alpha=0.1, s=1, color='blue')

        # Perfect prediction line
        min_val = min(true_all[:,i].min(), pred_all[:,i].min())
        max_val = max(true_all[:,i].max(), pred_all[:,i].max())

        # R² for this dimension
        r2 = r2_score(true_all[:, i], pred_all[:, i])
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Reconstruction')

        ax.set_xlabel('True')
        ax.set_ylabel('Predicted')
        ax.set_title(f'{target_names[i]}\nR² = {r2:.4f}')
        ax.grid(True, alpha=0.3)
    
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{newpath}/per_dimension_scatter_plot.png")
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

    plt.savefig(f"{save_path}/loss_plot.png")

    plt.close()

if __name__ == "__main__":
    if "--train" in sys.argv:
        train(load_config("train"))
    else:
        print("Incorrect usage")
        sys.exit(1)