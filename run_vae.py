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

from vq_vae import AutoEncoder, mlp
from hepsetreg.config import load_config
from run_classification import EarlyStopping, plot_loss

from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from hepsetreg.datasets.EventDatasetBase import EventDataset, load_arrays, _identity_collate

device = "cuda" if torch.cuda.is_available() else "cpu"

def train(config):    

    features = config["features"]
    N_EVENTS = 10_000  

    # |------------------------------------Create training loader------------------------------------|

    global_arr, jet_arr, lepton_arr, target_arr = load_arrays(config["train_path"], features)

    '''
    dataset = EventDataset(
        (global_arr[:N_EVENTS], jet_arr[:N_EVENTS], lepton_arr[:N_EVENTS], target_arr[:N_EVENTS]),
        features=features, keep_unscaled_data=True,
    ).to(device)

    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, collate_fn=_identity_collate)
    '''

    # |------------------------------------Create validation loader------------------------------------|
    val_global_arr, val_jet_arr, val_lepton_arr, val_target_arr = load_arrays(config["val_path"], features)
    '''
    dataset = EventDataset(
        (val_global_arr[:N_EVENTS], val_jet_arr[:N_EVENTS], val_lepton_arr[:N_EVENTS], val_target_arr[:N_EVENTS]),
        features=features, keep_unscaled_data=True,
    ).to(device)

    val_loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)
    '''

    # |------------------------------------Create test loader------------------------------------|
    test_global_arr, test_jet_arr, test_lepton_arr, test_target_arr = load_arrays(config["test_path"], features)
    '''
    dataset = EventDataset(
        (test_global_arr[:N_EVENTS], test_jet_arr[:N_EVENTS], test_lepton_arr[:N_EVENTS], test_target_arr[:N_EVENTS]),
        features=features, keep_unscaled_data=True,
    ).to(device)
    
    test_loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)
    '''
    test_target_arr = test_target_arr[:N_EVENTS]

    scaler_Y = StandardScaler()
    train_y_scaled = torch.as_tensor(scaler_Y.fit_transform(target_arr[:N_EVENTS]),dtype=torch.float32).to(device)
    val_y_scaled = torch.as_tensor(scaler_Y.transform(val_target_arr[:N_EVENTS]),dtype=torch.float32).to(device)
    test_y_scaled = torch.as_tensor(scaler_Y.transform(test_target_arr),dtype=torch.float32).to(device)

    train_loader = DataLoader(train_y_scaled,batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_y_scaled,batch_size=config["batch_size"], shuffle=False)

    model = AutoEncoder(
        len(features["target"]), config["latent_dim"],
        len(features["target"]), config['hidden_layers'], 
        config['start_neurons']).to(device)

    mse_loss = nn.MSELoss()

    learning_rate = config["learning_rate"]
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    from torch.optim.lr_scheduler import ReduceLROnPlateau
    scheduler = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=10)
    early_stopping = EarlyStopping(patience=config["early_stop_patience"])

    # Run a training loop
    print("Beginning Training Loop")
    print("="*60)

    losses = [] 
    val_losses = []
    times = []

    N_epochs = config["max_epochs"] # Number of epochs we iterate over

    for epoch in range(N_epochs):
        
        start_time = time.time()
        model.train()
        epoch_train_loss = 0.0
        
        for batch in train_loader:
            reco, z = model(batch)
            train_loss = mse_loss(reco, batch)

            optimiser.zero_grad()
            train_loss.backward()
            optimiser.step()
            epoch_train_loss += train_loss.item()
        losses.append(epoch_train_loss / len(train_loader))

        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                reco, z = model(batch)
                val_loss = mse_loss(reco,batch)

                epoch_val_loss += val_loss.item()
            
        val_losses.append(epoch_val_loss / len(val_loader))

        epoch_time = time.time() - start_time
        times.append(epoch_time)

        scheduler.step(val_losses[-1])

        if (epoch + 1) % 10 == 0: # If epoch number + 1 is divisible by 10, print ... Training
            print(f"Epoch {epoch+1}/{N_epochs} | Epoch Time: {epoch_time:.2f}s | Total Time: {np.sum(times):.2f}s | Epoch val loss: {val_losses[-1]:.4f} | Val loss improvement: {val_losses[-2] - val_losses[-1]}")

        early_stopping(val_losses[-1])
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            print(f'Final Epoch before early stop [{epoch+1}/{N_epochs}], Training Loss: {train_loss:.4f}, Validation Loss: {val_losses[-1]:.4f}')
            break

    plot_loss(losses,val_losses,"vae")

    from scipy.stats import iqr

    target_names = features['target']

    model.eval()
    with torch.no_grad():
        reco, _ = model(test_y_scaled.to(device))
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

    train_y_scaled = train_y_scaled.detach().cpu().numpy()
    val_y_scaled = val_y_scaled.detach().cpu().numpy()

    from sklearn.decomposition import PCA
    pca = PCA(n_components=config["latent_dim"]).fit(train_y_scaled)
    print("cumulative explained variance:", np.round(np.cumsum(pca.explained_variance_ratio_), 3))
    pca_reco = pca.inverse_transform(pca.transform(val_y_scaled))
    print("PCA val MSE:", np.mean((pca_reco - val_y_scaled) ** 2))
        

if __name__ == "__main__":
    if "--train" in sys.argv:
        train(load_config("train"))
    else:
        print("Incorrect usage")
        sys.exit(1)