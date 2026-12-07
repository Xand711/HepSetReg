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

from torch.utils.data import DataLoader
from hepsetreg.datasets.EventDatasetBase import EventDataModule, EventDataset, load_arrays, _identity_collate

from hepsetreg.config import load_config

device = "cuda" if torch.cuda.is_available() else "cpu"

def discretise_target(config, target, edges = None):
    """ Returns element classes of the given array according to given bin edges
        If no bins are provided then they are generated and returned
        
    """
    return_edges = False

    if edges is None:
        max_val = config.get("max_target")
        if max_val is not None and max_val != -1:
            beneath_max = (target <= max_val)
        else:
            beneath_max = np.ones_like(target, dtype=bool) # No filtering

        if config["percentile"] == True:
            percentiles = np.linspace(0, 100, config["bins"] + 1)
            edges = np.percentile(target[beneath_max], percentiles)
        else:
            edges = np.histogram_bin_edges(target[beneath_max], bins=config["bins"])
        
        return_edges = True

    if len(np.unique(edges)) != len(edges):
        logging.warning("Duplicate bin edges; some bins will be empty.")

    target_bins = np.digitize(target, edges[1:-1]).astype("int")
    in_range = (target >= edges[0]) & (target <= edges[-1])
    
    if return_edges:
        return target_bins, edges
    else:
        return target_bins, in_range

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
    def __init__(self, config, edges):
        self.config = config
        self.edges = edges

        if config["soft_targeting"] == True:
            self.method = soft_targeting(self.config)
        else:
            self.method = hard_targeting(self.config, edges)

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
    def __init__(self,config,edges):
        self.config = config
        self.edges = edges
        if config["loss"] == "CEL":
            self.loss = nn.CrossEntropyLoss()
        elif config["loss"] == "OLL":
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

    save_suffix = config["save_suffix"]
    print(f"Saving to {save_suffix} files")

    features = config["features"]

    # |------------------------------------Create training loader------------------------------------|
    global_arr, jet_arr, lepton_arr, target_arr = load_arrays(config["train_path"], features)
    target_bins, target_edges = discretise_target(config,target_arr)

    dataset = EventDataset(
        (global_arr, jet_arr, lepton_arr, target_bins),
        features=features, keep_unscaled_data=True,
    ).to(device)

    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

    # |------------------------------------Create validation loader------------------------------------|
    val_global_arr, val_jet_arr, val_lepton_arr, val_target_arr = load_arrays(config["val_path"], features)
    val_target_bins, val_mask = discretise_target(config,val_target_arr,target_edges)

    val_mask = val_mask.squeeze()

    val_dataset = EventDataset(
        (val_global_arr[val_mask], val_jet_arr[val_mask], val_lepton_arr[val_mask], val_target_bins[val_mask]),
        features=features, keep_unscaled_data=True,
    ).to(device)

    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

    # |------------------------------------Create testing loader------------------------------------|
    test_global_arr, test_jet_arr, test_lepton_arr, test_target_arr = load_arrays(config["test_path"], features)
    test_target_bins, test_mask = discretise_target(config,test_target_arr,target_edges)

    test_mask = test_mask.squeeze()

    test_dataset = EventDataset(
        (test_global_arr[test_mask], test_jet_arr[test_mask], test_lepton_arr[test_mask], test_target_bins[test_mask]),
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
    head = ClassifierHead(d_model=64, output_dim=config["bins"])
    model = EventClassifier(backbone, head).to(device)  # batch is already on `device` (dataset.to() above)

    loss_method = loss_calc(config,target_edges)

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

    plot_loss(losses,val_losses, save_suffix)

    model.eval()

    pred_centres_total = []
    target_centres_total = []
    pred_bins_total = []
    target_bins_total = []

    with torch.no_grad():
        for batch in test_loader:
            pred = torch.argmax(model(batch), dim=-1).detach().cpu().numpy()
            target = batch["target_unscaled"].squeeze(-1).detach().cpu().numpy()

            pred_centres = np.empty_like(pred, dtype=float)
            target_centres = np.empty_like(target, dtype=float)

            for i, upper_edge in enumerate(target_edges[1:]):
                lower_edge = target_edges[i]
                bin_centre = (lower_edge + upper_edge)/2

                pred_bin_truth = (pred == i)
                target_bin_truth = (target == i)

                pred_centres[pred_bin_truth] = bin_centre
                target_centres[target_bin_truth] = bin_centre

            pred_bins_total.append(pred)
            target_bins_total.append(target)
            pred_centres_total.append(pred_centres.reshape(-1, 1))
            target_centres_total.append(target_centres.reshape(-1, 1))
            
    pred_bins_total = np.concatenate(pred_bins_total)
    target_bins_total = np.concatenate(target_bins_total)
    pred_centres_total = np.vstack(pred_centres_total)
    target_centres_total = np.vstack(target_centres_total)

    from scipy.special import rel_entr
    from sklearn.metrics import precision_score, recall_score, f1_score
    from scipy.stats import wasserstein_distance

    WD = wasserstein_distance(target_centres_total.flatten(), pred_centres_total.flatten())

    epsilon = 1e-7

    p_counts, _ = np.histogram(pred_centres_total, bins=target_edges)
    q_counts, _ = np.histogram(target_centres_total, bins=target_edges)

    P = (p_counts + epsilon) / (np.sum(p_counts) + epsilon)
    Q = (q_counts + epsilon) /( np.sum(q_counts) + epsilon)

    # Calculate KLD
    KLD = np.sum(rel_entr(P, Q))
    
    macro_precision = precision_score(target_bins_total, pred_bins_total, average='macro', zero_division=0)
    macro_recall = recall_score(target_bins_total, pred_bins_total, average='macro', zero_division=0)
    macro_f1 = f1_score(target_bins_total, pred_bins_total, average='macro', zero_division=0)

    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"KL Divergence: {KLD:.4f}")
    print(f"Wasserstein Distance: {WD:.4f}")

    plt.figure(figsize=(6.4, 4.8), dpi=100.0)
    plt.hist(target_centres_total, bins=target_edges, color='red', histtype='step', label='True')
    plt.hist(pred_centres_total, bins=target_edges, color='blue', histtype='step', label='Predicted')
    plt.hist(test_target_arr[test_mask], bins=config['bins'], color='green', histtype='step', label='Rebinned Truth', alpha = 0.7)
    plt.xlabel("TTbar Mass")
    plt.ylabel("Number of Events")
    plt.title(f"Predicted Mass\n{config["bins"]} bins")
    
    plt.text(0.98, 0.98,
    f"Macro Precision: {macro_precision:.4f}\nMacro Recall: {macro_recall:.4f}\nMacro F1 Score: {macro_f1:.4f}\nKL Divergence: {KLD:.4f}\nWasserstein Distance: {WD:.4f}",
        transform=plt.gca().transAxes,
        horizontalalignment='right',
        verticalalignment='top'
    )
    
    plt.legend()
    plt.savefig(f"plots/class_hist_{save_suffix}.png")
    plt.close()
    
    
def plot_loss(train_loss, val_loss, save_suffix):

    train_loss = [t.detach().cpu().item() if hasattr(t, 'cpu') else t for t in train_loss]
    val_loss = [t.detach().cpu().item() if hasattr(t, 'cpu') else t for t in val_loss]

    plt.figure(figsize=(6.4, 4.8), dpi=100.0,)

    plt.plot(train_loss, label='Train Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()

    plt.savefig(f"plots/class_loss_{save_suffix}.png")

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