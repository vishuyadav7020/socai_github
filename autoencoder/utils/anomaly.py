# utils/anomaly.py

import torch

def compute_anomaly(model, x):
    with torch.no_grad():
        reconstructed = model(x)
        loss = ((x - reconstructed) ** 2).mean(dim=1)
    return loss