# training/test_autoencoder.py

import torch

from models.autoencoder import Autoencoder
from utils.parser import load_logs
from utils.encoder import encode_log


def test_autoencoder():
    logs = load_logs("data/logs.txt")[50000:50020]

    # ✅ MUST MATCH TRAINING MODEL
    model = Autoencoder(input_dim=8, hidden_dim=8, latent_dim=2)
    model.load_state_dict(torch.load("models/autoencoder.pth"))
    model.eval()

    THRESHOLD = 0.02  # 🔥 tune this later

    for log in logs:
        encoded = torch.tensor([encode_log(log)], dtype=torch.float32)

        with torch.no_grad():
            reconstructed = model(encoded)
            error = torch.mean((encoded - reconstructed) ** 2).item()

        print(log)
        print("Anomaly Score:", error)

        if error > THRESHOLD:
            print("🚨 ANOMALY")
        else:
            print("✅ NORMAL")

        print("-" * 50)


if __name__ == "__main__":
    test_autoencoder()