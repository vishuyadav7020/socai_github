# training/train.py

import torch
from torch.utils.data import DataLoader, TensorDataset

from models.autoencoder import Autoencoder
from utils.parser import load_logs
from utils.encoder import encode_log


def is_normal(log):
    # ✅ Balanced NORMAL definition
    return (
        log["status_code"] < 400
        and "admin" not in log["endpoint"]
    )


def train_autoencoder():
    logs = load_logs("data/logs.txt")[:50000]

    normal_logs = [log for log in logs if is_normal(log)]

    print("Total logs:", len(logs))
    print("Normal logs used:", len(normal_logs))

    encoded = [encode_log(log) for log in normal_logs]

    X = torch.tensor(encoded, dtype=torch.float32)

    dataset = TensorDataset(X)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # ✅ IMPORTANT: final architecture
    model = Autoencoder(input_dim=len(encoded[0]), hidden_dim=8, latent_dim=2)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.MSELoss()

    for epoch in range(10):
        total_loss = 0

        for (batch_x,) in loader:
            # 🔥 add noise (critical)
            noise = torch.randn_like(batch_x) * 0.01
            noisy_input = batch_x + noise

            reconstructed = model(noisy_input)

            loss = loss_fn(reconstructed, batch_x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"[AE] Epoch {epoch+1}, Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "models/autoencoder.pth")
    print("✅ Autoencoder saved!")


if __name__ == "__main__":
    train_autoencoder()