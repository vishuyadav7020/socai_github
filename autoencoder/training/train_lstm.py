import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from models.lstm_model import LSTMDetector
from utils.sequence import create_sequences
from utils.encoder import encode_log
from utils.parser import load_logs


def train():
    logs = load_logs("data/logs.txt")
    print(f"Loaded {len(logs)} logs")

    encoded = [encode_log(log) for log in logs]

    sequences, labels = create_sequences(encoded)

    X = torch.tensor(sequences, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    # 🔥 BALANCE DATA
    pos_idx = [i for i, l in enumerate(labels) if l == 1]
    neg_idx = [i for i, l in enumerate(labels) if l == 0]

    min_size = min(len(pos_idx), len(neg_idx))
    selected_idx = pos_idx[:min_size] + neg_idx[:min_size]

    X = X[selected_idx]
    y = y[selected_idx]

    # Split
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = LSTMDetector(input_dim=10)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(15):
        model.train()

        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            preds = (val_outputs > 0.5).float()
            acc = (preds == y_val).float().mean().item()

        print(f"[LSTM] Epoch {epoch+1}, Loss: {loss.item():.4f}, Val Acc: {acc:.4f}")

    torch.save(model.state_dict(), "models/lstm.pth")
    print("✅ LSTM model saved!")


if __name__ == "__main__":
    train()