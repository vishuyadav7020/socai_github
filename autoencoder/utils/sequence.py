# utils/sequence.py

def create_sequences(data, seq_len=5):
    sequences = []
    labels = []

    for i in range(len(data) - seq_len):
        seq = data[i:i + seq_len]
        next_item = data[i + seq_len]

        status = next_item[0] * 1000

        is_anomaly = 0

        # 🔥 Strong anomaly rules
        if status >= 500:
            is_anomaly = 1

        elif status >= 400:
            is_anomaly = 1

        elif next_item[5] == 1:  # admin access
            is_anomaly = 1

        elif next_item[6] == 1 and status >= 400:  # login failure
            is_anomaly = 1

        elif next_item[8] > 0.8:  # large response size
            is_anomaly = 1

        sequences.append(seq)
        labels.append(is_anomaly)

    return sequences, labels