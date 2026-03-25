# main_hybrid.py

from inference.hybrid_detector import HybridDetector
from utils.parser import load_logs


def main():
    logs = load_logs("data/logs.txt")[50000:50020]

    detector = HybridDetector()

    results = detector.detect(logs)

    for r in results:
        print(r["log"])
        print(f"AE Score: {r['ae_score']:.4f}")
        print(f"LSTM Score: {r['lstm_score']:.4f}")
        print(f"Final Score: {r['final_score']:.4f}")
        print(r["label"])
        print("-" * 60)


if __name__ == "__main__":
    main()