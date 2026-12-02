"""Sentetik reklam tıklama verisi: satır = tur, sütun = reklam (0/1 ödül)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import config

def generate(n_rounds=10000, probs=(0.05, 0.13, 0.09, 0.16, 0.11, 0.04, 0.27, 0.19, 0.07, 0.12), seed=42):
    rng = np.random.default_rng(seed)
    data = (rng.random((n_rounds, len(probs))) < np.array(probs)).astype(int)
    return pd.DataFrame(data, columns=[f"Ad {i+1}" for i in range(len(probs))])

if __name__ == "__main__":
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    generate().to_csv(config.DATA_FILE, index=False)
    print("Yazıldı:", config.DATA_FILE)
