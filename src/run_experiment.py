"""Veriyi config.DATA_FILE'dan okur, ajanları çalıştırır, sonuçları kaydeder."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from src.agents import UCB1, EpsilonGreedy, RandomAgent
from src.generate_data import generate

def load_data():
    if not config.DATA_FILE.exists():
        print("Veri bulunamadı, sentetik veri üretiliyor:", config.DATA_FILE)
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        generate().to_csv(config.DATA_FILE, index=False)
    return pd.read_csv(config.DATA_FILE).to_numpy()

def run(agent, data):
    rewards = np.zeros(len(data))
    for t, row in enumerate(data):
        arm = agent.select()
        rewards[t] = row[arm]
        agent.update(arm, row[arm])
    return rewards

if __name__ == "__main__":
    data = load_data()
    n_arms = data.shape[1]
    best = data.sum(axis=0).max()          # tek en iyi kolun toplam ödülü
    agents = {"UCB1": UCB1(n_arms), "Epsilon-Greedy": EpsilonGreedy(n_arms), "Random": RandomAgent(n_arms)}
    config.RESULTS_DIR.mkdir(exist_ok=True)
    plt.figure(figsize=(7, 4))
    for name, ag in agents.items():
        r = run(ag, data)
        regret = np.arange(1, len(r) + 1) * (best / len(r)) - np.cumsum(r)
        print(f"{name:15s} toplam ödül: {int(r.sum())}  pişmanlık: {regret[-1]:.0f}")
        plt.plot(regret, label=name)
    plt.xlabel("Tur"); plt.ylabel("Birikimli pişmanlık"); plt.legend(); plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "regret.png", dpi=150)
