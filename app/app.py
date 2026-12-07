"""Sınıf sunumu için canlı demo.

Proje kök klasöründen çalıştır:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.agents import EpsilonGreedy, RandomAgent, SlidingWindowUCB, UCB1
from src.environments import ReplayEnv
from src.simulation import run_experiment
from src.veri_isleme import load_processed, reward_matrix

st.set_page_config(page_title="UCB ile Wi-Fi Erişim Noktası Seçimi", layout="wide")
st.title("📶 UCB ile Wi-Fi Erişim Noktası Seçimi")
st.markdown(
    "Bir cihaz binada dolaşırken **hangi erişim noktasına bağlanacağını** bilmiyor. "
    "Her ölçümde bir erişim noktası seçiyor ve sadece onun sinyal gücünü görüyor. "
    "Veri: UCI **UJIIndoorLoc** (gerçek Wi-Fi ölçümleri). Demo, **test** kümesinde çalışır."
)
st.latex(r"a_t = \arg\max_a \left[ \hat{Q}(a) + c\sqrt{\frac{\ln t}{N(a)}} \right]")


@st.cache_data
def data():
    train, test, meta = load_processed()
    return reward_matrix(test, meta["arms"]), meta


R, meta = data()
arms = meta["arms"]
n = len(arms)

with st.sidebar:
    st.header("Ortam")
    mode = st.radio("Veri akışı", ["bootstrap", "sequential"],
                    format_func=lambda m: "Rastgele örnekleme (durağan)" if m == "bootstrap"
                    else "Zaman sırasıyla (gerçek akış)")
    T = st.select_slider("Adım sayısı", [500, 1000, 2000, 3000, len(R)], 2000)
    runs = st.slider("Tekrar sayısı", 1, 30, 10) if mode == "bootstrap" else 1
    st.header("Algoritmalar")
    use_rand = st.checkbox("Rastgele", True)
    use_eps = st.checkbox("ε-greedy", True)
    eps = st.slider("ε", 0.01, 0.5, 0.05, 0.01)
    use_ucb = st.checkbox("UCB1", True)
    c = st.slider("UCB keşif katsayısı c", 0.01, 2.0, 0.2, 0.01)
    use_sw = st.checkbox("Sliding-Window UCB", mode == "sequential")
    window = st.slider("Pencere (w)", 50, 2000, 500, 50)

make_env = lambda s: ReplayEnv(R, mode=mode, seed=s)
factories = []
if use_rand:
    factories.append(lambda s: RandomAgent(n, seed=s))
if use_eps:
    factories.append(lambda s: EpsilonGreedy(n, epsilon=eps, seed=s))
if use_ucb:
    factories.append(lambda s: UCB1(n, c=c, seed=s))
if use_sw:
    factories.append(lambda s: SlidingWindowUCB(n, window=window, c=c, seed=s))
if not factories:
    st.warning("En az bir algoritma seç.")
    st.stop()


@st.cache_data(show_spinner="Simülasyon çalışıyor...")
def simulate(key):
    return [run_experiment(f, make_env, T=T, runs=runs) for f in factories]


results = simulate((mode, T, runs, use_rand, use_eps, eps, use_ucb, c, use_sw, window))
lo, hi = meta["scaler_min_dbm"], meta["scaler_max_dbm"]
to_dbm = lambda r: lo + r * (hi - lo)

col1, col2 = st.columns(2)
x = np.arange(1, T + 1)
with col1:
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in results:
        ax.plot(x, r.mean_regret, label=r.name, lw=2)
        ax.fill_between(x, r.mean_regret - r.std_regret, r.mean_regret + r.std_regret, alpha=0.15)
    ax.set_title("Kümülatif pişmanlık (düşük = iyi)")
    ax.set_xlabel("Adım")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)
with col2:
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = np.array([r.counts.mean(axis=0) for r in results])
    width = 0.8 / len(results)
    idx = np.arange(n)
    for i, r in enumerate(results):
        ax.bar(idx + i * width, counts[i], width, label=r.name)
    ax.set_xticks(idx + width * (len(results) - 1) / 2, arms, rotation=45)
    ax.set_title("Hangi erişim noktası kaç kez seçildi?")
    ax.legend(fontsize=8)
    st.pyplot(fig)

st.subheader("Özet")
st.table({
    "Algoritma": [r.name for r in results],
    "Son pişmanlık": [f"{r.final_regret()[0]:.1f}" for r in results],
    "Ortalama sinyal (dBm)": [f"{to_dbm(r.mean_reward()):.1f}" for r in results],
    "En iyi noktayı seçme %": [f"{r.optimal_pct(min(500, T)):.1f}" for r in results],
})
