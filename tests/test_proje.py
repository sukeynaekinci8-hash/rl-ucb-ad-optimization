"""Algoritma ve ön işleme testleri.  Çalıştırma: pytest"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.agents import EpsilonGreedy, PerContextUCB, RandomAgent, SlidingWindowUCB, UCB1
from src.environments import BernoulliEnv, ReplayEnv
from src.simulation import run_contextual, run_experiment
from src import veri_isleme as vi

PROBS = [0.2, 0.5, 0.8]


# ---------------- Algoritmalar ----------------
def test_ucb_her_kolu_once_dener():
    agent = UCB1(4, seed=0)
    chosen = []
    for _ in range(4):
        a = agent.select()
        chosen.append(a)
        agent.update(a, 0.0)
    assert sorted(chosen) == [0, 1, 2, 3]


def test_artimli_ortalama():
    agent = UCB1(2, seed=0)
    for r in [1.0, 0.0, 1.0, 1.0]:
        agent.update(0, r)
    assert np.isclose(agent.values[0], 0.75)


def test_ucb_en_iyi_kolu_bulur():
    res = run_experiment(lambda s: UCB1(3, c=0.5, seed=s),
                         lambda s: BernoulliEnv(PROBS, seed=s), T=3000, runs=5)
    assert res.optimal_rate[:, -500:].mean() > 0.9


def test_ucb_rastgeleden_iyi():
    env = lambda s: BernoulliEnv(PROBS, seed=s)
    ucb = run_experiment(lambda s: UCB1(3, seed=s), env, T=2000, runs=5)
    rnd = run_experiment(lambda s: RandomAgent(3, seed=s), env, T=2000, runs=5)
    assert ucb.final_regret()[0] < rnd.final_regret()[0]


def test_pismanlik_azalmaz():
    res = run_experiment(lambda s: EpsilonGreedy(3, seed=s),
                         lambda s: BernoulliEnv(PROBS, seed=s), T=500, runs=2)
    assert np.all(np.diff(res.regret, axis=1) >= -1e-12)


def test_sliding_window_unutur():
    agent = SlidingWindowUCB(2, window=10, seed=0)
    for _ in range(10):
        agent.update(0, 1.0)
    for _ in range(10):
        agent.update(0, 0.0)
    assert agent.counts[0] == 10 and np.isclose(agent.values[0], 0.0)


def test_replay_ortami_sirali_oynatir():
    rewards = np.array([[0.1, 0.9], [0.8, 0.2]])
    env = ReplayEnv(rewards, mode="sequential")
    assert env.pull(1) == 0.9 and env.pull(0) == 0.8
    assert env.optimal_arm() == 0 or env.optimal_arm() == 1


def test_baglamli_ucb_her_bagalmda_dogru_kolu_bulur():
    rng = np.random.default_rng(0)
    ctx = rng.integers(2, size=4000)
    rewards = np.where(ctx[:, None] == 0, [0.9, 0.1], [0.1, 0.9]) + rng.normal(0, 0.05, (4000, 2))
    res = run_contextual(lambda s: PerContextUCB(2, 2, c=0.3, seed=s), rewards, ctx, T=2000, runs=3)
    assert res.optimal_rate[:, -500:].mean() > 0.9


# ---------------- Ön işleme ----------------
@pytest.fixture
def sahte_ham_veri():
    """UJIIndoorLoc formatında küçük bir örnek."""
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({f"WAP{i:03d}": rng.choice([100, -60, -75, -90], size=n) for i in range(1, 16)})
    df["WAP015"] = 100  # hiç algılanmayan nokta
    df["FLOOR"] = rng.integers(0, 4, n)
    df["BUILDINGID"] = 0
    df["PHONEID"] = rng.choice([6, 13, 14], n)
    df["TIMESTAMP"] = rng.permutation(np.arange(1_000, 1_000 + n))
    return df


def test_temizleme_100_degerlerini_kaldirir(sahte_ham_veri):
    df = vi.clean(sahte_ham_veri)
    waps = vi.wap_columns(df)
    assert (df[waps] == config.NOT_DETECTED).sum().sum() == 0
    assert "WAP015" not in df.columns
    assert df["TIMESTAMP"].is_monotonic_increasing


def test_bolme_zamana_gore_ve_sizintisiz(sahte_ham_veri):
    train, test, meta = vi.build_dataset(sahte_ham_veri)
    assert train["TIMESTAMP"].max() <= test["TIMESTAMP"].min()
    r_cols = [c for c in train.columns if c.startswith("r_")]
    # Eksik değer kalmadı ve ödüller [0, 1] aralığında
    assert not train[r_cols].isna().any().any() and not test[r_cols].isna().any().any()
    assert train[r_cols].to_numpy().min() >= 0 and test[r_cols].to_numpy().max() <= 1
    # Ölçekleyici sadece eğitim verisinden öğrenildi
    dbm_train = train[[c for c in train.columns if c.startswith("dbm_")]].to_numpy()
    assert np.isclose(meta["scaler_min_dbm"], dbm_train.min())
    assert np.isclose(meta["scaler_max_dbm"], dbm_train.max())


def test_one_hot_kodlama(sahte_ham_veri):
    train, test, meta = vi.build_dataset(sahte_ham_veri)
    floor_cols = [f"FLOOR_{f}" for f in meta["floors"]]
    assert (train[floor_cols].sum(axis=1) == 1).all()


# ---------------- 6. madde simülasyon ortamları ----------------
from src.environments import ChannelEnv, RouteEnv


def test_kanal_ortami_degisim_noktasi():
    env = ChannelEnv([0.2, 0.5, 0.8], change_points=[10], phases=[[0.9, 0.1, 0.1]], seed=0)
    assert env.optimal_arm() == 2
    for _ in range(11):
        env.pull(0)
    assert env.optimal_arm() == 0
    env.reset()
    assert env.optimal_arm() == 2


def test_ucb_bilissel_radyoda_en_iyi_kanali_bulur():
    res = run_experiment(lambda s: UCB1(4, c=0.5, seed=s),
                         lambda s: ChannelEnv([0.3, 0.5, 0.8, 0.4], seed=s), T=3000, runs=3)
    assert res.optimal_rate[:, -500:].mean() > 0.9


def test_sunucu_odulleri_ve_en_hizli_sunucu():
    env = RouteEnv([100, 40, 70], seed=0)
    rewards = [env.pull(i % 3) for i in range(300)]
    assert min(rewards) >= 0.0 and max(rewards) <= 1.0
    assert env.optimal_arm() == 1
    assert abs(env.to_latency(env.to_reward(55.0)) - 55.0) < 1e-9
