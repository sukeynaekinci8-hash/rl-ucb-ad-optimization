"""Simülasyon çalıştırıcısı: bir ajanı bir ortamda T adım koşturur ve
birden fazla tohum (seed) üzerinden ortalama sonuç döndürür."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RunResult:
    name: str
    regret: np.ndarray          # (runs, T) kümülatif pişmanlık
    optimal_rate: np.ndarray    # (runs, T) her adımda en iyi kol seçildi mi (0/1)
    rewards: np.ndarray         # (runs, T)
    counts: np.ndarray          # (runs, n_arms) kolların seçilme sayısı

    @property
    def mean_regret(self):
        return self.regret.mean(axis=0)

    @property
    def std_regret(self):
        return self.regret.std(axis=0)

    def final_regret(self):
        return float(self.regret[:, -1].mean()), float(self.regret[:, -1].std())

    def mean_reward(self):
        return float(self.rewards.mean())

    def optimal_pct(self, last=1000):
        return float(self.optimal_rate[:, -last:].mean() * 100)


def run_once(agent, env, T):
    agent.reset()
    env.reset()
    rewards = np.zeros(T)
    inst_regret = np.zeros(T)
    optimal = np.zeros(T)
    for t in range(T):
        arm = agent.select()
        # Ortam bu adımda değişebileceği için önce ödülü çek, sonra en iyiyi oku
        r = env.pull(arm)
        inst_regret[t] = env.optimal_mean() - env.means()[arm]
        optimal[t] = float(arm == env.optimal_arm())
        rewards[t] = r
        agent.update(arm, r)
    return np.cumsum(inst_regret), optimal, rewards, agent.counts.copy()


def run_experiment(make_agent, make_env, T=5000, runs=30, base_seed=0):
    """make_agent(seed) ve make_env(seed) fabrika fonksiyonlarıdır."""
    regrets, optimals, rewards, counts = [], [], [], []
    name = None
    for i in range(runs):
        seed = base_seed + i
        env = make_env(seed)
        agent = make_agent(seed + 10_000)
        name = agent.name
        reg, opt, rew, cnt = run_once(agent, env, T)
        regrets.append(reg)
        optimals.append(opt)
        rewards.append(rew)
        counts.append(cnt)
    return RunResult(
        name=name,
        regret=np.array(regrets),
        optimal_rate=np.array(optimals),
        rewards=np.array(rewards),
        counts=np.array(counts),
    )


def run_contextual(make_agent, rewards, contexts, T, runs=30, base_seed=0):
    """Bağlamlı ajanı kayıtlı veri üzerinde koşturur.

    Her adımda rastgele bir satır (ölçüm) çekilir; ajan o satırın bağlamını
    (kat) görür, bir erişim noktası seçer ve o satırdaki ödülü alır.
    Pişmanlık, o bağlamdaki en iyi erişim noktasına göre hesaplanır.
    """
    n_ctx = int(contexts.max()) + 1
    ctx_means = np.vstack([
        rewards[contexts == k].mean(axis=0) if np.any(contexts == k) else np.zeros(rewards.shape[1])
        for k in range(n_ctx)
    ])
    regrets, optimals, rews, counts = [], [], [], []
    name = None
    for i in range(runs):
        rng = np.random.default_rng(base_seed + i)
        agent = make_agent(base_seed + i + 10_000)
        name = agent.name
        agent.reset()
        idx = rng.integers(len(rewards), size=T)
        inst = np.zeros(T)
        opt = np.zeros(T)
        rew = np.zeros(T)
        for t, row in enumerate(idx):
            ctx = contexts[row]
            arm = agent.select(ctx) if hasattr(agent, "models") else agent.select()
            r = rewards[row, arm]
            if hasattr(agent, "models"):
                agent.update(ctx, arm, r)
            else:
                agent.update(arm, r)
            inst[t] = ctx_means[ctx].max() - ctx_means[ctx, arm]
            opt[t] = float(arm == ctx_means[ctx].argmax())
            rew[t] = r
        regrets.append(np.cumsum(inst))
        optimals.append(opt)
        rews.append(rew)
        counts.append(np.asarray(agent.counts).copy())
    return RunResult(name, np.array(regrets), np.array(optimals), np.array(rews), np.array(counts))
