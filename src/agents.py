"""Bandit ajanları: Random, ε-greedy, UCB1, Sliding-Window UCB, Discounted UCB.

Hepsi aynı arayüze sahiptir:
    agent.select()            -> seçilecek kolun indeksi
    agent.update(arm, reward) -> gözlenen ödülle tahminleri güncelle
"""
from __future__ import annotations

from collections import deque

import numpy as np


class Agent:
    name = "Agent"

    def __init__(self, n_arms: int, seed=None):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.t = 0
        self.counts = np.zeros(self.n_arms)
        self.values = np.zeros(self.n_arms)

    def select(self) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: float):
        self.t += 1
        self.counts[arm] += 1
        # Artımlı ortalama: Q <- Q + (r - Q) / N
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]

    def _argmax(self, x):
        # Eşitlikte rastgele seç (hep 0. kolu seçme yanlılığını önler)
        best = np.flatnonzero(x == x.max())
        return int(self.rng.choice(best))


class RandomAgent(Agent):
    name = "Rastgele"

    def select(self):
        return int(self.rng.integers(self.n_arms))


class EpsilonGreedy(Agent):
    def __init__(self, n_arms, epsilon=0.1, seed=None):
        self.epsilon = epsilon
        self.name = f"ε-greedy (ε={epsilon})"
        super().__init__(n_arms, seed)

    def select(self):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        return self._argmax(self.values)


class UCB1(Agent):
    """UCB1 (Auer vd., 2002).

    a_t = argmax_a [ Q(a) + c * sqrt( ln t / N(a) ) ]
    Önce her kol bir kez denenir.
    """

    def __init__(self, n_arms, c=np.sqrt(2), seed=None):
        self.c = c
        self.name = f"UCB1 (c={c:.2g})"
        super().__init__(n_arms, seed)

    def ucb_scores(self):
        t = max(self.t, 1)
        bonus = self.c * np.sqrt(np.log(t) / np.maximum(self.counts, 1e-12))
        return self.values + bonus

    def select(self):
        untried = np.flatnonzero(self.counts == 0)
        if len(untried) > 0:
            return int(untried[0])
        return self._argmax(self.ucb_scores())


class SlidingWindowUCB(Agent):
    """Sliding-Window UCB (Garivier & Moulines, 2011).

    Sadece son `window` gözlemi kullanır; böylece değişen ortamlara uyum sağlar.
    """

    def __init__(self, n_arms, window=500, c=np.sqrt(2), seed=None):
        self.window = window
        self.c = c
        self.name = f"SW-UCB (w={window})"
        super().__init__(n_arms, seed)

    def reset(self):
        super().reset()
        self.history = deque()
        self.sums = np.zeros(self.n_arms)

    def select(self):
        untried = np.flatnonzero(self.counts == 0)
        if len(untried) > 0:
            return int(untried[0])
        means = self.sums / self.counts
        n = min(self.t, self.window)
        bonus = self.c * np.sqrt(np.log(n) / self.counts)
        return self._argmax(means + bonus)

    def update(self, arm, reward):
        self.t += 1
        self.history.append((arm, reward))
        self.counts[arm] += 1
        self.sums[arm] += reward
        if len(self.history) > self.window:
            old_arm, old_reward = self.history.popleft()
            self.counts[old_arm] -= 1
            self.sums[old_arm] -= old_reward
        safe = np.maximum(self.counts, 1)
        self.values = np.where(self.counts > 0, self.sums / safe, 0.0)


class DiscountedUCB(Agent):
    """Discounted UCB (Kocsis & Szepesvári, 2006).

    Eski gözlemlerin ağırlığı her adımda gamma ile çarpılarak azalır.
    """

    def __init__(self, n_arms, gamma=0.99, c=np.sqrt(2), seed=None):
        self.gamma = gamma
        self.c = c
        self.name = f"D-UCB (γ={gamma})"
        super().__init__(n_arms, seed)

    def reset(self):
        super().reset()
        self.d_counts = np.zeros(self.n_arms)
        self.d_sums = np.zeros(self.n_arms)

    def select(self):
        untried = np.flatnonzero(self.counts == 0)
        if len(untried) > 0:
            return int(untried[0])
        n_total = self.d_counts.sum()
        means = self.d_sums / np.maximum(self.d_counts, 1e-12)
        bonus = self.c * np.sqrt(np.log(max(n_total, 1.0 + 1e-9)) / np.maximum(self.d_counts, 1e-12))
        return self._argmax(means + bonus)

    def update(self, arm, reward):
        self.t += 1
        self.counts[arm] += 1
        self.d_counts *= self.gamma
        self.d_sums *= self.gamma
        self.d_counts[arm] += 1
        self.d_sums[arm] += reward
        self.values = self.d_sums / np.maximum(self.d_counts, 1e-12)


class PerContextUCB:
    """Bağlama göre UCB: her bağlam (ör. kat) için ayrı bir UCB1.

    Kullanıcı hangi kattaysa o katın UCB'si karar verir. Kat bilgisi
    one-hot encode edilmiş FLOOR sütunlarından gelir.
    """

    def __init__(self, n_arms, n_contexts, c=np.sqrt(2), seed=None):
        self.n_arms = n_arms
        self.n_contexts = n_contexts
        self.c = c
        self.name = f"Kat bazlı UCB (c={c:.2g})"
        self.seed = seed
        self.reset()

    def reset(self):
        rng = np.random.default_rng(self.seed)
        self.models = [UCB1(self.n_arms, c=self.c, seed=int(rng.integers(1 << 31)))
                       for _ in range(self.n_contexts)]

    @property
    def counts(self):
        return sum(m.counts for m in self.models)

    def select(self, ctx):
        return self.models[ctx].select()

    def update(self, ctx, arm, reward):
        self.models[ctx].update(arm, reward)


class RoundRobin(Agent):
    """Sırayla dağıtım: yük dengeleyicilerin klasik varsayılanı. Hiç öğrenmez."""
    name = "Round-robin"

    def select(self):
        return int(self.t % self.n_arms)
