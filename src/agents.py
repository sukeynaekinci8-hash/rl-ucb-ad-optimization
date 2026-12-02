"""Ajanlar: UCB1 (üst güven sınırı), epsilon-greedy ve rastgele taban çizgisi."""
import numpy as np

class UCB1:
    def __init__(self, n_arms, c=2.0):
        self.n, self.c = n_arms, c
        self.counts = np.zeros(n_arms)
        self.sums = np.zeros(n_arms)
        self.t = 0

    def select(self):
        self.t += 1
        untried = np.where(self.counts == 0)[0]
        if len(untried):               # her kolu bir kez dene
            return int(untried[0])
        means = self.sums / self.counts
        bonus = np.sqrt(self.c * np.log(self.t) / self.counts)   # güven payı
        return int(np.argmax(means + bonus))                    # üst güven sınırı

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.sums[arm] += reward

class EpsilonGreedy:
    def __init__(self, n_arms, eps=0.1, seed=0):
        self.n, self.eps = n_arms, eps
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(n_arms)
        self.sums = np.zeros(n_arms)

    def select(self):
        if self.rng.random() < self.eps or self.counts.min() == 0:
            return int(self.rng.integers(self.n))
        return int(np.argmax(self.sums / self.counts))

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.sums[arm] += reward

class RandomAgent:
    def __init__(self, n_arms, seed=0):
        self.n, self.rng = n_arms, np.random.default_rng(seed)
    def select(self): return int(self.rng.integers(self.n))
    def update(self, arm, reward): pass
