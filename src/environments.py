"""Bandit ortamları.

`ReplayEnv` gerçek ölçüm verisini (UJIIndoorLoc) bir bandit ortamına çevirir:
her satır bir ölçüm anıdır ve o anda her erişim noktasının ölçeklenmiş sinyal
gücü bilinir. Ajan bir erişim noktası seçer ve sadece o noktanın ödülünü görür
(bandit geri bildirimi). Diğer erişim noktalarının değerleri ajana gösterilmez.

`BernoulliEnv` olasılıkları bilinen sentetik bir ortamdır; testlerde
algoritmaların doğruluğunu kontrol etmek için kullanılır.
"""
from __future__ import annotations

import numpy as np


class ReplayEnv:
    """Kayıtlı ödül matrisini (T_veri, K) bandit ortamı olarak oynatır.

    mode="bootstrap": her adımda rastgele bir satır çekilir (durağan ortam).
    mode="sequential": satırlar zaman sırasıyla oynatılır (gerçek akış;
                       kullanıcı bina içinde dolaştıkça en iyi nokta değişir).

    Pişmanlık, verideki ortalama ödüllere göre hesaplanır: en iyi sabit
    erişim noktasının ortalaması - seçilen noktanın ortalaması.
    """

    def __init__(self, rewards, mode="bootstrap", seed=None):
        self.rewards = np.asarray(rewards, dtype=float)
        if mode not in ("bootstrap", "sequential"):
            raise ValueError("mode 'bootstrap' ya da 'sequential' olmalı")
        self.mode = mode
        self.n_arms = self.rewards.shape[1]
        self._means = self.rewards.mean(axis=0)
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.t = 0

    def _row(self):
        if self.mode == "bootstrap":
            return int(self.rng.integers(len(self.rewards)))
        return self.t % len(self.rewards)

    def pull(self, arm: int) -> float:
        r = float(self.rewards[self._row(), arm])
        self.t += 1
        return r

    def optimal_mean(self) -> float:
        return float(self._means.max())

    def optimal_arm(self) -> int:
        return int(self._means.argmax())

    def means(self):
        return self._means.copy()


class BernoulliEnv:
    """Kol k, p_k olasılıkla 1 ödül verir. Test ve doğrulama için."""

    def __init__(self, probs, seed=None):
        self.probs = np.asarray(probs, dtype=float)
        self.n_arms = len(self.probs)
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.t = 0

    def pull(self, arm: int) -> float:
        self.t += 1
        return float(self.rng.random() < self.probs[arm])

    def optimal_mean(self) -> float:
        return float(self.probs.max())

    def optimal_arm(self) -> int:
        return int(self.probs.argmax())

    def means(self):
        return self.probs.copy()
