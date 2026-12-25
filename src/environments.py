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


# ============================================================================
# 6. madde senaryoları (simülasyon): bilişsel radyo ve yük dengeleyici
# ============================================================================
class ChannelEnv:
    """Bilişsel radyo: boş olma olasılığı bilinmeyen kanallar arasından seçim.

    Kanal k, birincil kullanıcı (lisanslı kullanıcı) tarafından meşgul
    edilmediği sürece iletim başarılı olur. Ödül: başarılı iletim = 1, çarpışma = 0.

    `change_points` ve `phases` verilirse ortam durağan değildir: i. değişim
    noktasında kanal olasılıkları `phases[i]` olur (birincil kullanıcı başka
    kanala geçer).
    """

    def __init__(self, probs, change_points=None, phases=None, seed=None):
        self.base_probs = np.asarray(probs, dtype=float)
        self.phases = [np.asarray(p, dtype=float) for p in (phases or [])]
        self.change_points = list(change_points or [])
        self.n_arms = len(self.base_probs)
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.probs = self.base_probs.copy()
        self.t = 0

    def pull(self, arm: int) -> float:
        if self.t in self.change_points:
            i = self.change_points.index(self.t)
            if i < len(self.phases):
                self.probs = self.phases[i].copy()
        self.t += 1
        return float(self.rng.random() < self.probs[arm])

    def optimal_mean(self) -> float:
        return float(self.probs.max())

    def optimal_arm(self) -> int:
        return int(self.probs.argmax())

    def means(self):
        return self.probs.copy()


class RouteEnv:
    """Yük dengeleyici: gecikmesi bilinmeyen sunucular arasından seçim.

    Her isteğin gecikmesi ~ Normal(ortalama_k, std) ms. Ödül [0, 1] aralığına
    dönüştürülür:  ödül = 1 - min(gecikme, max_latency) / max_latency
    (düşük gecikme = yüksek ödül).
    """

    def __init__(self, mean_latencies, std=15.0, max_latency=200.0, seed=None):
        self.mean_latencies = np.asarray(mean_latencies, dtype=float)
        self.n_arms = len(self.mean_latencies)
        self.std = std
        self.max_latency = max_latency
        self.seed = seed
        self._means = self._expected_rewards()
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.t = 0
        self.last_latency = None

    def to_reward(self, latency):
        return 1.0 - np.clip(latency, 0.0, self.max_latency) / self.max_latency

    def to_latency(self, reward):
        return (1.0 - np.asarray(reward)) * self.max_latency

    def _expected_rewards(self, n=200_000):
        rng = np.random.default_rng(12345)
        return np.array([self.to_reward(rng.normal(mu, self.std, n)).mean()
                         for mu in self.mean_latencies])

    def pull(self, arm: int) -> float:
        self.t += 1
        self.last_latency = float(self.rng.normal(self.mean_latencies[arm], self.std))
        return float(self.to_reward(self.last_latency))

    def optimal_mean(self) -> float:
        return float(self._means.max())

    def optimal_arm(self) -> int:
        return int(self._means.argmax())

    def means(self):
        return self._means.copy()
