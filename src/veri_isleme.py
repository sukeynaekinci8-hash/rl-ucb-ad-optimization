"""UJIIndoorLoc ham verisini bandit deneylerine hazırlayan ön işleme adımları.

Sıra (veri sızıntısını önlemek için önemli):
    1. Ham veriyi oku
    2. Temizle: 100 -> NaN, tekrar eden satırları at, binayı seç, zamana göre sırala
    3. Zamana göre eğitim / test ayır  (karıştırmadan!)
    4. Kolları (erişim noktalarını) SADECE eğitim verisinden seç
    5. Eksik değerleri doldur (algılanmadı -> -110 dBm)
    6. Ölçekleyiciyi SADECE eğitim verisine fit et, iki kümeye de uygula
    7. Kategorik değişkenleri (kat, telefon) one-hot encode et

Komut satırından:
    python -m src.veri_isleme
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src import config


def wap_columns(df):
    return [c for c in df.columns if c.startswith("WAP")]


def load_raw(path=None) -> pd.DataFrame:
    return pd.read_csv(path or config.RAW_FILE)


def clean(df: pd.DataFrame, building=config.BUILDING) -> pd.DataFrame:
    """100 değerlerini NaN yapar, tekrarları atar, binayı seçer, zamana göre sıralar."""
    df = df.copy()
    waps = wap_columns(df)
    df[waps] = df[waps].replace(config.NOT_DETECTED, np.nan)
    df = df.drop_duplicates()
    df = df[df["BUILDINGID"] == building]
    # Bu binada hiç algılanmayan erişim noktalarını at
    df = df.drop(columns=[c for c in waps if df[c].isna().all()])
    # Hiçbir erişim noktası algılanmayan (bilgi taşımayan) satırları at
    waps = wap_columns(df)
    df = df[df[waps].notna().any(axis=1)]
    return df.sort_values("TIMESTAMP", kind="stable").reset_index(drop=True)


def time_split(df: pd.DataFrame, test_size=config.TEST_SIZE):
    """Zamana göre ayırır: ilk %70 eğitim, son %30 test. Karıştırma yok."""
    cut = int(len(df) * (1 - test_size))
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def select_arms(train: pd.DataFrame, k=config.N_ARMS, max_corr=config.MAX_ARM_CORR):
    """Eğitim verisinde en sık algılanan, birbirinin kopyası olmayan k erişim noktası.

    Sık görülen noktalar çoğu zaman çiftler hâlinde gelir (ör. WAP155/WAP156):
    aynı cihazın iki frekans bandı. Bunlar neredeyse aynı sinyali verir ve
    bandit problemine yeni bir seçenek eklemez. Bu yüzden algılanma sıklığına
    göre sırayla gidip, daha önce seçilen bir noktayla korelasyonu
    `max_corr` değerini aşan noktayı atlıyoruz.
    """
    waps = wap_columns(train)
    ranked = train[waps].notna().mean().sort_values(ascending=False).index[: 5 * k]
    corr = fill_missing(train, list(ranked))[list(ranked)].corr()
    chosen = []
    for w in ranked:
        if all(corr.loc[w, c] < max_corr for c in chosen):
            chosen.append(w)
        if len(chosen) == k:
            break
    return chosen


def fill_missing(df: pd.DataFrame, arms):
    out = df.copy()
    out[arms] = out[arms].fillna(config.NO_SIGNAL_DBM)
    return out


def fit_scaler(train_filled: pd.DataFrame, arms) -> MinMaxScaler:
    """Tüm kollar için TEK bir ölçekleyici.

    Her sütunu ayrı ölçeklemek kolları kendi içinde normalize eder ve
    hangi erişim noktasının gerçekten daha güçlü olduğu bilgisini bozar.
    Bu yüzden bütün dBm değerlerini tek sütun gibi ele alıp tek ölçek
    öğreniyoruz.
    """
    scaler = MinMaxScaler(clip=True)
    scaler.fit(train_filled[arms].to_numpy().reshape(-1, 1))
    return scaler


def scale(df_filled: pd.DataFrame, arms, scaler) -> np.ndarray:
    x = df_filled[arms].to_numpy()
    return scaler.transform(x.reshape(-1, 1)).reshape(x.shape)


def encode_context(df: pd.DataFrame, floor_levels, phone_levels) -> pd.DataFrame:
    """FLOOR ve PHONEID için one-hot encoding. Kategoriler eğitimden gelir."""
    floor = pd.Categorical(df["FLOOR"], categories=floor_levels)
    phone = pd.Categorical(df["PHONEID"], categories=phone_levels)
    return pd.concat(
        [pd.get_dummies(floor, prefix="FLOOR", dtype=int),
         pd.get_dummies(phone, prefix="PHONE", dtype=int)],
        axis=1,
    ).set_index(df.index)


def build_dataset(raw: pd.DataFrame):
    """Tüm ön işleme hattı. (train_df, test_df, meta) döndürür."""
    df = clean(raw)
    train, test = time_split(df)
    arms = select_arms(train)

    train_f, test_f = fill_missing(train, arms), fill_missing(test, arms)
    scaler = fit_scaler(train_f, arms)
    r_train, r_test = scale(train_f, arms, scaler), scale(test_f, arms, scaler)

    floors = sorted(train["FLOOR"].unique().tolist())
    phones = sorted(train["PHONEID"].unique().tolist())

    def assemble(part, part_f, rewards):
        out = pd.DataFrame({"TIMESTAMP": part["TIMESTAMP"], "FLOOR": part["FLOOR"]})
        for i, a in enumerate(arms):
            out[f"dbm_{a}"] = part_f[a].to_numpy()
        for i, a in enumerate(arms):
            out[f"r_{a}"] = rewards[:, i]
        return pd.concat([out, encode_context(part, floors, phones)], axis=1)

    meta = {
        "building": config.BUILDING,
        "arms": arms,
        "scaler_min_dbm": float(scaler.data_min_[0]),
        "scaler_max_dbm": float(scaler.data_max_[0]),
        "floors": floors,
        "phones": phones,
        "n_train": len(train),
        "n_test": len(test),
        "train_time": [int(train["TIMESTAMP"].min()), int(train["TIMESTAMP"].max())],
        "test_time": [int(test["TIMESTAMP"].min()), int(test["TIMESTAMP"].max())],
    }
    return assemble(train, train_f, r_train), assemble(test, test_f, r_test), meta


def load_processed():
    train = pd.read_csv(config.PROCESSED_DIR / "train.csv")
    test = pd.read_csv(config.PROCESSED_DIR / "test.csv")
    meta = json.loads((config.PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    return train, test, meta


def reward_matrix(df: pd.DataFrame, arms) -> np.ndarray:
    return df[[f"r_{a}" for a in arms]].to_numpy()


def floor_context(df: pd.DataFrame, floors) -> np.ndarray:
    """One-hot FLOOR sütunlarından bağlam indeksini geri çıkarır."""
    onehot = df[[f"FLOOR_{f}" for f in floors]].to_numpy()
    return onehot.argmax(axis=1)


def main():
    raw = load_raw()
    train, test, meta = build_dataset(raw)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(config.PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(config.PROCESSED_DIR / "test.csv", index=False)
    (config.PROCESSED_DIR / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Eğitim: {len(train)} satır, test: {len(test)} satır, kollar: {meta['arms']}")


if __name__ == "__main__":
    main()
