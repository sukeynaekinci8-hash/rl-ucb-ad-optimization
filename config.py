"""Merkezi ayarlar: veri yolları burada tanımlanır."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"

# Gerçek veri seti (ör. Ads_CTR_Optimisation.csv) bu yola konur.
# Dosya yoksa src/generate_data.py sentetik veri üretir.
DATA_FILE = RAW_DIR / "ads_ctr.csv"
