"""Projedeki tüm sabitler tek yerde."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

RAW_FILE = RAW_DIR / "trainingData.csv"   # UCI UJIIndoorLoc

SEED = 42

# ---- Veri ----
NOT_DETECTED = 100        # UJIIndoorLoc'ta "erişim noktası algılanmadı" kodu
NO_SIGNAL_DBM = -110.0    # algılanmayan sinyalin dBm karşılığı (eksik değer doldurma)
BUILDING = 0              # çalışılan bina
N_ARMS = 10               # en sık görülen K erişim noktası = bandit kolları
MAX_ARM_CORR = 0.8        # birbirinin kopyası olan (aynı cihaz, iki bant) noktaları ele
TEST_SIZE = 0.30          # zamana göre ayrılan test oranı

# ---- Deney ----
RUNS = 30
EPSILON_GRID = [0.01, 0.05, 0.1, 0.2]
C_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 1.414, 2.0]
SW_WINDOW_GRID = [200, 500, 1000]
