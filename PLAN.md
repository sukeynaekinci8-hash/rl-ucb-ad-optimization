# Proje Planı

**Konu (6. madde):** Kablosuz kanal / ağ rotası seçimi. Kalitesi bilinmeyen kanallar arasından en iyisini seçen bir UCB ajanı; aynı mantıkla gecikmeye göre sunucu seçen bir yük dengeleyici.
**Veri:** UJIIndoorLoc (UCI Machine Learning Repository), gerçek Wi-Fi ölçümleri. Bilişsel radyo ve yük dengeleyici senaryoları simülasyon.

## Değerlendirme kriterleri ve projedeki karşılıkları

| # | Kriter | Puan | Nerede |
|---|---|---|---|
| 1 | Veri seti seçimi ve ön işleme | 20 | `data/raw/`, `src/veri_isleme.py`, `notebooks/02_on_isleme.ipynb` |
| 2 | Keşifsel veri analizi ve görselleştirme | 15 | `notebooks/01_eda.ipynb`, `reports/figures/eda_*.png` |
| 3 | Model eğitimi ve doğru uygulama | 25 | `src/agents.py`, `notebooks/03_ucb_model.ipynb` (zamana göre ayrım, eğitimde parametre ayarı) |
| 4 | Model değerlendirme ve metrik yorumlama | 20 | `notebooks/03_ucb_model.ipynb`, `04_kanal_ve_yuk_dengeleyici.ipynb`, `reports/` |
| 5 | GitHub teslimi ve kod düzeni | 20 | Bu depo, `README.md`, `tests/` |

## Haftalık plan

| Hafta | İş | Çıktı |
|---|---|---|
| 1 | Proje iskeleti, veri setinin seçilmesi ve indirilmesi | Klasör yapısı, `data/raw/trainingData.csv` |
| 2 | Keşifsel veri analizi | `01_eda.ipynb`, EDA grafikleri |
| 3 | Ön işleme hattı: temizleme, zamana göre ayrım, doldurma, ölçekleme, encoding | `src/veri_isleme.py`, `02_on_isleme.ipynb`, `data/processed/` |
| 4 | Algoritmalar: Rastgele, ε-greedy, UCB1, SW-UCB, kat bazlı UCB + testler | `src/agents.py`, `src/environments.py`, `tests/` |
| 5 | Parametre ayarı (eğitim) ve test değerlendirmesi | `03_ucb_model.ipynb`, `reports/`, `models/ucb_model.json` |
| 6 | 6. madde senaryoları: bilişsel radyo ve yük dengeleyici | `04_kanal_ve_yuk_dengeleyici.ipynb`, `reports/sonuclar_simulasyon.csv` |
| 7 | Canlı demo, README ve sunum | `app/app.py`, `README.md` |

## Açık riskler

- Veri gerçek bir hareket kaydı olduğu için zaman sırasıyla oynatıldığında ortam durağan değildir. Bu risk Sliding-Window UCB ile ayrıca ele alındı.
- Ölçekleyici ve kol seçimi eğitim verisinden yapıldı. Test döneminde en iyi erişim noktası değişirse model bunu ancak keşif yoluyla öğrenebilir.
