# Online Reklam Optimizasyonu (CTR): Pekiştirmeli Öğrenme ve UCB

Çok kollu haydut problemi üzerinde UCB1, epsilon-greedy ve rastgele ajanların karşılaştırması.

## Veri yolu
Tüm yollar `config.py` içinde. Veri dosyası: `data/raw/ads_ctr.csv` (satır = tur, sütun = reklam, değer = 0/1).
Dosya yoksa `src/generate_data.py` sentetik veri üretir. Gerçek veri için dosyayı aynı yola koyun.

## Çalıştırma
    python src/run_experiment.py   # sonuç: results/regret.png
    pytest tests

## 4 haftalık plan (her hafta sonu git push)
- **Hafta 1:** Kurulum, veri yolu, veri yükleme, UCB1 + taban çizgileri (bu iskelet).
- **Hafta 2:** UCB formülünün türetilmesi (Hoeffding), `c` parametresi taraması, çoklu tohum ile ortalama.
- **Hafta 3:** Varyantlar (UCB-Tuned, Thompson Sampling), gerçek veri seti, pişmanlık analizi.
- **Hafta 4:** Bağlamsal genişleme (LinUCB, isteğe bağlı), rapor, grafikler, README son hali.

## Git akışı
    git init && git add . && git commit -m "Hafta 1: iskelet" && git remote add origin <URL> && git push -u origin main
