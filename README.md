# 📶 Pekiştirmeli Öğrenme ile Wi-Fi Erişim Noktası Seçimi: UCB

Bir cihaz bina içinde dolaşırken **hangi Wi-Fi erişim noktasına bağlanmalı?** Sinyal güçleri önceden bilinmiyor ve cihaz yalnızca bağlandığı noktanın sinyalini görüyor. Bu bir **çok kollu kumar makinesi (multi-armed bandit)** problemi. Projede bu problemi **Üst Güven Sınırı (Upper Confidence Bound, UCB)** algoritmasıyla, gerçek Wi-Fi ölçümleri üzerinde çözüyoruz.

## Veri seti

**UJIIndoorLoc** — UCI Machine Learning Repository ([bağlantı](https://archive.ics.uci.edu/dataset/310/ujiindoorloc), CC BY 4.0)

- 19.937 ölçüm × 529 sütun: 520 erişim noktasının sinyal gücü (dBm), kat, bina, telefon, kullanıcı, zaman.
- Hücrelerin %96,5'i **"algılanmadı" (100)** koduyla dolu. Verideki asıl eksik değer problemi bu.
- Ayrıntılar için: [`docs/veri_sozlugu.md`](docs/veri_sozlugu.md)

## Problemin bandit olarak tanımı

| Bandit kavramı | Bu projedeki karşılığı |
|---|---|
| Kol (arm) | Bir Wi-Fi erişim noktası (10 adet) |
| Eylem | O ölçüm anında bir noktaya bağlanmak |
| Ödül | Bağlanılan noktanın ölçeklenmiş sinyal gücü [0, 1] |
| Bağlam (ek deney) | Kullanıcının bulunduğu kat (one-hot) |

$$a_t = \arg\max_a \left[ \hat{Q}(a) + c\sqrt{\frac{\ln t}{N(a)}} \right]$$

Q̂(a) erişim noktasının bugüne kadarki ortalama sinyalidir (**sömürü**). Karekök terimi ise az denenmiş noktaya verilen belirsizlik bonusudur (**keşif**).

## Proje yapısı

```
├── app/app.py                  # Canlı demo (Streamlit)
├── data/
│   ├── raw/                    # UJIIndoorLoc orijinal dosyaları
│   └── processed/              # train.csv, test.csv, meta.json
├── docs/veri_sozlugu.md        # Sütun açıklamaları, kaynak, lisans
├── models/ucb_model.json       # Eğitilmiş UCB modeli ve parametreleri
├── notebooks/
│   ├── 01_eda.ipynb            # Keşifsel veri analizi
│   ├── 02_on_isleme.ipynb      # Temizleme, ayrım, doldurma, ölçekleme, encoding
│   └── 03_ucb_model.ipynb      # Parametre ayarı, test, metrikler, yorum
├── reports/
│   ├── figures/                # Tüm grafikler
│   └── sonuclar.csv            # Sonuç tablosu
├── src/
│   ├── config.py               # Tüm sabitler
│   ├── veri_isleme.py          # Ön işleme hattı
│   ├── agents.py               # Rastgele, ε-greedy, UCB1, SW-UCB, kat bazlı UCB
│   ├── environments.py         # Kayıtlı veriyi bandit ortamına çeviren ReplayEnv
│   └── simulation.py           # Çok tekrarlı deney çalıştırıcı
├── tests/test_proje.py         # 11 birim testi
├── PLAN.md                     # Proje planı ve kriter eşleştirmesi
└── requirements.txt
```

## Kurulum ve çalıştırma

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python -m src.veri_isleme        # data/processed/ üretir
jupyter notebook                 # notebooks/ klasöründeki 01 → 02 → 03'ü sırayla çalıştır
pytest                           # testler
streamlit run app/app.py         # canlı demo
```

## Ön işleme (veri sızıntısını önleyen sıra)

1. **Temizleme:** 100 → NaN, 637 tekrar eden satır atıldı, bina 0 seçildi, hiç algılanmayan noktalar atıldı.
2. **Zamana göre ayrım:** İlk %70 eğitim (3.671 ölçüm), son %30 test (1.574 ölçüm). Karıştırma yapılmadı.
3. **Kol seçimi (sadece eğitimden):** En sık görülen ve birbirinin kopyası olmayan (korelasyon < 0,8) 10 erişim noktası seçildi.
4. **Eksik değer doldurma:** "Algılanmadı" değeri **-110 dBm** ("sinyal yok") ile dolduruldu. Ortalamayla doldurmak görünmeyen bir noktayı olduğundan iyi gösterirdi.
5. **Ölçekleme:** `MinMaxScaler`, **sadece eğitime** fit edildi (-110 dBm → 0, -33 dBm → 1). Tüm noktalar için tek ölçek kullanıldı ki noktalar arasındaki güç farkı korunsun.
6. **Encoding:** `FLOOR` ve `PHONEID` için one-hot. Kat bilgisi bağlamlı UCB'de kullanıldı.

## Sonuçlar (test verisi, 30 tekrar)

Parametreler (`c`, `ε`, pencere) **yalnızca eğitim verisinde** ızgara aramasıyla seçildi: **c = 0,1**, ε = 0,05, pencere = 200.

| Senaryo | Algoritma | Pişmanlık ↓ | Ort. sinyal (dBm) ↑ | En iyi nokta % ↑ |
|---|---|---|---|---|
| Rastgele örnekleme | Rastgele | 145,1 ± 2,6 | -95,8 | 10,0 |
| | ε-greedy (ε=0,05) | 43,4 ± 30,5 | -90,8 | 46,0 |
| | UCB1 (teorik c=√2) | 108,2 ± 3,5 | -94,1 | 19,0 |
| | **UCB1 (ayarlı c=0,1)** | **26,0 ± 21,8** | **-90,0** | **55,8** |
| Zaman sırası | ε-greedy | — | -85,3 | — |
| | UCB1 | — | -89,1 | — |
| | **Sliding-Window UCB** | — | **-71,5** | — |
| Kat bağlamı | UCB1 (bağlamsız) | 118,3 ± 23,8 | -90,0 | 25,4 |
| | **Kat bazlı UCB** | **34,4 ± 17,9** | **-85,9** | **50,5** |

Referans: Sonradan bakılarak seçilen en iyi sabit nokta -88,7 dBm, her an en iyi noktayı bilen "kâhin" ise -57,8 dBm sağlıyor.

![Test pişmanlığı](reports/figures/model_2_test_pismanlik.png)
![Zaman sırasıyla akış](reports/figures/model_4_sirali_akis.png)

### Yorum

- **Ayarlı UCB1** en düşük pişmanlığı veriyor ve en iyi sabit noktaya 1,3 dB kadar yaklaşıyor.
- **c parametresi kritik.** Ödüller küçük ve seyrek olduğu için teorik c=√2 aşırı keşif yapıyor. Eğitimde ayarlanan c, pişmanlığı 4 kat azalttı.
- **Gerçek akışta ortam değişiyor.** Kullanıcı dolaştıkça en iyi nokta değişiyor. Geçmişi unutabilen **Sliding-Window UCB**, en iyi sabit noktadan yaklaşık **17 dB daha iyi** sinyal sağlıyor.
- **Bağlam işe yarıyor.** Kat bilgisini kullanan UCB, pişmanlığı 118'den 34'e indiriyor.

Metrik seçimi: Bandit problemlerinde etiket olmadığı için accuracy veya F1 yerine **kümülatif pişmanlık**, **ortalama ödül** ve **en iyi kolu seçme oranı** kullanılır.

## Kaynaklar

- Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). *Finite-time Analysis of the Multiarmed Bandit Problem.* Machine Learning, 47, 235–256.
- Garivier, A., & Moulines, E. (2011). *On Upper-Confidence Bound Policies for Switching Bandit Problems.* ALT 2011.
- Torres-Sospedra, J. vd. (2014). *UJIIndoorLoc: A New Multi-building and Multi-floor Database for WLAN Fingerprint-based Indoor Localization Problems.* IPIN 2014.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2. baskı), Bölüm 2.
