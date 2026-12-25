# 📡 UCB ile Kablosuz Kanal ve Ağ Seçimi

**Proje konusu (6. madde): Kablosuz kanal / ağ rotası seçimi**
> *Gürültü seviyeleri bilinmeyen kanallar arasından en iyisini seçen bir ajan yaz (bilişsel radyo problemi). Gecikmeye göre sunucu seçen bir yük dengeleyici de aynı mantıkla kurulabilir.*

Kalitesi bilinmeyen seçenekler arasından en iyisini **deneyerek** bulmak, bir **çok kollu kumar makinesi (multi-armed bandit)** problemidir. Projede bu problemi **Üst Güven Sınırı (Upper Confidence Bound, UCB)** algoritmasıyla üç senaryoda çözüyoruz. Üçünde de **aynı `UCB1` sınıfı** kullanılıyor:

| # | Senaryo | Kol | Ödül | Veri | Notebook |
|---|---|---|---|---|---|
| 1 | **Wi-Fi erişim noktası / kanal seçimi** | 10 erişim noktası | Sinyal gücü (dBm → [0, 1]) | **Gerçek** (UCI UJIIndoorLoc) | 01, 02, 03 |
| 2 | **Bilişsel radyo** | 8 kanal | Kanal boşsa 1, birincil kullanıcıyla çarpışırsa 0 | Simülasyon | 04 |
| 3 | **Yük dengeleyici** | 5 sunucu | 1 − gecikme / 200 ms | Simülasyon | 04 |

Değerlendirme kriterleri (veri seti, ön işleme, EDA) gerçek veriyle karşılanıyor. Senaryo 2 ve 3 için açık, gerçek bir veri bulunamadığından bu senaryolar simülasyonla kuruldu. Bunun bir avantajı da var: Gerçek olasılıklar bilindiği için algoritmanın doğru kanalı ya da sunucuyu bulup bulmadığı kesin olarak ölçülebiliyor.

## Veri seti

**UJIIndoorLoc** — UCI Machine Learning Repository ([bağlantı](https://archive.ics.uci.edu/dataset/310/ujiindoorloc), CC BY 4.0)

- 19.937 ölçüm × 529 sütun: 520 erişim noktasının sinyal gücü (dBm), kat, bina, telefon, kullanıcı, zaman.
- Hücrelerin %96,5'i **"algılanmadı" (100)** koduyla dolu. Verideki asıl eksik değer problemi bu.
- Ayrıntılar için: [`docs/veri_sozlugu.md`](docs/veri_sozlugu.md)

## Problemin bandit olarak tanımı (Senaryo 1, gerçek veri)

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
│   ├── 03_ucb_model.ipynb      # Parametre ayarı, test, metrikler, yorum
│   └── 04_kanal_ve_yuk_dengeleyici.ipynb  # Bilişsel radyo ve yük dengeleyici
├── reports/
│   ├── figures/                # Tüm grafikler
│   ├── sonuclar.csv            # Wi-Fi sonuçları
│   └── sonuclar_simulasyon.csv # Kanal ve sunucu sonuçları
├── src/
│   ├── config.py               # Tüm sabitler
│   ├── veri_isleme.py          # Ön işleme hattı
│   ├── agents.py               # Rastgele, Round-robin, ε-greedy, UCB1, SW-UCB, D-UCB, kat bazlı UCB
│   ├── environments.py         # ReplayEnv (gerçek veri), ChannelEnv (bilişsel radyo), RouteEnv (sunucu)
│   └── simulation.py           # Çok tekrarlı deney çalıştırıcı
├── tests/test_proje.py         # 14 birim testi
├── PLAN.md                     # Proje planı ve kriter eşleştirmesi
└── requirements.txt
```

## Kurulum ve çalıştırma

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python -m src.veri_isleme        # data/processed/ üretir
jupyter notebook                 # notebooks/ klasöründeki 01 → 02 → 03 → 04'ü sırayla çalıştır
pytest                           # testler
streamlit run app/app.py         # canlı demo
```

## Canlı demo (`streamlit run app/app.py`)

| Sekme | İçerik |
|---|---|
| 🏠 Proje | Problem, restoran benzetmesi, UCB formülünün parça parça açıklaması, proje akışı, sözlük |
| 📡 Veri | Veri özeti, seçilen 10 erişim noktası, kat × sinyal ısı haritası, zaman içinde sinyal |
| 🔍 UCB Adım Adım | Algoritmanın her adımda neden o noktayı seçtiği (sömürü mü keşif mi), puan tablosu |
| 🎮 Simülasyon | Algoritmaları gerçek Wi-Fi test verisinde yarıştırma, etkileşimli grafikler ve otomatik yorum |
| 📻 Kanal & Sunucu | Bilişsel radyo (sabit ve değişen kanallar) ve yük dengeleyici senaryoları |
| 🏆 Sonuçlar | Ana bulgular, sonuç tablosu ve raporlanan grafikler |

## Ön işleme (veri sızıntısını önleyen sıra)

1. **Temizleme:** 100 → NaN, 637 tekrar eden satır atıldı, bina 0 seçildi, hiç algılanmayan noktalar atıldı.
2. **Zamana göre ayrım:** İlk %70 eğitim (3.671 ölçüm), son %30 test (1.574 ölçüm). Karıştırma yapılmadı.
3. **Kol seçimi (sadece eğitimden):** En sık görülen ve birbirinin kopyası olmayan (korelasyon < 0,8) 10 erişim noktası seçildi.
4. **Eksik değer doldurma:** "Algılanmadı" değeri **-110 dBm** ("sinyal yok") ile dolduruldu. Ortalamayla doldurmak görünmeyen bir noktayı olduğundan iyi gösterirdi.
5. **Ölçekleme:** `MinMaxScaler`, **sadece eğitime** fit edildi (-110 dBm → 0, -33 dBm → 1). Tüm noktalar için tek ölçek kullanıldı ki noktalar arasındaki güç farkı korunsun.
6. **Encoding:** `FLOOR` ve `PHONEID` için one-hot. Kat bilgisi bağlamlı UCB'de kullanıldı.

## Sonuçlar: Senaryo 1, Wi-Fi erişim noktası (gerçek veri, test, 30 tekrar)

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

## Sonuçlar: Senaryo 2–3, bilişsel radyo ve yük dengeleyici (simülasyon, 30 tekrar)

Parametreler **ayar tohumlarında** (0–29) seçildi, sonuçlar hiç görülmemiş **değerlendirme tohumlarında** (1000–1029) raporlandı. Bu, simülasyonda veri sızıntısını önlemenin karşılığı. Ayar kriteri "ortalama + standart sapma" oldu; böylece ortalamada iyi görünen ama bazen yanlış kola takılan riskli c değerleri elendi.

| Senaryo | Algoritma | Pişmanlık ↓ | Sonuç | En iyi seçim % ↑ |
|---|---|---|---|---|
| Bilişsel radyo, sabit kanallar | Rastgele | 2.252 ± 13 | %52,4 başarılı iletim | 12,6 |
| | ε-greedy (ε=0,1) | 269 ± 47 | %72,3 | 91,3 |
| | UCB1 (c=√2) | 386 ± 32 | %71,1 | 92,6 |
| | **UCB1 (c=0,5)** | **64 ± 13** | **%74,3** (üst sınır %75) | **99,4** |
| Bilişsel radyo, değişen kanallar | ε-greedy | 2.767 ± 507 | %67,4 | |
| | UCB1 (c=0,5) | 1.219 ± 413 | %75,1 | |
| | **SW-UCB (w=2000)** | **611 ± 118** | **%78,1** | |
| | D-UCB (γ=0,999) | 763 ± 53 | %77,4 | |
| Yük dengeleyici | Round-robin | 1.180 | 81,6 ms | 20,0 |
| | ε-greedy (ε=0,1) | 121 ± 6 | 60,4 ms | 92,1 |
| | **UCB1 (c=0,1)** | **4 ± 1** | **58,1 ms** (en hızlı: 58 ms) | **100** |

![Değişen kanallar](reports/figures/sim_3_kanal_degisen.png)
![Yük dengeleyici](reports/figures/sim_4_sunucu.png)

- **Bilişsel radyo:** UCB doğru kanalı %99,4 oranında buluyor. Birincil kullanıcı kanal değiştirdiğinde klasik UCB1 yaklaşık 5.000 deneme boyunca eski kanala takılı kalıyor; SW-UCB ise birkaç yüz denemede toparlanıyor ve pişmanlığı yarıya indiriyor.
- **Yük dengeleyici:** UCB, round-robin'e göre yanıt süresini **%29 kısaltıyor** (81,6 → 58,1 ms) ve en hızlı sunucunun performansına ulaşıyor.
- **Ortak sonuç:** Aynı `UCB1` sınıfı üç farklı problemi hiç değiştirilmeden çözdü. 6. maddedeki *"aynı mantıkla kurulabilir"* ifadesinin uygulamadaki karşılığı bu.

Metrik seçimi: Bandit problemlerinde etiket olmadığı için accuracy veya F1 yerine **kümülatif pişmanlık**, **ortalama ödül** ve **en iyi kolu seçme oranı** kullanılır.

## Kaynaklar

- Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). *Finite-time Analysis of the Multiarmed Bandit Problem.* Machine Learning, 47, 235–256.
- Garivier, A., & Moulines, E. (2011). *On Upper-Confidence Bound Policies for Switching Bandit Problems.* ALT 2011.
- Torres-Sospedra, J. vd. (2014). *UJIIndoorLoc: A New Multi-building and Multi-floor Database for WLAN Fingerprint-based Indoor Localization Problems.* IPIN 2014.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2. baskı), Bölüm 2.
