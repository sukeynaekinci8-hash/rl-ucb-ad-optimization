# Veri Sözlüğü — UJIIndoorLoc

**Kaynak:** UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/310/ujiindoorloc
**Lisans:** CC BY 4.0
**Atıf:** Torres-Sospedra, J. vd. (2014). *UJIIndoorLoc: A New Multi-building and Multi-floor Database for WLAN Fingerprint-based Indoor Localization Problems.* IPIN 2014.

## Ham dosyalar (`data/raw/`)

| Dosya | Satır | Kullanım |
|---|---|---|
| `trainingData.csv` | 19.937 | Projedeki tüm deneyler (bina 0) |
| `validationData.csv` | 1.111 | Veri setinin orijinal parçası, eksiksiz teslim için saklandı. Kullanıcıları ve zamanı farklı olduğu için bu projede kullanılmadı. |

## Sütunlar

| Sütun | Tip | Açıklama |
|---|---|---|
| `WAP001` … `WAP520` | int | Erişim noktasının sinyal gücü (RSSI, dBm). -104 ile 0 arası; **100 = algılanmadı** |
| `LONGITUDE`, `LATITUDE` | float | Konum (UTM, metre) |
| `FLOOR` | kategorik | Kat (0–4) |
| `BUILDINGID` | kategorik | Bina (0–2) |
| `SPACEID` | kategorik | Oda / alan kimliği |
| `RELATIVEPOSITION` | kategorik | 1 = oda içi, 2 = kapı önü |
| `USERID` | kategorik | Ölçümü yapan kullanıcı |
| `PHONEID` | kategorik | Kullanılan telefon |
| `TIMESTAMP` | int | UNIX zaman damgası (saniye) |

## İşlenmiş dosyalar (`data/processed/`)

`notebooks/02_on_isleme.ipynb` veya `python -m src.veri_isleme` ile üretilir.

| Sütun | Açıklama |
|---|---|
| `TIMESTAMP`, `FLOOR` | Ham veriden |
| `dbm_WAPxxx` | Seçilen 10 erişim noktasının dBm değeri (algılanmadı → -110) |
| `r_WAPxxx` | Bandit ödülü: dBm'in eğitimden öğrenilen Min-Max ile [0, 1]'e ölçeklenmiş hâli |
| `FLOOR_k`, `PHONE_k` | One-hot kodlanmış kat ve telefon |

`meta.json`: seçilen kollar, ölçekleyici aralığı, eğitim/test boyutları ve zaman aralıkları.
