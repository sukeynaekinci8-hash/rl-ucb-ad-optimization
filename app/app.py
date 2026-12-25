"""UCB ile Wi-Fi Erişim Noktası Seçimi — sınıf sunumu için etkileşimli demo.

Proje kök klasöründen çalıştır:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.agents import (DiscountedUCB, EpsilonGreedy, PerContextUCB, RandomAgent, RoundRobin,
                        SlidingWindowUCB, UCB1)
from src.environments import ChannelEnv, ReplayEnv, RouteEnv
from src.simulation import run_contextual, run_experiment
from src.veri_isleme import floor_context, load_processed, reward_matrix

# ----------------------------------------------------------------------------
# Sayfa ayarları ve stil
# ----------------------------------------------------------------------------
st.set_page_config(page_title="UCB ile Kablosuz Kanal Seçimi", page_icon="📡", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.hero {background: linear-gradient(120deg, #1d3b6e 0%, #16213a 55%, #0e1117 100%);
       border: 1px solid #2a3a5c; border-radius: 18px; padding: 28px 32px; margin-bottom: 18px;}
.hero h1 {margin: 0 0 6px 0; font-size: 2.2rem;}
.hero p {margin: 0; font-size: 1.05rem; color: #c9d3e6;}
.kart {background: #161B26; border: 1px solid #263046; border-radius: 14px; padding: 18px 20px; height: 100%;}
.kart h4 {margin: 0 0 8px 0; font-size: 1.05rem;}
.kart p, .kart li {color: #c4cbd8; font-size: 0.95rem; margin-bottom: 4px;}
.adim {background: #161B26; border: 1px solid #263046; border-radius: 12px; padding: 12px; text-align: center; height: 100%;}
.adim .no {display: inline-block; background: #4F9DFF; color: #0E1117; font-weight: 700;
           border-radius: 50%; width: 28px; height: 28px; line-height: 28px; margin-bottom: 6px;}
.adim .baslik {font-weight: 600; font-size: 0.95rem;}
.adim .alt {color: #9aa4b6; font-size: 0.82rem;}
.not {background: #13233d; border-left: 4px solid #4F9DFF; border-radius: 8px; padding: 12px 16px; color: #d4dcea;}
.kazanan {background: #12301f; border-left: 4px solid #2fbf71; border-radius: 8px; padding: 12px 16px; color: #d7efe1;}
.terim {background: #161B26; border: 1px solid #263046; border-radius: 12px; padding: 14px 16px;}
.terim code {font-size: 1rem;}
div[data-testid="stMetric"] {background: #161B26; border: 1px solid #263046; border-radius: 12px; padding: 12px 16px;}
</style>
""", unsafe_allow_html=True)

RENK = {
    "Rastgele": "#8a94a6",
    "ε-greedy": "#f5a524",
    "UCB1": "#4F9DFF",
    "SW-UCB": "#2fbf71",
    "Kat bazlı UCB": "#c07cff",
    "Round-robin": "#8a94a6",
    "D-UCB": "#ff7a59",
}


def renk(ad):
    for k, v in RENK.items():
        if ad.startswith(k):
            return v
    return "#cccccc"


def stil(fig, h=420):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=60, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#161B26",
                      legend=dict(orientation="h", y=-0.15, yanchor="top", x=0),
                      font=dict(size=13), title=dict(y=0.97))
    fig.update_xaxes(gridcolor="#263046")
    fig.update_yaxes(gridcolor="#263046")
    return fig


def kalite(dbm):
    if dbm >= -67:
        return "🟢 Mükemmel"
    if dbm >= -80:
        return "🟡 İyi"
    if dbm >= -90:
        return "🟠 Zayıf"
    if dbm > -109:
        return "🔴 Çok zayıf"
    return "⚫ Sinyal yok"


# ----------------------------------------------------------------------------
# Veri
# ----------------------------------------------------------------------------
@st.cache_data
def veri():
    train, test, meta = load_processed()
    return train, test, meta


train, test, meta = veri()
ARMS = meta["arms"]
K = len(ARMS)
R_TRAIN, R_TEST = reward_matrix(train, ARMS), reward_matrix(test, ARMS)
LO, HI = meta["scaler_min_dbm"], meta["scaler_max_dbm"]
to_dbm = lambda r: LO + np.asarray(r) * (HI - LO)
MODEL = {}
model_yolu = config.MODEL_DIR / "ucb_model.json"
if model_yolu.exists():
    import json
    MODEL = json.loads(model_yolu.read_text(encoding="utf-8"))
BEST_C = float(MODEL.get("c", 0.1))
BEST_EPS = float(MODEL.get("epsilon_karsilastirma", 0.05))
BEST_W = int(MODEL.get("sw_pencere", 200))

# ----------------------------------------------------------------------------
# Başlık
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>📡 UCB ile Kablosuz Kanal ve Ağ Seçimi</h1>
  <p><b>Proje konusu 6:</b> Kablosuz kanal / ağ rotası seçimi · Pekiştirmeli öğrenme · Çok kollu kumar makinesi (multi-armed bandit) · Üst Güven Sınırı (UCB)<br>
  Gerçek veri: <b>UJIIndoorLoc</b> (UCI) Wi-Fi ölçümleri &nbsp;·&nbsp; Ek senaryolar: bilişsel radyo ve yük dengeleyici</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🧭 Nasıl gezinilir?")
    st.markdown(
        "1. **🏠 Proje** sekmesinden problemi ve UCB'yi öğren\n"
        "2. **📡 Veri** sekmesinde erişim noktalarını tanı\n"
        "3. **🔍 UCB Adım Adım** ile algoritmanın nasıl karar verdiğini izle\n"
        "4. **🎮 Simülasyon** sekmesinde algoritmaları gerçek Wi-Fi verisinde yarıştır\n"
        "5. **📻 Kanal & Sunucu** sekmesinde bilişsel radyo ve yük dengeleyiciyi dene\n"
        "6. **🏆 Sonuçlar** sekmesinde proje bulgularını gör"
    )
    st.divider()
    st.markdown("### 📋 Proje künyesi")
    st.markdown(
        f"- **Bina:** {meta['building']}\n"
        f"- **Erişim noktası (kol):** {K}\n"
        f"- **Eğitim ölçümü:** {meta['n_train']:,}\n"
        f"- **Test ölçümü:** {meta['n_test']:,}\n"
        f"- **Ayarlı c:** {BEST_C}\n"
    )
    st.caption("Tüm simülasyonlar **test** verisi üzerinde çalışır. Parametreler eğitim verisinde ayarlandı.")

sek = st.tabs(["🏠 Proje", "📡 Veri", "🔍 UCB Adım Adım", "🎮 Simülasyon", "📻 Kanal & Sunucu", "🏆 Sonuçlar"])

# ============================================================================
# 1) PROJE
# ============================================================================
with sek[0]:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="kart"><h4>❓ Problem</h4>
        <p>Telefonun bina içinde dolaşıyor ve çevresinde <b>10 Wi-Fi erişim noktası</b> var.
        Hangisinin en güçlü sinyali verdiğini <b>önceden bilmiyor</b>.</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="kart"><h4>🤔 Neden zor?</h4>
        <p>Telefon her an <b>sadece bağlandığı</b> noktanın sinyalini görür. Diğerlerini görmek için onları
        <b>denemesi</b> gerekir; ama kötü bir noktayı denemek o anki bağlantıyı kötüleştirir.</p></div>""",
                    unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="kart"><h4>💡 Çözüm: UCB</h4>
        <p>Her noktaya "şimdiye kadarki başarısı + belirsizlik bonusu" puanı ver, en yüksek puanlıyı seç.
        Az denenen noktalar bonus kazanır, iyi olanlar ortalamasıyla öne çıkar.</p></div>""",
                    unsafe_allow_html=True)

    st.markdown("#### 🍽️ Günlük hayattan bir benzetme")
    st.markdown("""<div class="not">Yeni taşındığın bir şehirde 10 restoran var. Her akşam birine gidiyorsun.
    Hep aynı restorana gidersen daha iyisini hiç keşfedemezsin (<b>sömürü</b>). Her akşam başka birine gidersen de
    iyi olanı bulsan bile tadını çıkaramazsın (<b>keşif</b>). UCB'nin cevabı şu: <b>"Az denediğim restoranlara
    şans tanı, ama iyi olduğu kanıtlananı da ihmal etme."</b> Projede restoran = erişim noktası, lezzet = sinyal gücü.
    </div>""", unsafe_allow_html=True)

    st.markdown("#### 🧮 UCB formülü, parça parça")
    st.latex(r"a_t = \arg\max_a \Big[\; \underbrace{\hat{Q}(a)}_{\text{şimdiye kadarki ortalama}}"
             r" \;+\; \underbrace{c\sqrt{\tfrac{\ln t}{N(a)}}}_{\text{belirsizlik bonusu}} \;\Big]")
    t1, t2, t3, t4 = st.columns(4)
    terimler = [
        ("Q̂(a)", "Erişim noktası **a**'nın bugüne kadar verdiği ortalama ödül. Yüksekse \"bu nokta iyi\" demektir. → **sömürü**"),
        ("N(a)", "**a** noktasının kaç kez seçildiği. Az seçildiyse hakkında az bilgi var, yani belirsizlik yüksek."),
        ("ln t", "Toplam adım sayısının logaritması. Zaman geçtikçe yavaşça büyür; uzun süre denenmeyen noktayı tekrar denemeye iter."),
        ("c", f"Keşif katsayısı. Büyük c = çok keşif, küçük c = hızlı karar. Bu projede eğitim verisinde **c = {BEST_C}** seçildi."),
    ]
    for col, (ad, ack) in zip([t1, t2, t3, t4], terimler):
        with col:
            st.markdown(f"<div class='terim'><code>{ad}</code></div>", unsafe_allow_html=True)
            st.markdown(ack)

    st.markdown("#### 🛠️ Projenin akışı")
    adimlar = [
        ("Ham veri", "19.937 ölçüm, 520 erişim noktası"),
        ("Temizleme", "100 → NaN, tekrarlar silindi"),
        ("Zamana göre ayrım", "%70 eğitim, %30 test"),
        ("Doldurma ve ölçekleme", "-110 dBm, Min-Max → [0, 1]"),
        ("UCB'yi eğit", "c parametresi eğitimde ayarlandı"),
        ("Testte değerlendir", "pişmanlık, ortalama sinyal"),
    ]
    cols = st.columns(len(adimlar))
    for i, (col, (b, a)) in enumerate(zip(cols, adimlar), 1):
        with col:
            st.markdown(f"<div class='adim'><div class='no'>{i}</div><div class='baslik'>{b}</div>"
                        f"<div class='alt'>{a}</div></div>", unsafe_allow_html=True)

    st.markdown("#### 🎯 Proje konusu (6. madde) nasıl karşılanıyor?")
    st.markdown("""
| Konudaki ifade | Projedeki karşılığı | Nerede |
|---|---|---|
| *Kalitesi bilinmeyen kanallar arasından en iyisini seçen ajan* | Sinyal gücü bilinmeyen 10 Wi-Fi erişim noktası, **gerçek veri** | 📡 Veri · 🔍 Adım Adım · 🎮 Simülasyon |
| *Bilişsel radyo problemi* | Birincil kullanıcının meşgul ettiği 8 kanal; kullanıcı hareket edince en iyi kanal değişiyor | 📻 Kanal & Sunucu |
| *Gecikmeye göre sunucu seçen yük dengeleyici* | Gecikmesi bilinmeyen 5 sunucu; UCB ile round-robin karşılaştırması | 📻 Kanal & Sunucu |
| *Aynı mantıkla kurulabilir* | Üç senaryoda da **aynı `UCB1` sınıfı** kullanıldı; sadece ortam değişti | `src/agents.py` |
""")
    st.write("")
    with st.expander("📖 Sözlük: projede geçen terimler"):
        st.markdown("""
| Terim | Anlamı |
|---|---|
| **Kol (arm)** | Seçilebilecek seçeneklerden biri. Burada bir Wi-Fi erişim noktası. |
| **Ödül (reward)** | Seçimden sonra alınan geri bildirim. Burada 0–1 aralığına ölçeklenmiş sinyal gücü. |
| **RSSI / dBm** | Sinyal gücü. 0'a yakın = güçlü (-50 çok iyi), -90 altı = zayıf. |
| **Keşif (exploration)** | Bilgi toplamak için az bilinen seçenekleri denemek. |
| **Sömürü (exploitation)** | En iyi bilinen seçeneği kullanmak. |
| **Pişmanlık (regret)** | En iyi nokta seçilseydi alınacak ödül − alınan ödül, toplamı. Düşük = iyi. |
| **ε-greedy** | Zamanın %ε'unda rastgele, kalanında en iyi bilineni seçen basit yöntem. |
| **Sliding-Window UCB** | Sadece son *w* ölçümü hatırlayan UCB. Değişen ortamlara uyum sağlar. |
| **Discounted UCB** | Eski gözlemlerin ağırlığını her adımda biraz azaltan UCB. |
| **Bilişsel radyo** | Lisanslı kullanıcıların boş bıraktığı kanalları akıllıca kullanan telsiz sistemi. |
| **Birincil kullanıcı** | Kanalın lisans sahibi. Kanalı kullanıyorsa ikincil kullanıcının iletimi çarpışır. |
| **Round-robin** | İstekleri sunuculara sırayla dağıtan, hiç öğrenmeyen klasik yük dengeleme yöntemi. |
""")

# ============================================================================
# 2) VERİ
# ============================================================================
with sek[1]:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Toplam ölçüm", "19.937")
    m2.metric("Erişim noktası", "520")
    m3.metric("Algılanmadı oranı", "%96,5")
    m4.metric(f"Bina {meta['building']} ölçümü", f"{meta['n_train'] + meta['n_test']:,}".replace(",", "."))
    m5.metric("Seçilen kol", K)

    st.markdown("""<div class="not">Her satır, bir telefonun belli bir anda yaptığı tarama. O anda 520 erişim noktasından
    hangilerini ve ne güçte gördüğü kayıtlı. Görmediği noktalar <b>100</b> koduyla yazılmış; projede bunu
    "sinyal yok" (<b>-110 dBm</b>) olarak ele aldık.</div>""", unsafe_allow_html=True)
    st.write("")

    st.markdown("#### 📡 Seçilen 10 erişim noktası")
    dbm_tr = train[[f"dbm_{a}" for a in ARMS]].to_numpy()
    dbm_te = test[[f"dbm_{a}" for a in ARMS]].to_numpy()
    tablo = pd.DataFrame({
        "Erişim noktası": ARMS,
        "Eğitimde görülme %": (dbm_tr > -110).mean(0) * 100,
        "Eğitim ort. dBm": dbm_tr.mean(0),
        "Testte görülme %": (dbm_te > -110).mean(0) * 100,
        "Test ort. dBm": dbm_te.mean(0),
        "Görüldüğünde ort. dBm": [dbm_te[:, i][dbm_te[:, i] > -110].mean() for i in range(K)],
    })
    tablo["Görüldüğünde kalite"] = tablo["Görüldüğünde ort. dBm"].map(kalite)
    st.dataframe(tablo.round(1), hide_index=True, width="stretch")

    sol, sag = st.columns(2)
    with sol:
        en_iyi = int(np.argmax(dbm_te.mean(0)))
        fig = go.Figure(go.Bar(
            x=ARMS, y=dbm_te.mean(0) + 110, base=-110,
            marker_color=["#2fbf71" if i == en_iyi else "#4F9DFF" for i in range(K)],
            text=[f"{v:.1f}" for v in dbm_te.mean(0)], textposition="outside",
            hovertemplate="%{x}<br>ortalama: %{text} dBm<extra></extra>"))
        fig.update_yaxes(title="Ortalama sinyal (dBm)", range=[-112, -80])
        fig.update_layout(title="Testte ortalama sinyal (yeşil = en iyi)")
        st.plotly_chart(stil(fig), width="stretch")
        with st.expander("Bu grafik ne anlatıyor?"):
            st.markdown(f"Çubuk ne kadar **yukarıdaysa** o erişim noktası ortalamada o kadar güçlü. "
                        f"Testte en iyisi **{ARMS[en_iyi]}**. Algoritmanın bunu **bilmeden** bulması gerekiyor. "
                        "Ortalamalar düşük görünüyor çünkü nokta görülmediğinde -110 dBm sayılıyor.")
    with sag:
        hepsi = pd.concat([train, test])
        kat = hepsi.groupby("FLOOR")[[f"dbm_{a}" for a in ARMS]].mean()
        fig = go.Figure(go.Heatmap(
            z=kat.to_numpy(), x=ARMS, y=[f"Kat {f}" for f in kat.index],
            colorscale="Viridis", text=np.round(kat.to_numpy()).astype(int), texttemplate="%{text}",
            colorbar=dict(title="dBm")))
        fig.update_layout(title="Kat × erişim noktası: ortalama sinyal")
        st.plotly_chart(stil(fig), width="stretch")
        with st.expander("Bu grafik ne anlatıyor?"):
            st.markdown("Her satır bir kat. **Parlak** kutular güçlü sinyal demek. Dikkat: Her katta en parlak kutu "
                        "**farklı bir sütunda**. Yani en iyi erişim noktası, kullanıcının bulunduğu kata göre değişiyor. "
                        "Bu yüzden simülasyonda **kat bilgisini kullanan UCB** de var.")

    st.markdown("#### ⏱️ Zaman içinde sinyal: ortam sabit mi?")
    secili = st.multiselect("Erişim noktası seç", ARMS, default=[ARMS[0], ARMS[2], ARMS[4]], key="zaman_ap")
    pencere = st.slider("Hareketli ortalama penceresi (ölçüm)", 10, 200, 50, 10, key="zaman_w")
    if secili:
        fig = go.Figure()
        for a in secili:
            s = test[f"dbm_{a}"].rolling(pencere, min_periods=1).mean()
            fig.add_trace(go.Scatter(y=s, mode="lines", name=a, line=dict(width=2)))
        fig.update_layout(title="Test döneminde (zaman sırasıyla) sinyal gücü", xaxis_title="Ölçüm sırası",
                          yaxis_title="dBm")
        st.plotly_chart(stil(fig, 380), width="stretch")
        st.caption("Kullanıcı binada dolaştıkça bir noktanın sinyali yükselip alçalıyor; en iyi nokta zamanla "
                   "değişiyor. Simülasyondaki \"zaman sırasıyla\" modu tam olarak bu durumu test ediyor.")

# ============================================================================
# 3) UCB ADIM ADIM
# ============================================================================
@st.cache_data(show_spinner=False)
def ucb_gecmisi(c, adim, seed):
    agent = UCB1(K, c=c, seed=seed)
    env = ReplayEnv(R_TEST, seed=seed)
    kayit = []
    for _ in range(adim):
        Q, N = agent.values.copy(), agent.counts.copy()
        t = max(agent.t, 1)
        bonus = np.where(N > 0, c * np.sqrt(np.log(t) / np.maximum(N, 1)), np.nan)
        a = agent.select()
        r = env.pull(a)
        agent.update(a, r)
        kayit.append({"Q": Q, "N": N, "bonus": bonus, "secim": a, "odul": r})
    return kayit


with sek[2]:
    st.markdown("""<div class="not">Bu bölümde UCB'nin <b>her adımda neden o erişim noktasını seçtiğini</b> görebilirsin.
    Kaydırıcıyı hareket ettir: Mavi kısım şimdiye kadarki ortalama (sömürü), turuncu kısım belirsizlik bonusu (keşif).
    Toplamı en yüksek olan seçilir.</div>""", unsafe_allow_html=True)
    st.write("")
    k1, k2, k3 = st.columns([1, 1, 2])
    c_adim = k1.select_slider("Keşif katsayısı c", [0.05, 0.1, 0.2, 0.5, 1.0, 1.41], value=BEST_C
                              if BEST_C in [0.05, 0.1, 0.2, 0.5, 1.0, 1.41] else 0.1, key="adim_c")
    tohum = k2.number_input("Rastgelelik tohumu", 0, 999, 7, key="adim_seed")
    TOPLAM = 300
    gecmis = ucb_gecmisi(c_adim, TOPLAM, int(tohum))
    t = k3.slider("Adım", 1, TOPLAM, 25, key="adim_t")
    g = gecmis[t - 1]
    a = g["secim"]

    if t <= K:
        neden = (f"<b>Başlangıç turu:</b> UCB önce her erişim noktasını <b>bir kez</b> dener; henüz hiç bilgi yok. "
                 f"Bu adımda sıra <b>{ARMS[a]}</b>'da.")
    else:
        en_iyi_q = int(np.nanargmax(g["Q"]))
        if a == en_iyi_q:
            neden = (f"<b>Sömürü:</b> {ARMS[a]} şimdiye kadarki <b>en yüksek ortalamaya</b> sahip "
                     f"(Q̂ = {g['Q'][a]:.3f}). Bonusu da eklenince toplam puanı en yüksek kaldı.")
        else:
            neden = (f"<b>Keşif:</b> {ARMS[a]}'nın ortalaması en yüksek değil (Q̂ = {g['Q'][a]:.3f}; en yüksek "
                     f"{ARMS[en_iyi_q]}: {g['Q'][en_iyi_q]:.3f}). Ama sadece <b>{int(g['N'][a])} kez</b> denendiği için "
                     f"belirsizlik bonusu büyük (+{g['bonus'][a]:.3f}). UCB \"belki sandığımdan iyidir\" diyerek "
                     "onu deniyor.")

    s1, s2, s3 = st.columns(3)
    s1.metric("Seçilen erişim noktası", ARMS[a])
    s2.metric("Alınan sinyal", f"{to_dbm(g['odul']):.0f} dBm")
    s2.caption(f"Kalite: {kalite(float(to_dbm(g['odul'])))}")
    s3.metric("Karar türü", "Başlangıç" if t <= K else ("Sömürü" if a == int(np.nanargmax(g["Q"])) else "Keşif"))
    st.markdown(f"<div class='kazanan'>{neden}</div>", unsafe_allow_html=True)
    st.write("")

    Q = np.nan_to_num(g["Q"])
    B = np.nan_to_num(g["bonus"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=ARMS, y=Q, name="Q̂(a): ortalama (sömürü)", marker_color="#4F9DFF"))
    fig.add_trace(go.Bar(x=ARMS, y=B, name="bonus: belirsizlik (keşif)", marker_color="#f5a524"))
    if t > K:
        fig.add_annotation(x=ARMS[a], y=Q[a] + B[a], text="◀ seçildi", showarrow=True, arrowhead=2,
                           ax=40, ay=-30, font=dict(color="#2fbf71", size=14))
    fig.update_layout(barmode="stack", title=f"Adım {t}: her erişim noktasının UCB puanı",
                      yaxis_title="Puan = Q̂ + bonus")
    st.plotly_chart(stil(fig, 420), width="stretch")

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Bu adımdaki karar tablosu**")
        tab = pd.DataFrame({"Erişim noktası": ARMS, "Kaç kez denendi N(a)": g["N"].astype(int),
                            "Ortalama Q̂(a)": g["Q"], "Bonus": g["bonus"], "UCB puanı": g["Q"] + g["bonus"]})
        st.dataframe(tab.round(3), hide_index=True, width="stretch")
    with d2:
        secimler = np.array([h["secim"] for h in gecmis[:t]])
        say = np.bincount(secimler, minlength=K)
        fig = go.Figure(go.Bar(x=ARMS, y=say, marker_color=["#2fbf71" if i == a else "#4F9DFF" for i in range(K)]))
        fig.update_layout(title=f"İlk {t} adımda kaç kez seçildi?", yaxis_title="Seçim sayısı")
        st.plotly_chart(stil(fig, 330), width="stretch")
    st.caption("İpucu: Adımı 300'e çekince UCB'nin büyük çoğunlukla bir iki noktaya yoğunlaştığını görürsün. "
               "c'yi 1.41 yapınca keşfin ne kadar arttığına bak.")

# ============================================================================
# 6) SONUÇLAR
# ============================================================================
with sek[5]:
    st.markdown("#### 🔑 Dört ana bulgu")
    b1, b2 = st.columns(2)
    with b1:
        st.markdown("""<div class="kart"><h4>1️⃣ Ayarlı UCB en iyi algoritma</h4>
        <p>Pişmanlık <b>26</b>. ε-greedy'de 43, rastgele seçimde 145. Kullanıcıya en iyi sabit noktaya çok yakın
        (-90,0 / -88,7 dBm) sinyal sağlıyor.</p></div>""", unsafe_allow_html=True)
        st.write("")
        st.markdown("""<div class="kart"><h4>3️⃣ Ortam değişince unutmak gerekiyor</h4>
        <p>Zaman sırasıyla oynatılan testte Sliding-Window UCB <b>-71,5 dBm</b> sağladı. Klasik UCB1'de bu değer
        -89,1 dBm. Fark, en iyi sabit noktaya göre yaklaşık <b>17 dB</b>.</p></div>""", unsafe_allow_html=True)
    with b2:
        st.markdown("""<div class="kart"><h4>2️⃣ c parametresi kritik</h4>
        <p>Ders kitabındaki c = √2 değeri pişmanlığı <b>108</b>'e çıkarıyor. Eğitimde ayarlanan c = 0,1 ile
        bu değer 4 kat azalıyor.</p></div>""", unsafe_allow_html=True)
        st.write("")
        st.markdown("""<div class="kart"><h4>4️⃣ Bağlam işe yarıyor</h4>
        <p>Kat bilgisini kullanan UCB, pişmanlığı <b>118'den 34'e</b> indiriyor ve doğru noktayı bulma oranını
        %25'ten %51'e çıkarıyor.</p></div>""", unsafe_allow_html=True)

    st.write("")
    b3, b4 = st.columns(2)
    with b3:
        st.markdown("""<div class="kart"><h4>5️⃣ Bilişsel radyo: UCB doğru kanalı buluyor</h4>
        <p>Ayarlı UCB (c = 0,5) son 1000 denemede en iyi kanalı <b>%99,4</b> oranında seçiyor; pişmanlığı
        <b>64</b> (rastgele: 2.252). Kanallar değişince SW-UCB pişmanlığı klasik UCB'ye göre <b>yarıya</b> indiriyor
        (611'e karşı 1.219).</p></div>""", unsafe_allow_html=True)
    with b4:
        st.markdown("""<div class="kart"><h4>6️⃣ Yük dengeleyici: %29 daha hızlı yanıt</h4>
        <p>UCB (c = 0,1), round-robin'e göre ortalama yanıt süresini <b>81,6 ms'den 58,1 ms'ye</b> indiriyor.
        Bu, en hızlı sunucunun (58 ms) neredeyse aynısı; son 1000 isteğin %100'ü doğru sunucuya gidiyor.</p></div>""",
                    unsafe_allow_html=True)

    st.markdown("#### 📋 Sonuç tablosu: Wi-Fi erişim noktası (gerçek veri, test, 30 tekrar)")
    yol = config.REPORT_DIR / "sonuclar.csv"
    if yol.exists():
        df = pd.read_csv(yol).rename(columns={
            "senaryo": "Senaryo", "algoritma": "Algoritma", "pismanlik": "Pişmanlık ↓",
            "pismanlik_std": "± std", "ort_odul": "Ort. ödül ↑", "ort_dbm": "Ort. sinyal (dBm) ↑",
            "en_iyi_secim_yuzde": "En iyi nokta % ↑"})
        st.dataframe(df, hide_index=True, width="stretch")

    st.markdown("#### 📋 Sonuç tablosu: bilişsel radyo ve yük dengeleyici (simülasyon, 30 tekrar)")
    yol = config.REPORT_DIR / "sonuclar_simulasyon.csv"
    if yol.exists():
        df = pd.read_csv(yol).rename(columns={
            "senaryo": "Senaryo", "algoritma": "Algoritma", "pismanlik": "Pişmanlık ↓",
            "pismanlik_std": "± std", "ort_odul": "Ort. ödül ↑", "en_iyi_secim_yuzde": "En iyi seçim % ↑",
            "ort_gecikme_ms": "Ort. gecikme (ms) ↓"})
        st.dataframe(df, hide_index=True, width="stretch")

    st.markdown("#### 🖼️ Raporlanan grafikler")
    figs = [
        ("model_1_c_duyarlilik.png", "c parametresine duyarlılık (eğitim verisi)"),
        ("model_2_test_pismanlik.png", "Testte pişmanlık ve en iyi noktayı seçme oranı"),
        ("model_4_sirali_akis.png", "Zaman sırasıyla akışta alınan sinyal"),
        ("model_5_baglamli.png", "Kat bilgisinin etkisi"),
        ("sim_2_kanal_pismanlik.png", "Bilişsel radyo: durağan kanallar"),
        ("sim_3_kanal_degisen.png", "Bilişsel radyo: birincil kullanıcı hareket edince"),
        ("sim_4_sunucu.png", "Yük dengeleyici: pişmanlık ve yanıt süresi"),
    ]
    for (dosya, baslik) in figs:
        yol = config.FIG_DIR / dosya
        if yol.exists():
            st.markdown(f"**{baslik}**")
            st.image(str(yol), width="stretch")


# ============================================================================
# 5) KANAL & SUNUCU (6. madde simülasyonları)
# ============================================================================
@st.cache_data(show_spinner=False)
def simule_kanal(algos, T, runs, c, w, degisen):
    K_ch = len(config.CHANNEL_PROBS)
    cps = [T // 4, T // 2, 3 * T // 4] if degisen else []
    env = lambda s: ChannelEnv(config.CHANNEL_PROBS, change_points=cps,
                               phases=config.CHANNEL_PHASES if degisen else None, seed=s)
    fab = {
        "Rastgele": lambda s: RandomAgent(K_ch, seed=s),
        "ε-greedy": lambda s: EpsilonGreedy(K_ch, epsilon=0.1, seed=s),
        "UCB1": lambda s: UCB1(K_ch, c=c, seed=s),
        "SW-UCB": lambda s: SlidingWindowUCB(K_ch, window=w, c=c, seed=s),
        "D-UCB": lambda s: DiscountedUCB(K_ch, gamma=0.999, c=c, seed=s),
    }
    return {ad: run_experiment(fab[ad], env, T=T, runs=runs, base_seed=1_000) for ad in algos}, cps


@st.cache_data(show_spinner=False)
def simule_sunucu(algos, T, runs, c, gecikmeler):
    K_sv = len(gecikmeler)
    env = lambda s: RouteEnv(list(gecikmeler), std=config.SERVER_STD, max_latency=config.SERVER_MAX_LATENCY, seed=s)
    fab = {
        "Round-robin": lambda s: RoundRobin(K_sv, seed=s),
        "Rastgele": lambda s: RandomAgent(K_sv, seed=s),
        "ε-greedy": lambda s: EpsilonGreedy(K_sv, epsilon=0.1, seed=s),
        "UCB1": lambda s: UCB1(K_sv, c=c, seed=s),
    }
    return {ad: run_experiment(fab[ad], env, T=T, runs=runs, base_seed=1_000) for ad in algos}


def pismanlik_grafigi(sonuc, baslik, cps=()):
    fig = go.Figure()
    x = None
    for ad, r in sonuc.items():
        m, s = r.mean_regret, r.std_regret
        x = np.arange(1, len(m) + 1)
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[m + s, (m - s)[::-1]], fill="toself",
                                 fillcolor=renk(ad), opacity=0.15, line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=m, name=ad, line=dict(color=renk(ad), width=3)))
    for v in cps:
        fig.add_vline(x=v, line_dash="dot", line_color="#ff5c5c")
    fig.update_layout(title=baslik, xaxis_title="Adım", yaxis_title="Pişmanlık")
    return stil(fig)


with sek[4]:
    st.markdown("""<div class="not"><b>Proje konusu (6. madde):</b> <i>"Gürültü seviyeleri bilinmeyen kanallar arasından
    en iyisini seçen bir ajan yaz (bilişsel radyo problemi). Gecikmeye göre sunucu seçen bir yük dengeleyici de aynı
    mantıkla kurulabilir."</i><br><br>Bu sekmede iki senaryo da <b>aynı UCB koduyla</b> çalışıyor. Spektrum doluluğu ve
    sunucu gecikmesi için açık, gerçek bir veri bulunmadığından veriler <b>simülasyonla</b> üretildi. Avantajı şu:
    Gerçek olasılıkları bildiğimiz için algoritmanın doğru seçimi yapıp yapmadığını kesin olarak ölçebiliyoruz.
    Ayrıntılı analiz için: <code>notebooks/04_kanal_ve_yuk_dengeleyici.ipynb</code></div>""", unsafe_allow_html=True)
    st.write("")
    senaryo = st.radio("Senaryo", ["📻 Bilişsel radyo: kanal seçimi", "🖥️ Yük dengeleyici: sunucu seçimi"],
                       horizontal=True, label_visibility="collapsed")

    if senaryo.startswith("📻"):
        a1, a2 = st.columns([3, 2])
        with a1:
            st.markdown("""<div class="kart"><h4>📻 Senaryo</h4><p>Lisanssız bir cihaz 8 kanaldan birini seçip veri
            gönderiyor. Kanalları zaman zaman <b>lisanslı kullanıcı</b> (birincil kullanıcı) kullanıyor. Kanal boşsa
            iletim başarılı (<b>ödül 1</b>), doluysa çarpışma (<b>ödül 0</b>). Hangi kanalın ne kadar boş olduğu
            bilinmiyor.</p></div>""", unsafe_allow_html=True)
        with a2:
            p = config.CHANNEL_PROBS
            fig = go.Figure(go.Bar(x=[f"K{i + 1}" for i in range(len(p))], y=p,
                                   marker_color=["#2fbf71" if v == max(p) else "#4F9DFF" for v in p],
                                   text=[f"%{v * 100:.0f}" for v in p], textposition="outside"))
            fig.update_layout(title="Gizli gerçek: kanalların boş olma oranı")
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(stil(fig, 260), width="stretch")

        with st.form("kanal_form"):
            f1, f2, f3 = st.columns(3)
            degisen = f1.toggle("Birincil kullanıcı hareket etsin", value=False,
                                help="Açıkken en iyi kanal simülasyon boyunca 3 kez değişir (kırmızı çizgiler).")
            T_k = f1.select_slider("Adım (iletim denemesi)", [2000, 4000, 6000, 8000, 10000], 6000)
            runs_k = f2.slider("Tekrar sayısı", 1, 20, 5, key="k_runs")
            algos_k = f2.multiselect("Algoritmalar", ["Rastgele", "ε-greedy", "UCB1", "SW-UCB", "D-UCB"],
                                     default=["Rastgele", "ε-greedy", "UCB1"], key="k_algos")
            c_k = f3.slider("UCB keşif katsayısı c", 0.05, 2.0, float(config.SIM_C), 0.05, key="k_c")
            w_k = f3.slider("SW-UCB pencere", 200, 4000, 1000, 100, key="k_w")
            st.form_submit_button("▶️ Çalıştır", type="primary", width="stretch")
        if degisen and not {"SW-UCB", "D-UCB"} & set(algos_k):
            st.info("İpucu: Değişen kanallarda **SW-UCB** ve **D-UCB**'yi de seçip klasik UCB1 ile karşılaştır.")
        if algos_k:
            with st.spinner("Simülasyon çalışıyor..."):
                sonuc_k, cps = simule_kanal(tuple(algos_k), T_k, runs_k, c_k, w_k, degisen)
            basari = {ad: r.mean_reward() * 100 for ad, r in sonuc_k.items()}
            kaz = max(basari, key=basari.get)
            cols = st.columns(len(sonuc_k))
            for col, (ad, r) in zip(cols, sonuc_k.items()):
                col.metric(("🏆 " if ad == kaz else "") + ad + " · başarılı iletim", f"%{basari[ad]:.1f}")
                col.caption(f"Pişmanlık: **{r.final_regret()[0]:.0f}** · En iyi kanal: **%{r.optimal_pct(500):.0f}**")
            st.markdown(f"<div class='kazanan'>🏆 <b>{kaz}</b> iletimlerin <b>%{basari[kaz]:.1f}</b>'ini başarıyla "
                        f"gönderdi. Hep en iyi kanalı bilen biri en fazla %{max(config.CHANNEL_PROBS) * 100:.0f}"
                        f"{' (değişimlerden sonra en fazla %85)' if degisen else ''} başarı sağlayabilirdi.</div>",
                        unsafe_allow_html=True)
            st.write("")
            g1, g2 = st.columns(2)
            with g1:
                st.plotly_chart(pismanlik_grafigi(sonuc_k, "📉 Kümülatif pişmanlık (düşük = iyi)", cps), width="stretch")
            with g2:
                fig = go.Figure()
                pen = max(T_k // 30, 50)
                for ad, r in sonuc_k.items():
                    fig.add_trace(go.Scatter(y=np.convolve(r.optimal_rate.mean(0), np.ones(pen) / pen, "valid") * 100,
                                             name=ad, line=dict(color=renk(ad), width=3)))
                for v in cps:
                    fig.add_vline(x=v, line_dash="dot", line_color="#ff5c5c")
                fig.update_layout(title="🎯 En iyi kanalı seçme oranı (%)", xaxis_title="Adım")
                fig.update_yaxes(range=[0, 100])
                st.plotly_chart(stil(fig), width="stretch")
            with st.expander("Bu grafikler ne anlatıyor?"):
                st.markdown("**Soldaki** grafik, en iyi kanalı seçmemenin toplam bedeli. Düz artan çizgi öğrenmeyen bir "
                            "algoritma, yataylaşan çizgi en iyi kanalı bulan bir algoritma demek. **Sağdaki** grafik, "
                            "algoritmanın o sırada doğru kanalı ne sıklıkla seçtiğini gösterir. Kırmızı noktalı çizgiler "
                            "birincil kullanıcının kanal değiştirdiği anlar. Klasik UCB1 geçmişin tamamını hatırladığı "
                            "için bu anlardan sonra geç toparlanır; SW-UCB ve D-UCB eskiyi unuttukları için hızlı uyum sağlar.")
    else:
        b1, b2 = st.columns([3, 2])
        with b1:
            st.markdown("""<div class="kart"><h4>🖥️ Senaryo</h4><p>Gelen istekler 5 sunucudan birine yönlendiriliyor.
            Her sunucunun ortalama yanıt süresi farklı ama <b>bilinmiyor</b>; ölçümler de gürültülü (±15 ms).
            Klasik yük dengeleyiciler <b>round-robin</b> (sırayla dağıtım) kullanır ve hiç öğrenmez. UCB ise gecikmeleri
            gözleyip istekleri en hızlı sunucuya kaydırır. <b>Ödül = 1 − gecikme / 200 ms.</b></p></div>""",
                        unsafe_allow_html=True)
        with b2:
            st.markdown("**Sunucuların gizli ortalama gecikmeleri (ms)** · istersen değiştir")
            gc = st.columns(5)
            gecikmeler = tuple(int(gc[i].number_input(f"S{i + 1}", 10, 190, int(v), 5, key=f"sv{i}"))
                               for i, v in enumerate(config.SERVER_LATENCIES))
        with st.form("sunucu_form"):
            f1, f2, f3 = st.columns(3)
            T_s = f1.select_slider("İstek sayısı", [1000, 2000, 4000, 6000, 10000], 4000)
            runs_s = f1.slider("Tekrar sayısı", 1, 20, 5, key="s_runs")
            algos_s = f2.multiselect("Algoritmalar", ["Round-robin", "Rastgele", "ε-greedy", "UCB1"],
                                     default=["Round-robin", "ε-greedy", "UCB1"], key="s_algos")
            c_s = f3.slider("UCB keşif katsayısı c", 0.05, 2.0, 0.1, 0.05, key="s_c")
            st.form_submit_button("▶️ Çalıştır", type="primary", width="stretch")
        if algos_s:
            with st.spinner("Simülasyon çalışıyor..."):
                sonuc_s = simule_sunucu(tuple(algos_s), T_s, runs_s, c_s, gecikmeler)
            ms = lambda r: (1 - np.asarray(r)) * config.SERVER_MAX_LATENCY
            ort_ms = {ad: float(ms(r.rewards.mean())) for ad, r in sonuc_s.items()}
            kaz = min(ort_ms, key=ort_ms.get)
            rr = ort_ms.get("Round-robin")
            cols = st.columns(len(sonuc_s))
            for col, (ad, r) in zip(cols, sonuc_s.items()):
                fark = f"{ort_ms[ad] - rr:+.1f} ms (round-robin'e göre)" if rr is not None and ad != "Round-robin" else None
                col.metric(("🏆 " if ad == kaz else "") + ad, f"{ort_ms[ad]:.1f} ms", fark, delta_color="inverse")
                col.caption(f"Pişmanlık: **{r.final_regret()[0]:.0f}** · En hızlı sunucu: **%{r.optimal_pct(500):.0f}**")
            iyilesme = f" Round-robin'e göre yanıt süresi <b>%{(1 - ort_ms[kaz] / rr) * 100:.0f} daha kısa</b>." \
                if rr and kaz != "Round-robin" else ""
            st.markdown(f"<div class='kazanan'>🏆 <b>{kaz}</b> ortalama <b>{ort_ms[kaz]:.1f} ms</b> yanıt süresi sağladı "
                        f"(en hızlı sunucu: {min(gecikmeler)} ms).{iyilesme}</div>", unsafe_allow_html=True)
            st.write("")
            g1, g2 = st.columns(2)
            with g1:
                fig = go.Figure()
                pen = max(T_s // 30, 30)
                for ad, r in sonuc_s.items():
                    fig.add_trace(go.Scatter(y=ms(np.convolve(r.rewards.mean(0), np.ones(pen) / pen, "valid")),
                                             name=ad, line=dict(color=renk(ad), width=3)))
                fig.add_hline(y=min(gecikmeler), line_dash="dash", line_color="#e6e9ef",
                              annotation_text="en hızlı sunucu", annotation_position="top right")
                fig.update_layout(title=f"⏱️ Ortalama yanıt süresi ({pen} isteklik ortalama)", xaxis_title="İstek",
                                  yaxis_title="ms")
                st.plotly_chart(stil(fig), width="stretch")
            with g2:
                fig = go.Figure()
                for ad, r in sonuc_s.items():
                    fig.add_trace(go.Bar(x=[f"S{i + 1} ({g} ms)" for i, g in enumerate(gecikmeler)],
                                         y=r.counts.mean(0), name=ad, marker_color=renk(ad)))
                fig.update_layout(barmode="group", title="📦 İsteklerin sunuculara dağılımı", yaxis_title="İstek sayısı")
                st.plotly_chart(stil(fig), width="stretch")
            with st.expander("Bu grafikler ne anlatıyor?"):
                st.markdown("**Soldaki** grafikte aşağısı daha iyi. Round-robin tüm sunuculara eşit yük verdiği için "
                            "ortalama gecikmeye takılı kalır. UCB birkaç yüz istekte en hızlı sunucuyu bulup çizgiyi "
                            "kesikli referansa indirir. **Sağdaki** grafik, isteklerin nereye gittiğini gösterir. İpucu: "
                            "En hızlı iki sunucunun gecikmesini birbirine yaklaştır (ör. 58 ve 60 ms) ve UCB'nin "
                            "ayırt etmesinin nasıl zorlaştığını izle.")
            st.caption("Not: Bu basit modelde sunucular yük altında yavaşlamıyor. Gerçek bir sistemde bu da "
                       "modellenmeli; o durumda ortam değişken hâle gelir ve SW-UCB doğal bir aday olur.")


# ============================================================================
# 4) SİMÜLASYON
# ============================================================================
@st.cache_data(show_spinner=False)
def simule(mod, T, runs, algos, eps, c, w):
    env = lambda s: ReplayEnv(R_TEST, mode=mod, seed=s)
    fab = {
        "Rastgele": lambda s: RandomAgent(K, seed=s),
        "ε-greedy": lambda s: EpsilonGreedy(K, epsilon=eps, seed=s),
        "UCB1": lambda s: UCB1(K, c=c, seed=s),
        "SW-UCB": lambda s: SlidingWindowUCB(K, window=w, c=c, seed=s),
    }
    out = {}
    for ad in algos:
        if ad == "Kat bazlı UCB":
            ctx = floor_context(test, meta["floors"])
            out[ad] = run_contextual(lambda s: PerContextUCB(K, len(meta["floors"]), c=c, seed=s),
                                     R_TEST, ctx, T=T, runs=runs)
        else:
            out[ad] = run_experiment(fab[ad], env, T=T, runs=runs)
    return out


with sek[3]:
    st.markdown("""<div class="not">Algoritmaları <b>aynı test verisinde</b> yarıştır. Ayarları değiştir,
    <b>Çalıştır</b>'a bas. Varsayılan değerler, eğitim verisinde bulunan en iyi ayarlardır.</div>""",
                unsafe_allow_html=True)
    st.write("")
    with st.form("sim"):
        f1, f2, f3 = st.columns(3)
        with f1:
            mod = st.radio("Veri akışı", ["bootstrap", "sequential"],
                           format_func=lambda m: "🎲 Rastgele örnekleme (ortam sabit)" if m == "bootstrap"
                           else "⏱️ Zaman sırasıyla (kullanıcı dolaşıyor)")
            T = st.slider("Adım sayısı", 200, 3000, 1500, 100)
            runs = st.slider("Tekrar sayısı (ortalama alınır)", 1, 30, 10) if mod == "bootstrap" else 1
        with f2:
            secenek = ["Rastgele", "ε-greedy", "UCB1", "SW-UCB"] + (["Kat bazlı UCB"] if mod == "bootstrap" else [])
            varsayilan = ["Rastgele", "ε-greedy", "UCB1"] if mod == "bootstrap" else ["ε-greedy", "UCB1", "SW-UCB"]
            algos = st.multiselect("Algoritmalar", secenek, default=varsayilan)
        with f3:
            c = st.slider("UCB keşif katsayısı c", 0.01, 2.0, BEST_C, 0.01)
            eps = st.slider("ε (ε-greedy rastgelelik oranı)", 0.01, 0.5, BEST_EPS, 0.01)
            w = st.slider("SW-UCB pencere boyutu", 50, 1500, BEST_W, 50)
        st.form_submit_button("▶️ Çalıştır", type="primary", width="stretch")

    if mod == "sequential":
        st.caption("Zaman sırası modunda veri tek bir akış olduğu için tekrar sayısı 1'dir. "
                   "Kat bazlı UCB bu modda kullanılmaz.")
    if not algos:
        st.warning("En az bir algoritma seç.")
        st.stop()

    with st.spinner("Simülasyon çalışıyor..."):
        sonuc = simule(mod, T, runs, tuple(algos), eps, c, w)

    ort_dbm = {ad: float(to_dbm(r.mean_reward())) for ad, r in sonuc.items()}
    kazanan = max(ort_dbm, key=ort_dbm.get)
    sabit_en_iyi = float(to_dbm(R_TEST.mean(0).max()))

    kolonlar = st.columns(len(sonuc))
    for col, (ad, r) in zip(kolonlar, sonuc.items()):
        with col:
            st.metric(("🏆 " if ad == kazanan else "") + ad, f"{ort_dbm[ad]:.1f} dBm",
                      f"{ort_dbm[ad] - sabit_en_iyi:+.1f} dB (en iyi sabit noktaya göre)",
                      delta_color="normal")
            st.caption(f"Pişmanlık: **{r.final_regret()[0]:.1f}** · En iyi noktayı seçme: "
                       f"**%{r.optimal_pct(min(500, T)):.0f}**")
    st.markdown(f"<div class='kazanan'>🏆 Bu ayarlarla en iyi sonucu <b>{kazanan}</b> verdi: kullanıcıya ortalama "
                f"<b>{ort_dbm[kazanan]:.1f} dBm</b> sinyal sağladı. Karşılaştırma için, testteki en iyi sabit erişim "
                f"noktası sonradan bakınca {sabit_en_iyi:.1f} dBm veriyor.</div>", unsafe_allow_html=True)
    st.write("")

    x = np.arange(1, T + 1)
    g1, g2 = st.columns(2)
    with g1:
        fig = go.Figure()
        for ad, r in sonuc.items():
            m, s = r.mean_regret, r.std_regret
            fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[m + s, (m - s)[::-1]], fill="toself",
                                     fillcolor=renk(ad), opacity=0.15, line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=x, y=m, name=ad, line=dict(color=renk(ad), width=3)))
        fig.update_layout(title="📉 Kümülatif pişmanlık (düşük = iyi)", xaxis_title="Adım", yaxis_title="Pişmanlık")
        st.plotly_chart(stil(fig), width="stretch")
        with st.expander("Bu grafik ne anlatıyor?"):
            st.markdown("Her adımda \"en iyi nokta seçilseydi ne kadar daha iyi olurdu?\" farkını toplar. "
                        "**Düz bir çizgi gibi sürekli artıyorsa** algoritma öğrenmiyor demektir (Rastgele). "
                        "**Zamanla yataylaşıyorsa** algoritma en iyi noktayı bulmuş ve hata yapmayı bırakmıştır. "
                        "Gölgeli alan tekrarlar arasındaki dalgalanmayı (±1 standart sapma) gösterir.")
    with g2:
        pen = max(T // 20, 20)
        fig = go.Figure()
        for ad, r in sonuc.items():
            y = to_dbm(np.convolve(r.rewards.mean(0), np.ones(pen) / pen, "valid"))
            fig.add_trace(go.Scatter(y=y, name=ad, line=dict(color=renk(ad), width=3)))
        fig.add_hline(y=sabit_en_iyi, line_dash="dash", line_color="#e6e9ef",
                      annotation_text="en iyi sabit nokta", annotation_position="bottom right")
        fig.update_layout(title=f"📶 Alınan sinyal ({pen} adımlık ortalama)", xaxis_title="Adım", yaxis_title="dBm")
        st.plotly_chart(stil(fig), width="stretch")
        with st.expander("Bu grafik ne anlatıyor?"):
            st.markdown("Kullanıcının o sırada **fiilen aldığı sinyal**. Yukarısı daha iyi. Kesikli çizgi, test "
                        "bitince geriye bakıp tek bir en iyi noktayı seçseydik alacağımız değer. "
                        "Zaman sırası modunda SW-UCB'nin bu çizginin **üstüne** çıkabildiğine dikkat et: "
                        "Ortam değiştikçe en iyi noktayı takip ediyor.")

    fig = go.Figure()
    for ad, r in sonuc.items():
        fig.add_trace(go.Bar(x=ARMS, y=r.counts.mean(0), name=ad, marker_color=renk(ad)))
    fig.update_layout(barmode="group", title="🔢 Hangi erişim noktası kaç kez seçildi?", yaxis_title="Seçim sayısı")
    st.plotly_chart(stil(fig, 380), width="stretch")
    with st.expander("Bu grafik ne anlatıyor?"):
        st.markdown("**Rastgele** her noktayı eşit seçer. İyi bir algoritma ise seçimlerini **birkaç güçlü noktada** "
                    f"toplar. Testte ortalaması en yüksek nokta **{ARMS[int(R_TEST.mean(0).argmax())]}**.")
