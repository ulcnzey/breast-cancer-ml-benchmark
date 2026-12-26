import streamlit as st
import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Meme Kanseri Sınıflandırma Demo", page_icon="🩺", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("breast_cancer_svc.pkl")

model = load_model()
feature_names = list(load_breast_cancer().feature_names)

st.title("🩺 Meme Kanseri Sınıflandırma (SVC + Pipeline)")
st.caption("Uyarı: Bu uygulama eğitim ve portföy amaçlı bir ML demosudur; klinik teşhis yerine geçmez.")

# Karar eşiği (Recall'ı artırmak için kullanıcı 0.50'nin altına çekebilir!)
threshold = st.sidebar.slider("Karar Eşiği (Kötü Huylu Eşiği)", 0.10, 0.90, 0.35, 0.05)
st.sidebar.info("Eşiği düşürmek Recall'ı artırır (hasta kaçırma riskini azaltır).")

tab1, tab2 = st.tabs(["📂 Toplu CSV Testi", "🎚️ Tekil Hasta Simülasyonu"])

with tab1:
    st.write("30 hücre özelliğini içeren bir `.csv` dosyası yükleyin.")
    uploaded = st.file_uploader("CSV Dosyası Seçin", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        missing = [c for c in feature_names if c not in df.columns]
        if missing:
            st.error(f"Eksik sütunlar var: {missing[:5]}...")
        else:
            probs = model.predict_proba(df[feature_names])[:, 1]
            preds = (probs >= threshold).astype(int)
            out = df.copy()
            out["Kötü Huylu Olasılığı (%)"] = (probs * 100).round(2)
            out["Tahmin"] = ["Kötü Huylu (1)" if p == 1 else "İyi Huylu (0)" for p in preds]
            st.dataframe(out[["Kötü Huylu Olasılığı (%)", "Tahmin"] + feature_names[:4]], use_container_width=True)
            st.download_button(
                "Sonuçları CSV Olarak İndir",
                out.to_csv(index=False).encode("utf-8"),
                "tahmin_sonuclari.csv",
                "text/csv"
            )

with tab2:
    st.write("En etkili özelliklerden birkaçını değiştirerek modelin kararını anlık test edin:")
    # Varsayılan değer olarak veri setinin medyanlarını al
    sample_data = load_breast_cancer(as_frame=True).data.median().to_dict()
    
    cols = st.columns(3)
    key_features = ["worst radius", "worst perimeter", "worst concave points", "mean radius", "mean concavity", "worst area"]
    for i, feat in enumerate(key_features):
        with cols[i % 3]:
            val = float(sample_data[feat])
            sample_data[feat] = st.number_input(feat, value=round(val, 4), format="%.4f")
            
    if st.button("Tahmin Et", type="primary"):
        input_df = pd.DataFrame([sample_data])[feature_names]
        prob = model.predict_proba(input_df)[0][1]
        if prob >= threshold:
            st.error(f"**Sonuç: Kötü Huylu (Malignant)** — Olasılık: %{prob*100:.2f}")
        else:
            st.success(f"**Sonuç: İyi Huylu (Benign)** — Kötü huylu olma olasılığı: %{prob*100:.2f}")