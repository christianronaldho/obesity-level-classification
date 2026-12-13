# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import joblib
import os
import json

st.set_page_config(page_title="Obesity Level Classification", layout="wide")

# --- 1. Load Model XGBoost saja ---
@st.cache_resource
def load_model():
    missing_files = []
    required_files = [
        "xgb_model.pkl",
        "label_encoder.pkl",
        "feature_names.pkl",
        "model_info.json"
    ]

    for f in required_files:
        if not os.path.exists(f):
            missing_files.append(f)

    if missing_files:
        st.error(f"File berikut tidak ditemukan: {', '.join(missing_files)}")
        st.error("Jalankan 'python model.py' untuk menghasilkan file model.")
        return None, None, 0.0

    # Load XGBoost model
    xgb_model = joblib.load("xgb_model.pkl")
    le = joblib.load("label_encoder.pkl")

    # Load accuracy
    with open("model_info.json", "r") as f:
        info = json.load(f)

    return xgb_model, le, info.get("xgb_accuracy", 0.0)


xgb_model, le, xgb_acc = load_model()

if xgb_model is None:
    st.stop()

# --- 2. UI Header ---
st.title("Obesity Level Classification")
st.caption(f"Coursework demo · XGBoost test accuracy {xgb_acc:.2%}")
st.markdown("---")


# --- 3. Form Input User ---
st.sidebar.header("Input Parameter")

def user_input_features():
    gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
    age = st.sidebar.slider("Usia (Tahun)", 10, 100, 25)
    height = st.sidebar.number_input("Tinggi Badan (m)", 1.00, 2.50, 1.70, 0.01)
    weight = st.sidebar.number_input("Berat Badan (kg)", 30.0, 200.0, 70.0, 0.1)

    family_history = st.sidebar.selectbox("Riwayat Obesitas di Keluarga", ["yes", "no"])
    favc = st.sidebar.selectbox("Sering Makan Kalori Tinggi (FAVC)", ["yes", "no"])
    fcvc = st.sidebar.slider("Konsumsi Sayur (FCVC)", 1.0, 3.0, 2.0, 0.1)
    ncp = st.sidebar.slider("Jumlah Makan Utama (NCP)", 1.0, 4.0, 3.0, 0.1)
    caec = st.sidebar.selectbox("Ngemil (CAEC)", ["no", "Sometimes", "Frequently", "Always"])

    smoke = st.sidebar.selectbox("Merokok", ["yes", "no"])
    ch2o = st.sidebar.slider("Konsumsi Air (CH2O)", 1.0, 3.0, 2.0, 0.1)
    scc = st.sidebar.selectbox("Monitor Kalori (SCC)", ["yes", "no"])
    faf = st.sidebar.slider("Aktivitas Fisik (FAF)", 0.0, 3.0, 1.0, 0.1)
    tue = st.sidebar.slider("Waktu Gadget (TUE)", 0.0, 2.0, 1.0, 0.1)

    calc = st.sidebar.selectbox("Konsumsi Alkohol (CALC)", ["no", "Sometimes", "Frequently"])
    mtrans = st.sidebar.selectbox("Transportasi (MTRANS)", ["Public_Transportation", "Automobile", "Motorbike", "Bike", "Walking"])

    data = {
        'Gender': gender,
        'Age': age,
        'Height': height,
        'Weight': weight,
        'family_history_with_overweight': int(family_history == 'yes'),
        'FAVC': int(favc == 'yes'),
        'FCVC': fcvc,
        'NCP': ncp,
        'CAEC': '0' if caec == 'no' else caec,
        'SMOKE': int(smoke == 'yes'),
        'CH2O': ch2o,
        'SCC': int(scc == 'yes'),
        'FAF': faf,
        'TUE': tue,
        'CALC': '0' if calc == 'no' else calc,
        'MTRANS': mtrans
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()


# --- 4. Layout Hasil ---
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Data Input Anda")
    st.dataframe(input_df.T.astype(str))

    st.markdown("---")

    if st.button("PREDIKSI", type="primary"):
        prediction = xgb_model.predict(input_df)
        prediction_proba = xgb_model.predict_proba(input_df)

        predicted_label = le.inverse_transform(prediction)[0]

        with col2:
            st.subheader("Hasil Prediksi (XGBoost)")

            if "Obesity" in predicted_label:
                st.error(f"⚠️ **{predicted_label}**")
            elif "Overweight" in predicted_label:
                st.warning(f"⚠️ **{predicted_label}**")
            else:
                st.success(f"✅ **{predicted_label}**")

            st.markdown("---")
            st.write("Probabilitas:")
            proba_df = pd.DataFrame(
                prediction_proba.T,
                index=le.classes_,
                columns=["Probabilitas"]
            )
            st.bar_chart(proba_df)

    else:
        with col2:
            st.info("Isi parameter di sidebar lalu klik PREDIKSI.")
