import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc
from xgboost import plot_importance

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Prediksi Kepuasan Pelanggan E-Commerce",
    page_icon="📊",
    layout="wide"
)

# ======================================================
# LOAD DATASET
# ======================================================
df = pd.read_csv("data/Customer_support_data.csv")
df.columns = df.columns.str.strip()

# ======================================================
# LOAD MODEL
# ======================================================
model = joblib.load("model/xgboost_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

# ======================================================
# TARGET (CSAT → BINER)
# ======================================================
TARGET_COL = "CSAT Score"

X = df[feature_names].copy()
y = df[TARGET_COL]

# Binarisasi CSAT
# 1 = Puas (CSAT >= 4), 0 = Tidak Puas
y = (y >= 4).astype(int)

# Encode fitur kategorikal
for col in X.columns:
    if X[col].dtype == "object":
        X[col] = pd.factorize(X[col])[0]

# ======================================================
# SPLIT DATA
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================================================
# HEADER
# ======================================================
st.markdown(
    """
    <h1 style='text-align:center;'>📊 Sistem Prediksi Kepuasan Pelanggan E-Commerce</h1>
    <h4 style='text-align:center; color:grey;'>
    Implementasi Ensemble Learning menggunakan XGBoost
    </h4>
    """,
    unsafe_allow_html=True
)
st.markdown("---")

# ======================================================
# IDENTITAS
# ======================================================
c1, c2, c3 = st.columns(3)
with c1:
    st.info("👤 **Nama**\nArdi Kamal Karima")
with c2:
    st.info("🆔 **NIM**\n301230023")
with c3:
    st.info("🏫 **Kelas**\n5C")

# ======================================================
# SIDEBAR MENU
# ======================================================
menu = st.sidebar.radio(
    "📂 Menu",
    ["EDA", "Evaluasi Model", "Prediksi Kepuasan"]
)

# ======================================================
# 📊 EDA
# ======================================================
if menu == "EDA":
    st.subheader("Distribusi Kepuasan Pelanggan")

    fig, ax = plt.subplots()
    sns.countplot(x=y.map({0: "Tidak Puas", 1: "Puas"}), ax=ax)
    ax.set_xlabel("Kepuasan")
    st.pyplot(fig)

    st.subheader("Korelasi Fitur Numerik")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# ======================================================
# 📈 EVALUASI MODEL
# ======================================================
elif menu == "Evaluasi Model":
    st.subheader("Confusion Matrix")

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Tidak Puas", "Puas"],
        yticklabels=["Tidak Puas", "Puas"],
        ax=ax
    )
    st.pyplot(fig)

    st.subheader("ROC Curve")

    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--")
    ax.legend()
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    st.pyplot(fig)

    st.subheader("Feature Importance")

    fig, ax = plt.subplots()
    plot_importance(model, max_num_features=10, ax=ax)
    st.pyplot(fig)

# ======================================================
# 🔍 PREDIKSI 
# ======================================================
else:
    st.subheader("Form Prediksi Kepuasan Pelanggan")

    st.markdown("""
    **Petunjuk Pengisian:**
    - Gunakan **angka** sesuai hasil encoding data.
    - Untuk kolom kategori:
        - 0 = kategori pertama
        - 1 = kategori kedua, dst.
    - Jika ragu, gunakan nilai **0** sebagai contoh.
    """)

    input_data = {}
    col1, col2 = st.columns(2)

    for i, col in enumerate(feature_names):
        help_text = "Masukkan nilai numerik (contoh: 0, 1, 2)"
        if i % 2 == 0:
            with col1:
                input_data[col] = st.number_input(col, value=0, help=help_text)
        else:
            with col2:
                input_data[col] = st.number_input(col, value=0, help=help_text)

    input_df = pd.DataFrame([input_data])

    if st.button("🔍 Prediksi Kepuasan", use_container_width=True):
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]

        if pred == 1:
            st.success("✅ Pelanggan Diprediksi **PUAS**")
            st.markdown(
                f"""
                Berdasarkan data yang dimasukkan, sistem memprediksi bahwa
                pelanggan **merasa puas terhadap layanan e-commerce**.
                Model memiliki tingkat keyakinan sebesar **{prob:.2%}**.
                """
            )
        else:
            st.error("❌ Pelanggan Diprediksi **TIDAK PUAS**")
            st.markdown(
                f"""
                Berdasarkan hasil prediksi, pelanggan **berpotensi tidak puas**
                terhadap layanan yang diterima.
                Tingkat keyakinan model sebesar **{1 - prob:.2%}**,
                sehingga disarankan adanya evaluasi kualitas layanan.
                """
            )

# ======================================================
# FOOTER
# ======================================================
st.markdown("---")
st.caption(
    "TA-14 Praktikum Machine Learning | "
    "Implementasi Ensemble Learning dengan XGBoost"
)
