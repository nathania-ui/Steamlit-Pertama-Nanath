import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.datasets import load_iris, load_diabetes, load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, accuracy_score, silhouette_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from groq import Groq 

# Konfigurasi Halaman
st.set_page_config(page_title="AI App Nanath", page_icon="🤖", layout="wide")

# Sidebar Navigasi
st.sidebar.title("🤖 Navigasi Aplikasi")
menu = st.sidebar.radio("Pilih Modul Machine Learning:", 
    ["🏠 Beranda", "📈 Regresi (Diabetes)", "🌸 Klasifikasi (Iris)", "🍷 Clustering (Wine)", "🧠 Deep Learning (Iris)", "💬 Komentar & Sentimen"])

# ==========================================
# HALAMAN 1: BERANDA
# ==========================================
if menu == "🏠 Beranda":
    st.title("Selamat Datang di AI App Nanath")
    st.write("""
    Aplikasi ini dibangun untuk memenuhi tugas mata kuliah AI. 
    Silakan pilih modul di sebelah kiri untuk mencoba berbagai algoritma Machine Learning.
    """)
    st.info("Fitur: Regresi, Klasifikasi, Clustering (K-Means), Deep Learning (TensorFlow), dan Analisa Sentimen (Groq LLM).")

# ==========================================
# HALAMAN 2: REGRESI (Dataset Diabetes)
# ==========================================
elif menu == "📈 Regresi (Diabetes)":
    st.title("📈 Prediksi Penyakit Diabetes (Regresi)")
    st.write("Menggunakan algoritma Linear Regression pada dataset bawaan scikit-learn.")
    
    diabetes = load_diabetes()
    df_diabetes = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
    df_diabetes['target'] = diabetes.target
    
    st.subheader("Data Sampel")
    st.dataframe(df_diabetes.head())
    
    X = df_diabetes.drop('target', axis=1)
    y = df_diabetes['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model_reg = LinearRegression()
    model_reg.fit(X_train, y_train)
    
    y_pred = model_reg.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    
    st.subheader("Hasil Evaluasi Model")
    st.metric(label="Mean Squared Error (MSE)", value=f"{mse:.2f}")
    
    st.subheader("Coba Prediksi")
    bmi = st.slider("Pilih nilai BMI (Body Mass Index)", float(df_diabetes['bmi'].min()), float(df_diabetes['bmi'].max()), 0.0)
    
    if st.button("Prediksi Diabetes"):
        input_data = X_test.iloc[0:1].copy()
        input_data['bmi'] = bmi
        prediksi = model_reg.predict(input_data)[0]
        st.success(f"Hasil Prediksi Target: **{prediksi:.2f}**")

# ==========================================
# HALAMAN 3: KLASIFIKASI (Dataset Iris)
# ==========================================
elif menu == "🌸 Klasifikasi (Iris)":
    st.title("🌸 Klasifikasi Bunga Iris (Logistic Regression)")
    st.write("Menggunakan algoritma Logistic Regression.")
    
    iris = load_iris()
    df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
    df_iris['target'] = iris.target
    df_iris['species'] = df_iris['target'].map({i: name for i, name in enumerate(iris.target_names)})
    
    st.subheader("Data Sampel")
    st.dataframe(df_iris.head())
    
    X = df_iris.drop(['target', 'species'], axis=1)
    y = df_iris['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model_clf = LogisticRegression(max_iter=200)
    model_clf.fit(X_train, y_train)
    
    y_pred = model_clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    st.subheader("Hasil Evaluasi Model")
    st.metric(label="Akurasi Model", value=f"{acc * 100:.2f}%")
    
    st.subheader("Coba Prediksi")
    col1, col2, col3, col4 = st.columns(4)
    sl = col1.slider("Sepal Length", 4.0, 8.0, 5.8)
    sw = col2.slider("Sepal Width", 2.0, 4.5, 3.0)
    pl = col3.slider("Petal Length", 1.0, 7.0, 3.8)
    pw = col4.slider("Petal Width", 0.1, 2.5, 1.2)
    
    if st.button("Prediksi Spesies"):
        input_data = np.array([[sl, sw, pl, pw]])
        pred = model_clf.predict(input_data)[0]
        st.success(f"Hasil Prediksi: **{iris.target_names[pred].capitalize()}**")

# ==========================================
# HALAMAN 4: CLUSTERING (Dataset Wine)
# ==========================================
elif menu == "🍷 Clustering (Wine)":
    st.title("🍷 Clustering Kualitas Wine (K-Means)")
    st.write("Mengelompokkan data wine berdasarkan kemiripan fitur kimia menggunakan K-Means.")
    
    wine = load_wine()
    df_wine = pd.DataFrame(wine.data, columns=wine.feature_names)
    
    st.subheader("Visualisasi Clustering 2D")
    fitur_x = st.selectbox("Pilih Sumbu X", df_wine.columns, index=0)
    fitur_y = st.selectbox("Pilih Sumbu Y", df_wine.columns, index=1)
    
    n_clusters = st.slider("Jumlah Cluster (K)", min_value=2, max_value=6, value=3)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_wine['Cluster'] = kmeans.fit_predict(df_wine[[fitur_x, fitur_y]])
    
    sil_score = silhouette_score(df_wine[[fitur_x, fitur_y]], df_wine['Cluster'])
    st.metric(label="Silhouette Score", value=f"{sil_score:.3f}")
    
    fig = px.scatter(df_wine, x=fitur_x, y=fitur_y, color=df_wine['Cluster'].astype(str),
                     title=f"K-Means Clustering (K={n_clusters})",
                     labels={'color': 'Cluster'})
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# HALAMAN 5: DEEP LEARNING (Iris)
# ==========================================
elif menu == "🧠 Deep Learning (Iris)":
    st.title("🧠 Deep Learning Ringan (TensorFlow)")
    st.write("Membandingkan akurasi Neural Network sederhana dengan klasifikasi biasa.")
    
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model_dl = Sequential([
        Dense(16, activation='relu', input_shape=(4,)),
        Dense(8, activation='relu'),
        Dense(3, activation='softmax')
    ])
    
    model_dl.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    with st.spinner("Sedang melatih model Neural Network..."):
        history = model_dl.fit(X_train, y_train, epochs=50, validation_split=0.2, verbose=0)
        
    loss, accuracy = model_dl.evaluate(X_test, y_test, verbose=0)
    
    st.subheader("Hasil Evaluasi Model Deep Learning")
    st.metric(label="Akurasi Data Uji", value=f"{accuracy * 100:.2f}%")
    
    fig_loss = px.line(history.history, y=['loss', 'val_loss'], title="Grafik Loss (Training vs Validation)")
    st.plotly_chart(fig_loss, use_container_width=True)

# ==========================================
# HALAMAN 6: KOMENTAR & SENTIMEN (GROQ LLM)
# ==========================================
elif menu == "💬 Komentar & Sentimen":
    st.title("💬 Komentar Publik & Analisa AI")
    st.write("Berikan komentar Anda tentang aplikasi ini. AI akan menganalisa sentimen dan membuat ringkasannya.")
    
    # Mengambil API Key secara aman dari Streamlit Secrets
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except KeyError:
        api_key = None
        st.warning("⚠️ Sistem belum dikonfigurasi: 'GROQ_API_KEY' belum dimasukkan ke dalam Streamlit Secrets.")
    
    with st.form("form_komentar", clear_on_submit=True):
        nama = st.text_input("Nama Anda:")
        komentar = st.text_area("Komentar Anda:")
        submit = st.form_submit_button("Kirim Komentar")
        
        if submit:
            if not api_key:
                st.error("Gagal mengirim: API Key Groq tidak ditemukan di sistem.")
            elif not nama or not komentar:
                st.warning("⚠️ Nama dan Komentar tidak boleh kosong!")
            else:
                if 'list_komentar' not in st.session_state:
                    st.session_state.list_komentar = []
                st.session_state.list_komentar.append({"Nama": nama, "Komentar": komentar})
                st.success("Komentar berhasil dikirim!")
    
    st.subheader("📋 Daftar Komentar Publik")
    if 'list_komentar' in st.session_state and len(st.session_state.list_komentar) > 0:
        df_komentar = pd.DataFrame(st.session_state.list_komentar)
        st.dataframe(df_komentar, use_container_width=True)
        
        if st.button("🤖 Analisa Semua Komentar dengan AI"):
            if not api_key:
                st.error("API Key Groq tidak ditemukan!")
            else:
                with st.spinner("AI sedang membaca dan menganalisa komentar..."):
                    try:
                        client = Groq(api_key=api_key)
                        semua_teks = " | ".join(st.session_state.list_komentar[i]['Komentar'] for i in range(len(st.session_state.list_komentar)))
                        
                        prompt = f"""
                        Anda adalah seorang analis data. Berikut adalah kumpulan komentar publik tentang aplikasi Machine Learning:
                        "{semua_teks}"
                        
                        Tugas Anda:
                        1. Buatkan 1 paragraf ringkasan (summary) dari keseluruhan komentar tersebut.
                        2. Tentukan sentimen keseluruhan (Positif, Negatif, atau Netral) beserta alasannya.
                        
                        Format output:
                        **Ringkasan:** [Tulis ringkasan di sini]
                        **Sentimen:** [Tulis sentimen dan alasannya di sini]
                        """
                        
                        chat_completion = client.chat.completions.create(
                            messages=[{"role": "user", "content": prompt}],
                            model="llama-3.1-8b-instant", 
                        )
                        
                        hasil_ai = chat_completion.choices[0].message.content
                        st.markdown("---")
                        st.subheader("✨ Hasil Analisa AI")
                        st.info(hasil_ai)
                        
                    except Exception as e:
                        st.error(f"Terjadi kesalahan saat menghubungi AI: {e}")
    else:
        st.info("Belum ada komentar. Silakan isi form di atas.")