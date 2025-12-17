import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------
# Judul & Deskripsi
# -------------------------------------------------
st.set_page_config(page_title="Klaster Pendidikan SD Purwakarta", layout="wide")

st.title("Analisis Klastering Wilayah Kabupaten Purwakarta")
st.write(
    "Aplikasi ini menampilkan hasil klastering wilayah di Kabupaten Purwakarta "
    "berdasarkan data penduduk dan sumber daya pendidikan sekolah dasar "
    "periode 2022–2024."
)

# -------------------------------------------------
# Load Data
# -------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("finaldata.csv")

df = load_data()

# -------------------------------------------------
# Filter Tahun
# -------------------------------------------------
st.subheader("Filter Data")
tahun = st.selectbox("Pilih Tahun", sorted(df["Tahun"].unique()))
df_year = df[df["Tahun"] == tahun]

# -------------------------------------------------
# Feature Engineering (rasio sederhana)
# -------------------------------------------------
df_year = df_year.copy()
df_year["murid_per_guru"] = df_year["Murid_SD"] / df_year["Guru_SD"]
df_year["murid_per_sekolah"] = df_year["Murid_SD"] / df_year["Sekolah_SD"]

features = df_year[[
    "Penduduk",
    "Sekolah_SD",
    "Guru_SD",
    "Murid_SD",
    "murid_per_guru",
    "murid_per_sekolah"
]]

# -------------------------------------------------
# Scaling & K-Means (k = 3)
# -------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_year["cluster"] = kmeans.fit_predict(X_scaled)

# -------------------------------------------------
# Tabel Data
# -------------------------------------------------
st.subheader("Data & Hasil Klastering")
st.dataframe(
    df_year[[
        "Kecamatan", "Penduduk", "Sekolah_SD",
        "Guru_SD", "Murid_SD", "cluster"
    ]],
    use_container_width=True
)

# -------------------------------------------------
# Visualisasi Ringkas
# -------------------------------------------------
st.subheader("Visualisasi Klaster")

fig, ax = plt.subplots()
scatter = ax.scatter(
    df_year["murid_per_guru"],
    df_year["murid_per_sekolah"],
    c=df_year["cluster"]
)
ax.set_xlabel("Murid per Guru")
ax.set_ylabel("Murid per Sekolah")
ax.set_title("Sebaran Klaster Berdasarkan Beban Pendidikan")
st.pyplot(fig)

# -------------------------------------------------
# Ringkasan Klaster
# -------------------------------------------------
st.subheader("Karakteristik Klaster")

cluster_summary = df_year.groupby("cluster")[[
    "Penduduk", "Sekolah_SD", "Guru_SD", "Murid_SD",
    "murid_per_guru", "murid_per_sekolah"
]].mean().round(2)

st.dataframe(cluster_summary, use_container_width=True)

# -------------------------------------------------
# Penjelasan & Rekomendasi
# -------------------------------------------------
st.subheader("Interpretasi & Rekomendasi")

st.markdown("""
**Klaster 0**  
Wilayah dengan kondisi relatif seimbang antara jumlah murid, guru, dan sekolah.  
**Rekomendasi:** mempertahankan kualitas layanan pendidikan yang sudah berjalan.

**Klaster 1**  
Wilayah dengan beban pendidikan sedang dan potensi peningkatan kapasitas.  
**Rekomendasi:** penambahan guru atau optimalisasi distribusi sekolah dasar.

**Klaster 2**  
Wilayah dengan beban pendidikan paling tinggi.  
**Rekomendasi:** menjadi prioritas dalam pemerataan sumber daya pendidikan.
""")

st.caption(
    "Catatan: Analisis ini bersifat pendukung dan digunakan sebagai gambaran awal "
    "untuk membantu pengambilan keputusan."
)
