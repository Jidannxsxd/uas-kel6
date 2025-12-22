import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(layout="wide")
st.title("Analisis Cluster Pendidikan SD Purwakarta")
data = pd.read_csv("finaldata.csv")

pilihan = st.selectbox("Pilih Analisis", ["Perbandingan Tiap Tahun", "Gabungan 3 Tahun", "2022", "2023", "2024"])

def proses_cluster(data_input):
    data_temp = data_input.copy()
    data_temp["murid_per_sekolah"] = data_temp["Murid_SD"] / data_temp["Sekolah_SD"]
    data_temp["murid_per_guru"] = data_temp["Murid_SD"] / data_temp["Guru_SD"]
    data_temp = data_temp.replace([float('inf'), -float('inf')], pd.NA).dropna()
    
    X = data_temp[["murid_per_sekolah", "murid_per_guru"]]
    X_scaled = StandardScaler().fit_transform(X)
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    data_temp["Cluster"] = kmeans.fit_predict(X_scaled)
    return data_temp

warna_cluster = {0: 'red', 1: 'orange', 2: 'green'}
penjelasan = {
    0: {"nama": "Beban Tinggi", "info": "Rasio murid/sekolah & murid/guru tinggi"},
    1: {"nama": "Beban Sedang", "info": "Distribusi sumber daya seimbang"},
    2: {"nama": "Beban Rendah", "info": "Rasio pendidikan rendah"}
}

if pilihan == "Perbandingan Tiap Tahun":
    st.subheader("Perbandingan Cluster 2022-2024")
    
    # Grafik per tahun
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, tahun in enumerate([2022, 2023, 2024]):
        data_tahun = data[data['Tahun'] == tahun]
        hasil = proses_cluster(data_tahun)
        
        for cluster in [0, 1, 2]:
            subset = hasil[hasil['Cluster'] == cluster]
            axes[idx].scatter(subset['murid_per_sekolah'], subset['murid_per_guru'], 
                             color=warna_cluster[cluster], s=50)
        axes[idx].set_title(f'Tahun {tahun}')
        axes[idx].set_xlabel('Murid/Sekolah')
        if idx == 0: axes[idx].set_ylabel('Murid/Guru')
    st.pyplot(fig)
    
    # Tabel perbandingan
    semua_data = []
    for tahun in [2022, 2023, 2024]:
        hasil = proses_cluster(data[data['Tahun'] == tahun])
        for _, row in hasil.iterrows():
            semua_data.append({'Tahun': tahun, 'Kecamatan': row['Kecamatan'], 'Cluster': row['Cluster']})
    
    df_semua = pd.DataFrame(semua_data)
    pivot_data = df_semua.pivot_table(index='Kecamatan', columns='Tahun', values='Cluster', aggfunc='first')
    
    def warna_tabel(val):
        warna = {0: 'background-color: #ffcccc', 1: 'background-color: #fff2cc', 2: 'background-color: #d9ead3'}
        return warna.get(val, '')
    
    st.dataframe(pivot_data.style.applymap(warna_tabel), height=300)
    
    # Penjelasan cluster
    st.subheader("Penjelasan Cluster")
    col1, col2, col3 = st.columns(3)
    for i, col in enumerate([col1, col2, col3]):
        with col:
            st.markdown(f"**Cluster {i}**")
            st.info(penjelasan[i]["nama"])
            st.write(f"Warna: {warna_cluster[i]}")
    
else:
    if pilihan == "Gabungan 3 Tahun":
        data_filter = data.groupby("Kecamatan").mean().reset_index()
        judul = "Gabungan 3 Tahun"
    else:
        data_filter = data[data['Tahun'] == int(pilihan)]
        judul = f"Tahun {pilihan}"
    
    st.subheader(f"Analisis {judul}")
    hasil = proses_cluster(data_filter)
    
    # Visualisasi
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    for cluster in [0, 1, 2]:
        subset = hasil[hasil['Cluster'] == cluster]
        ax1.scatter(subset['murid_per_sekolah'], subset['murid_per_guru'], 
                   color=warna_cluster[cluster], label=f'Cluster {cluster}', s=70)
    ax1.set_xlabel('Murid/Sekolah')
    ax1.set_ylabel('Murid/Guru')
    ax1.legend()
    
    cluster_counts = hasil['Cluster'].value_counts().sort_index()
    ax2.bar(['0', '1', '2'], cluster_counts.values, color=['red', 'orange', 'green'])
    ax2.set_xlabel('Cluster')
    ax2.set_ylabel('Jumlah Kecamatan')
    
    st.pyplot(fig)
    
    # Detail cluster
    st.subheader("Detail Cluster")
    for cluster in [0, 1, 2]:
        subset = hasil[hasil['Cluster'] == cluster]
        with st.expander(f"Cluster {cluster} - {penjelasan[cluster]['nama']} ({len(subset)} kecamatan)"):
            st.write(f"**Penjelasan:** {penjelasan[cluster]['info']}")
            st.write(f"**Contoh:** {', '.join(subset['Kecamatan'].head(3).tolist())}")
    
    # Tabel data
    st.dataframe(hasil[['Kecamatan', 'Cluster', 'murid_per_sekolah', 'murid_per_guru']], height=300)
    
    # Download
    csv = hasil.to_csv(index=False)
    st.download_button("📥 Download", csv, f"hasil_{judul}.csv", "text/csv")

st.markdown("---")
st.markdown('[Data dari BPS Purwakarta](https://purwakartakab.bps.go.id/id/statistics-table/3/VWtKTmFFbDZaSFJWWVhOYU16WmhaRzlCYlM5Wlp6MDkjMw%3D%3D/number-of-schools--teachers--and-pupils-in-primary-schools-under-the-ministry-of-education--culture--research--and-technology-by-subdistrict-in-purwakarta-regency--2023.html)', unsafe_allow_html=True)
