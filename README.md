# Aplikasi Prediksi Status Akademik Mahasiswa

Web Streamlit untuk memuat model terpilih (**Varian 3 — Naive Bayes**) dan memprediksi status mahasiswa: `Dropout`, `Enrolled`, atau `Graduate`.

## Menjalankan

```bash
cd proyek_akhir_ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Isi folder

| Berkas | Keterangan |
| --- | --- |
| `app.py` | Antarmuka web Streamlit |
| `model_terpilih.joblib` | Pipeline model hasil notebook |
| `metadata.json` | Nama fitur, rentang, dan kelas |
| `lima_baris_uji.csv` | Contoh uji prediksi batch |
