"""Aplikasi web prediksi status akademik mahasiswa.

Memuat Pipeline dari model_terpilih.joblib (Naive Bayes — Varian 3)
dan memanggil predict() / predict_proba(). Tidak melatih ulang model.

Jalankan:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title='Prediksi Status Akademik Mahasiswa',
    page_icon='🎓',
    layout='wide',
)

# Label tampilan (nilai yang dikirim ke model tetap kode asli di metadata).
LABEL_KATEGORIK = {
    'Marital status': {
        '1': '1 — Belum menikah',
        '2': '2 — Menikah',
        '3': '3 — Duda/janda',
        '4': '4 — Cerai',
        '5': '5 — Tinggal bersama',
        '6': '6 — Pisah secara hukum',
    },
    'Daytime/evening attendance': {
        '1': '1 — Siang',
        '0': '0 — Malam',
    },
    'Gender': {
        '1': '1 — Laki-laki',
        '0': '0 — Perempuan',
    },
    'Displaced': {'1': '1 — Ya', '0': '0 — Tidak'},
    'Educational special needs': {'1': '1 — Ya', '0': '0 — Tidak'},
    'Debtor': {'1': '1 — Ya', '0': '0 — Tidak'},
    'Tuition fees up to date': {'1': '1 — Ya', '0': '0 — Tidak'},
    'Scholarship holder': {'1': '1 — Ya', '0': '0 — Tidak'},
    'International': {'1': '1 — Ya', '0': '0 — Tidak'},
    'Course': {
        '33': '33 — Biofuel Production Technologies',
        '171': '171 — Animation and Multimedia Design',
        '8014': '8014 — Social Service (evening)',
        '9003': '9003 — Agronomy',
        '9070': '9070 — Communication Design',
        '9085': '9085 — Veterinary Nursing',
        '9119': '9119 — Informatics Engineering',
        '9130': '9130 — Equinculture',
        '9147': '9147 — Management',
        '9238': '9238 — Social Service',
        '9254': '9254 — Tourism',
        '9500': '9500 — Nursing',
        '9556': '9556 — Oral Hygiene',
        '9670': '9670 — Advertising and Marketing Management',
        '9773': '9773 — Journalism and Communication',
        '9853': '9853 — Basic Education',
        '9991': '9991 — Management (evening)',
    },
}

LABEL_FITUR = {
    'Marital status': 'Status pernikahan',
    'Application mode': 'Jalur pendaftaran',
    'Application order': 'Urutan pilihan program',
    'Course': 'Program studi',
    'Daytime/evening attendance': 'Jadwal kuliah',
    'Previous qualification': 'Kualifikasi sebelumnya',
    'Previous qualification (grade)': 'Nilai kualifikasi sebelumnya',
    'Nacionality': 'Kewarganegaraan',
    "Mother's qualification": 'Kualifikasi ibu',
    "Father's qualification": 'Kualifikasi ayah',
    "Mother's occupation": 'Pekerjaan ibu',
    "Father's occupation": 'Pekerjaan ayah',
    'Admission grade': 'Nilai masuk',
    'Displaced': 'Mahasiswa pindahan/pengungsi',
    'Educational special needs': 'Kebutuhan pendidikan khusus',
    'Debtor': 'Memiliki tunggakan',
    'Tuition fees up to date': 'UKT sudah lunas',
    'Gender': 'Jenis kelamin',
    'Scholarship holder': 'Penerima beasiswa',
    'Age at enrollment': 'Usia saat mendaftar',
    'International': 'Mahasiswa internasional',
    'Curricular units 1st sem (credited)': 'SKS diakui sem. 1',
    'Curricular units 1st sem (enrolled)': 'SKS diambil sem. 1',
    'Curricular units 1st sem (evaluations)': 'Evaluasi sem. 1',
    'Curricular units 1st sem (approved)': 'SKS lulus sem. 1',
    'Curricular units 1st sem (grade)': 'Nilai rata-rata sem. 1',
    'Curricular units 1st sem (without evaluations)': 'Tanpa evaluasi sem. 1',
    'Curricular units 2nd sem (credited)': 'SKS diakui sem. 2',
    'Curricular units 2nd sem (enrolled)': 'SKS diambil sem. 2',
    'Curricular units 2nd sem (evaluations)': 'Evaluasi sem. 2',
    'Curricular units 2nd sem (approved)': 'SKS lulus sem. 2',
    'Curricular units 2nd sem (grade)': 'Nilai rata-rata sem. 2',
    'Curricular units 2nd sem (without evaluations)': 'Tanpa evaluasi sem. 2',
    'Unemployment rate': 'Tingkat pengangguran (%)',
    'Inflation rate': 'Tingkat inflasi (%)',
    'GDP': 'PDB',
}

KELOMPOK = {
    'Identitas & latar belakang': [
        'Marital status',
        'Gender',
        'Age at enrollment',
        'Nacionality',
        'International',
        'Displaced',
        'Educational special needs',
    ],
    'Pendaftaran & keluarga': [
        'Application mode',
        'Application order',
        'Course',
        'Daytime/evening attendance',
        'Previous qualification',
        'Previous qualification (grade)',
        'Admission grade',
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
    ],
    'Keuangan & beasiswa': [
        'Debtor',
        'Tuition fees up to date',
        'Scholarship holder',
    ],
    'Performa semester 1': [
        'Curricular units 1st sem (credited)',
        'Curricular units 1st sem (enrolled)',
        'Curricular units 1st sem (evaluations)',
        'Curricular units 1st sem (approved)',
        'Curricular units 1st sem (grade)',
        'Curricular units 1st sem (without evaluations)',
    ],
    'Performa semester 2': [
        'Curricular units 2nd sem (credited)',
        'Curricular units 2nd sem (enrolled)',
        'Curricular units 2nd sem (evaluations)',
        'Curricular units 2nd sem (approved)',
        'Curricular units 2nd sem (grade)',
        'Curricular units 2nd sem (without evaluations)',
    ],
    'Indikator ekonomi': [
        'Unemployment rate',
        'Inflation rate',
        'GDP',
    ],
}

WARNA_KELAS = {
    'Dropout': ('#b91c1c', '#fef2f2'),
    'Enrolled': ('#b45309', '#fffbeb'),
    'Graduate': ('#15803d', '#f0fdf4'),
}


@st.cache_resource
def muat_artefak():
    model = joblib.load(ROOT / 'model_terpilih.joblib')
    with open(ROOT / 'metadata.json', encoding='utf-8') as f:
        meta = json.load(f)
    return model, meta


def label_fitur(kolom: str) -> str:
    return LABEL_FITUR.get(kolom, kolom)


def opsi_kategorik(kolom: str, nilai: list[str]) -> tuple[list[str], dict[str, str]]:
    """Kembalikan opsi tampilan dan peta tampilan -> kode model."""
    peta_label = LABEL_KATEGORIK.get(kolom, {})
    tampilan = []
    balik = {}
    for kode in nilai:
        teks = peta_label.get(str(kode), str(kode))
        tampilan.append(teks)
        balik[teks] = str(kode)
    return tampilan, balik


def input_numerik(kolom: str, rentang: list[float]):
    bawah, atas = rentang
    judul = label_fitur(kolom)
    bulat = float(bawah).is_integer() and float(atas).is_integer()
    if bulat:
        return st.number_input(
            judul,
            min_value=int(bawah),
            max_value=int(atas),
            value=int((bawah + atas) // 2),
            step=1,
            key=f'num_{kolom}',
        )
    return st.number_input(
        judul,
        min_value=float(bawah),
        max_value=float(atas),
        value=float(round((bawah + atas) / 2, 3)),
        step=0.01,
        format='%.3f',
        key=f'num_{kolom}',
    )


def input_kategorik(kolom: str, nilai: list[str]):
    opsi, balik = opsi_kategorik(kolom, nilai)
    dipilih = st.selectbox(label_fitur(kolom), opsi, key=f'cat_{kolom}')
    return balik[dipilih]


def tampilkan_hasil(hasil: str, peluang=None, classes=None):
    warna, latar = WARNA_KELAS.get(str(hasil), ('#334155', '#f8fafc'))
    arti = {
        'Dropout': 'mahasiswa diperkirakan berisiko putus studi',
        'Enrolled': 'mahasiswa diperkirakan masih terdaftar / belum lulus',
        'Graduate': 'mahasiswa diperkirakan akan lulus',
    }.get(str(hasil), '')

    st.markdown(
        f"""
        <div style="border:1px solid {warna};background:{latar};padding:1.1rem 1.25rem;
                    border-radius:12px;margin:0.5rem 0 1rem 0;">
          <div style="font-size:0.85rem;color:#64748b;letter-spacing:0.04em;">
            HASIL PREDIKSI
          </div>
          <div style="font-size:1.75rem;font-weight:700;color:{warna};margin-top:0.25rem;">
            {hasil}
          </div>
          <div style="color:#334155;margin-top:0.35rem;">{arti}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if peluang is not None and classes is not None:
        tabel = pd.DataFrame(
            {
                'Kelas': [str(c) for c in classes],
                'Peluang': [round(float(p), 4) for p in peluang],
            }
        ).set_index('Kelas')
        st.subheader('Peluang tiap kelas')
        st.bar_chart(tabel)
        st.caption(
            'Peluang Naive Bayes bisa sangat dekat ke 0 atau 1. Angka itu '
            'menunjukkan keyakinan model, bukan probabilitas sejati di dunia nyata.'
        )


model, meta = muat_artefak()

# ---------------------------------------------------------------- header
st.title('Prediksi Status Akademik Mahasiswa')
st.caption(
    f"Model: {meta['nama_model']} · dilatih {meta['tanggal_dibuat']} · "
    f"scikit-learn {meta['versi_sklearn']}"
)

with st.expander('Tentang model ini', expanded=False):
    st.write(
        'Model memperkirakan status akademik mahasiswa ke dalam tiga kelas: '
        '**Dropout**, **Enrolled**, atau **Graduate**. Dilatih pada dataset '
        "*Predict Students' Dropout and Academic Success* "
        '(Realinho et al., UCI Machine Learning Repository).'
    )
    if 'metrik_uji' in meta:
        m = meta['metrik_uji']
        c1, c2 = st.columns(2)
        c1.metric('Akurasi uji', f"{m.get('accuracy', 0):.2%}")
        c2.metric('Macro-F1 uji', f"{m.get('macro_f1', 0):.4f}")
    st.warning(
        'Keluaran model adalah dugaan statistik untuk dukungan keputusan akademik, '
        'bukan kepastian, dan tidak boleh dipakai sebagai dasar tunggal '
        'tindakan terhadap mahasiswa.'
    )

tab_satu, tab_banyak = st.tabs(['Prediksi satu mahasiswa', 'Prediksi banyak baris (CSV)'])

# --------------------------------------------------------- satu mahasiswa
with tab_satu:
    isian: dict = {}
    for nama_kelompok, daftar_kolom in KELOMPOK.items():
        st.subheader(nama_kelompok)
        kolom_ui = st.columns(3)
        for i, kolom in enumerate(daftar_kolom):
            with kolom_ui[i % 3]:
                if kolom in meta['fitur_numerik']:
                    isian[kolom] = input_numerik(kolom, meta['rentang_numerik'][kolom])
                else:
                    isian[kolom] = input_kategorik(kolom, meta['nilai_kategorik'][kolom])

    # Urutan kolom wajib sama dengan saat model dilatih.
    baris = pd.DataFrame([isian])[meta['kolom_input']]

    st.divider()
    st.subheader('Ringkasan input')
    st.dataframe(baris, use_container_width=True)

    if st.button('Prediksi status', type='primary', use_container_width=False):
        hasil = model.predict(baris)[0]
        peluang = model.predict_proba(baris)[0] if hasattr(model, 'predict_proba') else None
        tampilkan_hasil(
            str(hasil),
            peluang=peluang,
            classes=getattr(model, 'classes_', None),
        )

# --------------------------------------------------------- banyak baris
with tab_banyak:
    st.write(
        'Unggah CSV dengan kolom fitur yang sama seperti data latih '
        '(lihat `lima_baris_uji.csv`). Kolom target bersifat opsional.'
    )
    st.download_button(
        'Unduh contoh lima_baris_uji.csv',
        data=(ROOT / 'lima_baris_uji.csv').read_bytes(),
        file_name='lima_baris_uji.csv',
        mime='text/csv',
    )

    berkas = st.file_uploader('Berkas CSV', type='csv')
    if berkas is not None:
        data = pd.read_csv(berkas)
        # Pastikan fitur kategorik bertipe string seperti saat pelatihan.
        for kolom in meta['fitur_kategorik']:
            if kolom in data.columns:
                data[kolom] = data[kolom].astype(str)

        kurang = [k for k in meta['kolom_input'] if k not in data.columns]
        if kurang:
            st.error(f'Kolom berikut tidak ada di berkas: {kurang}')
        else:
            siap = data[meta['kolom_input']]
            data['y_prediksi_aplikasi'] = model.predict(siap)
            st.dataframe(data, use_container_width=True)

            if 'y_prediksi_colab' in data.columns:
                cocok = (data['y_prediksi_colab'] == data['y_prediksi_aplikasi']).all()
                if cocok:
                    st.success('Seluruh prediksi aplikasi sama dengan prediksi Colab.')
                else:
                    st.error(
                        'Ada prediksi yang berbeda. Periksa urutan kolom, tipe data, '
                        'dan apakah berkas model sudah versi terbaru.'
                    )
            else:
                ringkas = data['y_prediksi_aplikasi'].value_counts().rename_axis('Kelas').reset_index(name='Jumlah')
                st.write('Ringkasan prediksi:')
                st.dataframe(ringkas, use_container_width=True)
