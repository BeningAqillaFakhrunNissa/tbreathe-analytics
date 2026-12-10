"""TBreathe: alat input dataset dan evaluasi eksperimen, bukan penggunaan klinis."""
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

COLUMNS = ['id_uji', 'aktivitas', 'jam_jadwal', 'selisih_menit', 'pir_terdeteksi', 'tombol_ditekan', 'durasi_respon_detik', 'label']
LABELS = ['Tepat Waktu', 'Terlambat', 'Terlewat']


def read_dataset(source):
    df = pd.read_csv(source, encoding='utf-8-sig', dtype={'id_uji': 'string', 'jam_jadwal': 'string'})
    df.columns = df.columns.str.strip()
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError('Kolom belum lengkap: ' + ', '.join(missing))
    if len(df.columns) != len(COLUMNS) or set(df.columns) != set(COLUMNS):
        raise ValueError('Gunakan tepat 8 kolom dataset TBreathe.')
    df = df[COLUMNS].copy()
    for c in ['id_uji', 'aktivitas', 'jam_jadwal', 'label']:
        df[c] = df[c].astype('string').str.strip()
        if df[c].isna().any() or df[c].eq('').any():
            raise ValueError(f'Kolom {c} tidak boleh kosong.')
    for c in ['id_uji', 'aktivitas']:
        if df[c].str.startswith(('=', '+', '-', '@')).any() or df[c].str.contains(r'[\r\n\t]', regex=True).any():
            raise ValueError('Teks CSV tidak aman pada ' + c)
    if df.id_uji.duplicated().any():
        raise ValueError('id_uji harus unik.')
    if len(df) < 150 or set(df.label) != set(LABELS):
        raise ValueError('Diperlukan minimal 150 baris dan ketiga label: Tepat Waktu, Terlambat, Terlewat.')
    for c in ['pir_terdeteksi', 'tombol_ditekan']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        if not df[c].isin([0,1]).all():
            raise ValueError(f'{c} harus bernilai 0 atau 1.')
    if not df.jam_jadwal.str.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d').all():
        raise ValueError('jam_jadwal harus dalam format HH:MM.')
    df['menit_jadwal'] = df.jam_jadwal.str[:2].astype(int)*60 + df.jam_jadwal.str[3:].astype(int)
    # Kolom hasil respons tidak pernah digunakan untuk prediksi.
    for c in ['selisih_menit', 'durasi_respon_detik']:
        original = df[c].copy()
        df[c] = pd.to_numeric(original, errors='coerce')
        valid = df[c].ge(0) & df[c].lt(float('inf'))
        if (original.notna() & ~valid).any():
            raise ValueError(f'{c} harus berupa angka nonnegatif atau kosong.')
        if df.loc[df.label.ne('Terlewat'), c].isna().any():
            raise ValueError(f'{c} wajib diisi untuk respons yang dikonfirmasi.')
    if not df.tombol_ditekan.eq(df.label.ne('Terlewat').astype(int)).all():
        raise ValueError('Status tombol dan label tidak konsisten untuk format uji tombol ini.')
    return df


def label_check(df, repeat=5, alert=15):
    # Batas waktu adalah contoh konfigurasi uji, bukan aturan terapi.
    durations = df.durasi_respon_detik
    expected = pd.Series('Terlewat', index=df.index)
    confirmed = df.tombol_ditekan.eq(1)
    expected.loc[confirmed & durations.lt(repeat*60)] = 'Tepat Waktu'
    expected.loc[confirmed & durations.ge(repeat*60) & durations.lt(alert*60)] = 'Terlambat'
    return int(df.label.ne(expected).sum())


def train_experiment(df, use_pir=False):
    features = ['menit_jadwal'] + (['pir_terdeteksi'] if use_pir else [])
    if df.label.value_counts().min() < 4:
        raise ValueError('Minimal empat baris untuk setiap kelas pada uji split ini.')
    train, test = train_test_split(df, test_size=.25, random_state=42, stratify=df.label)
    model = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42, class_weight='balanced', n_jobs=1)
    model.fit(train[features], train.label)
    pred = model.predict(test[features]); y = test.label
    result = {
        'schema_version': 1, 'project': 'TBreathe', 'algorithm': 'Random Forest',
        'evaluation_status': 'exploratory_only', 'label_policy': 'imported_labels_not_verified',
        'split_method': 'stratified_random_rows_not_independent_sessions',
        'features': features, 'dataset_count': int(len(df)), 'train_count': int(len(train)), 'test_count': int(len(test)),
        'labels': LABELS, 'class_counts': {k:int(df.label.eq(k).sum()) for k in LABELS},
        'metrics': {'accuracy': float(accuracy_score(y,pred)), 'precision': float(precision_score(y,pred,labels=LABELS,average='macro',zero_division=0)), 'recall': float(recall_score(y,pred,labels=LABELS,average='macro',zero_division=0)), 'f1': float(f1_score(y,pred,labels=LABELS,average='macro',zero_division=0))},
        'confusion_matrix': confusion_matrix(y,pred,labels=LABELS).tolist(),
        'created_at': datetime.now(timezone.utc).isoformat(),
        'live_prediction': None,
        'notes': ['Evaluasi uji program dengan label CSV asli, bukan validasi perangkat atau medis.', 'Identitas sesi tidak tersedia; split baris bukan pengujian sesi independen.', 'Tidak memuat data baris, identitas, jadwal individual, kredensial, atau model terlatih.']
    }
    predictions = pd.DataFrame({'id_uji': test.id_uji.to_numpy(), 'label_aktual': y.to_numpy(), 'label_prediksi': pred, 'confidence': model.predict_proba(test[features]).max(axis=1), 'evaluasi': ['Benar' if a == b else 'Salah' for a,b in zip(y,pred)]})
    return result, predictions


def main():
    import streamlit as st
    st.set_page_config(page_title='TBreathe Analytics', layout='centered')
    st.markdown("""<style>
    .block-container {max-width: 940px; padding-top: 2.6rem; padding-bottom: 2rem;}
    h1 {font-size: 2rem !important; color:#24566a;}
    h2, h3 {font-size: 1.25rem !important;}
    </style>""", unsafe_allow_html=True)
    st.title('TBreathe Analytics')
    st.caption('Impor, proses, dan ekspor dataset pengujian')
    st.subheader('Impor dataset')
    with st.expander('Format CSV (8 kolom)'):
        st.code(','.join(COLUMNS), language='text')
    anonymous = st.checkbox('Data uji anonim, tanpa identitas atau data kesehatan pasien.')
    if not anonymous:
        st.session_state.pop('result', None)
        st.session_state.pop('input_key', None)
        return
    upload = st.file_uploader('Pilih CSV', type=['csv'])
    if upload is None:
        st.session_state.pop('result', None)
        st.session_state.pop('input_key', None)
        return
    try:
        df = read_dataset(upload)
    except (ValueError, TypeError, UnicodeError, pd.errors.ParserError) as exc:
        st.session_state.pop('result', None)
        st.session_state.pop('input_key', None)
        st.error(str(exc))
        return
    st.success(f'{len(df)} data berhasil dibaca · 8 kolom')
    counts = df.label.value_counts().reindex(LABELS, fill_value=0)
    for col, label, bg, fg in zip(st.columns(3), LABELS, ['#e7f4eb','#fdf2dc','#fbeaec'], ['#286e58','#89641c','#a34b51']):
        n = int(counts[label])
        col.markdown(f'<div style="background:{bg};color:{fg};padding:14px;border-radius:12px;min-height:100px"><div>{label}</div><strong style="font-size:26px">{n}</strong><div>{n/len(df):.1%}</div></div>', unsafe_allow_html=True)
    st.divider()
    left, right = st.columns([3,1])
    left.subheader('Pratinjau dataset')
    right.download_button('Ekspor CSV', df[COLUMNS].to_csv(index=False).encode('utf-8-sig'), 'dataset_tbreathe.csv', 'text/csv')
    st.dataframe(df[COLUMNS], hide_index=True, height=220, use_container_width=True)
    mismatch = label_check(df)
    st.caption(f'Aturan contoh 5/15 menit: {mismatch} label berbeda. Label asli dipertahankan. Durasi Terlewat bukan waktu konfirmasi.')
    st.divider()
    st.subheader('Proses dataset')
    st.caption('Random Forest — uji alur program. Belum ada identitas sesi untuk evaluasi independen. Fitur hasil respons tidak dipakai sebagai input model.')
    use_pir = st.checkbox('PIR diukur sebelum pengingat pada seluruh baris.', value=False)
    st.caption('Fitur: jam jadwal' + (' dan PIR sebelum pengingat.' if use_pir else ' saja.'))
    key = (hashlib.sha256(upload.getvalue()).hexdigest(), use_pir)
    if st.session_state.get('input_key') != key:
        st.session_state.pop('result', None)
        st.session_state['input_key'] = key
    if st.button('Proses dataset', type='primary'):
        try:
            result, predictions = train_experiment(df, use_pir)
            result['example_policy_mismatch_count'] = mismatch
            st.session_state['result'] = (result, predictions)
        except ValueError as exc:
            st.session_state.pop('result', None)
            st.error(str(exc))
    stored = st.session_state.get('result')
    if stored:
        result, predictions = stored
        st.success('Uji training selesai. Hasil siap diekspor.')
        st.caption(f"Data latih {result['train_count']} · Data uji {result['test_count']} · Evaluasi eksploratif")
        a,b = st.columns(2)
        a.download_button('Ekspor hasil prediksi', predictions.to_csv(index=False).encode('utf-8-sig'), 'hasil_prediksi_tbreathe.csv', 'text/csv')
        evaluation = [{'jenis':'metrik','aktual':'','prediksi':'','nama':k,'nilai':v} for k,v in result['metrics'].items()]
        evaluation += [{'jenis':'confusion_matrix','aktual':x,'prediksi':y,'nama':'jumlah','nilai':result['confusion_matrix'][i][j]} for i,x in enumerate(LABELS) for j,y in enumerate(LABELS)]
        b.download_button('Ekspor evaluasi', pd.DataFrame(evaluation).to_csv(index=False).encode('utf-8-sig'), 'evaluasi_model_tbreathe.csv', 'text/csv')
        st.download_button('Unduh hasil ML (JSON)', json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), 'tbreathe_ml_result.json', 'application/json')
        st.caption('File hasil siap untuk integrasi berikutnya. Belum dikirim ke D1 atau website. Hasil uji belum memvalidasi perangkat maupun prediksi live.')


if __name__ == '__main__':
    main()
