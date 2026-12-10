"""TBreathe: alat input dataset dan evaluasi eksperimen, bukan penggunaan klinis."""
import hashlib
from html import escape
import json
import os
import requests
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


def fetch_device(url, key, token):
    # Hanya endpoint proyek yang sudah dipakai oleh pengujian lokal.
    if url != 'https://tbreathe-api.beningaqilla73.workers.dev/api/device/status':
        return None, 'URL API lokal belum sesuai.'
    if not key or not token:
        return None, 'Autentikasi pengujian lokal belum tersedia.'
    try:
        response = requests.get(url, headers={'X-Demo-Key': key, 'Authorization': 'Bearer ' + token}, timeout=5, allow_redirects=False)
        if response.status_code != 200:
            return None, 'API belum dapat diakses atau sesi berakhir.'
        data = response.json()
        if data.get('success') is not True or data.get('source') != 'esp32_physical':
            return None, 'Sumber data ESP32 belum terverifikasi.'
        latest = data.get('latest')
        if not isinstance(latest, dict):
            return None, 'Belum ada pembacaan perangkat.'
        stamp = pd.to_datetime(latest.get('receivedAt'), utc=True, errors='coerce')
        if pd.isna(stamp):
            return None, 'Waktu pembacaan sensor belum tersedia.'
        age = (pd.Timestamp.now(tz='UTC') - stamp).total_seconds()
        if not -10 <= age < 45:
            return None, 'Data tidak terbaru. Periksa perangkat dan koneksi.'
        return {'stamp': stamp, **{k: latest.get(k) if isinstance(latest.get(k), bool) else None for k in ['pir', 'buttonPressed', 'ledOn', 'speakerOn', 'micReady']}}, 'Terhubung — data terbaru diterima'
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        return None, 'Pembacaan API gagal. Periksa koneksi.'


def metric_grid(st, pairs, columns):
    # Values are escaped even though most labels and values are fixed.
    cards = ''.join(
        f'<div class="tb-metric"><span>{escape(str(label))}</span>'
        f'<strong>{escape(str(value))}</strong></div>'
        for label, value in pairs
    )
    st.markdown(f'<div class="tb-grid tb-grid-{columns}">{cards}</div>', unsafe_allow_html=True)


def show_monitor(st):
    # Jangan membaca token pasien sebagai kredensial bersama pada aplikasi publik.
    local = st.get_option('server.address') == '127.0.0.1'
    url = os.environ.get('TBREATHE_STATUS_URL', '') if local else ''
    key = os.environ.get('TBREATHE_DEMO_KEY', '') if local else ''
    token = os.environ.get('TBREATHE_STATUS_TOKEN', '') if local else ''
    ready = bool(local and url and key and token)

    @st.fragment(run_every='5s' if ready else None)
    def monitor():
        with st.container(border=True):
            st.subheader('Monitoring perangkat IoT')
            latest, status = (fetch_device(url, key, token) if ready else (None, 'Monitoring online belum terhubung' if not local else 'Koneksi pengujian lokal belum dikonfigurasi'))
            tone = 'online' if latest is not None else 'offline'
            status_label = 'Terhubung' if latest is not None else 'Belum terhubung'
            st.markdown(f'<span class="tb-status {tone}"><i></i>{status_label}</span>', unsafe_allow_html=True)
            def value(k, yes, no):
                val = latest.get(k) if latest is not None else None
                return yes if val is True else no if val is False else '—'
            metric_grid(st, [
                ('PIR', value('pir', 'Gerakan', 'Diam')),
                ('Tombol', value('buttonPressed', 'Ditekan', 'Dilepas')),
                ('LED', value('ledOn', 'Menyala', 'Mati')),
                ('Speaker', value('speakerOn', 'Aktif', 'Nonaktif')),
                ('Mikrofon', value('micReady', 'Siap', 'Belum siap')),
            ], 5)
            if latest is None:
                st.caption(status)
            if latest is not None:
                st.caption('Pembaruan sensor setiap 5 detik. Pembacaan terakhir: ' + latest['stamp'].tz_convert('Asia/Jakarta').strftime('%H:%M:%S WIB'))
                samples = st.session_state.get('local_pir_samples', [])
                if latest['pir'] is not None and (not samples or latest['stamp'] > samples[-1]['waktu']):
                    samples = (samples + [{'waktu': latest['stamp'], 'PIR': int(latest['pir'])}])[-120:]
                    st.session_state['local_pir_samples'] = samples
            elif not ready:
                st.session_state.pop('local_pir_samples', None)
            samples = st.session_state.get('local_pir_samples', [])
            if samples:
                with st.expander('Riwayat PIR sesi pengujian', expanded=True):
                    st.line_chart(pd.DataFrame(samples).set_index('waktu')['PIR'])
                    st.caption('1 = gerakan, 0 = diam. Sampel yang diterima selama sesi ini, bukan riwayat tersimpan di database.')
            else:
                st.markdown('<div class="tb-empty"><b>Grafik sensor PIR</b><br>Menunggu pembacaan sensor.</div>', unsafe_allow_html=True)
            st.caption('Prediksi live belum terhubung. Status sensor bukan bukti konsumsi obat.')
    monitor()


def main():
    import streamlit as st
    st.set_page_config(page_title='TBreathe Analytics', layout='wide')
    st.markdown("""<style>
    .stApp {background:#f4f7fb;}
    .block-container {max-width:1220px; padding-top:3.4rem; padding-bottom:2rem; padding-left:2rem; padding-right:2rem;}
    h1 {font-size:1.85rem !important; color:#203849; letter-spacing:-.025em; padding-bottom:.12rem !important;}
    h2, h3 {font-size:1.08rem !important; color:#203849; padding-top:0 !important; padding-bottom:.1rem !important;}
    [data-testid="stVerticalBlock"] {gap:.75rem;}
    [data-testid="stVerticalBlockBorderWrapper"] {background:#fff; border:1px solid #e2e9ef; border-radius:14px;}
    [data-testid="stCaptionContainer"] p {font-size:.81rem; color:#65798b;}
    .tb-grid {display:grid; gap:12px; min-width:0;}
    .tb-grid-5 {grid-template-columns:repeat(5,minmax(0,1fr));}
    .tb-grid-4 {grid-template-columns:repeat(4,minmax(0,1fr));}
    .tb-grid-3 {grid-template-columns:repeat(3,minmax(0,1fr));}
    .tb-metric,.tb-card {box-sizing:border-box; min-width:0; padding:14px 16px; border-radius:11px; display:flex; flex-direction:column; gap:7px; overflow-wrap:anywhere;}
    .tb-metric {background:#edf3f9; min-height:77px; border:1px solid #e5edf5;}
    .tb-metric span {font-size:.82rem; color:#60768a;}
    .tb-metric strong {font-size:1.17rem; color:#24566a; line-height:1.3;}
    .tb-card {min-height:104px; justify-content:space-between; font-size:.88rem;}
    .tb-card strong {font-size:1.65rem; line-height:1.2;}
    .tb-card small {font-size:.78rem;}
    .tb-status {display:inline-flex; align-items:center; gap:6px; font-size:.78rem; font-weight:600; border-radius:20px; padding:5px 10px;}
    .tb-status i {width:7px; height:7px; border-radius:50%; background:currentColor;}
    .tb-status.online {background:#e7f4eb; color:#286e58;}
    .tb-status.offline {background:#edf3f9; color:#65798b;}
    .tb-empty {text-align:center; padding:19px 12px; border:1px dashed #dbe6ee; background:#f8fafc; border-radius:10px; color:#65798b; font-size:.82rem;}
    .tb-empty b {font-size:.87rem; color:#3b5669;}
    .stButton button,.stDownloadButton button,[data-testid="stPopoverButton"] {font-size:.82rem; border-radius:8px; min-height:2.25rem;}
    @media(max-width:900px) {.tb-grid-5 {grid-template-columns:repeat(3,minmax(0,1fr));}}
    @media(max-width:600px) {
      .block-container {padding-left:1rem; padding-right:1rem;}
      .tb-grid-5,.tb-grid-4 {grid-template-columns:repeat(2,minmax(0,1fr));}
      .tb-grid-3 {gap:7px;}
      .tb-card,.tb-metric {padding:10px;}
      .tb-card strong {font-size:1.35rem;}
    }
    @media(max-width:340px) {.tb-grid-3 {grid-template-columns:1fr;}}
    </style>""", unsafe_allow_html=True)
    st.title('TBreathe Analytics')
    st.caption('Monitoring IoT, analisis data, dan evaluasi Machine Learning')
    show_monitor(st)
    # Reservasi posisi dashboard sebelum bagian pengelolaan file.
    distribution = st.container(border=True)
    evaluation_panel = st.container(border=True)
    dataset_panel = st.container(border=True)
    with dataset_panel:
        title_col, import_col, export_col = st.columns([4, 1.5, 1.5], vertical_alignment='center')
        title_col.subheader('Dataset pengujian')
        with import_col:
            with st.popover('Impor CSV', use_container_width=True):
                st.caption('Gunakan data simulasi/pengujian anonim saja, bukan data pasien.')
                upload = st.file_uploader('Pilih CSV (8 kolom)', type=['csv'], label_visibility='collapsed')
                st.caption('Format: ' + ', '.join(COLUMNS))
        df = None
        if upload is not None:
            try:
                if upload.size > 5 * 1024 * 1024:
                    raise ValueError('Ukuran CSV maksimal 5 MB untuk pengujian.')
                df = read_dataset(upload)
            except (ValueError, TypeError, UnicodeError, pd.errors.ParserError) as exc:
                st.error(str(exc))
        with export_col:
            st.download_button('Ekspor CSV', df[COLUMNS].to_csv(index=False).encode('utf-8-sig') if df is not None else b'', 'dataset_tbreathe.csv', 'text/csv', disabled=df is None, use_container_width=True)
        if df is not None:
            st.success(f'{len(df)} data berhasil dibaca · 8 kolom')
        else:
            st.session_state.pop('result', None)
            st.session_state.pop('input_key', None)
    counts = df.label.value_counts().reindex(LABELS, fill_value=0) if df is not None else None
    with distribution:
        st.subheader('Distribusi respons')
        st.caption('Sumber: label CSV yang diimpor' if df is not None else 'Riwayat respons perangkat belum terhubung.')
        cards = []
        for label, bg, fg in zip(LABELS, ['#e7f4eb','#fdf2dc','#fbeaec'], ['#286e58','#89641c','#a34b51']):
            n = int(counts[label]) if counts is not None else '—'
            percent = f'{n/len(df):.1%}'.replace('.', ',') if counts is not None else '—%'
            cards.append(f'<div class="tb-card" style="background:{bg};color:{fg}"><div>{label}</div><strong>{n}</strong><small>{percent}</small></div>')
        st.markdown('<div class="tb-grid tb-grid-3">' + ''.join(cards) + '</div>', unsafe_allow_html=True)
        if counts is not None:
            with st.expander('Grafik distribusi kelas', expanded=True):
                st.bar_chart(counts, height=180)
        else:
            st.markdown('<div class="tb-empty"><b>Grafik distribusi kelas</b><br>Menunggu data respons.</div>', unsafe_allow_html=True)
    with dataset_panel:
        if df is None:
            st.markdown('<div class="tb-empty"><b>Belum ada data pengujian</b><br>Impor CSV untuk memulai analisis.</div>', unsafe_allow_html=True)
        else:
            st.dataframe(df[COLUMNS], hide_index=True, height=250, use_container_width=True)
            st.caption(f'{len(df)} data · 8 kolom')
            mismatch = label_check(df)
            with st.expander('Catatan validasi'):
                st.write(f'Aturan contoh 5/15 menit: {mismatch} label berbeda. Label asli dipertahankan. Durasi Terlewat bukan waktu konfirmasi.')
        st.markdown('**Random Forest · evaluasi awal**')
        with st.popover('Pengaturan fitur uji'):
            use_pir = st.checkbox('PIR diukur sebelum pengingat pada seluruh baris.', value=False, disabled=df is None)
    with dataset_panel:
        if df is not None:
            st.caption('Fitur: jam jadwal' + (' dan PIR sebelum pengingat.' if use_pir else ' saja.') + ' Split baris, belum ada identitas sesi.')
            key = (hashlib.sha256(upload.getvalue()).hexdigest(), use_pir)
            if st.session_state.get('input_key') != key:
                st.session_state.pop('result', None)
                st.session_state['input_key'] = key
        if st.button('Proses dataset', type='primary', disabled=df is None) and df is not None:
            try:
                result, predictions = train_experiment(df, use_pir)
                result['example_policy_mismatch_count'] = mismatch
                st.session_state['result'] = (result, predictions)
            except ValueError as exc:
                st.session_state.pop('result', None)
                st.error(str(exc))
        stored = st.session_state.get('result') if df is not None else None
        prediction_csv = evaluation_csv = b''
        result_json = ''
        if stored:
            result, predictions = stored
            st.success('Uji training selesai. Hasil siap diekspor.')
            st.caption(f"Data latih {result['train_count']} · Data uji {result['test_count']} · Evaluasi eksploratif")
            prediction_csv = predictions.to_csv(index=False).encode('utf-8-sig')
            evaluation = [{'jenis':'metrik','aktual':'','prediksi':'','nama':k,'nilai':v} for k,v in result['metrics'].items()]
            evaluation += [{'jenis':'confusion_matrix','aktual':x,'prediksi':y,'nama':'jumlah','nilai':result['confusion_matrix'][i][j]} for i,x in enumerate(LABELS) for j,y in enumerate(LABELS)]
            evaluation_csv = pd.DataFrame(evaluation).to_csv(index=False).encode('utf-8-sig')
            result_json = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with evaluation_panel:
        st.subheader('Evaluasi model')
        metric_grid(st, [(label, f"{result['metrics'][key]:.1%}" if stored else '—') for label, key in [('Accuracy','accuracy'), ('Precision','precision'), ('Recall','recall'), ('F1-Score','f1')]], 4)
        if stored:
            st.caption('Precision, Recall, F1: macro average. Evaluasi eksploratif, bukan validasi akhir.')
            with st.expander('Confusion matrix'):
                st.caption('Baris aktual, kolom prediksi.')
                st.dataframe(pd.DataFrame(result['confusion_matrix'], index=LABELS, columns=LABELS))
            with st.expander('Hasil prediksi data uji'):
                st.dataframe(predictions, hide_index=True, height=220, use_container_width=True)
        else:
            st.caption('Hasil tersedia setelah proses dataset.')
    with dataset_panel:
        with st.popover('Ekspor hasil ML', disabled=not stored):
            st.download_button('Hasil prediksi (CSV)', prediction_csv, 'hasil_prediksi_tbreathe.csv', 'text/csv', disabled=not stored, use_container_width=True)
            st.download_button('Evaluasi (CSV)', evaluation_csv, 'evaluasi_model_tbreathe.csv', 'text/csv', disabled=not stored, use_container_width=True)
            st.download_button('Ringkasan ML (JSON)', result_json, 'tbreathe_ml_result.json', 'application/json', disabled=not stored, use_container_width=True)
        st.caption('Hasil belum dikirim ke D1 atau website. Hasil uji belum memvalidasi perangkat maupun prediksi live.')


if __name__ == '__main__':
    main()
