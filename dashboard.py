"""Prototype dashboard for anonymous TBreathe test data, not clinical use."""
import os
import requests
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

FEATURES = ['pir_active_ratio', 'pir_transitions', 'prior_response_ratio']
LABELS = ['respons_cepat', 'respons_terlambat', 'tidak_ada_respons']
st.set_page_config(page_title='TBreathe | IoT & ML', page_icon='🌿', layout='wide')
st.title('TBreathe · Monitoring & Machine Learning')
st.caption('Prototipe SIC Stage 3 — data uji anonim; bukan diagnosis atau verifikasi konsumsi obat.')
url = os.environ.get('TBREATHE_STATUS_URL', '')
@st.fragment(run_every='5s')
def monitor():
    st.subheader('Monitoring sensor fisik')
    if not url:
        st.info('Atur TBREATHE_STATUS_URL di lingkungan server setelah API ESP32 siap. Belum ada data.')
        return
    try:
        if not url.startswith('https://'):
            raise ValueError('Gunakan HTTPS')
        headers = {
            'X-Demo-Key': os.environ.get('TBREATHE_DEMO_KEY', ''),
            'Authorization': 'Bearer ' + os.environ.get('TBREATHE_STATUS_TOKEN', '')
        }
        r = requests.get(url, headers=headers, timeout=5, allow_redirects=False)
        r.raise_for_status()
        d = r.json()
        if d.get('source') != 'esp32_physical':
            raise ValueError('Sumber bukan ESP32 fisik')
        latest = d.get('latest') or {}
        ts = pd.to_datetime(latest.get('receivedAt'), utc=True, errors='coerce')
        age = (pd.Timestamp.now(tz='UTC') - ts).total_seconds() if pd.notna(ts) else None
        st.write('Status:', 'Terhubung' if age is not None and -10 <= age < 45 else 'Belum ada data terbaru')
        cols = st.columns(3)
        for col, name, key in zip(cols, ['PIR', 'Tombol', 'LED'], ['pir', 'buttonPressed', 'ledOn']):
            val = latest.get(key); col.metric(name, 'Aktif' if val is True else 'Tidak aktif' if val is False else '—')
        events = pd.DataFrame(d.get('events') or [])
        if {'receivedAt','pir'}.issubset(events.columns):
            events['waktu'] = pd.to_datetime(events['receivedAt'], utc=True, errors='coerce')
            events['PIR'] = events['pir'].map({True:1,False:0})
            series = events.dropna(subset=['waktu','PIR']).sort_values('waktu').set_index('waktu')[['PIR']]
            if not series.empty: st.line_chart(series)
        model = st.session_state.get('model')
        features = latest.get('prediction_features')
        if model is not None and age is not None and -10 <= age < 45 and isinstance(features, dict) and all(k in features for k in FEATURES):
            frame = pd.DataFrame([features])[FEATURES].apply(pd.to_numeric, errors='coerce')
            if frame.notna().all().all() and (frame['pir_active_ratio'].between(0,1)&frame['prior_response_ratio'].between(0,1)&frame['pir_transitions'].ge(0)).all():
                st.metric('Prediksi model (Python)', model.predict(frame)[0]); st.caption('Prediksi respons pengingat, bukan kondisi kesehatan. Belum dikirim ke aktuator.')
            else: st.info('Fitur live tidak valid.')
        else: st.info('Prediksi live menunggu model dan fitur sensor dari firmware/backend.')
    except Exception as e:
        st.warning('Data API belum bisa dibaca. Periksa koneksi dan format respons.')
monitor()
st.divider()
st.subheader('Training dan evaluasi')
st.write('Unggah CSV data uji asli: minimal 150 baris, tiga kelas, dan sesi independen. Fitur dihitung sebelum hasil respons diketahui. Jangan unggah identitas atau data kesehatan pasien.')
st.code('session_id,pir_active_ratio,pir_transitions,prior_response_ratio,label', language='text')
upload = st.file_uploader('Dataset CSV berlabel', type=['csv'])
if upload is not None:
    try:
        df = pd.read_csv(upload)
        needed = ['session_id',*FEATURES,'label']
        if not set(needed).issubset(df.columns): raise ValueError('Kolom CSV belum lengkap.')
        df = df[needed].dropna().drop_duplicates().copy()
        df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors='coerce')
        df = df.dropna()
        if len(df)<150 or set(df.label)!=set(LABELS): raise ValueError('Setelah cleaning diperlukan ≥150 baris unik dan tepat tiga kelas.')
        if not (df.pir_active_ratio.between(0,1)&df.prior_response_ratio.between(0,1)&df.pir_transitions.ge(0)).all(): raise ValueError('Rentang fitur tidak valid.')
        st.write('Jumlah baris bersih:',len(df)); st.bar_chart(df.label.value_counts())
        if st.button('Latih & evaluasi Random Forest'):
            # Keep entire sessions on one side to avoid same-session leakage.
            splits = GroupShuffleSplit(n_splits=50,test_size=.25,random_state=42).split(df,groups=df.session_id)
            valid = next(((a,b) for a,b in splits if set(df.iloc[a].label)==set(LABELS) and set(df.iloc[b].label)==set(LABELS)),None)
            if valid is None: raise ValueError('Sesi tiap kelas belum cukup beragam untuk split independen.')
            a,b=valid; train,test=df.iloc[a],df.iloc[b]
            model=RandomForestClassifier(n_estimators=50,max_depth=6,random_state=42,class_weight='balanced').fit(train[FEATURES],train.label)
            yhat=model.predict(test[FEATURES]); y=test.label
            st.session_state.model=model
            st.session_state.metrics={'Accuracy':accuracy_score(y,yhat),'Precision macro':precision_score(y,yhat,average='macro',zero_division=0),'Recall macro':recall_score(y,yhat,average='macro',zero_division=0),'F1 macro':f1_score(y,yhat,average='macro',zero_division=0)}
            st.session_state.matrix=pd.DataFrame(confusion_matrix(y,yhat,labels=LABELS),index=LABELS,columns=LABELS)
            st.session_state.split=(len(train),len(test))
        if 'metrics' in st.session_state:
            st.caption(f"Hasil pelatihan terakhir: train {st.session_state.split[0]}, test {st.session_state.split[1]} baris")

            st.write('Confusion matrix (baris aktual, kolom prediksi)'); st.dataframe(st.session_state.matrix)
            st.caption('Model hanya tersimpan di sesi Streamlit. Belum merupakan deployment Edge.')
    except Exception as e: st.error(str(e))
else: st.info('Belum ada dataset. Tidak ada metrik atau prediksi yang dibuat-buat.')



st.divider()
st.subheader("Evaluasi model")

metrics = st.session_state.get("metrics", {})

items = [
    ("Accuracy", "Accuracy"),
    ("Precision", "Precision macro"),
    ("Recall", "Recall macro"),
    ("F1-Score", "F1 macro")
]

for col, (label, key) in zip(st.columns(4), items):
    value = metrics.get(key)
    col.metric(
        label,
        f"{value:.2%}" if value is not None else chr(8212)
    )

if not metrics:
    st.caption("Model belum dilatih.")
else:
    st.caption("Metrik hasil pelatihan terakhir.")
