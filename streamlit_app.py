from pathlib import Path
import io
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from model_utils import make_features

BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / 'streamlit_app_artifacts'
MODEL_PATH = ARTIFACTS / 'appointment_rf_streamlit.joblib'
METRICS_PATH = ARTIFACTS / 'metrics.json'
DEFAULT_THRESHOLD = 0.55

st.set_page_config(page_title='Appointment Attendance Predictor', layout='wide')

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding='utf-8'))
    return {}

def predict_frame(model, raw_df, threshold):
    features = make_features(raw_df)
    prob = model.predict_proba(features)[:, 1]
    result = raw_df.copy()
    result['NoShow_Probability'] = np.round(prob, 4)
    result['Prediction'] = np.where(prob >= threshold, 'Likely No-show', 'Likely Attend')
    result['Risk_Level'] = pd.cut(
        prob, bins=[-0.01, 0.30, 0.60, 1.01],
        labels=['Low', 'Medium', 'High']
    ).astype(str)
    return result

st.title('Appointment Attendance Predictor')
st.caption('Random Forest model — default threshold: 0.55')

if not MODEL_PATH.exists():
    st.error('Model file is missing. Run train_streamlit_rf.py first.')
    st.stop()

model = load_model()
metrics = load_metrics()

with st.sidebar:
    st.header('Decision settings')
    threshold = st.slider(
        'No-show threshold', min_value=0.10, max_value=0.90,
        value=float(metrics.get('threshold', DEFAULT_THRESHOLD)), step=0.01,
        help='Lower values catch more possible no-shows but create more false alarms.'
    )
    st.info('Use a lower threshold when missing a no-show is more costly than sending an extra reminder.')

if metrics:
    st.subheader('Validation metrics')
    cols = st.columns(5)
    for col, label, key in zip(cols, ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'], ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']):
        col.metric(label, f"{metrics.get(key, 0):.1%}")
    st.caption('Metrics are calculated on a patient-grouped holdout set. The threshold above is used for app predictions.')

single_tab, batch_tab = st.tabs(['Single appointment', 'Batch CSV'])

with single_tab:
    st.subheader('Enter appointment details')
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input('Age', min_value=0, max_value=115, value=37)
        gender = st.selectbox('Gender', ['F', 'M'])
        neighbourhood = st.text_input('Neighbourhood', value='JARDIM CAMBURI')
        scholarship = st.selectbox('Scholarship', [0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
        sms = st.selectbox('SMS received', [0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
    with c2:
        scheduled_day = st.date_input('Scheduled date')
        scheduled_time = st.time_input('Scheduled time')
        appointment_day = st.date_input('Appointment date')
        hypertension = st.selectbox('Hypertension', [0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
        diabetes = st.selectbox('Diabetes', [0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
    with c3:
        alcoholism = st.selectbox('Alcoholism', [0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
        handicap = st.selectbox('Handicap level', [0, 1, 2, 3, 4])
        st.write('')
        st.write('')
        run_single = st.button('Predict attendance', type='primary', use_container_width=True)

    if run_single:
        scheduled = pd.Timestamp.combine(pd.Timestamp(scheduled_day), scheduled_time).tz_localize('UTC')
        appointment = pd.Timestamp(appointment_day).tz_localize('UTC')
        row = pd.DataFrame([{
            'Age': age, 'Gender': gender, 'Neighbourhood': neighbourhood,
            'Scholarship': scholarship, 'SMS_received': sms,
            'Hipertension': hypertension, 'Diabetes': diabetes,
            'Alcoholism': alcoholism, 'Handcap': handicap,
            'ScheduledDay': scheduled.isoformat(), 'AppointmentDay': appointment.isoformat(),
        }])
        result = predict_frame(model, row, threshold)
        p = float(result.iloc[0]['NoShow_Probability'])
        st.divider()
        if p >= threshold:
            st.error(f'Prediction: Likely No-show — probability {p:.1%}')
        else:
            st.success(f'Prediction: Likely Attend — no-show probability {p:.1%}')
        st.progress(min(max(p, 0.0), 1.0), text=f'No-show probability: {p:.1%}')
        st.dataframe(result[['Prediction', 'Risk_Level', 'NoShow_Probability']], use_container_width=True, hide_index=True)

with batch_tab:
    st.subheader('Upload a CSV for batch predictions')
    st.write('The CSV should contain the original appointment columns, including ScheduledDay and AppointmentDay.')
    uploaded = st.file_uploader('Choose CSV', type=['csv'])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            result = predict_frame(model, batch, threshold)
            st.success(f'Generated predictions for {len(result):,} rows.')
            st.dataframe(result.head(100), use_container_width=True)
            csv_bytes = result.to_csv(index=False).encode('utf-8-sig')
            st.download_button('Download predictions CSV', data=csv_bytes, file_name='appointment_predictions.csv', mime='text/csv')
        except Exception as exc:
            st.error(f'Could not process this file: {exc}')

with st.expander('Model notes'):
    st.markdown('- `1` means likely no-show and `0` means likely attendance.\n- PatientId and AppointmentID are not required for prediction and are not used as model features.\n- If SMS status is not known at prediction time, set SMS received to 0 and retrain a dedicated pre-SMS model for production use.')
