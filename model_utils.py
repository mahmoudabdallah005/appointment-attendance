from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = [
    'Age', 'Gender', 'Scholarship', 'Hypertension', 'Diabetes', 'Alcoholism',
    'Handicap', 'SMS_received', 'WaitingDays', 'BookingPeriod', 'ApptWeekday',
    'Neighbourhood', 'ScheduledHour', 'AppointmentMonth', 'ChronicCount'
]
CATEGORICAL = ['Gender', 'BookingPeriod', 'ApptWeekday', 'Neighbourhood']
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]


def make_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    # Accept both raw Kaggle names and cleaned notebook names.
    rename = {'Hipertension': 'Hypertension', 'Handcap': 'Handicap', 'No-show': 'NoShow'}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if 'Age' in df:
        df['Age'] = pd.to_numeric(df['Age'], errors='coerce').clip(lower=0)
    if 'ScheduledDay' in df.columns and 'AppointmentDay' in df.columns:
        s = pd.to_datetime(df['ScheduledDay'], utc=True, errors='coerce')
        a = pd.to_datetime(df['AppointmentDay'], utc=True, errors='coerce')
        df['WaitingDays'] = (a.dt.normalize() - s.dt.normalize()).dt.days
        df['ScheduledHour'] = s.dt.hour
        df['AppointmentMonth'] = a.dt.month
        df['ApptWeekday'] = a.dt.day_name()
        df['BookingPeriod'] = pd.cut(
            s.dt.hour, bins=[-1, 11, 17, 23],
            labels=['Morning', 'Afternoon', 'Evening']
        ).astype(object)
    else:
        for c in ['WaitingDays', 'ScheduledHour', 'AppointmentMonth', 'ApptWeekday', 'BookingPeriod']:
            if c not in df.columns:
                df[c] = np.nan
    for c in ['Scholarship', 'Hypertension', 'Diabetes', 'Alcoholism', 'Handicap', 'SMS_received']:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
    df['ChronicCount'] = (
        df['Hypertension'] + df['Diabetes'] + df['Alcoholism'] + (df['Handicap'] > 0).astype(int)
    )
    for c in CATEGORICAL:
        if c not in df.columns:
            df[c] = np.nan
    return df[FEATURES].copy()


def build_pipeline(random_state=42):
    pre = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), NUMERIC),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]), CATEGORICAL),
    ])
    clf = RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_leaf=7,
        class_weight='balanced', random_state=random_state, n_jobs=-1
    )
    return Pipeline([('preprocess', pre), ('model', clf)])


def load_model(path):
    return joblib.load(path)
