import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Config:
    # Server settings
    HOST = '0.0.0.0'
    PORT = 5000
    DEBUG = False
    # Firebase
    FIREBASE_DATABASE_URL = 'https://msd-monitor-system-default-rtdb.europe-west1.firebasedatabase.app/'
    FIREBASE_CREDENTIALS_PATH = os.environ.get(
        'FIREBASE_CREDENTIALS_PATH',
        str(PROJECT_ROOT / 'msd-monitor-system-firebase-adminsdk-fbsvc-57e212bc0a.json'),
    )
    FIREBASE_STORAGE_URL = 'https://ergo-a4b30-default-rtdb.firebaseio.com/'
    # Data ingestion – exact sensor IDs as sent by ESP32
    EXPECTED_SENSORS = [
        'NECK', 'UPPER_BACK',
        'R_BICEPS', 'L_BICEPS',
        'R_FOREARM', 'L_FOREARM',
        'R_HAND', 'L_HAND',
        'R_THIGH', 'L_THIGH',      # note capital T, lowercase rest
        'R_SHANK', 'L_SHANK'        # if used
    ]
    POST_INTERVAL_MS = 100

    # Paths
    CSV_DIR = os.environ.get('CSV_DIR', 'csv_data')
    REPORTS_DIR = os.environ.get('REPORTS_DIR', 'reports')
    LOGS_DIR = os.environ.get('LOGS_DIR', 'logs')
    SECRET_KEY = os.environ.get('SECRET_KEY', 'development-only-change-in-production')
    SENSOR_API_KEY = os.environ.get('SENSOR_API_KEY')
    SENSOR_ANGLE_LIMIT_DEG = 180.0
    SENSOR_TIMESTAMP_MAX_FUTURE_SEC = 300
    SENSOR_TIMESTAMP_MAX_AGE_SEC = 86400
    DOCTOR_EMAIL = os.environ.get('DOCTOR_EMAIL', 'doctor@exemple.com')
    DOCTOR_PASSWORD = os.environ.get('DOCTOR_PASSWORD', 'doctor123')
    PATIENT_PASSWORD = os.environ.get('PATIENT_PASSWORD', 'patient123')

    # Risk model parameters
    CWD = 3600
    ET = 28800
    CF = 15
    PF = 5
    MF = 25
    MRQ = 60
    MDR = 0
    E = 90
    CWL = 5
    PWL = 2
    MVC = 10
    RR = 600
    AR = 120
    RISK_WEIGHTS = [0.2, 0.2, 0.2, 0.2, 0.2]

    # RULA defaults
    RULA_LEGS_SCORE = 1

    # REBA defaults
    REBA_LEGS_SCORE = 1

    # Ensure directories exist
    for d in [CSV_DIR, REPORTS_DIR, LOGS_DIR]:
        os.makedirs(d, exist_ok=True)`n