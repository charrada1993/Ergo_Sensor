from src.ergo_sensor.ai.engine import AIModels
from src.ergo_sensor.ai.features import FeatureExtractor
from src.ergo_sensor.biomechanics.angles import compute_joint_angles
from src.ergo_sensor.biomechanics.reba import REBAEngine
from src.ergo_sensor.biomechanics.rula import RULAEngine
from src.ergo_sensor.config import Config


def test_joint_angles_and_engine_scores():
    sensor_data = {
        'UPPER_BACK': (0.0, 10.0, 0.0),
        'NECK': (0.0, 15.0, 0.0),
        'R_BICEPS': (0.0, 30.0, 0.0),
        'R_FOREARM': (0.0, 80.0, 0.0),
        'R_HAND': (0.0, 85.0, 0.0),
    }
    angles = compute_joint_angles(sensor_data)
    assert abs(angles['Neck'] - 5.0) < 0.01

    reba = REBAEngine(Config).compute_side(
        trunk_flexion=angles['Trunk_Pitch'],
        neck_flexion=angles['Neck'],
        upper_arm_flexion=angles['R_Shoulder'],
        forearm_flexion=angles['R_Elbow'],
        wrist_flexion=angles['R_Wrist'],
    )
    rula = RULAEngine(Config).compute_side(
        shoulder_flexion=angles['R_Shoulder'],
        elbow_flexion=angles['R_Elbow'],
        wrist_flexion=angles['R_Wrist'],
        neck_flexion=angles['Neck'],
        trunk_flexion=angles['Trunk_Pitch'],
    )
    assert isinstance(reba['final'], int)
    assert isinstance(rula['final'], int)


def test_ai_fallback_is_transparent():
    models = AIModels(model_dir='models')
    prediction = models.predict({
        'global_risk_score': 0.5,
        'neck': 25.0,
        'trunk': 30.0,
        'shoulder': 50.0,
        'elbow': 90.0,
        'wrist': 20.0,
        'hip': 20.0,
        'knee': 40.0,
    })
    assert prediction['inference_mode'] == 'fallback'
    assert prediction['risk_level'] in {'SAFE', 'LOW', 'MODERATE', 'HIGH'}
    assert 'model_warning' in prediction


def test_feature_extractor_returns_expected_fields():
    extractor = FeatureExtractor({'feature_cols': ['neck', 'trunk', 'global_risk_score']})
    features = extractor.extract(
        [{'Neck': 20.0, 'Trunk_Pitch': 15.0}],
        [0.2],
        [1],
        [1],
        [1],
        [1],
        0,
    )
    assert features['neck'] == 20.0
    assert features['trunk'] == 15.0`n