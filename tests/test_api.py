import time

from src.ergo_sensor.app import app


def test_health_endpoint():
    client = app.test_client()
    response = client.get('/api/health')
    assert response.status_code == 200
    payload = response.get_json()
    assert payload['status'] == 'ok'
    assert 'firebase' in payload


def test_time_endpoint():
    client = app.test_client()
    response = client.get('/api/time')
    assert response.status_code == 200
    assert abs(int(response.text) - int(time.time())) < 10


def test_sensor_validation():
    client = app.test_client()
    assert client.post('/api/data', json={'bad': 'payload'}).status_code == 400
    assert client.post('/api/data', json={
        'sensor_id': 'UNKNOWN',
        'roll': 0,
        'pitch': 0,
        'yaw': 0,
    }).status_code == 400
    assert client.post('/api/data', json={
        'sensor_id': 'NECK',
        'roll': 181,
        'pitch': 0,
        'yaw': 0,
    }).status_code == 400
    assert client.post('/api/data', json={
        'sensor_id': 'NECK',
        'roll': 1,
        'pitch': 2,
        'yaw': 3,
        'timestamp': time.time(),
    }).status_code == 200


def test_latest_angles_after_data():
    client = app.test_client()
    for sensor_id, roll, pitch, yaw in (
        ('UPPER_BACK', 0, 10, 0),
        ('NECK', 0, 15, 0),
        ('R_BICEPS', 0, 30, 0),
        ('R_FOREARM', 0, 80, 0),
        ('R_HAND', 0, 85, 0),
    ):
        assert client.post('/api/data', json={
            'sensor_id': sensor_id,
            'roll': roll,
            'pitch': pitch,
            'yaw': yaw,
            'timestamp': time.time(),
        }).status_code == 200
    response = client.get('/api/angles/latest')
    assert response.status_code == 200`n