# Beetle ESP32-C3 GY-91 firmware

PlatformIO firmware for one DFRobot Beetle ESP32-C3 + GY-91 node. It reads the
MPU9250 accelerometer and gyroscope, estimates roll/pitch with a complementary
filter, integrates relative yaw from the gyroscope, and posts the backend's
`/api/data` payload.

## Setup

1. Install PlatformIO Core or the VS Code PlatformIO extension.
2. Copy `include/secrets.example.h` to `include/secrets.h` and fill in the Wi-Fi
   name/password, reachable API endpoint, and this board's unique `SENSOR_ID`.
   `secrets.h` is ignored by Git.
3. Check SDA/SCL GPIOs in `include/config.h` against the pinout of your Beetle
   board revision and your wiring. Defaults are GPIO 4 (SDA) and GPIO 5 (SCL).
   If the GY-91's MPU9250 AD0 pin is high, change `MPU9250_ADDRESS` from `0x68`
   to `0x69` in `include/config.h`.
4. Keep the node still while it estimates gyroscope bias during startup.
5. From this directory, run `pio run`, then `pio run --target upload`. Use
   `pio device monitor` to view status.

Supported `SENSOR_ID` values match the backend exactly:
`NECK`, `UPPER_BACK`, `R_BICEPS`, `L_BICEPS`, `R_FOREARM`, `L_FOREARM`,
`R_HAND`, `L_HAND`, `R_THIGH`, `L_THIGH`, `R_SHANK`, `L_SHANK`.

The endpoint should be the full URL, for example
`http://192.168.1.50:5000/api/data` when the backend is reachable on a trusted
LAN. The firmware omits `timestamp`, allowing the backend to use its own clock
and avoiding an NTP dependency. Configure `SENSOR_API_KEY` if the backend
requires `X-API-Key`. For HTTPS,
place the server's trusted CA certificate in `ROOT_CA_CERT`; TLS certificate
verification is never bypassed. Don't send credentials over public plain HTTP.

## Power and timing

The device runs at 80 MHz, uses Wi-Fi modem sleep and reduced transmit power,
samples the IMU in a separate task at 100 Hz, and posts at 10 Hz to match the
server's default sensor interval. It intentionally does not deep-sleep because
the backend marks nodes offline when frames stop arriving. If the battery
budget requires deep-sleep duty-cycling, the backend's online timeout and
dashboard semantics must be changed too.

## Measurement limits

The GY-91's BMP280 and magnetometer are not used. Yaw is gyroscope-integrated
relative yaw and will drift over time; absolute heading requires magnetometer
calibration and fusion. Roll/pitch depend on the sensor's mounting orientation.
This firmware sends angles, not the full nine-axis sensor frame.
