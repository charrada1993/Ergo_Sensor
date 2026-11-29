# Hardware Setup Guide

This guide explains how to build and configure the wearable sensor nodes for Ergo Sensor.

---

## Components

Each sensor node uses a DFRobot Beetle ESP32-C3 and a GY-91 module. The GY-91
contains an MPU9250 IMU (used by the firmware) and a BMP280 barometer (not used
by the current posture API). Power the GY-91 from 3.3 V; do not connect its
I/O to 5 V. A protected 3.7 V LiPo can be connected to the Beetle's battery
input; check the board revision's battery-input polarity before wiring.

---

## 🔌 Wiring Diagram (I2C)

| Beetle ESP32-C3 | GY-91 | Description |
| :--- | :--- | :--- |
| 3V3 | VCC | 3.3 V power |
| GND | GND | Common ground |
| GPIO 4 (default) | SDA | I2C data |
| GPIO 5 (default) | SCL | I2C clock |

The firmware's SDA/SCL pins and MPU9250 I2C address are configurable in
`firmware/esp32-c3-mpu9250/include/config.h`. Verify pin numbers against the
silk-screen/pinout for your board revision before wiring. Keep I2C pull-ups at
3.3 V.

---

## PlatformIO Firmware

1. Open `firmware/esp32-c3-mpu9250` in VS Code with the PlatformIO extension.
2. Copy `include/secrets.example.h` to `include/secrets.h`; set Wi-Fi credentials,
   backend `POST /api/data` URL, optional API key, and this node's sensor ID.
3. Check `include/config.h` for the board's I2C pins and sensor I2C address.
4. Build and upload the `dfrobot_beetle_esp32c3` environment. Open the serial
   monitor at 115200 baud for setup and connection diagnostics.

Use one board per body segment and assign each a distinct ID accepted by the
backend (`NECK`, `UPPER_BACK`, `R_BICEPS`, `L_BICEPS`, `R_FOREARM`, `L_FOREARM`,
`R_HAND`, `L_HAND`, `R_THIGH`, `L_THIGH`, `R_SHANK`, or `L_SHANK`).
The backend expects a 10 Hz stream. Firmware uses Wi-Fi modem sleep and reduced
CPU frequency but does not deep-sleep, since the dashboard requires continuous
telemetry. Plain HTTP is only appropriate on a trusted local network; use HTTPS
with the server's CA certificate configured for traffic over untrusted networks.

---

## 🏃 Sensor Placement Strategy

For a complete 12-sensor audit, place the nodes as follows:

| Segment | Location | Importance |
| :--- | :--- | :--- |
| **Neck** | C7 Vertebra (base of neck) | High (Posture) |
| **Trunk** | T12 Vertebra (mid-back) | High (Core) |
| **Arms** | Bilateral Biceps & Forearms | High (RULA) |
| **Legs** | Bilateral Thighs & Shanks | Medium (REBA) |

> 💡 **Tip**: Use medical-grade Velcro straps to ensure the sensors don't move during high-intensity tasks.

---

## 🎯 Calibration Procedure

1. **Power On**: Turn on all sensor nodes.
2. **Neutral Stance**: Have the worker stand upright with arms by their side (All-Angle Position 0).
3. **Trigger API**: Click **"Calibrate"** on the Web Dashboard.
4. **Verification**: Check the 3D Digital Twin to ensure the virtual skeleton matches the physical worker.
