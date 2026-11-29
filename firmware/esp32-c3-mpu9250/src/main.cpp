#include <Arduino.h>
#include <WiFi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include "config.h"
#include "mpu9250.h"
#include "uplink.h"

namespace {
constexpr uint8_t kExpectedSensorCount = 12;
constexpr const char* kExpectedSensorIds[kExpectedSensorCount] = {
    "NECK",      "UPPER_BACK", "R_BICEPS", "L_BICEPS",
    "R_FOREARM", "L_FOREARM",  "R_HAND",   "L_HAND",
    "R_THIGH",   "L_THIGH",    "R_SHANK",  "L_SHANK",
};
constexpr uint32_t kMaxWifiRetryMs = 60000;

Mpu9250 imu;
Uplink uplink;
Orientation latestOrientation = {};
portMUX_TYPE orientationMux = portMUX_INITIALIZER_UNLOCKED;
bool orientationAvailable = false;
uint32_t lastOrientationMs = 0;
uint32_t lastPostMs = 0;
uint32_t lastLogMs = 0;
uint32_t nextWifiAttemptMs = 0;
uint32_t wifiRetryMs = 1000;
bool configurationValid = false;

bool validSensorId() {
    for (uint8_t i = 0; i < kExpectedSensorCount; ++i) {
        if (strcmp(config::sensorId, kExpectedSensorIds[i]) == 0) {
            return true;
        }
    }
    return false;
}

void startWifi() {
    Serial.println("Connecting to Wi-Fi...");
    WiFi.begin(config::wifiSsid, config::wifiPassword);
    nextWifiAttemptMs = millis() + wifiRetryMs;
    wifiRetryMs = min(wifiRetryMs * 2, kMaxWifiRetryMs);
}

void maintainWifi(uint32_t nowMs) {
    if (WiFi.status() == WL_CONNECTED) {
        wifiRetryMs = 1000;
        return;
    }

    uplink.stop();
    if (static_cast<int32_t>(nowMs - nextWifiAttemptMs) >= 0) {
        startWifi();
    }
}

void sensorTask(void* parameter) {
    (void)parameter;
    bool ready = false;
    TickType_t wakeTime = xTaskGetTickCount();

    while (true) {
        if (!ready) {
            ready = imu.begin(
                Wire,
                config::i2cSdaPin,
                config::i2cSclPin,
                config::mpu9250Address);
            if (!ready) {
                Serial.println("MPU9250 not found; retrying in 5 seconds.");
                vTaskDelay(pdMS_TO_TICKS(5000));
                continue;
            }
            Serial.printf("MPU9250 ready for sensor ID %s.\n", config::sensorId);
            wakeTime = xTaskGetTickCount();
        }

        vTaskDelayUntil(&wakeTime, pdMS_TO_TICKS(config::sampleIntervalMs));
        Orientation reading = {};
        if (!imu.readOrientation(millis(), reading)) {
            ready = false;
            Serial.println("MPU9250 read failed; retrying in 5 seconds.");
            vTaskDelay(pdMS_TO_TICKS(5000));
            continue;
        }

        portENTER_CRITICAL(&orientationMux);
        latestOrientation = reading;
        lastOrientationMs = millis();
        orientationAvailable = true;
        portEXIT_CRITICAL(&orientationMux);
    }
}

}  // namespace

void setup() {
    Serial.begin(115200);
    delay(100);
    setCpuFrequencyMhz(80);

    if (!validSensorId()) {
        Serial.println("Invalid SENSOR_ID; choose one from the firmware README.");
        return;
    }
    if (config::wifiSsid[0] == '\0') {
        Serial.println("Configure Wi-Fi in include/secrets.h before uploading.");
        return;
    }
    configurationValid = true;

    Serial.println("Starting Beetle ESP32-C3 GY-91 node.");
    Serial.println("Keep the IMU still during the startup gyro calibration.");
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(true);
    WiFi.setAutoReconnect(false);
    WiFi.setTxPower(WIFI_POWER_8_5dBm);
    startWifi();

    if (xTaskCreate(sensorTask, "imu-sample", 4096, nullptr, 2, nullptr) != pdPASS) {
        configurationValid = false;
        Serial.println("Could not create IMU sampling task.");
    }
}

void loop() {
    if (!configurationValid) {
        delay(1000);
        return;
    }

    const uint32_t nowMs = millis();
    maintainWifi(nowMs);

    if (WiFi.status() == WL_CONNECTED &&
        nowMs - lastPostMs >= config::postIntervalMs) {
        lastPostMs = nowMs;
        Orientation snapshot = {};
        bool haveOrientation = false;
        portENTER_CRITICAL(&orientationMux);
        snapshot = latestOrientation;
        haveOrientation = orientationAvailable &&
                          nowMs - lastOrientationMs <= 500;
        portEXIT_CRITICAL(&orientationMux);

        if (haveOrientation) {
            const int status = uplink.post(snapshot);
            if (status != HTTP_CODE_OK && nowMs - lastLogMs >= 5000) {
                lastLogMs = nowMs;
                if (status > 0) {
                    Serial.printf("Backend rejected frame: HTTP %d\n", status);
                } else {
                    Serial.printf("Telemetry request failed: %s\n",
                                  HTTPClient::errorToString(status).c_str());
                }
            }
        }
    }

    delay(1);
}
