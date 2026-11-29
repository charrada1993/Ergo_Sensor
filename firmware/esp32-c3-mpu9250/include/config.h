#pragma once

#if __has_include("secrets.h")
#include "secrets.h"
#endif

#ifndef WIFI_SSID
#define WIFI_SSID ""
#endif

#ifndef WIFI_PASSWORD
#define WIFI_PASSWORD ""
#endif

#ifndef API_ENDPOINT
#define API_ENDPOINT "http://192.168.1.100:5000/api/data"
#endif

#ifndef SENSOR_ID
#define SENSOR_ID "NECK"
#endif

#ifndef SENSOR_API_KEY
#define SENSOR_API_KEY ""
#endif

#ifndef ROOT_CA_CERT
#define ROOT_CA_CERT ""
#endif

#ifndef MPU9250_ADDRESS
#define MPU9250_ADDRESS 0x68
#endif

#ifndef I2C_SDA_PIN
#define I2C_SDA_PIN 4
#endif

#ifndef I2C_SCL_PIN
#define I2C_SCL_PIN 5
#endif

namespace config {

constexpr char wifiSsid[] = WIFI_SSID;
constexpr char wifiPassword[] = WIFI_PASSWORD;
constexpr char apiEndpoint[] = API_ENDPOINT;
constexpr char sensorId[] = SENSOR_ID;
constexpr char sensorApiKey[] = SENSOR_API_KEY;
constexpr char rootCaCert[] = ROOT_CA_CERT;
constexpr int i2cSdaPin = I2C_SDA_PIN;
constexpr int i2cSclPin = I2C_SCL_PIN;

constexpr uint32_t sampleIntervalMs = 10;
constexpr uint32_t postIntervalMs = 100;
constexpr uint32_t httpTimeoutMs = 2500;
constexpr uint32_t httpConnectTimeoutMs = 2500;
constexpr uint8_t mpu9250Address = MPU9250_ADDRESS;

}  // namespace config
