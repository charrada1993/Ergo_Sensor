#include "uplink.h"

#include <stdio.h>
#include <string.h>

#include "config.h"

void Uplink::stop() {
    if (started_) {
        http_.end();
        started_ = false;
    }
}

int Uplink::post(const Orientation& orientation) {
    if (!started_ && !beginHttp()) {
        return HTTPC_ERROR_CONNECTION_REFUSED;
    }

    char payload[128];
    const int length = snprintf(
        payload,
        sizeof(payload),
        "{\"sensor_id\":\"%s\",\"roll\":%.3f,\"pitch\":%.3f,"
        "\"yaw\":%.3f}",
        config::sensorId,
        orientation.roll,
        orientation.pitch,
        orientation.yaw);

    if (length <= 0 || static_cast<size_t>(length) >= sizeof(payload)) {
        return HTTPC_ERROR_TOO_LESS_RAM;
    }

    const int status = http_.POST(
        reinterpret_cast<uint8_t*>(payload), static_cast<size_t>(length));
    if (status < 0) {
        stop();
    }
    return status;
}

bool Uplink::beginHttp() {
    const bool secure = strncmp(config::apiEndpoint, "https://", 8) == 0;
    const bool plain = strncmp(config::apiEndpoint, "http://", 7) == 0;

    if (secure) {
        if (config::rootCaCert[0] == '\0') {
            if (!configurationErrorLogged_) {
                Serial.println(
                    "HTTPS requires ROOT_CA_CERT; refusing insecure TLS.");
                configurationErrorLogged_ = true;
            }
            return false;
        }
        secureClient_.setCACert(config::rootCaCert);
        secureClient_.setTimeout(config::httpTimeoutMs);
        if (!http_.begin(secureClient_, config::apiEndpoint)) {
            return false;
        }
    } else {
        if (!plain) {
            if (!configurationErrorLogged_) {
                Serial.println(
                    "API_ENDPOINT must start with http:// or https://.");
                configurationErrorLogged_ = true;
            }
            return false;
        }
        if (!http_.begin(plainClient_, config::apiEndpoint)) {
            return false;
        }
    }

    http_.setConnectTimeout(config::httpConnectTimeoutMs);
    http_.setTimeout(config::httpTimeoutMs);
    http_.setReuse(true);
    http_.addHeader("Content-Type", "application/json");
    if (config::sensorApiKey[0] != '\0') {
        http_.addHeader("X-API-Key", config::sensorApiKey);
    }
    started_ = true;
    return true;
}
