#pragma once

#include <Arduino.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>

#include "mpu9250.h"

class Uplink {
public:
    void stop();
    int post(const Orientation& orientation);

private:
    bool beginHttp();

    HTTPClient http_;
    WiFiClient plainClient_;
    WiFiClientSecure secureClient_;
    bool started_ = false;
    bool configurationErrorLogged_ = false;
};
