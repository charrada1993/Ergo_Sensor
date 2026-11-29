#pragma once

#include <Arduino.h>
#include <Wire.h>

struct Orientation {
    float roll;
    float pitch;
    float yaw;
};

class Mpu9250 {
public:
    bool begin(TwoWire& wire, int sdaPin, int sclPin, uint8_t address);
    bool readOrientation(uint32_t nowMs, Orientation& orientation);

private:
    bool writeRegister(uint8_t reg, uint8_t value);
    bool readRegisters(uint8_t firstReg, uint8_t* buffer, size_t length);
    bool readRaw(int16_t values[7]);
    bool calibrateGyroscope();

    TwoWire* wire_ = nullptr;
    uint8_t address_ = 0;
    float gyroBiasX_ = 0.0f;
    float gyroBiasY_ = 0.0f;
    float gyroBiasZ_ = 0.0f;
    float roll_ = 0.0f;
    float pitch_ = 0.0f;
    float yaw_ = 0.0f;
    uint32_t lastUpdateMs_ = 0;
};
