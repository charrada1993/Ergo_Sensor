#include "mpu9250.h"

#include <math.h>

namespace {
constexpr uint8_t kWhoAmI = 0x75;
constexpr uint8_t kPwrMgmt1 = 0x6B;
constexpr uint8_t kPwrMgmt2 = 0x6C;
constexpr uint8_t kSampleRateDivider = 0x19;
constexpr uint8_t kConfig = 0x1A;
constexpr uint8_t kGyroConfig = 0x1B;
constexpr uint8_t kAccelConfig = 0x1C;
constexpr uint8_t kAccelConfig2 = 0x1D;
constexpr uint8_t kAccelXoutH = 0x3B;
constexpr uint8_t kGyroLsbPerDps = 65;
constexpr uint8_t kGyroCalibrationSamples = 100;
constexpr float kRadiansToDegrees = 57.2957795f;
constexpr float kComplementaryAlpha = 0.96f;
}  // namespace

bool Mpu9250::begin(TwoWire& wire, int sdaPin, int sclPin, uint8_t address) {
    wire_ = &wire;
    address_ = address;
    wire_->begin(sdaPin, sclPin);
    wire_->setClock(400000);
    wire_->setTimeOut(20);

    uint8_t identity = 0;
    if (!readRegisters(kWhoAmI, &identity, 1) ||
        (identity != 0x71 && identity != 0x73)) {
        return false;
    }

    if (!writeRegister(kPwrMgmt1, 0x80)) {
        return false;
    }
    delay(100);

    const bool configured =
        writeRegister(kPwrMgmt1, 0x01) &&
        writeRegister(kPwrMgmt2, 0x00) &&
        writeRegister(kConfig, 0x03) &&
        writeRegister(kSampleRateDivider, 0x09) &&
        writeRegister(kGyroConfig, 0x08) &&
        writeRegister(kAccelConfig, 0x00) &&
        writeRegister(kAccelConfig2, 0x03);

    if (!configured) {
        return false;
    }

    delay(100);
    if (!calibrateGyroscope()) {
        return false;
    }

    int16_t raw[7] = {};
    if (!readRaw(raw)) {
        return false;
    }

    const float ax = raw[0] / 16384.0f;
    const float ay = raw[1] / 16384.0f;
    const float az = raw[2] / 16384.0f;
    roll_ = atan2f(ay, az) * kRadiansToDegrees;
    pitch_ = atan2f(-ax, sqrtf(ay * ay + az * az)) * kRadiansToDegrees;
    yaw_ = 0.0f;
    lastUpdateMs_ = millis();
    return true;
}

bool Mpu9250::readOrientation(uint32_t nowMs, Orientation& orientation) {
    int16_t raw[7] = {};
    if (!readRaw(raw)) {
        return false;
    }

    const uint32_t elapsedMs = nowMs - lastUpdateMs_;
    lastUpdateMs_ = nowMs;
    if (elapsedMs == 0) {
        return false;
    }

    const float ax = raw[0] / 16384.0f;
    const float ay = raw[1] / 16384.0f;
    const float az = raw[2] / 16384.0f;
    const float accelRoll = atan2f(ay, az) * kRadiansToDegrees;
    const float accelPitch =
        atan2f(-ax, sqrtf(ay * ay + az * az)) * kRadiansToDegrees;

    if (elapsedMs > 500) {
        roll_ = accelRoll;
        pitch_ = accelPitch;
        orientation = {roll_, pitch_, yaw_};
        return true;
    }

    const float dt = elapsedMs / 1000.0f;
    const float gx = (raw[4] / static_cast<float>(kGyroLsbPerDps)) - gyroBiasX_;
    const float gy = (raw[5] / static_cast<float>(kGyroLsbPerDps)) - gyroBiasY_;
    const float gz = (raw[6] / static_cast<float>(kGyroLsbPerDps)) - gyroBiasZ_;

    roll_ = kComplementaryAlpha * (roll_ + gx * dt) +
            (1.0f - kComplementaryAlpha) * accelRoll;
    pitch_ = kComplementaryAlpha * (pitch_ + gy * dt) +
             (1.0f - kComplementaryAlpha) * accelPitch;
    yaw_ += gz * dt;
    while (yaw_ > 180.0f) {
        yaw_ -= 360.0f;
    }
    while (yaw_ < -180.0f) {
        yaw_ += 360.0f;
    }

    orientation = {roll_, pitch_, yaw_};
    return true;
}

bool Mpu9250::writeRegister(uint8_t reg, uint8_t value) {
    wire_->beginTransmission(address_);
    wire_->write(reg);
    wire_->write(value);
    return wire_->endTransmission() == 0;
}

bool Mpu9250::readRegisters(uint8_t firstReg, uint8_t* buffer, size_t length) {
    wire_->beginTransmission(address_);
    wire_->write(firstReg);
    if (wire_->endTransmission(false) != 0) {
        return false;
    }

    const size_t received = wire_->requestFrom(address_, length, true);
    if (received != length) {
        while (wire_->available()) {
            wire_->read();
        }
        return false;
    }

    for (size_t i = 0; i < length; ++i) {
        buffer[i] = static_cast<uint8_t>(wire_->read());
    }
    return true;
}

bool Mpu9250::readRaw(int16_t values[7]) {
    uint8_t bytes[14] = {};
    if (!readRegisters(kAccelXoutH, bytes, sizeof(bytes))) {
        return false;
    }

    for (size_t i = 0; i < 7; ++i) {
        values[i] = static_cast<int16_t>(
            (static_cast<uint16_t>(bytes[i * 2]) << 8) | bytes[i * 2 + 1]);
    }
    return true;
}

bool Mpu9250::calibrateGyroscope() {
    int32_t sumX = 0;
    int32_t sumY = 0;
    int32_t sumZ = 0;

    for (uint8_t i = 0; i < kGyroCalibrationSamples; ++i) {
        int16_t raw[7] = {};
        if (!readRaw(raw)) {
            return false;
        }

        sumX += raw[4];
        sumY += raw[5];
        sumZ += raw[6];
        delay(5);
    }

    const float scale = 1.0f / (kGyroLsbPerDps * kGyroCalibrationSamples);
    gyroBiasX_ = sumX * scale;
    gyroBiasY_ = sumY * scale;
    gyroBiasZ_ = sumZ * scale;
    return true;
}
