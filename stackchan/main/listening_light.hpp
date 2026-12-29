#pragma once
#include <M5Unified.h>
#include <utility/M5IOE1_Class.hpp>
#include <array>

// K151 body LEDs use the PY32 expander's RGB565 RAM on the internal I2C bus.
// Register map: M5Stack StackChan-BSP, PY32IOExpander.cpp.
class ListeningLight {
public:
    bool set(int listening) {
        if (!configured) {
            uint8_t version = 0;
            if (!body.readRegister(0x02, &version, 1) || version == 0 || version == 0xff ||
                !body.setDirection(dataPin, true) || !body.setPullMode(dataPin, body.pull_up) ||
                !body.setHighImpedance(dataPin, false) || !body.writeRegister8(configReg, count))
                return false;
            configured = true;
        }
        std::array<uint8_t, 2 * count> pixels{};
        if (listening) {
            for (size_t i = 0; i < pixels.size(); i += 2) {
                pixels[i] = (listening==2?blue:mint) & 0xff;
                pixels[i + 1] = (listening==2?blue:mint) >> 8;
            }
        }
        if (body.writeRegister(colorRam, pixels.data(), pixels.size()) &&
            body.writeRegister8(configReg, count | refresh)) return true;
        configured = false;
        return false;
    }

    // Read the controller's color buffer independently of the last command.
    bool matches(int listening) const {
        std::array<uint8_t, count * 2> pixels;
        if (!body.readRegister(colorRam, pixels.data(), pixels.size())) return false;
        const uint16_t expected = listening==2 ? blue : listening ? mint : 0;
        for (size_t i = 0; i < pixels.size(); i += 2)
            if ((pixels[i] | (pixels[i + 1] << 8)) != expected)
                return false;
        return true;
    }

private:
    static constexpr uint16_t blue=0x0002, mint = 0x00c2; // RGB 0, 24, 16 keeps LED switching noise low at the microphone
    static constexpr uint8_t count = 12, dataPin = 13, configReg = 0x24, refresh = 0x40, colorRam = 0x30;
    m5::M5IOE1_Class body{0x6f, 100000};
    bool configured = false;
};
