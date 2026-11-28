#pragma once
#include <M5Unified.h>

// K151's Si12T shares the CoreS3 internal I2C bus. Register settings follow
// M5Stack's StackChan-BSP Si12T driver (Low / Level 3, three head electrodes).
class HeadTouch {
public:
    bool begin() {
        if (!M5.In_I2C.scanID(address)) return false;
        for (uint8_t reg = 0x0a; reg <= 0x0f; ++reg)
            if (!write(reg, 0)) return false;
        if (!write(0x09, 0x0f) || !write(0x09, 0x07) || !write(0x08, 0x22)) return false;
        for (uint8_t reg = 0x02; reg <= 0x06; ++reg)
            if (!write(reg, 0x33)) return false;
        uint8_t sensitivity = 0;
        online = read(0x02, sensitivity) && sensitivity == 0x33;
        return online;
    }
    void reset() { armed = false; down = false; raw = false; changed = 0; }
    bool pressed() const { return raw; }
    bool released(int64_t now) {
        if (!online || now - polled < 25000) return false;
        polled = now;
        uint8_t value = 0;
        if (!read(0x10, value)) { reset(); return false; }
        bool pressed = (value & 0x3f) != 0;
        if (pressed != raw) { raw = pressed; changed = now; }
        if (now - changed < 65000) return false;
        if (pressed) { down = armed; return false; }
        bool trigger = down;
        down = false;
        armed = true;
        return trigger;
    }
private:
    static constexpr uint8_t address = 0x68;
    static bool write(uint8_t reg, uint8_t v) { return M5.In_I2C.writeRegister8(address, reg, v, 100000); }
    static bool read(uint8_t reg, uint8_t &v) { return M5.In_I2C.readRegister(address, reg, &v, 1, 100000); }
    bool online = false, armed = false, down = false, raw = false;
    int64_t changed = 0, polled = 0;
};
