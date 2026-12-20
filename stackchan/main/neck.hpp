#pragma once
#include <M5Unified.h>
#include <utility/M5IOE1_Class.hpp>
#include <SCSCL.h>
#include <algorithm>
#include <cstdio>
#include "esp_timer.h"

// K151 body VM enable is PY32 pin 0. Position units are 0.3125 degrees.
class Neck {
public:
    void think(bool defer = false) {
        bool available = body.setDirection(0, true) && body.setPullMode(0, body.pull_up) &&
                    body.digitalWrite(0, true) && bus.begin(UART_NUM_1, 1000000, 6, 7);
        if (!available) return;
        if (defer) {
            // The bus can power up while the LM and TTS run on the same main task.
            bootUntil = esp_timer_get_time() + 900000;
            return;
        }
        const int64_t deadline = esp_timer_get_time() + 900000;
        while (bus.Ping(1) < 0 && esp_timer_get_time() < deadline)
            vTaskDelay(pdMS_TO_TICKS(25));

        startMotion();
    }

    void pollStart() {
        if (bootUntil && esp_timer_get_time() >= bootUntil) {
            bootUntil = 0;
            startMotion();
        }
    }

private:
    int64_t bootUntil = 0;
    void startMotion() {
        prepared = true;
        prepare(yaw);
        prepare(pitch);
        move(yaw, yaw.target);
    }

public:
    void nod() {
        if (!prepared) return;
        report("think");
        move(yaw, yaw.home);
        move(pitch, pitch.target);
        returnAt = esp_timer_get_time() + 420000;
    }

    void tick() {
        if (returnAt && esp_timer_get_time() >= returnAt) returnHome();
    }

    void finish() {
        if (bootUntil) {
            bootUntil = 0;
            bus.end();
            gpio_reset_pin(GPIO_NUM_6);
            gpio_reset_pin(GPIO_NUM_7);
        }
        if (!prepared) return;
        if (returnAt) returnHome();
        if (yaw.moved && !returned) {
            move(yaw, yaw.home);
            settleAt = esp_timer_get_time() + travelMs * 1000;
        }
        int64_t remaining = settleAt - esp_timer_get_time();
        if (remaining > 0) vTaskDelay(pdMS_TO_TICKS((remaining + 999) / 1000) + 1);
        report("rest");
        relax();
        bus.end();
        gpio_reset_pin(GPIO_NUM_6);
        gpio_reset_pin(GPIO_NUM_7);
        prepared = returned = false;
        returnAt = settleAt = 0;
    }

    void releaseForPowerOff() {
        if (prepared) relax();
    }

    void (*log)(const char *) = nullptr;

private:
    struct Axis { int id, excursion, home = -1, target = -1; bool moved = false; };
    static constexpr int travelMs = 300;
    Axis yaw{1,24}, pitch{2,24};
    bool prepared = false, returned = false;
    int64_t returnAt = 0, settleAt = 0;
    m5::M5IOE1_Class body{0x6f, 100000};
    SCSCL bus;

    void relax() {
        // Keep VM at its normal level. Switching this rail changes microphone
        // noise when the LEDs or display draw current during listening.
        bus.EnableTorque(yaw.id, 0);
        bus.EnableTorque(pitch.id, 0);
    }

    void prepare(Axis &axis) {
        axis.moved = false;
        axis.target = -1;
        const int position = bus.ReadPos(axis.id);
        int lo = bus.readWord(axis.id, SCSCL_MIN_ANGLE_LIMIT_L);
        int hi = bus.readWord(axis.id, SCSCL_MAX_ANGLE_LIMIT_L);
        if (lo < 0 || hi > 1023 || hi <= lo || position < lo || position > hi) return;
        // Keep one rest pose across turns inside the servo deadband, but
        // follow the user if they have repositioned the relaxed head.
        if (axis.home < lo || axis.home > hi || std::abs(position - axis.home) > 16)
            axis.home = position;
        int direction = hi - axis.home >= axis.excursion ? 1 : -1;
        axis.target = std::clamp(axis.home + direction * axis.excursion, lo, hi);
    }

    void move(Axis &axis, int pos) {
        if (axis.target < 0) return;
        if (!axis.moved) {
            if (bus.WritePos(axis.id, axis.home, travelMs, 0) != 1 || bus.getState() != 0 ||
                bus.EnableTorque(axis.id, 1) != 1 || bus.getState() != 0) return;
            axis.moved = true;
        }
        bus.WritePos(axis.id, pos, travelMs, 0);
    }

    void report(const char *phase) {
        if (!log) return;
        char msg[96];
        std::snprintf(msg, sizeof(msg), "NECK:%s yaw=%d pitch=%d origin=%d,%d\n",
                      phase, bus.ReadPos(yaw.id), bus.ReadPos(pitch.id), yaw.home, pitch.home);
        log(msg);
    }

    void returnHome() {
        report("nod");
        move(pitch, pitch.home);
        returned = true;
        returnAt = 0;
        settleAt = esp_timer_get_time() + travelMs * 1000;
    }
};
