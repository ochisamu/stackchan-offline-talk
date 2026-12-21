#pragma once
#include <M5Unified.h>
#include <utility/M5IOE1_Class.hpp>
#include <SCSCL.h>
#include "neck_pose.hpp"
#include "nvs.h"
#include <cstdio>
#include "esp_timer.h"

// K151 body VM enable is PY32 pin 0. Position units are 0.3125 degrees.
class Neck {
public:
    // Read calibration without changing the BSP settings or the servo EEPROM.
    // Do not learn an origin from a head that happened to be tilted at reset.
    void homeOnBoot(bool (*stop)()) {
        nvs_handle_t storage;
        if (nvs_open("servo", NVS_READONLY, &storage) == ESP_OK) {
            for (auto axis : {&yaw, &pitch}) {
                int32_t value;
                if (nvs_get_i32(storage, axis == &yaw ? "zero_pos_1" : "zero_pos_2", &value) == ESP_OK &&
                    value >= 0 && value <= 1000)
                    axis->home = value;
            }
            nvs_close(storage);
        }
        if (!openBus()) return;
        const int64_t deadline = esp_timer_get_time() + 900000;
        while ((bus.Ping(1) < 0 || bus.Ping(2) < 0) && esp_timer_get_time() < deadline)
            vTaskDelay(pdMS_TO_TICKS(25));
        prepared = true;
        report("boot");
        auto interrupted = [&]() {
            if (!stop()) return false;
            if (log) log("NECK:interrupted\n");
            return true;
        };
        bool ok = prepare(yaw) && prepare(pitch);
        for (int i = 0; ok && i < 24 && (!atHome(yaw) || !atHome(pitch)); ++i) {
            if (interrupted()) { ok = false; break; }
            if (!stepHome(yaw) || !stepHome(pitch)) {
                if (log) log("NECK:command_failed\n");
                ok = false;
                break;
            }
            for (int t = 0; t < 10; ++t) {
                vTaskDelay(pdMS_TO_TICKS(25) + 1);
                if (interrupted()) { ok = false; break; }
            }
            if (ok) ok = checkStep(yaw) && checkStep(pitch);
        }
        relax();
        report(ok && atHome(yaw) && atHome(pitch) ? "home" : "home_stopped");
        prepared = false;
        closeBus();
    }

    void think(bool defer = false) {
        if (!openBus()) return;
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
        } else if (lookBackAt && esp_timer_get_time() >= lookBackAt) {
            // Return during synthesis. Do not wait on a servo in the audio callback.
            lookBackAt = 0;
            centerYaw();
        }
    }

private:
    int64_t bootUntil = 0, lookBackAt = 0;
    bool centered = false;
    void centerYaw() {
        if (!centered && yaw.moved && move(yaw, yaw.home)) {
            centered = true;
            settleAt = esp_timer_get_time() + travelMs * 1000;
        }
    }

    void startMotion() {
        prepared = true;
        // Leave a deliberately repositioned head alone until the next boot.
        for (auto axis : {&yaw, &pitch}) {
            if (!prepare(*axis) || std::abs(axis->position - axis->home) > 24 ||
                axis->home + neck_pose::excursion > axis->hi) {
                axis->target = -1;
                continue;
            }
            axis->target = axis->home + neck_pose::excursion;
        }
        centered = false;
        if (move(yaw, yaw.target))
            lookBackAt = esp_timer_get_time() + 850000;
    }

public:
    void nod() {
        if (!prepared) return;
        report("think");
        lookBackAt = 0;
        centerYaw();
        move(pitch, pitch.target);
        returnAt = esp_timer_get_time() + 420000;
    }

    void tick() {
        if (returnAt && esp_timer_get_time() >= returnAt) returnHome();
    }

    void finish() {
        if (bootUntil) {
            bootUntil = 0;
            closeBus();
        }
        if (!prepared) return;
        if (returnAt) returnHome();
        lookBackAt = 0;
        centerYaw();
        int64_t remaining = settleAt - esp_timer_get_time();
        if (remaining > 0) vTaskDelay(pdMS_TO_TICKS((remaining + 999) / 1000) + 1);
        report("rest");
        relax();
        closeBus();
        prepared = false;
        returnAt = settleAt = 0;
    }

    void releaseForPowerOff() {
        if (prepared) relax();
    }

    void (*log)(const char *) = nullptr;

private:
    struct Axis {
        int id, home, position = -1, target = -1, lo = -1, hi = -1;
        bool moved = false;
    };
    static constexpr int travelMs = 300;
    Axis yaw{1, neck_pose::yawZero}, pitch{2, neck_pose::pitchZero};
    bool prepared = false;
    int64_t returnAt = 0, settleAt = 0;
    m5::M5IOE1_Class body{0x6f, 100000};
    SCSCL bus;

    void relax() {
        // Keep VM at its normal level. Switching this rail changes microphone
        // noise when the LEDs or display draw current during listening.
        bus.EnableTorque(yaw.id, 0);
        bus.EnableTorque(pitch.id, 0);
    }

    bool openBus() {
        return body.setDirection(0, true) && body.setPullMode(0, body.pull_up) &&
               body.digitalWrite(0, true) && bus.begin(UART_NUM_1, 1000000, 6, 7);
    }
    void closeBus() {
        bus.end();
        gpio_reset_pin(GPIO_NUM_6);
        gpio_reset_pin(GPIO_NUM_7);
    }

    bool prepare(Axis &axis) {
        axis.moved = false;
        axis.target = -1;
        axis.position = bus.ReadPos(axis.id);
        if (axis.position < 0 || bus.getState()) return false;
        axis.lo = bus.readWord(axis.id, SCSCL_MIN_ANGLE_LIMIT_L);
        if (bus.getState()) return false;
        axis.hi = bus.readWord(axis.id, SCSCL_MAX_ANGLE_LIMIT_L);
        return !bus.getState() && neck_pose::valid(axis.position, axis.home, axis.lo, axis.hi);
    }

    static bool atHome(const Axis &axis) {
        return neck_pose::arrived(axis.position, axis.home);
    }

    bool stepHome(Axis &axis) {
        if (atHome(axis)) {
            axis.target = -1;
            return true;
        }
        axis.target = neck_pose::next(axis.position, axis.home);
        return move(axis, axis.target, 220);
    }

    bool checkStep(Axis &axis) {
        if (axis.target < 0) return true;
        // Allow time to settle, but never keep driving a stalled joint.
        for (int retry = 0; retry < 2; ++retry) {
            axis.position = bus.ReadPos(axis.id);
            if (bus.getState() || !neck_pose::valid(axis.position, axis.home, axis.lo, axis.hi)) break;
            if (neck_pose::arrived(axis.position, axis.target)) return true;
            if (!retry) vTaskDelay(pdMS_TO_TICKS(70));
        }
        if (log) {
            char msg[80];
            std::snprintf(msg, sizeof(msg), "NECK:step_failed axis=%d pos=%d goal=%d\n",
                          axis.id, axis.position, axis.target);
            log(msg);
        }
        return false;
    }

    bool move(Axis &axis, int pos, int ms = travelMs) {
        if (axis.target < 0 || pos < axis.lo || pos > axis.hi) return false;
        if (!axis.moved) {
            // Set the current position before enabling torque. The previous
            // firmware may have left a different goal in the servo.
            if (bus.WritePos(axis.id, axis.position, ms, 0) != 1 || bus.getState() != 0 ||
                bus.EnableTorque(axis.id, 1) != 1 || bus.getState() != 0) return false;
            axis.moved = true;
        }
        return bus.WritePos(axis.id, pos, ms, 0) == 1 && bus.getState() == 0;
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
        returnAt = 0;
        settleAt = esp_timer_get_time() + travelMs * 1000;
    }
};
