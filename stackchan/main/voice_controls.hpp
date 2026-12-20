#pragma once
#include "nvs.h"
#include "nvs_flash.h"
#include <cstdint>

struct VoiceControls {
    bool brief = true;
    uint8_t volume = 1, speed = 0;
    static constexpr uint8_t levels[] = {145, 200, 245};
    nvs_handle_t storage{};
    void load() {
        if (nvs_flash_init() != ESP_OK || nvs_open("voice_ui", NVS_READWRITE, &storage) != ESP_OK) return;
        uint8_t value;
        if (nvs_get_u8(storage, "brief", &value) == ESP_OK && value < 2) brief = value;
        if (nvs_get_u8(storage, "volume", &value) == ESP_OK && value < 3) volume = value;
        if (nvs_get_u8(storage, "speed", &value) == ESP_OK && value < 2) speed = value;
    }
    void setBrief(bool value) {
        if (brief == value) return;
        brief = value;
        if (storage && nvs_set_u8(storage, "brief", value) == ESP_OK) nvs_commit(storage);
    }
    void select(bool isVolume, uint8_t value) {
        auto &setting = isVolume ? volume : speed;
        if (setting == value) return;
        setting = value;
        if (storage && nvs_set_u8(storage, isVolume ? "volume" : "speed", value) == ESP_OK)
            nvs_commit(storage);
    }
};
