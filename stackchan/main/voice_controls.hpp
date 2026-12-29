#pragma once
#include "nvs.h"
#include "nvs_flash.h"
#include <cstdint>

struct VoiceControls {
    uint8_t mode = 1; // tap, wake once, conversation
    uint8_t volume = 1, speed = 0;
    static constexpr uint8_t levels[] = {145, 200, 245};
    nvs_handle_t storage{};
    void load() {
        if (nvs_flash_init() != ESP_OK || nvs_open("voice_ui", NVS_READWRITE, &storage) != ESP_OK) return;
        uint8_t value;
        if (nvs_get_u8(storage,"hands", &value)==ESP_OK && value<=2)mode=value;
        if (nvs_get_u8(storage, "volume", &value) == ESP_OK && value < 3) volume = value;
        if (nvs_get_u8(storage, "speed", &value) == ESP_OK && value < 2) speed = value;
    }
    void nextMode(){
        mode=(mode+1)%3;
        if(storage && nvs_set_u8(storage,"hands",mode)==ESP_OK)nvs_commit(storage);
    }
    void select(bool isVolume, uint8_t value) {
        auto &setting = isVolume ? volume : speed;
        if (setting == value) return;
        setting = value;
        if (storage && nvs_set_u8(storage, isVolume ? "volume" : "speed", value) == ESP_OK)
            nvs_commit(storage);
    }
};
