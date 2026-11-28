#pragma once
#include <M5Unified.h>
#include "esp_timer.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace screen {
constexpr uint32_t bg = 0x090B0E, ink = 0xFFF5DE, mint = 0x9BDCCA, coral = 0xFCA88B;
enum class State { Ready, Listening, Recognizing, Thinking, Rendering, Speaking, Retry, Settings };
static M5Canvas canvas(&M5.Display);
static State state = State::Ready;
static std::string status;
static std::vector<std::string> lines;
static int64_t entered = 0, painted = 0;
static constexpr int64_t idleTimeoutUs = 60LL * 1000000;
static int64_t lastActivity = 0;
static bool sleeping = false;
static float mouth = 0;
static bool headAvailable = false;

inline bool init() {
    canvas.setPsram(true);
    canvas.setColorDepth(16);
    if (!canvas.createSprite(320, 240)) return false;
    canvas.setFont(&fonts::efontJA_16);
    return true;
}

inline void caption(const char *text) {
    lines.clear();
    std::string line;
    for (const char *p = text; *p;) {
        const char *start = p++;
        while ((static_cast<unsigned char>(*p) & 0xC0) == 0x80) ++p;
        std::string next = line + std::string(start, p);
        if (!line.empty() && canvas.textWidth(next.c_str()) > 296) {
            lines.push_back(line);
            line.assign(start, p);
        } else line.swap(next);
    }
    if (!line.empty()) lines.push_back(line);
}

inline uint8_t volumeChoice = 1, speedChoice = 0;
inline void settingsButton(int x, int y, int width, const char *label, bool selected) {
    canvas.fillRoundRect(x + 2, y, width - 4, 42, 8, selected ? mint : 0x2A3033);
    canvas.setTextColor(selected ? bg : ink);
    canvas.drawString(label, x + width / 2, y + 21);
}
inline void drawSettings() {
    canvas.fillScreen(bg);
    canvas.setTextDatum(textdatum_t::middle_center);
    canvas.setTextColor(ink, bg);
    canvas.drawString("声の設定", 160, 17);
    canvas.drawString("音量", 160, 49);
    const char *levels[] = {"小さめ", "ふつう", "大きめ"};
    for (int i = 0; i < 3; ++i) settingsButton(i * 320 / 3, 64, 106, levels[i], volumeChoice == i);
    canvas.setTextColor(ink, bg);
    canvas.drawString("話す速さ", 160, 124);
    settingsButton(0, 140, 160, "ゆっくり", speedChoice == 0);
    settingsButton(160, 140, 160, "ふつう", speedChoice == 1);
    settingsButton(80, 193, 160, "完了", false);
    canvas.pushSprite(0, 0);
}
inline void draw(int64_t now) {
    if (state == State::Settings) { drawSettings(); painted = now; return; }
    const int64_t ms = (now - entered) / 1000;
    const bool idle = state == State::Ready, listening = state == State::Listening;
    const bool pondering = state == State::Thinking || state == State::Recognizing || state == State::Rendering;
    const int pages = (lines.size() + 1) / 2;
    bool captioned = !lines.empty() && (!idle || ms < std::max(8500, pages * 3500));
    canvas.fillScreen(bg);
    canvas.setTextDatum(textdatum_t::top_center);
    if (!idle) {
        uint32_t color = state == State::Retry ? coral : mint;
        canvas.setTextColor(color, bg);
        canvas.drawString(status.c_str(), 160, 9);
    }
    // Compact the face only while captions need the space below its mouth.
    const int cy = captioned ? 81 : 97;
    const float phase = static_cast<float>((now / 1000) % 60000);
    const int gx = pondering ? 7 : idle ? std::lround(3 * std::sin(phase / 1160)) : 0;
    const int gy = pondering ? -5 : idle ? std::lround(2 * std::sin(phase / 1300)) : 0;
    const int blinkMs = static_cast<int>((now / 1000) % 4670);
    const float openness = blinkMs < 176 ? std::min(1.f, std::abs(blinkMs - 88) / 80.f) : 1.f;
    for (int x : {98, 222}) {
        int ry = std::max(2, static_cast<int>((listening ? 22 : 18) * openness));
        canvas.fillEllipse(x + gx, cy + gy, 16, ry, ink);
    }
    const uint32_t cheek = listening || state == State::Speaking ? 0xCD8273 : 0x83584F;
    for (int x : {67, 253}) {
        canvas.fillEllipse(x, cy + 24, 10, 3, cheek);
    }
    const int y = cy + 45;
    if (state == State::Speaking && mouth > .065f) {
        int opening = 3 + std::lround(mouth * 12);
        canvas.fillEllipse(160, y, 16, opening, ink);
        if (opening > 8) canvas.fillEllipse(160, y + opening / 2, 8, 3, coral);
    } else if (listening) canvas.fillEllipse(160, y, 7, 5, ink);
    else {
        canvas.fillEllipse(160, y, 17, 7, ink);
        canvas.fillEllipse(160, y - 4, 18, 7, bg);
    }
    if (captioned) {
        const int page = (ms / 3500) % pages;
        canvas.setTextColor(ink, bg);
        for (int i = 0; i < 2 && page * 2 + i < static_cast<int>(lines.size()); ++i)
            canvas.drawString(lines[page * 2 + i].c_str(), 160, 151 + i * 22);
    }
    if (idle || state == State::Retry) {
        canvas.setTextColor(0xABB7B7, bg);
        canvas.setTextDatum(textdatum_t::middle_center);
        canvas.drawString(headAvailable ? "頭か顔をタップしてお話し" : "顔をタップしてお話し", 160, 207);
        canvas.drawString("顔長押しで声の設定", 160, 229);
    } else if (listening) {
        // A symmetric input meter follows the microphone during the whole turn.
        const int lit = std::lround(mouth * 5);
        for (int i = -5; i <= 5; ++i) {
            int height = 4 + 2 * (5 - std::abs(i));
            canvas.fillRoundRect(157 + i * 9, 210 - height / 2, 6, height, 2,
                                 std::abs(i) <= lit ? mint : 0x363E40);
        }
    }
    canvas.pushSprite(0, 0);
    painted = now;
}

inline bool activity() {
    lastActivity = esp_timer_get_time();
    if (!sleeping) return false;
    M5.Display.wakeup();
    sleeping = false;
    draw(lastActivity);
    return true;
}

inline bool sleepIfIdle() {
    if (sleeping || (state != State::Ready && state != State::Retry && state != State::Settings) ||
        esp_timer_get_time() - lastActivity < idleTimeoutUs) return false;
    M5.Display.sleep();  // Panel and backlight only; the two touch sensors keep polling.
    sleeping = true;
    return true;
}

inline void show(State next, const char *label) {
    state = next;
    status = label;
    entered = lastActivity = esp_timer_get_time();
    mouth = 0;
    draw(entered);
}
inline void tick(float voice = 0) {
    int64_t now = esp_timer_get_time();
    if (sleeping || state == State::Settings || now - painted < 50000) return;
    mouth = voice > mouth ? voice : .40f * mouth + .60f * voice;
    draw(now);
}
}
