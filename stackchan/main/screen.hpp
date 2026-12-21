#pragma once
#include <M5Unified.h>
#include "esp_timer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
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
static int16_t batteryPercent = -1;
static bool charging = false;
static int64_t batteryDue = 0;

inline void updateBattery(int64_t now) {
    if (now < batteryDue) return;
    batteryDue = now + 5000000;
    // Read with error reporting: a bus failure must not appear as 0% charge.
    uint8_t status[2]{}, percent = 0;
    const bool valid = M5.In_I2C.readRegister(0x34, 0x00, status, 2, 100000) &&
                       (status[0] & 0x08) &&
                       M5.In_I2C.readRegister(0x34, 0xA4, &percent, 1, 100000) && percent <= 100;
    batteryPercent = valid ? percent : -1;
    charging = valid && (status[1] & 0x60) == 0x20;
}

inline void drawBattery() {
    const uint32_t color = charging ? mint : batteryPercent >= 0 && batteryPercent <= 15 ? coral : 0xABB7B7;
    char label[8] = "--";
    if (batteryPercent >= 0) std::snprintf(label, sizeof(label), "%d%%", batteryPercent);
    canvas.setTextDatum(textdatum_t::middle_right);
    canvas.setTextColor(color, bg);
    canvas.drawString(label, 286, 17);
    canvas.drawRoundRect(290, 11, 22, 12, 2, color);
    canvas.fillRect(312, 15, 2, 4, color);
    if (batteryPercent > 0)
        canvas.fillRect(292, 13, std::max(1, 18 * batteryPercent / 100), 8, color);
    if (charging) {
        canvas.fillRect(297, 12, 9, 10, bg);
        canvas.drawFastHLine(298, 17, 7, color);
        canvas.drawLine(298, 17, 303, 12, color);
        canvas.drawLine(304, 17, 299, 22, color);
    }
}

static bool chibiSelected = true;
static bool showVoiceSwitch = false;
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
    if (showVoiceSwitch) settingsButton(0, 193, 160, chibiSelected ? "声：chibi" : "声：Sano", true);
    else {
        canvas.setTextColor(ink, bg);
        canvas.drawString("chibi-tts", 80, 214);
    }
    settingsButton(160, 193, 160, "完了", false);
    drawBattery();
    canvas.pushSprite(0, 0);
}
// Paint only the eyes while inference runs. All canvas and I2C access
// stays on the main task, outside the microphone and playback loops.
struct Gaze {
    int x, y, radius;
    bool smile;
    bool operator==(const Gaze &) const = default;
};
static Gaze lastGaze{};
static int lastEyeY = 0;
inline Gaze gaze(int64_t now) {
    const int64_t ms = (now-entered)/1000;
    const bool idle=state==State::Ready, listening=state==State::Listening;
    const bool thinking=state==State::Thinking || state==State::Recognizing;
    const bool responding=state==State::Rendering;
    const float phase=float((now/1000)%60000);
    // Glance aside with the head, then meet the listener before playback.
    const int glance = responding ? std::clamp<int>((1440-ms)/80, 0, 5) : 0;
    const int gx=thinking ? (ms<1200 ? 6 : -5) : idle ? std::lround(3*std::sin(phase/1160)) :
                 glance;
    const int gy=thinking ? -4 : idle ? std::lround(2*std::sin(phase/1300)) : -glance/2;
    const int blinkMs=static_cast<int>((now/1000)%4670);
    const float openness=blinkMs<176 ? std::min(1.f,std::abs(blinkMs-88)/80.f) : 1.f;
    if ((state==State::Recognizing && ms<600) || (responding && ms<420))
        return {0, 0, 0, true};
    return {gx, gy, std::max(2,static_cast<int>((listening ? 22 : 18)*openness)), false};
}
inline void eyes(int cy, int64_t now) {
    lastEyeY = cy;
    lastGaze = gaze(now);
    for(int x:{98,222}) {
        if (lastGaze.smile) {
            canvas.fillEllipse(x,cy,17,12,ink);
            canvas.fillEllipse(x,cy+7,18,12,bg);
        } else {
            canvas.fillEllipse(x+lastGaze.x,cy+lastGaze.y,16,lastGaze.radius,ink);
        }
    }
}
inline void react() {
    int64_t now=esp_timer_get_time();
    if (sleeping || now-painted < 200000 || (state!=State::Recognizing &&
        state!=State::Thinking && state!=State::Rendering)) return;
    if (gaze(now) == lastGaze) {
        painted = now;
        return;
    }
    int cy=lines.empty()?97:81;
    for(int x:{98,222}) canvas.fillRect(x-24,cy-23,49,44,bg);
    eyes(cy,now);
    for(int x:{98,222}) {
        M5.Display.setClipRect(x-24,cy-23,49,44);
        canvas.pushSprite(0,0);
    }
    M5.Display.clearClipRect();
    painted=now;
}
inline void drawMouth(int cy) {
    const int y = cy + 45;
    if (state == State::Speaking && mouth > .065f) {
        int opening = 3 + std::lround(mouth * 12);
        canvas.fillEllipse(160, y, 16, opening, ink);
        if (opening > 8) canvas.fillEllipse(160, y + opening / 2, 8, 3, coral);
    } else if (state == State::Listening) canvas.fillEllipse(160, y, 7, 5, ink);
    else {
        canvas.fillEllipse(160, y, 17, 7, ink);
        canvas.fillEllipse(160, y - 4, 18, 7, bg);
    }
}

// A full 320x240 transfer competes with the vocoder for PSRAM bandwidth.
// Between subtitle pages only the eyes and mouth move.
inline void speakingFrame(int64_t now) {
    const int cy = lines.empty() ? 97 : 81;
    for (int x : {98, 222}) canvas.fillRect(x - 20, cy - 20, 41, 41, bg);
    eyes(cy, now);
    canvas.fillRect(139, cy + 28, 43, 35, bg);
    drawMouth(cy);
    for (int x : {98, 222}) {
        M5.Display.setClipRect(x - 20, cy - 20, 41, 41);
        canvas.pushSprite(0, 0);
    }
    M5.Display.setClipRect(139, cy + 28, 43, 35);
    canvas.pushSprite(0, 0);
    M5.Display.clearClipRect();
    painted = now;
}

inline void drawCaption(int page) {
    canvas.setTextDatum(textdatum_t::top_center);
    canvas.setTextColor(ink, bg);
    for (int i = 0; i < 2 && page * 2 + i < static_cast<int>(lines.size()); ++i)
        canvas.drawString(lines[page * 2 + i].c_str(), 160, 151 + i * 22);
}

inline void draw(int64_t now) {
    updateBattery(now);
    if (state == State::Settings) { drawSettings(); painted = now; return; }
    const int64_t ms = (now - entered) / 1000;
    const bool idle = state == State::Ready, listening = state == State::Listening;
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
    eyes(cy,now);
    const uint32_t cheek = listening || state == State::Speaking ? 0xCD8273 : 0x83584F;
    for (int x : {67, 253}) {
        canvas.fillEllipse(x, cy + 24, 10, 3, cheek);
    }
    drawMouth(cy);
    if (captioned) drawCaption((ms / 3500) % pages);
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
    drawBattery();
    canvas.pushSprite(0, 0);
    painted = now;
}

inline bool activity() {
    lastActivity = esp_timer_get_time();
    if (!sleeping) return false;
    M5.Display.wakeup();
    sleeping = false;
    batteryDue = 0;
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

// During inference react() updates just the eyes. On the way to playback
// the mouth stays closed and the new reply remains on subtitle page zero.
inline void show(State next, const char *label) {
    const auto previous = state;
    state = next;
    status = label;
    entered = lastActivity = esp_timer_get_time();
    mouth = 0;
    const bool reply = previous == State::Thinking && next == State::Rendering;
    const bool startVoice = previous == State::Rendering && next == State::Speaking;
    const int cy = lines.empty() ? 97 : 81;
    if ((reply || startVoice) && lastEyeY == cy) {
        auto send = [](int x, int y, int w, int h) {
            M5.Display.setClipRect(x, y, w, h);
            canvas.pushSprite(0, 0);
        };
        updateBattery(entered);
        canvas.fillRect(64, 4, 256, 26, bg);
        canvas.setTextDatum(textdatum_t::top_center);
        canvas.setTextColor(mint, bg);
        canvas.drawString(status.c_str(), 160, 9);
        drawBattery();
        send(64, 4, 256, 26);
        for (int x : {98, 222}) canvas.fillRect(x - 24, cy - 23, 49, 44, bg);
        eyes(cy, entered);
        if (startVoice)
            for (int x : {67, 253}) canvas.fillEllipse(x, cy + 24, 10, 3, 0xCD8273);
        for (int x : {56, 197}) send(x, cy - 23, 67, 52);
        if (reply && !lines.empty()) {
            canvas.fillRect(0, 149, 320, 46, bg);
            drawCaption(0);
            send(0, 149, 320, 46);
        }
        M5.Display.clearClipRect();
        painted = entered;
        return;
    }
    draw(entered);
}
inline void tick(float voice = 0) {
    int64_t now = esp_timer_get_time();
    if (sleeping || now - painted < 50000) return;
    if (state == State::Settings && now < batteryDue) return;
    mouth = voice > mouth ? voice : .40f * mouth + .60f * voice;
    if (state == State::Speaking && now < batteryDue &&
        (lines.size() <= 2 || (now - entered) / 3500000 == (painted - entered) / 3500000))
        speakingFrame(now);
    else
        draw(now);
}
}
