#pragma once
#include <M5Unified.h>
#include "esp_timer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace screen {
constexpr uint32_t bg = 0x090B0E, ink = 0xFFF5DE, mint = 0x9BDCCA, coral = 0xFCA88B;
enum class State { Ready, Listening, Recognizing, Thinking, Rendering, Speaking, Retry, Settings };
static M5Canvas canvas(&M5.Display);
static State state = State::Ready;
static std::string status;
static std::vector<std::string> lines, heard;
static int secondsLeft = 0;
static bool reviewing = false;
constexpr int faceY = 96, subtitleY = 174, pageMs = 3500;
static int64_t entered = 0, painted = 0;
// One clock across reply generation, synthesis and playback. Never wait
// for the display before submitting audio to the speaker.
constexpr int64_t heardPageUs = 2400000;
static int64_t heardFrom = 0, heardUntil = 0;
static constexpr int64_t idleTimeoutUs = 60LL * 1000000;
static int64_t lastActivity = 0;
static bool sleeping = false;
static float mouth = 0;
static bool headAvailable = false;

inline bool init() {
    canvas.setPsram(true);
    canvas.setColorDepth(16);
    if (!canvas.createSprite(320, 240)) return false;
    #include "../generated/ui_font.inc"
    static const lgfx::U8g2font font(uiGlyphs);
    canvas.setFont(&font);
    return true;
}

inline void caption(const char *text) {
    // Reuse the already wrapped transcription after the reply. Keep only
    // this turn in RAM. Nothing is written to flash.
    if (state==State::Thinking && *text) heard.swap(lines);
    else { heard.clear(); heardUntil = 0; }
    lines.clear();
    // Balance full-width Japanese rather than leaving a single kana
    // on a new line. No extra layout pass for a short caption.
    int width=296;
    if (std::strlen(text)>54) {
        int total=canvas.textWidth(text);
        if (total>width) width=std::min(width, total/((total+295)/296)+15);
    }
    std::string line;
    for (const char *p = text; *p;) {
        const char *start = p++;
        while ((static_cast<unsigned char>(*p) & 0xC0) == 0x80) ++p;
        std::string next = line + std::string(start, p);
        // Reserve a full-width stop or comma with the preceding kana.
        bool stop = !std::strncmp(p, "。", 3) || !std::strncmp(p, "、", 3);
        bool punctuation = !std::strncmp(start, "。", 3) || !std::strncmp(start, "、", 3);
        int limit = punctuation ? 296 : std::min(width, stop ? 280 : 296);
        if (!line.empty() && canvas.textWidth(next.c_str()) > limit) {
            lines.push_back(line);
            line.assign(start, p);
        } else line.swap(next);
    }
    if (!line.empty()) lines.push_back(line);
}

inline uint8_t handsMode=0;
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
    if (state == State::Settings || (batteryPercent >= 0 && batteryPercent <= 15)) {
        char label[8] = "--";
        if (batteryPercent >= 0) std::snprintf(label, sizeof(label), "%d%%", batteryPercent);
        canvas.setTextDatum(textdatum_t::middle_right);
        canvas.setTextColor(color, bg);
        canvas.drawString(label, 286, 17);
    }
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
    canvas.drawString("設定", 160, 17);
    canvas.drawString("音量", 160, 49);
    const char *levels[] = {"小さめ", "ふつう", "大きめ"};
    for (int i = 0; i < 3; ++i) settingsButton(i * 320 / 3, 64, 106, levels[i], volumeChoice == i);
    canvas.setTextColor(ink, bg);
    canvas.drawString("話す速さ", 160, 124);
    settingsButton(0, 140, 160, "ゆっくり", speedChoice == 0);
    settingsButton(160, 140, 160, "ふつう", speedChoice == 1);
    if (showVoiceSwitch) settingsButton(0, 193, 160, chibiSelected ? "声：chibi" : "声：Sano", true);
    else {
        const char *modes[]={"TAP","WAKE","TALK"};
        settingsButton(0,193,160,modes[handsMode],handsMode!=0);
    }
    settingsButton(160, 193, 160, "完了", false);
    drawBattery();
    canvas.pushSprite(0, 0);
}
// Refresh only the eyes and listening dots during inference. All canvas and I2C access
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
    const int gx=thinking ? std::lround(6*std::sin(ms/470.f)) : idle ? std::lround(3*std::sin(phase/1160)) :
                 glance;
    const int gy=thinking ? -3-std::lround(2*std::sin(ms/360.f)) : idle ? std::lround(2*std::sin(phase/1300)) : -glance/2;
    const int blinkMs=static_cast<int>((now/1000)%4670);
    const float openness=blinkMs<176 ? std::min(1.f,std::abs(blinkMs-88)/80.f) : 1.f;
    if ((state==State::Recognizing && ms<240) || (responding && ms<420))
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
// Count completed animation updates so a USB replay can detect UI stalls.
static int recognitionUpdates = 0;
static int64_t longestUpdateUs = 0;
inline void thinkingDots(int64_t now) {
    const int step = ((now - entered) / 120000) % 8;
    for (int i = 0; i < 3; ++i) {
        const int d = std::abs(step - 2*i - 1);
        canvas.fillCircle(146 + i*14, 192 - (d == 0 ? 5 : d == 1 ? 2 : 0),
                          d == 0 ? 4 : 3, mint);
    }
}
inline void react() {
    int64_t now=esp_timer_get_time();
    if (sleeping || now-painted < (state==State::Recognizing ? 100000 : 200000) || (state!=State::Recognizing &&
        state!=State::Thinking && state!=State::Rendering)) return;
    if (!(gaze(now) == lastGaze)) {
        const int cy=faceY;
        for(int x:{98,222}) canvas.fillRect(x-24,cy-23,49,44,bg);
        eyes(cy,now);
        for(int x:{98,222}) {
            M5.Display.setClipRect(x-24,cy-23,49,44);
            canvas.pushSprite(0,0);
        }
        M5.Display.clearClipRect();
    }
    if (state == State::Recognizing) {
        canvas.fillRect(140,182,41,15,bg);
        thinkingDots(now);
        M5.Display.setClipRect(140,182,41,15);
        canvas.pushSprite(0,0);
        M5.Display.clearClipRect();
        ++recognitionUpdates;
        longestUpdateUs = std::max(longestUpdateUs, now-painted);
    }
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
    const int cy = faceY;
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

inline void drawCaption(const std::vector<std::string>& text, int page, uint32_t color) {
    canvas.setTextDatum(textdatum_t::top_center);
    canvas.setTextColor(color, bg);
    size_t first = 2 * page;
    bool two = first + 1 < text.size();
    canvas.drawString(text[first].c_str(), 160, subtitleY + (two ? 0 : 11));
    if (two) canvas.drawString(text[first+1].c_str(), 160, subtitleY + 22);
}

// The input moves from lines to heard as soon as the reply is available.
// Track the page and speaker separately from the eye/mouth refresh clock.
struct Subtitle {
    bool input;
    int page;
    bool operator==(const Subtitle &) const = default;
};
static Subtitle visible{false, -1};

inline Subtitle subtitleAt(int64_t now) {
    if (state == State::Thinking) return {true, lines.empty() ? -1 : 0};
    if (now < heardUntil && !heard.empty())
        return {true, int((now - heardFrom) / heardPageUs)};
    const int pages = int(((reviewing ? heard : lines).size()+1)/2);
    if (!pages) return {false, -1};
    const int page = int((now - std::max(entered, heardUntil)) / (pageMs * 1000LL));
    if (state == State::Ready && !reviewing && page >= pages) return {false, -1};
    return {reviewing, page % pages};
}

inline void paintSubtitle(Subtitle sub) {
    visible = sub;
    if (sub.page < 0) return;
    const auto &text = sub.input && state != State::Thinking ? heard : lines;
    drawCaption(text, sub.page, sub.input ? mint : ink);
}

inline void drawMeter() {
    canvas.setTextDatum(textdatum_t::top_center);
    // A symmetric input meter follows the microphone during the whole turn.
    if (secondsLeft>0 && secondsLeft<=3) {
        canvas.setTextColor(coral,bg);
        canvas.drawString(secondsLeft==3 ? "3" : secondsLeft==2 ? "2" : "1",160,172);
    }
    const int lit = std::lround(mouth * 5);
    for (int i = -5; i <= 5; ++i) {
        int height = 4 + 2 * (5 - std::abs(i));
        canvas.fillRoundRect(157 + i * 9, 210 - height / 2, 6, height, 2,
                             std::abs(i) <= lit ? mint : 0x363E40);
    }
}
inline void draw(int64_t now) {
    updateBattery(now);
    if (state == State::Settings) { drawSettings(); painted = now; return; }
    const int64_t ms = (now - entered) / 1000;
    const bool listening = state == State::Listening;
    if (reviewing && ms >= std::max(5000, int((heard.size()+1)/2)*pageMs))
        reviewing = false;
    canvas.fillScreen(bg);
    canvas.setTextDatum(textdatum_t::top_center);
    const int cy = faceY;
    eyes(cy,now);
    const uint32_t cheek = listening || state == State::Speaking ? 0xCD8273 : 0x83584F;
    for (int x : {67, 253}) {
        canvas.fillEllipse(x, cy + 24, 10, 3, cheek);
    }
    drawMouth(cy);
    if (state == State::Retry) {
        canvas.setTextColor(coral, bg);
        canvas.drawString(status.c_str(), 160, subtitleY+11);
    } else if (state == State::Recognizing) {
        thinkingDots(now);
    } else if (listening) {
        drawMeter();
    } else {
        paintSubtitle(subtitleAt(now));
    }
    drawBattery();
    canvas.pushSprite(0, 0);
    painted = now;
}

// A horizontal flick swaps the last reply for the transcription, without
// starting the microphone. A second flick returns to the reply.
inline void toggleTranscript() {
    if (state != State::Ready || heard.empty() || sleeping) return;
    reviewing = !reviewing && esp_timer_get_time() >= heardUntil;
    heardUntil = 0;
    entered = lastActivity = esp_timer_get_time();
    draw(entered);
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
    reviewing = false;
    heard.clear();
    heardUntil = 0;
    lines.clear();
    return true;
}

// During inference react() updates the eyes and dots. On the way to playback
// the mouth stays closed and the transcription stays readable.
inline void show(State next, const char *label) {
    const auto previous = state;
    reviewing = false;
    if (next == State::Settings || next == State::Retry) lines.clear();
    secondsLeft = 0;
    if (next==State::Settings || next==State::Listening || next==State::Retry) {
        heard.clear();
        heardUntil = 0;
    }
    if (next == State::Recognizing) {
        recognitionUpdates = 0;
        longestUpdateUs = 0;
    }
    state = next;
    status = label;
    entered = lastActivity = esp_timer_get_time();
    if (next == State::Thinking) {
        heardFrom = entered;
        heardUntil = entered + ((lines.size()+1)/2)*heardPageUs;
    }
    mouth = 0;
    const bool reply = previous == State::Thinking && next == State::Rendering;
    const bool startVoice = previous == State::Rendering && next == State::Speaking;
    const int cy = faceY;
    if ((reply || startVoice) && lastEyeY == cy) {
        auto send = [](int x, int y, int w, int h) {
            M5.Display.setClipRect(x, y, w, h);
            canvas.pushSprite(0, 0);
        };
        for (int x : {98, 222}) canvas.fillRect(x - 24, cy - 23, 49, 44, bg);
        eyes(cy, entered);
        if (startVoice)
            for (int x : {67, 253}) canvas.fillEllipse(x, cy + 24, 10, 3, 0xCD8273);
        for (int x : {56, 197}) send(x, cy - 23, 67, 52);
        const auto sub = subtitleAt(entered);
        if (sub != visible) {
            canvas.fillRect(0, subtitleY, 320, 44, bg);
            paintSubtitle(sub);
            send(0, subtitleY, 320, 44);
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
    // In standby most frames change only the eyes. A full PSRAM/LCD
    // transfer competes with ASR on both cores and can drain the mic FIFO.
    if(state==State::Ready && !reviewing && now<batteryDue && subtitleAt(now)==visible){
        if(!(gaze(now)==lastGaze)){
            for(int x:{98,222})canvas.fillRect(x-24,faceY-23,49,44,bg);
            eyes(faceY,now);
            for(int x:{98,222}){
                M5.Display.setClipRect(x-24,faceY-23,49,44);
                canvas.pushSprite(0,0);
            }
            M5.Display.clearClipRect();
        }
        painted=now;
        return;
    }
    // Keep the high-priority capture task off the LCD bus between blinks.
    if (state == State::Listening && now < batteryDue && gaze(now) == lastGaze) {
        canvas.fillRect(108, 170, 104, 50, bg);
        drawMeter();
        M5.Display.setClipRect(108, 170, 104, 50);
        canvas.pushSprite(0, 0);
        M5.Display.clearClipRect();
        painted = now;
    } else if (state == State::Speaking && now < batteryDue &&
        subtitleAt(now) == visible)
        speakingFrame(now);
    else
        draw(now);
}
}
