extern "C" void kome_select(int);
namespace student { extern int streamFrames; }
#include <M5Unified.h>
#include "driver/usb_serial_jtag.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "mbedtls/sha256.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "ralomi_bridge.h"
#include "speech.h"
#include "chibi.hpp"
#include "chibi_profile.hpp"
#ifdef K151_LEXIBIT
static_assert(distilledVoice && !enableSano);
#endif
extern "C" {
#include "klm.h"
#include "lm_bridge.h"

#include "reply_support.h"
#include "saanotts.h"
}
#include "companion.hpp"
#include "screen.hpp"
#include "head_touch.hpp"
#include "listening_light.hpp"
#include "utterance.hpp"
#include "asr_input.hpp"
#include "early_asr.hpp"
#include "neck.hpp"
#include "playback_queue.hpp"
#include "voice_controls.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "wake.hpp"
#include "spi_flash_mmap.h"
#include "esp_rom_crc.h"
extern "C" { const uint64_t *wake_draft=nullptr; }
namespace {
using screen::State;
const int8_t *wakeWeights=nullptr;
constexpr float wakeThreshold=4.4f;
bool called=false,follow=false;
bool loadWake(){
    static spi_flash_mmap_handle_t handle;
    const void *ptr=nullptr;
    // Five 27,280-byte wake classifiers followed by the reply draft n-grams.
    // No microphone test fixture in the release image. Fall back to tap on error.
    constexpr size_t weights=5*27280, bytes=weights+2849*sizeof(uint64_t);
    if(spi_flash_mmap(0xa10000,bytes,SPI_FLASH_MMAP_DATA,&ptr,&handle)!=ESP_OK)return false;
    const auto data=static_cast<const uint8_t*>(ptr);
    if(esp_rom_crc32_le(0,data,bytes)!=0x26338870u){
        spi_flash_munmap(handle);
        return false;
    }
    wakeWeights=static_cast<const int8_t*>(ptr);
    studentWeights=wakeWeights+54560;
    roomWeights=studentWeights+54560;
    wake_draft=reinterpret_cast<const uint64_t*>(data+weights);
    return true;
}
HeadTouch head;
Neck neck;
ListeningLight listeningLight;
int64_t retryLightOffAt = 0;
constexpr int rate = Utterance::rate, diagnosticSamples = 5 * rate;
VoiceControls controls;
// Only the current synchronous USB playback test uses the lower mixer
// setting. Never change the user's saved volume or the exported PCM.
bool usbPlaybackTest = false;
constexpr uint8_t testVolume = 22;
uint8_t playbackVolume() {
    const auto normal = controls.levels[controls.volume];
    return usbPlaybackTest ? std::min(normal, testVolume) : normal;
}
bool useChibi = true;
void showSettings() {
    screen::chibiSelected=useChibi;
    screen::showVoiceSwitch=enableSano;
    screen::volumeChoice = controls.volume;
    screen::speedChoice = controls.speed;
    screen::handsMode=controls.mode;
    screen::show(State::Settings, "");
}
constexpr uint32_t external = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
template<typename T> using Buffer = std::unique_ptr<T, decltype(&std::free)>;
template<typename T> Buffer<T> allocate(size_t count) {
    return {static_cast<T*>(heap_caps_malloc(count * sizeof(T), external)), &std::free};
}
void logText(const char *msg) {
    // A USB host is optional. A full log queue must never stall a battery-powered turn.
    usb_serial_jtag_write_bytes(msg, std::strlen(msg), 0);
}
void setPlaybackVolume() {
    const auto level = playbackVolume();
    M5.Speaker.setVolume(level);
    if (usbPlaybackTest) {
        char msg[40];
        std::snprintf(msg, sizeof msg, "TEST_VOLUME:%u\n", unsigned(level));
        logText(msg);
    }
}
void wakeForInput() {
    if (screen::activity()) logText("DISPLAY:on\n");
}
void setListeningLight(int listening) {
    if (listeningLight.set(listening)) {
        retryLightOffAt = 0;
        logText(listening==2?"MIC_LED:watch":listening ? "MIC_LED:on" : "MIC_LED:off");
        logText(listeningLight.matches(listening) ? ":confirmed\n" : ":sent\n");
    } else {
        if (!retryLightOffAt) logText("MIC_LED:unavailable\n");
        retryLightOffAt = esp_timer_get_time() + 1000000;
    }
}
void pollPowerButton() {
    static int64_t nextPoll = 0;
    const int64_t now = esp_timer_get_time();
    if (now < nextPoll) return;
    nextPoll = now + 50000;
    // The AXP2101 latches a short press until getKeyState() reads it.
    constexpr uint8_t shortPress = 2;
    if (!(M5.Power.getKeyState() & shortPress)) return;
    logText("POWER:off\n");
    M5.Speaker.stop();
    M5.Speaker.end();
    M5.Mic.end();
    setListeningLight(false);
    neck.releaseForPowerOff();
    M5.Display.setBrightness(0);
    M5.Power.powerOff();
}

[[noreturn]] void waitForPowerOff() {
    logText(lm_flash_attach() ? "LM_EXT:ready\n" : "LM_EXT:base\n");
    M5.Power.getKeyState(); // Discard the startup event on the error screen as well.
    for (;;) {
        pollPowerButton();
        vTaskDelay(pdMS_TO_TICKS(50));
    }
}

void retry(const char *reason, const char *label) {
    neck.finish();
    logText("ERROR:"); logText(reason); logText("\n");
    screen::show(State::Retry, label);
}
void ready() { screen::show(State::Ready, "スタックチャン"); }
void logDuration(const char *name, int64_t start) {
    char line[72];
    std::snprintf(line, sizeof(line), "%s:%lld\n", name, static_cast<long long>((esp_timer_get_time() - start) / 1000));
    logText(line);
}

float speechLevel(const int16_t *pcm, size_t samples) {
    float energy = 0;
    for (size_t i = 0; i < samples; i += 4) {
        float v = pcm[i] / 32768.f;
        energy += v * v;
    }
    float rms = samples ? std::sqrt(energy / ((samples + 3) / 4)) : 0;
    return std::clamp((rms - .008f) * 9.f, 0.f, 1.f);
}

static int64_t turnStart = 0, voiceStart = 0;
void speakSano(const char *reading, const char *display) {
    pollPowerButton();
    const int64_t renderAt = esp_timer_get_time();
    screen::caption(display);
    screen::show(State::Rendering, "声をつくっています");
    char normalized[1024];
    if (klm_tts_text(reading, normalized, sizeof(normalized)) <= 0) {
        retry("TTS_TEXT", "読み上げられませんでした"); return;
    }
    if (!M5.Speaker.begin()) { retry("TTS_OUTPUT", "音声を準備できませんでした"); return; }
    setPlaybackVolume();
    size_t total = 0;
    std::unique_ptr<SpeechStream, decltype(&speech_close)> stream(
        speech_open(normalized, controls.speed == 0, &total), &speech_close);
    auto pcm = allocate<int16_t>(total);
    const auto cfg = M5.Speaker.config();
    const int64_t drainUs = 1000000LL * cfg.dma_buf_len * cfg.dma_buf_count / cfg.sample_rate;
    size_t produced = 0, queued = 0;
    // Keep the submitted prefix immutable until end() has joined the mixer.
    // On K151 the mixer, display and servos slow down synthesis after playback
    // starts. Keep half a reply ready even if the initial pulls are fast.
    constexpr size_t packet = SAAN_SR / 8;
    const size_t minimumLead = std::min(total, std::max(2 * packet, total / 2));
    size_t prebuffer = minimumLead, firstBlock = 0;
    int64_t firstBlockAt = 0, playbackAt = 0, drainDeadline = 0;
    bool ok = stream && pcm, interrupted = false;
    head.reset();
    while (ok && (queued < total || M5.Speaker.isPlaying(0))) {
        pollPowerButton();
        if (head.released(esp_timer_get_time())) { interrupted = true; break; }
        if (produced < total) {
            int n = speech_next(stream.get(), pcm.get() + produced, total - produced);
            if (n <= 0) { ok = false; break; }
            produced += n;
            const int64_t now = esp_timer_get_time();
            if (!firstBlockAt) {
                firstBlockAt = now;
                firstBlock = produced;
            } else if (!queued && produced >= 2 * packet) {
                // Exclude the first pull's decoder warmup. On a slow render,
                // accumulate enough audio to cover the estimated remaining work.
                double usPerSample = 1.15 * (now - firstBlockAt) / (produced - firstBlock);
                if (usPerSample > 1000000.0 / SAAN_SR) {
                    size_t lead = total * (1.0 - 1000000.0 / (SAAN_SR * usPerSample));
                    prebuffer = std::clamp(2 * packet + lead, minimumLead, total);
                }
            }
            if (produced == total) {
                stream.reset();
                logDuration("TTS_ALL_PCM_MS", renderAt);
                drainDeadline = now + 2000000 + total * 1000000LL / SAAN_SR;
            }
        }
        size_t slots = M5.Speaker.isPlaying(0);
        if (produced >= prebuffer && slots < 2 && queued < produced &&
            (produced == total || produced - queued >= packet)) {
            // Submit all available samples. Restricting the packet size here
            // can starve the mixer even with a large synthesized backlog.
            size_t n = produced - queued;
            if (!M5.Speaker.playRaw(pcm.get() + queued, n, SAAN_SR, false, 1, 0)) { ok = false; break; }
            if (!queued) {
                playbackAt = esp_timer_get_time();
                logDuration("TTS_FIRST_QUEUE_MS", renderAt);
                logDuration("VOICE_TO_QUEUE_MS", voiceStart);
                logDuration("TURN_FIRST_QUEUE_MS", turnStart);
                screen::show(State::Speaking, "お話し中");
                neck.nod();
            } else if (!slots) {
                // Re-anchor the face if synthesis fell behind actual playback.
                playbackAt = esp_timer_get_time() - queued * 1000000LL / SAAN_SR;
                logText("SPEAKER:queue_empty\n");
            }
            queued += n;
        }
        if (queued) {
            const int64_t elapsed = std::max<int64_t>(0, esp_timer_get_time() - playbackAt - drainUs);
            size_t offset = std::min(queued, size_t(elapsed * SAAN_SR / 1000000));
            neck.tick();
            screen::tick(speechLevel(pcm.get() + offset, std::min(queued - offset, size_t(SAAN_SR / 40))));
        }
        if (drainDeadline && esp_timer_get_time() > drainDeadline) { ok = false; break; }
        vTaskDelay(1);
    }
    if (!ok || interrupted) M5.Speaker.stop(0);
    else vTaskDelay(pdMS_TO_TICKS(10 + drainUs / 1000));
    M5.Speaker.end();
    neck.finish();
    if (!ok) { retry("TTS_OUTPUT", "音声を再生できませんでした"); return; }
    if (interrupted) { logText("SPEAKER_STOPPED\n"); screen::caption(""); ready(); return; }
    char metric[80];
    std::snprintf(metric, sizeof(metric), "SPEAKER_DONE:samples=%u rate=%d volume=%u\n", unsigned(total), SAAN_SR, unsigned(playbackVolume()));
    logText(metric);
    ready();
}

void tryChibi(const char *text,bool exportAudio=false,bool silent=false,const char *display=nullptr,
              int delayMs = -2, float testSpeed = 0.f);
static bool splitReplies = !distilledVoice; // Temporary USB override, not stored in NVS.
constexpr int wholeReply = -2, autoReply = -3;
void speak(const char *reading,const char *display) {
    // Time both engines from receipt of the complete reply, including LCD updates.
    voiceStart = esp_timer_get_time();
    if (useChibi) {
        tryChibi(reading, false, false, display ? display : reading,
                 splitReplies ? autoReply : wholeReply);
    } else speakSano(reading, display);
}

void onInference() {
    pollPowerButton();
    neck.pollStart();
    screen::react();
}
void replyTo(const char *text, bool fromMic=false) {
    if(called && fromMic){
        // Strip a vocative only after an independent positive acoustic trigger.
        for(auto pre:{"ねえすたっくちゃん","すたっくちゃん","すたっくちゃーん" ,"すたくちゃん"}){
            size_t n=strlen(pre);
            if(strncmp(pre,text,n))continue;
            text+=n;
            if(!strncmp(text,"。",3))text+=3;
            if(!*text){logText("WAKE:prompt\n");neck.finish();ready();follow=true;return;}
            break;
        }
    }
    const int64_t started = esp_timer_get_time();
    pollPowerButton();
    wakeForInput();
    if (!fromMic) turnStart = started;
    if (!fromMic || !useChibi) neck.think(useChibi);
    else neck.pollStart();
    char output[256] = {};
    // Start inference only after ASR is final. Draw the recognized text
    // concurrently, then join before TTS borrows the shared DMA channel.
    struct Job {
        const char *text;
        char *answer;
        size_t capacity;
        SemaphoreHandle_t done;
        bool ok;
    } job{text, output, sizeof(output), nullptr, false};
    if (fromMic && useChibi) {
        job.done = xSemaphoreCreateBinary();
        if (job.done && xTaskCreatePinnedToCore([](void *arg) {
            auto *j = static_cast<Job *>(arg);
            j->ok = lm_bridge_chat(j->text, j->answer, j->capacity, logText, nullptr);
            xSemaphoreGive(j->done);
            vTaskDelete(nullptr);
        }, "reply", 8192, &job, 2, nullptr, 1) != pdPASS) {
            vSemaphoreDelete(job.done);
            job.done = nullptr;
        }
    }
    screen::caption(text);
    screen::show(State::Thinking, "考えています");
    const bool running = job.done != nullptr;
    if (running) {
        while (xSemaphoreTake(job.done, pdMS_TO_TICKS(45)) != pdTRUE) onInference();
        vSemaphoreDelete(job.done);
        vTaskDelay(2);
    }
    if (running ? job.ok : lm_bridge_chat(text, output, sizeof(output), logText, onInference)) {
        const auto reply = stackchan_generated(output);
        logDuration("REPLY_MS", started);
        speak(reply.reading, reply.display);
    } else retry("REPLY", "もう一度話してね");
}

void recognize(const float *samples, int count, Buffer<float> &recording) {
    const int64_t started = esp_timer_get_time();
    pollPowerButton();
    char text[1024] = {};
    if (!ralomi_transcribe_progress(samples, count, text, sizeof(text), onInference)) {
        retry("NO_WORDS", "聞きとれませんでした"); return;
    }
    recording.reset(); // The synchronous decoder has returned its text.
    logDuration("ASR_MS", started);
    logDuration("TURN_ASR_READY_MS", turnStart);
    logText("HEARD:"); logText(text); logText("\n");
    replyTo(text,true);
}

bool usbBytes(const void *data, size_t size) {
    const uint8_t *bytes = static_cast<const uint8_t*>(data);
    while (size) {
        size_t chunk = std::min<size_t>(size, 512);
        int written = usb_serial_jtag_write_bytes(bytes, chunk, pdMS_TO_TICKS(100));
        if (written <= 0) return false;
        bytes += written; size -= written;
    }
    return true;
}

bool waitForMic(size_t outstanding, int timeoutMs) {
    const int64_t deadline = esp_timer_get_time() + timeoutMs * 1000LL;
    while (M5.Mic.isRecording() >= outstanding) {
        pollPowerButton();
        if (esp_timer_get_time() >= deadline) return false;
        vTaskDelay(1);
    }
    return true;
}

// The CoreS3 startup pulse is in the first 160 ms. Keep the next 80 ms
// as real pre-roll and queue the following audio before enabling the ready cues.
constexpr int settleSamples = 8 * Utterance::samples;
constexpr int blockFrames = MicSchedule::blockFrames, blockSamples = blockFrames * Utterance::samples;

void stopMic() {
    M5.Mic.end();
    setListeningLight(false);
}

bool startMic(int16_t *stereo, int followingSamples) {
    if (!M5.Mic.begin()) { retry("MIC_INIT", "マイクを準備できませんでした"); return false; }
    auto startup = allocate<int16_t>(2 * (settleSamples + blockSamples));
    if (startup && M5.Mic.record(startup.get(), 2 * (settleSamples + blockSamples), rate, true) &&
        M5.Mic.record(stereo + 2 * blockSamples, 2 * followingSamples, rate, true) && waitForMic(2, 900)) {
        std::copy_n(startup.get() + 2 * settleSamples, 2 * blockSamples, stereo);
        return true;
    }
    stopMic();
    retry("MIC_START", "マイクを準備できませんでした");
    return false;
}

#include "standby.hpp"
void recordDiagnostic() {
    wakeForInput();
    auto stereo = allocate<int16_t>(2 * diagnosticSamples);
    if (!stereo) { retry("MEMORY", "メモリが足りません"); return; }
    if (!startMic(stereo.get(), diagnosticSamples - blockSamples)) return;
    setListeningLight(true);
    screen::caption("");
    screen::show(State::Listening, "マイク確認中");
    logText("LISTENING:5\n");
    bool ok = waitForMic(1, 6500);
    stopMic();
    if (!ok) { retry("MIC_READ", "録音できませんでした"); return; }
    logText("PCM:320000:16000:2:16\n");
    if (usbBytes(stereo.get(), 2 * diagnosticSamples * sizeof(int16_t))) ready();
    else retry("SERIAL", "転送を中断しました");
}

void finishUtterance(Utterance::Result result, Utterance &vad, Buffer<int16_t> &stereo, EarlyAsr &early) {
    if (result == Utterance::Result::Error || result == Utterance::Result::More) {
        retry("MIC_READ", "録音できませんでした"); return;
    }
    if (result == Utterance::Result::Silence) {
        logText("VAD_END:no_speech\n");
        if(!controls.mode)screen::caption("声が聞こえなかったよ");
        ready();
        return;
    }
    // The ASR worker on this core runs at priority 5. Let the one-time
    // transition to the thinking face run before its next projection.
    const auto priority = uxTaskPriorityGet(nullptr);
    if (priority < 6) vTaskPrioritySet(nullptr, 6);
    screen::caption("");
    screen::show(State::Recognizing, "聞きとっています");
    logDuration("VAD_TO_FACE_MS", turnStart);
    if (priority < 6) vTaskPrioritySet(nullptr, priority);

    int count = vad.endSample() - vad.firstSample();
    char metric[120];
    std::snprintf(metric, sizeof(metric), "VAD_END:%s elapsed_ms=%d kept_ms=%d\n",
                  result == Utterance::Result::Limit ? "limit" : "pause", vad.analyzedMs(), count * 1000 / rate);
    logText(metric);
    // Capture is over. Warm up the servos while the ASR worker finishes.
    if (useChibi) neck.think(true);
    const char *recognized = early.finish(vad, onInference);
    // The worker has joined. A tiny live VAD instance can split free PSRAM
    // even after the recording is released; only its frame boundaries remain useful.
    vad.releaseDetector();
    if (usbPlaybackTest) {
        const auto gap = std::max(screen::longestUpdateUs, esp_timer_get_time() - screen::painted);
        std::snprintf(metric, sizeof(metric), "ASR_UI:updates=%d max_gap_ms=%d\n",
                      screen::recognitionUpdates, int(gap / 1000));
        logText(metric);
    }
    if (recognized) {
        stereo.reset();
        logDuration("TURN_ASR_READY_MS", turnStart);
        logText("HEARD:"); logText(recognized); logText("\n");
        replyTo(recognized, true);
        return;
    }
    // A missing worker or an unsuccessful decode gets one synchronous
    // attempt on the complete recording.
    const int pad = vad.padSamples();
    auto audio = allocate<float>(count + pad);
    if (!audio) { retry("MEMORY", "メモリが足りません"); return; }
    const int16_t *clip = stereo.get() + 2 * vad.firstSample();
    std::fill_n(audio.get(), pad, 0.f);
    conditionForAsr(clip, count, audio.get() + pad);
    stereo.reset();
    count = vad.pause().compact(audio.get() + pad, count);
    recoverQuietEnd(audio.get(), count + pad);
    const auto span = asrSpan(audio.get(), count + pad);
    recognize(span.data, span.samples, audio);
}

constexpr int captureFrames = Utterance::waitFrames + Utterance::maxVoiceFrames;
constexpr int captureSamples = (captureFrames + 10) * Utterance::samples;

void listen() {
    wakeForInput();
    // Keep the next request queued while inspecting the completed block. Both
    // requests use distinct storage, kept alive until end() releases the ADC.
    auto stereo = allocate<int16_t>(captureSamples * 2);
    MicSchedule schedule;
    Utterance vad;
    EarlyAsr early;
    if (!stereo || !vad.init()) { retry("VAD_INIT", "録音を準備できませんでした"); return; }
    if (!startMic(stereo.get(), blockSamples)) return;
    const auto captureStart = esp_timer_get_time();
    int maxLag = 0, queueEmpty = 0;
    auto queueBlock = [&](int first) {
        return M5.Mic.record(stereo.get() + first * Utterance::samples * 2,
                             (schedule.queued - first) * Utterance::samples * 2, rate, true);
    };
    // The ASR worker runs at priority 5 on the same core. Refill the
    // second 60-100 ms request before allowing speculative work to run.
    const auto prior = uxTaskPriorityGet(nullptr);
    if (prior < 6) vTaskPrioritySet(nullptr, 6);
    if (!queueBlock(2 * blockFrames)) {
        vTaskPrioritySet(nullptr, prior);
        stopMic();
        retry("MIC_READ", "録音できませんでした");
        return;
    }
    vad.calibrate(stereo.get(), blockFrames);
    setListeningLight(true);
    screen::caption("");
    screen::show(State::Listening, "どうぞ話してね");
    head.reset();
    char captureInfo[80];
    std::snprintf(captureInfo, sizeof(captureInfo), "MIC_NOISE:rms=%.1f\n", vad.noiseRms());
    logText(captureInfo);
    logText("LISTENING:VAD\n");
    auto result = Utterance::Result::More;
    while (schedule.begin < captureFrames && result == Utterance::Result::More) {
        if (schedule.begin && !waitForMic(2, 700)) {
            result = Utterance::Result::Error;
            break;
        }
        // The first block was already available when timing started.
        const int dueMs = (schedule.end - blockFrames) * 20;
        const int wallMs = int((esp_timer_get_time() - captureStart) / 1000);
        maxLag = std::max(maxLag, wallMs - dueMs);
        if (schedule.begin && !M5.Mic.isRecording()) ++queueEmpty;
        bool alreadySpeaking = vad.started();
        for (int f = schedule.begin; f < schedule.end && result == Utterance::Result::More; ++f)
            result = vad.push(stereo.get() + f * Utterance::samples * 2, early.decodingTail());
        schedule.advance(vad);
        if (result == Utterance::Result::More && schedule.begin > blockFrames && !queueBlock(schedule.end)) {
            result = Utterance::Result::Error;
            break;
        }
        if (!alreadySpeaking && vad.started()) {
            logText("VAD_START\n");
        }
        early.advance(vad, stereo.get());
        if (vad.started()) {
            screen::secondsLeft=vad.remainingSeconds();
            screen::tick(vad.meter());
        }
    }
    turnStart=esp_timer_get_time();
    stopMic();
    std::snprintf(captureInfo, sizeof(captureInfo), "CAPTURE:wall_ms=%d max_lag_ms=%d empty=%d\n",
                  int((turnStart-captureStart)/1000), maxLag, queueEmpty);
    logText(captureInfo);
    vTaskPrioritySet(nullptr, prior);
    finishUtterance(result, vad, stereo, early);
}

#include "handturn.hpp"
void reportModelHash() {
    const auto *partition = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, static_cast<esp_partition_subtype_t>(0x43), "tiny_lm");
    uint32_t header[3]{};
    if (!partition || esp_partition_read(partition, 0, header, sizeof(header)) != ESP_OK ||
#ifdef KLM_WIDE6
        std::memcmp(header, "KLMW6v1", 8) ||
#else
        (std::memcmp(header, "KLMW8v2", 8) && std::memcmp(header, "KLMW8v3", 8) &&
         std::memcmp(header, "KLMW8v4", 8) && std::memcmp(header, "KLMW8v5", 8)) ||
#endif
        header[2] < 48 || header[2] > partition->size) {
        logText("SLM_SHA256:UNAVAILABLE\n");
        return;
    }
    const void *bytes = nullptr;
    esp_partition_mmap_handle_t handle{};
    if (esp_partition_mmap(partition, 0, header[2], ESP_PARTITION_MMAP_DATA, &bytes, &handle) != ESP_OK) {
        logText("SLM_SHA256:UNAVAILABLE\n");
        return;
    }
    unsigned char hash[32];
    const int error = mbedtls_sha256(static_cast<const unsigned char*>(bytes), header[2], hash, 0);
    esp_partition_munmap(handle);
    if (error) { logText("SLM_SHA256:UNAVAILABLE\n"); return; }
    char line[80] = "SLM_SHA256:";
    size_t pos = std::strlen(line);
    for (unsigned char value : hash) pos += std::snprintf(line + pos, sizeof(line) - pos, "%02x", unsigned(value));
    std::snprintf(line + pos, sizeof(line) - pos, "\n");
    logText(line);
}
constexpr char demoText[] = "今日はいい天気だね。";
struct ChibiPlayback {
    const int16_t *pcm;
    int64_t start;
    bool conversation;
    size_t queued = 0;
    int64_t playAt = 0;
    int64_t lastPaint = 0;
    bool opened = false, failed = false, stopped = false;
    int64_t minLead = INT64_MAX;
    size_t skipped = 0;

    bool pump(size_t ready, size_t total, bool joining = false) {
        const bool last = ready == total;
        if (!last && !distilledVoice && ready < chibi_queue::initialSamples) return true;
        if (!opened) {
            if (!M5.Speaker.begin()) return false;
            opened = true;
            setPlaybackVolume();
            if (!distilledVoice) screen::show(State::Speaking, "お話し中");
        }
        do {
            const auto now = esp_timer_get_time();
            pollPowerButton();
            if (head.released(now)) { stopped = true; return false; }
            if (playAt && now - playAt > 7000000) return false;
            size_t slots = M5.Speaker.isPlaying(0);
            const auto remaining = playAt + (int64_t(queued)-int64_t(skipped)) * 1000000LL / chibi::sampleRate - now;
            // Leave room for the final DMA submission on short replies. A
            // tiny tail is ready well before the current buffer expires.
            const bool tinyTail = !last && total-ready <= (30+18)*256 && remaining > 110000;
            const bool feed = distilledVoice ? (!queued || last || (remaining <= 155000 && !tinyTail)) :
                                                chibi_queue::shouldQueue(queued,ready,remaining,total);
            if (slots < 2 && (joining || feed)) {
                if (queued) {
                    minLead = std::min<int64_t>(minLead, remaining);
                    if (!slots) logText("SPEAKER:queue_empty\n");
                }
                if (distilledVoice && conversation && !queued && !joining) {
                    skipped = chibi_queue::silentPrefix(pcm, ready);
                    // Keep enough real time after trimming the leading zeros.
                    if (!last && ready-skipped < 144*24) return true;
                }
                const size_t offset = queued ? queued : skipped;
                if (!M5.Speaker.playRaw(pcm + offset, ready - offset, chibi::sampleRate, false, 1, 0)) return false;
                if (!queued) {
                    playAt = esp_timer_get_time();
                    logDuration("CHIBI_FIRST_QUEUE_MS", start);
                    char metric[52];
                    snprintf(metric,sizeof metric,"PREFILL_SAMPLES:%u\n",unsigned(ready-offset));
                    logText(metric);
                    if (conversation) {
                        logDuration("VOICE_TO_QUEUE_MS", voiceStart);
                        logDuration("TURN_FIRST_QUEUE_MS", turnStart);
                        neck.nod();
                    }
                    if (distilledVoice) screen::show(State::Speaking, "お話し中");
                }
                queued = ready;
            }
            if (conversation) neck.tick();
            if (now - lastPaint >= 185000 && now >= playAt && remaining > 210000) {
                size_t at = std::min(ready, skipped + size_t((now - playAt) * chibi::sampleRate / 1000000));
                screen::tick(speechLevel(pcm + at, std::min(ready - at, size_t(600))));
                lastPaint = now;
            }
            if (queued == ready) return true;
            if (!last && (distilledVoice || slots < 2 || !chibi_queue::waitForSlot(queued, ready, remaining)))
                return true;
            vTaskDelay(pdMS_TO_TICKS(last ? 5 : 2));
        } while (true);
    }

    static bool push(void *context, size_t ready, size_t total) {
        return submit(context, ready, total, false);
    }
    static bool submit(void *context, size_t ready, size_t total, bool joining) {
        auto &self = *static_cast<ChibiPlayback *>(context);
        if (self.pump(ready, total, joining)) return true;
        self.failed = !self.stopped;
        return false;
    }
};

// Never synthesize two utterances concurrently: the
// chibi worker, mapping and SRAM arena are shared. Hold the first PCM until
// a checkpoint in the second pass, without sleeping the inference task.
struct SentencePlayback {
    explicit SentencePlayback(ChibiPlayback &output) : play(output) {}
    ChibiPlayback &play;
    size_t prefix = 0;
    int64_t releaseAt = 0;
    bool joined = false;
    static inline SentencePlayback *active = nullptr;

    bool release() {
        if (play.queued || !prefix) return true;
        return ChibiPlayback::push(&play, prefix, prefix);
    }

    chibi::SentenceTail tail;
    int64_t startSecond = 0;
    bool automatic = false;
    static bool defer(void *arg, size_t ready, size_t total) {
        auto &pair = *static_cast<SentencePlayback *>(arg);
        if (pair.automatic && pair.tail.ids.empty())
            return ChibiPlayback::push(&pair.play, ready, total);
        return true;
    }

    // Remove only quiet trailing padding; leave a guard after the last
    // audible sample, and never touch a buffer after offering it to M5.
    void trim() {
        const size_t guard = 105 * 24;
        size_t i = prefix;
        while (i && play.pcm[i-1] > -110 && play.pcm[i-1] < 110) --i;
        if (i && prefix > i + guard) {
            const size_t remove = std::min(prefix - i - guard, size_t(215 * 24));
            prefix -= remove & ~size_t(15);
        }
    }
    void schedule() {
        if (!automatic || releaseAt != INT64_MAX || !tail.frames) return;
        const int frames = tail.frames;
        const int64_t now = esp_timer_get_time();
        // Calibrated after the duration predictor on K151, mixed kernel.
        // Outside the measured lengths, wait for the acoustic model
        // or the first packet instead of extrapolating the delay.
        if (!chibi::timedContinuation(frames)) {
            // After the main acoustic pass, a long prefix
            // can cover the much smaller initial waveform pass.
            if (tail.acousticReady && prefix >= chibi::sampleRate)
                releaseAt = now;
            return;
        }
        const int64_t remaining = frames * 7200LL + std::max(0, 135 - frames) * 2500LL
                                + std::max(0, frames - 190) * 1300LL;
        // Include 150 ms of headroom and check this deadline once between
        // normal UI polls. A busy inference tile can still delay the callback.
        releaseAt = now + remaining + 150000 - int64_t(prefix) * 1000000 / chibi::sampleRate;
        if (releaseAt > now) chibi::requestProgressAt(releaseAt);
        char line[112];
        std::snprintf(line,sizeof line,"PREDICT:frames=%d elapsed=%lld release=%lld\n",frames,
            (long long)((now-startSecond)/1000),(long long)((releaseAt-startSecond)/1000));
        logText(line);
    }

    static bool append(void *arg, size_t ready, size_t total) {
        auto &pair = *static_cast<SentencePlayback *>(arg);
        auto &play = pair.play;
        if (ready != total && ready < chibi_queue::initialSamples) {
            // One slot already holds the prefix. Queue the first packet of
            // the continuation before starting the next attention pass.
            const int64_t left = play.playAt + int64_t(pair.prefix) * 1000000 / chibi::sampleRate
                               - esp_timer_get_time();
            const bool early = chibi::timedContinuation(pair.tail.frames)
                             ? chibi_queue::joinReady(ready, left)
                             : (ready >= 22 * 256 && left <= 185000);
            if (!pair.automatic || !play.queued || !early)
                return true;
        }
        if (!pair.release()) return false;
        const bool joining = !pair.joined && pair.automatic && play.queued &&
                             chibi::timedContinuation(pair.tail.frames);
        if (!pair.joined) {
            const int64_t now = esp_timer_get_time();
            const int64_t lead = play.playAt + int64_t(pair.prefix) * 1000000 / chibi::sampleRate - now;
            char line[96];
            std::snprintf(line, sizeof line, "JOIN:prefix=%u lead_us=%lld slots=%u ready=%u\n",
                unsigned(pair.prefix), (long long)lead, unsigned(M5.Speaker.isPlaying(0)), unsigned(ready));
            logText(line);
            // Recover the playback clock after a late join. Leave the
            // negative lead in the log, including the actual slot count.
            if (lead < 0) play.playAt -= lead;
            pair.joined = true;
        }
        return ChibiPlayback::submit(&play, pair.prefix + ready, pair.prefix + total, joining);
    }
};

void tryChibi(const char *text, bool exportAudio, bool silent,const char *display, int delayMs, float testSpeed) {
    const bool conversation = display != nullptr;
    if(!conversation && !std::strcmp(text,demoText)) {
        display=demoText;
        text="きょうわいいてんきだね。";
    }
    if(!std::strcmp(text,"こんにちは")) {
        if(!display) display=text;
        text="こんにちわ";
    }
    wakeForInput();
    head.reset();
    screen::caption(display ? display : text);
    screen::show(State::Rendering, "声をつくっています");
    if(conversation) logDuration("TURN_CAPTION_MS", turnStart);
    size_t initial = heap_caps_get_free_size(external);
    bool monitoring = heap_caps_monitor_local_minimum_free_size_start() == ESP_OK;
    const bool automatic = delayMs == autoReply;
    const char *cut = !distilledVoice && delayMs != wholeReply ? std::strstr(text, "。") : nullptr;
    constexpr size_t dotSize = sizeof("。") - 1;
    if (cut && (cut == text || !cut[dotSize])) cut = nullptr;
    // The schedule is calibrated for the default kernel with both cores
    // available. Keep a single utterance when the extra PCM will not fit.
    if (automatic && (std::strcmp(chibi::kernelName(), "mixed") || initial < 4 * 1024 * 1024))
        cut = nullptr;
    auto pcm = allocate<int16_t>(chibi::maxFrames * 256 * (cut ? 2 : 1));
    if (!pcm && cut) {
        cut = nullptr;
        pcm = allocate<int16_t>(chibi::maxFrames * 256);
    }
    const size_t largest = heap_caps_get_largest_free_block(external);
    size_t samples = 0;
    int64_t start = esp_timer_get_time();
    bool stopped = false;
    logText("CHIBI:start\nVOICE:" CHIBI_VOICE CHIBI_SUFFIX "\n");
    auto progress = [](const char *stage) {
        pollPowerButton();
        neck.pollStart();
        if (stage) {
            logText(stage);
            logText("\n");
        }
        auto *pair = SentencePlayback::active;
        if (pair) {
            if (head.released(esp_timer_get_time())) {
                pair->play.stopped = true;
                return false;
            }
            pair->schedule();
            if (!pair->play.queued && esp_timer_get_time() >= pair->releaseAt && !pair->release())
                return false;
        }
        if (pair && pair->play.queued) {
            auto &play = pair->play;
            const auto now = esp_timer_get_time();
            if (play.conversation) neck.tick();
            if (now - play.lastPaint >= 185000) {
                const size_t offset = std::min(play.queued, size_t((now-play.playAt) * chibi::sampleRate / 1000000));
                screen::tick(speechLevel(play.pcm + offset, std::min(play.queued - offset, size_t(600))));
                play.lastPaint = now;
            }
        } else screen::react();
        return pair || !head.released(esp_timer_get_time());
    };
    ChibiPlayback playback{pcm.get(), start, conversation};
    const float speed = testSpeed ? testSpeed : (conversation && controls.speed == 0 ? .93f : 1.f);
    bool rendered = false;
    if (cut && pcm) {
        std::string first;
        if (!automatic) first.assign(text, size_t(cut - text) + dotSize);
        SentencePlayback pair(playback);
        pair.automatic = automatic;
        const bool immediate = delayMs == -1;
        if (chibi::synthesize(automatic ? text : first.c_str(), pcm.get(), pair.prefix,
                              progress, automatic ? display : nullptr, speed,
                              immediate ? ChibiPlayback::push : SentencePlayback::defer,
                              immediate ? static_cast<void *>(&playback) : &pair,
                              automatic ? &pair.tail : nullptr)) {
            if (automatic && pair.tail.ids.empty()) {
                logText("PAIR:fallback\n");
                samples = pair.prefix;
                rendered = true;
            } else {
                logDuration("PREFIX_DONE_MS", start);
                if (automatic) {
                    pair.trim();
                    pair.tail.frames = 0;
                    pair.tail.acousticReady = false;
                }
                pair.startSecond = esp_timer_get_time();
                pair.releaseAt = automatic ? INT64_MAX : pair.startSecond + int64_t(delayMs) * 1000;
                SentencePlayback::active = &pair;
                size_t tail = 0;
                rendered = chibi::synthesize(cut + dotSize, pcm.get() + pair.prefix, tail, progress,
                                             nullptr, speed, SentencePlayback::append, &pair,
                                             automatic ? &pair.tail : nullptr);
                SentencePlayback::active = nullptr;
                samples = pair.prefix + tail;
            }
        }
    } else if (pcm) {
        rendered = chibi::synthesize(text, pcm.get(), samples, progress, display, speed,
                                     silent ? nullptr : ChibiPlayback::push, &playback);
    }
    stopped = playback.stopped;
    if (!rendered && playback.opened) {
        M5.Speaker.stop(0);
        M5.Speaker.end();
        if (!playback.failed) stopped = true;
    }
    if (monitoring) {
        size_t minimum = heap_caps_get_minimum_free_size(external);
        heap_caps_monitor_local_minimum_free_size_stop();
        char stats[128];
        std::snprintf(stats, sizeof stats, "CHIBI_PSRAM:before=%zu min_free=%zu largest_after_pcm=%zu samples=%zu\n",
                      initial, minimum, largest, samples);
        logText(stats);
    }
    if (!rendered && !stopped) {
        if (playback.failed) retry("SPEAKER", "再生できませんでした");
        else retry("CHIBI", "読み上げられませんでした");
        return;
    }
    if (rendered && samples) {
        const auto us = esp_timer_get_time() - start;
        // Real-time factor in 1/10000 units. Same start as CHIBI_SYNTH_MS,
        // including setup and queue submission but excluding playback drain.
        const auto rtf = (us * chibi::sampleRate + 50LL * samples) / (100LL * samples);
        char stats[150];
        std::snprintf(stats, sizeof stats,
                      "CHIBI_SYNTH_MS:%lld\nCHIBI_AUDIO_MS:%u\nCHIBI_RTF:%u.%04u\nCHIBI_SKIP_SAMPLES:%u\n",
                      static_cast<long long>(us / 1000), unsigned(samples * 1000ULL / chibi::sampleRate),
                      unsigned(rtf / 10000), unsigned(rtf % 10000), unsigned(playback.skipped));
        logText(stats);
    }
    if (rendered && !silent) {
        auto playAt = playback.playAt;
        bool ok = true;
        if (playback.minLead != INT64_MAX) {
            char buf[64];
            std::snprintf(buf,sizeof buf,"CHIBI_MIN_LEAD_MS:%d\n",int(playback.minLead/1000));
            logText(buf);
        }
        while (ok && M5.Speaker.isPlaying(0)) {
            if(conversation) neck.tick();
            pollPowerButton();
            const auto now = esp_timer_get_time();
            if (head.released(now)) { stopped = true; break; }
            if (now - playAt > 7000000) { ok = false; break; }
            size_t at = std::min(samples, playback.skipped + size_t((now - playAt) * chibi::sampleRate / 1000000));
            screen::tick(speechLevel(pcm.get() + at, std::min(samples - at, size_t(600))));
            vTaskDelay(pdMS_TO_TICKS(10));
        }
        if (stopped || !ok) M5.Speaker.stop(0);
        else {
            const auto cfg = M5.Speaker.config();
            int drain = 10 + cfg.dma_buf_len * cfg.dma_buf_count * 1000 / cfg.sample_rate;
            vTaskDelay(pdMS_TO_TICKS(drain));
        }
        M5.Speaker.end();
        if (!ok) { retry("SPEAKER", "再生できませんでした"); return; }
    }
    if (conversation) neck.finish();
    if (exportAudio && !stopped) {
        char header[64];
        std::snprintf(header, sizeof header, "CHIBI_PCM:%zu\n", samples * sizeof(int16_t));
        logText(header);
        if (!usbBytes(pcm.get(), samples * sizeof(int16_t))) logText("ERROR:USB_PCM\n");
    }
    if(conversation && !stopped && !usbPlaybackTest && controls.mode==2)follow=true;
    if (exportAudio && !stopped)
        usbBytes("CHIBI:done\n", sizeof("CHIBI:done\n") - 1);
    else
        logText(stopped ? "CHIBI:stopped\n" : "CHIBI:done\n");
    head.reset();
    ready();
}

#include "waketest.hpp"
void command(const char *s) {
    if(!strcmp(s,"WAKE?")){
        auto &r=standbyMic;
        char line[276];
        snprintf(line,sizeof(line),"WAKE:mode=%d running=%d blocks=%u empty=%u worst_us=%u hits=%u restarts=%u peak=%u floor=%u room=%u checks=%u rescued=%u busy=%u check_ms=%u led_off=%u kd=%u queued=%u replayed=%u psram=%u\n",
          controls.mode,!!r.ring,unsigned(r.consumed),unsigned(r.starves),unsigned(r.worst),unsigned(r.hits),unsigned(r.restarts),unsigned(r.gate.peak),unsigned(r.gate.floor),unsigned(roomWeights!=nullptr),unsigned(r.review.submitted),unsigned(r.recovered),unsigned(!!r.review.done),unsigned(r.review.done?0:r.review.elapsed),unsigned(listeningLight.matches(0)),unsigned(studentWeights!=nullptr),unsigned(r.queued),unsigned(r.retried),
          unsigned(heap_caps_get_free_size(external)));
        logText(line);return;
    }
    if(standbyMic.ring)standbyMic.release();
    follow=false;
    usbPlaybackTest = !std::strncmp(s, "TEST", 4) || !std::strncmp(s, "CHIBIWAV", 8) || !std::strncmp(s, "KVERIFY ", 8) ||
                      !std::strcmp(s, "CHIBI") || !std::strncmp(s, "CHIBI ", 6) ||
                      !std::strncmp(s, "ASKSAY ", 7);
    struct ResetTestVolume {
        ~ResetTestVolume() { usbPlaybackTest = false; }
    } resetTestVolume;
    if (!std::strcmp(s,"K30") || !std::strcmp(s,"KREF")) { kome_select(s[1]=='R'); logText("KOME:ok\n"); }
    else if (!std::strcmp(s, "ID")) {
        logText(controls.mode==2?"CHAT_MODE:talk\n":controls.mode==1?"CHAT_MODE:wake\n":"CHAT_MODE:tap\n");
        logText(screen::headAvailable ? "HEAD_TOUCH:SI12T\n" : "HEAD_TOUCH:UNAVAILABLE\n");
        // CoreS3 AXP2101 DLDO1 powers the LCD backlight.
        uint8_t rail = 0;
        if (M5.In_I2C.readRegister(0x34, 0x90, &rail, 1, 100000))
            logText((rail & 0x80) ? "BACKLIGHT:on\n" : "BACKLIGHT:off\n");
        reportModelHash();
#ifdef K151_ASR12
        logText("STACKCHAN_OFFLINE:K151 CHIBI_ASR12_Q3 BPE_W8A8 CHIBI_" CHIBI_PROFILE "\n");
#else
        logText(useChibi?"STACKCHAN_OFFLINE:K151 CHIBI_ASR6 BPE_W8A8 CHIBI_" CHIBI_PROFILE "\n":"STACKCHAN_OFFLINE:K151 CHIBI_ASR6 BPE_W8A8 SANOTTS\n");
#endif
    } else if (!std::strcmp(s, "FRAME")) {
        // Export exactly the frame shown on the panel, with no camera access.
        logText("RGB:320:240\n");
        uint8_t row[320 * 3]{};
        for (int y = 0; y < 240; ++y) {
            if (!screen::sleeping) screen::canvas.readRectRGB(0, y, 320, 1, row);
            if (usb_serial_jtag_write_bytes(row, sizeof(row), pdMS_TO_TICKS(80)) != sizeof(row)) break;
        }
    }
    else if (!std::strcmp(s, "CHIBIKERNEL") || !std::strncmp(s, "CHIBIKERNEL ", 12)) {
        using chibi::Kernel;
        if (s[11]) {
            const char *k = s + 12;
            if (!std::strcmp(k, "block")) chibi::setKernel(Kernel::Block);
            else if (!std::strcmp(k, "mixed")) chibi::setKernel(Kernel::Mixed);
            else if (!std::strcmp(k, "full")) chibi::setKernel(Kernel::Full);
            else { logText("ERROR:KERNEL\n"); return; }
        }
        logText("CHIBI_KERNEL:"); logText(chibi::kernelName()); logText("\n");
    }
    else if (!std::strcmp(s, "CHIBISPLIT") || !std::strncmp(s, "CHIBISPLIT ", 11)) {
        if (distilledVoice) { logText("CHIBI_SPLIT:off (distilled)\n"); return; }
        if (s[10]) {
            if (!std::strcmp(s + 11, "off")) splitReplies = false;
            else if (!std::strcmp(s + 11, "on")) splitReplies = true;
            else { logText("ERROR:SPLIT\n"); return; }
        }
        logText(splitReplies ? "CHIBI_SPLIT:on\n" : "CHIBI_SPLIT:off\n");
    }
    // TESTSENT S|N delay_ms text   (-3 automatic, -2 whole, -1 immediate, >=0 deferred)
    else if (!std::strncmp(s, "TESTSENT ", 9)) {
        char *end = nullptr;
        if ((s[9] != 'S' && s[9] != 'N') || s[10] != ' ') { logText("ERROR:SENT\n"); return; }
        long delay = std::strtol(s + 11, &end, 10);
        if (end == s + 11 || *end != ' ' || !end[1] || delay < -3 || delay > 3000) {
            logText("ERROR:SENT\n"); return;
        }
        tryChibi(end + 1, true, false, nullptr, int(delay), s[9] == 'S' ? .93f : 1.f);
    }
    else if (!std::strncmp(s, "PREBUF ", 7)) {
        int frames=atoi(s+7);
        if (frames>=0 && frames<=30 && frames%10==0) student::streamFrames=frames;
        logText("PREBUF:done\n");
    }
    else if (!std::strncmp(s, "KVERIFY ", 8)) tryChibi(s+8,true,false,s+8,-1,.93f);
    else if (!std::strncmp(s, "CHIBIBENCH ", 11)) tryChibi(s + 11, true, true);
    else if (!std::strcmp(s, "CHIBIBENCH")) tryChibi(demoText, true, true);
    else if (!std::strncmp(s, "CHIBIWAV ", 9)) tryChibi(s + 9, true);
    else if (!std::strcmp(s, "CHIBIWAV")) tryChibi(demoText, true);
    else if (!std::strcmp(s, "CHIBI")) tryChibi(demoText);
    else if (!std::strncmp(s, "CHIBI ", 6)) tryChibi(s + 6);
    else if (!std::strcmp(s, "CHIBIMODE")) { useChibi=true; logText("VOICE:chibi\n"); }
    else if (!std::strcmp(s, "SANOMODE")) {
        if (enableSano) { useChibi=false; logText("VOICE:sano\n"); }
        else logText("ERROR:SANOTTS_DISABLED\n");
    }
    else if(!strncmp(s,"TESTOLD ",8))wakeReplay(atoi(s+8),false,false,1);
    else if(!strncmp(s,"TESTNOW ",8))wakeReplay(atoi(s+8),false,false,2);
    else if(!strncmp(s,"TESTSECOND ",11))wakeReplay(atoi(s+11),false,true);
    else if(!strncmp(s,"TESTCALL ",9))wakeReplay(atoi(s+9),true);
    else if(!strncmp(s,"TESTWAKE ",9))wakeReplay(atoi(s+9));
    else if(!strncmp(s,"WAKE_MODE ",10) && wakeWeights && strlen(s)==11 && s[10]>='0' && s[10]<='2'){
        controls.mode=s[10]-'0';logText("WAKE_MODE:ok\n");
    }
    else if (!std::strcmp(s, "CHAT")) listen();
    else if (!std::strcmp(s, "REC")) recordDiagnostic();
    else if (!std::strcmp(s, "VOICESETTINGS")) {
        if(screen::state==State::Settings) ready();
        else showSettings();
        logText(screen::state==State::Settings ? "VOICESETTINGS:on\n" : "VOICESETTINGS:off\n");
    }
    else if (!std::strcmp(s, "MEMRESET")) {
        lm_bridge_forget();
        logText("MEMRESET:ok\n");
    }
    else if (!std::strncmp(s, "MEMBENCH ", 9)) {
        char answer[512];
        lm_bridge_chat(s+9, answer, sizeof(answer), logText, nullptr);
    }
    else if (!std::strncmp(s, "LMBENCH ", 8)) {
        char answer[512];
        lm_bridge_reply_progress(s+8, answer, sizeof(answer), logText, nullptr);
    }
    else if (!std::strncmp(s, "ASKSAY ", 7)) replyTo(s + 7);
    else if (*s) logText("ERROR:COMMAND\n");
}
}

extern "C" void app_main() {
    auto usb = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usb.tx_buffer_size = 4096;usb.rx_buffer_size=4096;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb));
    auto cfg = M5.config();
    cfg.external_display_value = 0;
    cfg.pmic_button = false; // pollPowerButton is the sole consumer of latched key events.
    cfg.internal_imu = cfg.internal_rtc = false;
    M5.begin(cfg);
    M5.Speaker.end(); M5.Mic.end();
    auto mic = M5.Mic.config();
    mic.magnification = 8;
    // Drain I2S before the capture loop, display transfers and ASR.
    mic.task_priority = 8;
    mic.dma_buf_count = 12;
    M5.Mic.config(mic);
    controls.load();
    if(!loadWake()){controls.mode=0;logText("WAKE:bad_weights\n");}else logText("WAKE:ready\n");
    M5.Display.setBrightness(105);
    if (!screen::init()) { logText("ERROR:DISPLAY_ALLOC\n"); waitForPowerOff(); }
    screen::headAvailable = head.begin();
    neck.log = logText;
    setListeningLight(false);
    if (M5.Display.width() != 320 || M5.Display.height() != 240 || !esp_psram_is_initialized() || (enableSano && !speech_init())) {
        retry("INIT", "本体・モデルを確認してね");
        waitForPowerOff();
    }
    if (!lm_bridge_preload()) logText("LM:load_on_demand\n");
#ifdef K151_ENC_PREVIEW
    if (!asr6_warmup()) logText("ASR6:warmup_failed\n");
#endif
    if (!chibi::verifyWeights()) {
        logText("CHIBI:bad_weights\n");
        retry("CHIBI", "モデルを確認してね");
        waitForPowerOff();
    }

    logText(lm_flash_attach() ? "LM_EXT:ready\n" : "LM_EXT:base\n");
    M5.Power.getKeyState(); // Discard the press that powered the device on.
    neck.homeOnBoot([] {
        pollPowerButton();
        head.released(esp_timer_get_time());
        return head.pressed();
    });
    head.reset();
    ready();
    char line[512];
    size_t used = 0;
    bool overflow = false;
    bool touchArmed = false;
    for (;;) {
        pollPowerButton();
        M5.update();
        const auto touch = M5.Touch.getDetail();
        const bool faceTap = touch.wasClicked() && touchArmed;
        const bool headTap = head.released(esp_timer_get_time());
        if (head.pressed() || M5.Touch.getCount()) wakeForInput();
        const bool inSettings = screen::state == State::Settings;
        if(inSettings || faceTap || headTap || touch.wasHold()){
            if(standbyMic.ring)standbyMic.release();
            follow=false;
        }
        if (inSettings && (faceTap || headTap)) {
            if (headTap || (touch.y >= 193 && touch.y < 235 && touch.x >= 160 && touch.x < 320)) ready();
            else {
                if (!enableSano && wakeWeights && touch.y>=193 && touch.y<235 && touch.x<160)controls.nextMode();
                if (enableSano && touch.y >= 193 && touch.y < 235 && touch.x < 160) useChibi=!useChibi;
                if (touch.y >= 64 && touch.y < 106) controls.select(true, std::clamp(int(touch.x) * 3 / 320, 0, 2));
                if (touch.y >= 140 && touch.y < 182) controls.select(false, touch.x >= 160);
                showSettings();
            }
            touchArmed = false;
        } else if (!inSettings && touchArmed && touch.wasFlicked() &&
                   std::abs(touch.distanceX()) >= 48 &&
                   std::abs(touch.distanceX()) > std::abs(touch.distanceY())) {
            screen::toggleTranscript();
            touchArmed = false;
        } else if (!inSettings && touchArmed && touch.wasHold()) {
            showSettings();
            touchArmed = false;
        } else if (!inSettings && faceTap && touch.x >= 246 && touch.y < 42) {
            tryChibi(demoText);
            touchArmed = false;
        } else if (!inSettings && (faceTap || headTap)) {
            // Consume one gesture per turn. Require a fresh press after
            // playback, including when a head tap interrupted speech.
            listen();
            head.reset();
            touchArmed = false;
        } else if (!M5.Touch.getCount()) touchArmed = true;
        if(retryLightOffAt && esp_timer_get_time()>=retryLightOffAt)setListeningLight(0);
        if(controls.mode && screen::state!=State::Settings && !used && !head.pressed() && !M5.Touch.getCount()){
            if(follow){
                follow=false;
                if(standbyMic.ring)standbyMic.release();
                listen();head.reset();touchArmed=false;
            }else if(standbyMic.poll()){
                logText("WAKE:hit\n");wakeTurn();head.reset();touchArmed=false;
            }
        }
        if (screen::sleepIfIdle()) { lm_bridge_forget(); logText("DISPLAY:off\n"); }
        if(!standbyMic.review.done)screen::tick();
        char bytes[64];
        int n = usb_serial_jtag_read_bytes(bytes, sizeof(bytes), pdMS_TO_TICKS(standbyMic.ring?5:15));
        for (int i = 0; i < n; ++i) {
            if (bytes[i] == '\n') {
                line[used] = 0;
                if (!overflow) command(line);
                else logText("ERROR:LONG_COMMAND\n");
                used = 0; overflow = false; touchArmed = false; head.reset();
            } else if (bytes[i] != '\r') {
                if (used + 1 < sizeof(line)) line[used++] = bytes[i];
                else overflow = true;
            }
        }
    }
}
