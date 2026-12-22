// K151 experimental adapter. The only input path is local 16 kHz mono PCM.
#include "ralomi_bridge.h"
#include "reading.h"
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include "esp_rom_crc.h"
#include "spi_flash_mmap.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "driver/usb_serial_jtag.h"
#include <memory>
#include <cstring>
#include <cstdio>

namespace {
using namespace chibi_asr;
std::unique_ptr<Recognizer> active;
const uint8_t *payload;
constexpr size_t bytes = 5518544;
bool mapModel() {
    static spi_flash_mmap_handle_t handle;
    if (payload) return true;
    const void *address = nullptr;
    if(spi_flash_mmap(0x410000, bytes + sizeof(OuterHeader), SPI_FLASH_MMAP_DATA,
                      &address, &handle) != ESP_OK) return false;
    auto *hdr = static_cast<const OuterHeader *>(address);
    auto *p = reinterpret_cast<const uint8_t *>(hdr + 1);
    if(hdr->magic != OUTER_MAGIC || hdr->flags || hdr->uncompressed_size != bytes ||
       hdr->compressed_size != bytes || hdr->payload_crc32 != 0xf07466fb ||
       esp_rom_crc32_le(0, p, bytes) != hdr->payload_crc32) {
        spi_flash_munmap(handle);
        return false;
    }
    payload = p;
    return true;
}
}
bool ralomi_open() {
    if(active) return true;
    if(!mapModel()) return false;
    try {
        ModelBuffer buf;
        buf.data = const_cast<uint8_t*>(payload);
        buf.size = bytes;
        set_num_threads(2);
        active.reset(new Recognizer(std::move(buf), 0, true));
        return true;
    } catch (...) { return false; }
}
void ralomi_close() { active.reset(); }
bool ralomi_decode_open(const float *pcm, int samples, char *out, size_t cap,
                        bool (*keep)(void *), void *ctx) {
    if(!active || !pcm || !out || !cap || samples <= 0 || samples > 16000*11 ||
       (keep && !keep(ctx))) return false;
    out[0]=0;
    try {
        Timings t;
        active->continue_decode=keep;
        active->decode_context=ctx;
        mem_reset_peak();
        auto start = esp_timer_get_time();
        auto result = active->recognize(pcm, samples, &t);
        const int64_t elapsed = esp_timer_get_time() - start;
        char metric[200];
        std::snprintf(metric,sizeof metric,
            "ASR6: mel=%.0f sub=%.0f enc=%.0f ctc=%.0f total_ms=%lld input_ms=%d rtf=%.3f min_psram=%u min_internal=%u\n",
            t.fbank_ms,t.subsample_ms,t.encoder_ms,t.ctc_ms,elapsed/1000,samples/16,
            double(elapsed)*.016/samples,(unsigned)mem_min_free_psram(),(unsigned)mem_min_free_internal());
        usb_serial_jtag_write_bytes(metric,std::strlen(metric),0);
        if(keep && !keep(ctx)) return false;
        return to_hiragana(result.kana,out,cap);
    } catch (...) {return false;}
}
bool ralomi_transcribe_progress(const float *p, int n, char *s, size_t cap, void (*progress)()) {
    if(progress) progress();
    bool ok=ralomi_open() && ralomi_decode_open(p,n,s,cap,nullptr,nullptr);
    ralomi_close();
    return ok;
}
