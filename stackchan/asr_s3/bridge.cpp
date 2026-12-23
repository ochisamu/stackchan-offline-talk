// K151 experimental adapter. The only input path is local 16 kHz mono PCM.
#include "ralomi_bridge.h"
#include "reading.h"
#include "asr6_preview.h"
#include "src/s3_tile.h"
#include <climits>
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
// The ASR worker opens one recognizer per turn. Measure all calls, even
// when a resumed utterance cancels a decode or the cache is discarded.
int64_t turn_work_us = 0;
struct AsrWork {
    const int64_t start = esp_timer_get_time();
    ~AsrWork() { turn_work_us += esp_timer_get_time() - start; }
};
const uint8_t *payload;
#ifdef K151_ENC_PREVIEW
constexpr size_t bytes = K151_KD_BYTES;
constexpr uint32_t model_crc = K151_KD_CRC;
#else
constexpr size_t bytes = 5518544;
constexpr uint32_t model_crc = 0xf07466fb;
#endif
// Run once, before starting either ASR worker. Only adopt a fixed-width
// kernel after checking signed arithmetic and timing it on this chip.
static void selectDot(int width, AsrDot candidate, AsrDot &selected) {
    alignas(16) int8_t input[256], weights[4096];
    alignas(16) int32_t expected[64], actual[65];
    const int rows = sizeof(weights) / width;
    uint32_t seed = 0x4621u;
    auto sample = [&]() {
        seed = 1664525u*seed + 1013904223u;
        return int8_t(int(seed>>24)-128);
    };
    for (int i=0; i<width; ++i) input[i]=sample();
    for (int r=0; r<rows; ++r) {
        int sum=0;
        for (int i=0; i<width; ++i) {
            int8_t w=sample();
            weights[r*width+i]=w;
            sum+=input[i]*w;
        }
        expected[r]=sum;
    }
    bool ok=true;
    for (int n : {1,rows-1,rows}) {
        std::fill_n(actual,rows+1,0x12345678);
        candidate(input,weights,width,n,actual);
        if (actual[n]!=0x12345678 || std::memcmp(actual,expected,n*sizeof(int32_t))) ok=false;
    }
    auto measure = [&](AsrDot fn) {
        const auto start = esp_timer_get_time();
        for (int i=0; i<32; ++i) fn(input,weights,width,rows,actual);
        return int(esp_timer_get_time()-start);
    };
    int old_us=INT_MAX, new_us=INT_MAX;
    if (ok) {
        for (int i=0; i<3; ++i) {
            old_us=std::min(old_us,measure(chibi_dot8_tile));
            new_us=std::min(new_us,measure(candidate));
        }
        if (new_us<old_us) selected=candidate;
    }
    char line[128];
    std::snprintf(line,sizeof line,"ASR6_DOT: k=%d exact=%d ref_us=%d fixed_us=%d enabled=%d\n",
                  width,int(ok),ok?old_us:-1,ok?new_us:-1,int(selected==candidate));
    usb_serial_jtag_write_bytes(line,std::strlen(line),0);
}

bool mapModel() {
    static spi_flash_mmap_handle_t handle;
    if (payload) return true;
    const void *address = nullptr;
#ifdef K151_DEEP_ASR
    // Join otherwise unused 64 KiB pages without moving voice/SLM data.
    // Reserve 256 KiB at the start of testaudio for the lossless PCM16 fixture.
    constexpr size_t pages = (bytes + sizeof(OuterHeader) + 65535) / 65536;
    static_assert(pages <= 128);
    int physical[pages]; // boot task stack is internal RAM
    for (int i = 0; i < int(pages); ++i)
        physical[i] = i < 90 ? 0x41 + i : i < 112 ? 0xea + i - 90 :
                      i < 124 ? 0xa5 + i - 112 : i < 127 ? 0x3e + i - 124 : 0xe0;
    if (spi_flash_mmap_pages(physical, pages, SPI_FLASH_MMAP_DATA,
                             &address, &handle) != ESP_OK) return false;
#else
    if(spi_flash_mmap(0x410000, bytes + sizeof(OuterHeader), SPI_FLASH_MMAP_DATA,
                      &address, &handle) != ESP_OK) return false;
#endif
    auto *hdr = static_cast<const OuterHeader *>(address);
    auto *p = reinterpret_cast<const uint8_t *>(hdr + 1);
    if(hdr->magic != OUTER_MAGIC || hdr->flags || hdr->uncompressed_size != bytes ||
       hdr->compressed_size != bytes || hdr->payload_crc32 != model_crc ||
       esp_rom_crc32_le(0, p, bytes) != hdr->payload_crc32) {
        spi_flash_munmap(handle);
        return false;
    }
    // Check all nibble combinations and the exact lane order once.
    // Leave the scalar expansion enabled if the on-chip test fails.
    alignas(16) uint8_t packed[256], expanded[512];
    for (int i=0; i<256; ++i) packed[i]=uint8_t(i);
    asr_unpack(packed,expanded,16,nibble_mask);
    vector_unpack=true;
    for (int i=0; i<256; ++i) {
        const int base=(i/4)*8+(i%4);
        if (expanded[base]!=(i&15) || expanded[base+4]!=(i>>4)) {
            vector_unpack=false;
            break;
        }
    }
#ifdef K151_FULL_Q3
    // Compare two tiles to catch lane order and pointer advance errors.
    vector_unpack3=false;
    unpack_q3_tile(packed,reinterpret_cast<int8_t *>(expanded),256);
    asr_unpack3(packed,expanded+256,2,q3_masks);
    vector_unpack3=std::memcmp(expanded,expanded+256,256)==0;
    const char *info=vector_unpack3 ? "ASR12:Q3 SIMD OK\n" : "ASR12:Q3 scalar\n";
    usb_serial_jtag_write_bytes(info,std::strlen(info),0);
#endif
    selectDot(64,asr_dot64,s3_dot64);
    selectDot(256,asr_dot256,s3_dot256);
    payload = p;
    return true;
}
}
bool asr6_warmup() { return mapModel(); }
bool ralomi_open() {
    if(active) return true;
    if(!mapModel()) return false;
    try {
        ModelBuffer buf;
        buf.data = const_cast<uint8_t*>(payload);
        buf.size = bytes;
        set_num_threads(2);
        turn_work_us = 0;
        active.reset(new Recognizer(std::move(buf), 0, true));
        return true;
    } catch (...) { return false; }
}
void asr6_drop_preview() {
    if (active) active->discard_preview();
}
void asr6_preview(const float *pcm, int samples, bool (*keep)(void *), void *ctx) {
    if (!active || !pcm || samples<=0 || !keep || !keep(ctx)) return;
    // Leave room for the recording and the unmodified final pass.
    const bool teacher = active->config().encoder_layers==12 || (active->paired_model() && samples>40000);
    if (heap_caps_get_free_size(MALLOC_CAP_SPIRAM)<(teacher ? 512u : 1536u)*1024) return;
    AsrWork work;
    if (active->chunk_model() && !teacher) {
        // Finish the current chunk if VAD fires halfway through it. The final
        // pass can reuse the completed state, or discard it on a PCM change.
        try { active->preview_encoder(pcm, samples); }
        catch (...) { active->discard_preview(); }
        return;
    }
    active->continue_decode=keep;
    active->decode_context=ctx;
    try {
        if (teacher) active->preview_teacher(pcm,samples);
        else active->preview(pcm,samples);
    }
    catch (const Cancelled &) { /* Final audio is ready. Keep completed tiles. */ }
    catch (...) { active->discard_preview(); }
    active->continue_decode=nullptr;
    active->decode_context=nullptr;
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
        // Release speculative buffers first if a long turn has consumed the
        // memory needed for the full mel matrix and the subsampling scratch.
        // A matched teacher prefix releases its PCM guard before decoding.
        const bool teacher = active->config().encoder_layers==12 || (active->paired_model() && samples>40000);
        if (heap_caps_get_free_size(MALLOC_CAP_SPIRAM)<(teacher ? 640u : 1280u)*1024)
            active->discard_preview();
        mem_reset_peak();
        AsrWork work;
        RecognizeOptions opts;
        opts.streaming_enc = active->chunk_model();
        Result result;
        try {
            result = active->recognize(pcm, samples, &t, opts);
        } catch (const std::bad_alloc &) {
            // A fragmented heap can have enough free bytes but no large
            // contiguous block. Retry the original full pass without caches.
            if (!teacher || (keep && !keep(ctx))) throw;
            active->discard_preview();
            result = active->recognize(pcm, samples, &t, opts);
        }
        const int64_t elapsed = esp_timer_get_time() - work.start;
        const int64_t total=elapsed+turn_work_us;
        char metric[220];
        if (active->config().encoder_layers==12) {
            std::snprintf(metric,sizeof metric,"ASR12: q3_simd=%d frames=%d shared=%d\n",
#ifdef K151_FULL_Q3
                          int(vector_unpack3),
#else
                          0,
#endif
                          result.frames,t.shared_frames);
            usb_serial_jtag_write_bytes(metric,std::strlen(metric),0);
        } else if (opts.streaming_enc) {
            std::snprintf(metric,sizeof metric,"CHUNK: size=%d reused=%d frames=%d full=%d shared=%d loss=%.4f\n",
                          active->config().stream_chunk,t.encoded_prefix,result.frames,t.full_context,t.shared_frames,double(t.frame_loss));
            usb_serial_jtag_write_bytes(metric,std::strlen(metric),0);
        }
        std::snprintf(metric,sizeof metric,"STREAM: hits=%d rows=%d preview_ms=%.0f final_ms=%lld final_rtf=%.3f\n",
                      t.reused_rows,t.preview_rows,turn_work_us/1000.,elapsed/1000,double(elapsed)*.016/samples);
        usb_serial_jtag_write_bytes(metric,std::strlen(metric),0);
        std::snprintf(metric,sizeof metric,
            "ASR6: mel=%.0f sub=%.0f enc=%.0f ctc=%.0f total_ms=%lld input_ms=%d rtf=%.3f min_psram=%u min_internal=%u\n",
            t.fbank_ms,t.subsample_ms,t.encoder_ms,t.ctc_ms,total/1000,samples/16,
            double(total)*.016/samples,(unsigned)mem_min_free_psram(),(unsigned)mem_min_free_internal());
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
