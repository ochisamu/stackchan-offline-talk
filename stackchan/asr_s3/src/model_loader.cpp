// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"

#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef ESP_PLATFORM
#include <esp_log.h>
// S3 reads uncompressed model bytes directly from flash.
#else
#include <fstream>
#include <zlib.h>
#endif

namespace chibi_asr {

uint32_t crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

ModelBuffer::~ModelBuffer() {
#ifndef ESP_PLATFORM
    if (data) free_aligned(data);
#endif
}

ModelBuffer &ModelBuffer::operator=(ModelBuffer &&o) noexcept {
    if (this != &o) {
#ifndef ESP_PLATFORM
        if (data) free_aligned(data);
#endif
        data = o.data;
        size = o.size;
        o.data = nullptr;
        o.size = 0;
    }
    return *this;
}

#ifndef ESP_PLATFORM

ModelBuffer load_model_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open model.bin: " + path);
    OuterHeader hdr{};
    f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!f || hdr.magic != OUTER_MAGIC) throw std::runtime_error("invalid model.bin outer header: " + path);

    std::vector<uint8_t> comp(hdr.compressed_size);
    f.read(reinterpret_cast<char *>(comp.data()), comp.size());
    if (!f) throw std::runtime_error("failed reading model.bin payload: " + path);

    ModelBuffer out;
    out.size = hdr.uncompressed_size;
    out.data = static_cast<uint8_t *>(alloc_aligned(out.size, false));
    if (!out.data) throw std::bad_alloc();

    if (hdr.flags & FLAG_ZLIB) {
        uLongf dst_len = hdr.uncompressed_size;
        int rc = uncompress(out.data, &dst_len, comp.data(), comp.size());
        if (rc != Z_OK || dst_len != hdr.uncompressed_size)
            throw std::runtime_error("zlib decompress failed (rc=" + std::to_string(rc) + ")");
    } else {
        if (hdr.compressed_size != hdr.uncompressed_size)
            throw std::runtime_error("uncompressed model.bin size mismatch");
        std::memcpy(out.data, comp.data(), out.size);
    }

    uint32_t crc = crc32_ieee(out.data, out.size);
    if (crc != hdr.payload_crc32)
        throw std::runtime_error("model.bin CRC32 mismatch");
    return out;
}

#endif
} // namespace chibi_asr
