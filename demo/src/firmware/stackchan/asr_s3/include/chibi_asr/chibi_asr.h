// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/model_format.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#endif
#include <utility>
#include <vector>

namespace chibi_asr {

constexpr int SAMPLE_RATE = 16000;

struct ModelBuffer {
    uint8_t *data = nullptr;
    size_t size = 0;

    ModelBuffer() = default;
    ~ModelBuffer();
    ModelBuffer(const ModelBuffer &) = delete;
    ModelBuffer &operator=(const ModelBuffer &) = delete;
    ModelBuffer(ModelBuffer &&o) noexcept : data(o.data), size(o.size) {
        o.data = nullptr;
        o.size = 0;
    }
    ModelBuffer &operator=(ModelBuffer &&o) noexcept;
};

ModelBuffer load_model_file(const std::string &path);
#ifdef ESP_PLATFORM
ModelBuffer load_model_partition(const char *label = "model");
#endif

struct Config {
    std::string name;
    std::string version;
    // audio
    int sample_rate = 16000;
    int n_fft = 512;
    int hop = 160;
    int window = 400;
    int n_mels = 80;
    float f_min = 20.0f;
    float f_max = 8000.0f;
    float log_floor = 1e-6f;
    // network
    int d = 256;
    int heads = 4;
    int ff = 1024;
    int kernel = 15;
    int subsample_channels = 128;
    int encoder_layers = 12;
    int full_layers = 6; // Full-context depth of a paired K151 model
    int decoder_layers = 6;
    float rope_base = 10000.0f;
    float norm_eps = 1e-5f;
    // stream
    int stream_chunk = 16;
    int stream_left = 4;
    // decoding
    float pad = 0.5f;
    int beam = 4;
    float length_ratio = 0.4f;
    int min_length = 10;
    int ctc_beam = 8;
    int ctc_top = 8;
    float blank_skip = 0.999f;
    float w_ctc = 0.7f;
    float b_len = -0.5f;
    float unaligned_ctc = -1e9f;
    // vocab
    std::string unknown = "□";
    std::vector<std::string> kana_tokens;
    std::vector<std::string> text_tokens;
    std::vector<std::string> text_shown;
};

struct Candidate {
    std::vector<int> tokens;
    std::string text;
    float decoder = 0.0f;
    float ctc = 0.0f;
    std::string sources;
};

struct Timings {
    int encoded_prefix = 0;
    int shared_frames = 0;
    int full_context = 0; // 1: long turn, 2: uncertain student
    float frame_loss = 0.f;
    bool review_keyword = false;
    int tail_candidate = 0; // competing final kana in the student CTC beam
    int preview_rows = 0, reused_rows = 0;
    double preview_ms = 0.0;
    double fbank_ms = 0.0;
    double subsample_ms = 0.0;
    double encoder_ms = 0.0;
    double ctc_ms = 0.0;
    double decoder_ms = 0.0;
    double rescore_ms = 0.0;

    double total_ms() const {
        return preview_ms + fbank_ms + subsample_ms + encoder_ms + ctc_ms + decoder_ms + rescore_ms;
    }
};

struct Result {
    std::string kana;
    std::string ctc;
    std::string text;
    std::vector<std::pair<std::string, float>> beams;
    std::vector<std::pair<std::string, float>> prefix;
    std::vector<Candidate> candidates;
    int frames = 0;
};

struct Streamed {
    std::string kana;
    std::string ctc;
    int frames = 0;
};

struct RecognizeOptions {
#ifdef ASR6_TEST_ENCODER
    bool independent_frontend = false; // full reference for streaming equivalence tests
#endif
    bool ctc_only = false;       // true: デコーダ省略（FAST モード）
    bool streaming_enc = false;  // true: stream_chunk/stream_left マスク適用
    // When set, recognize throws Cancelled at its next encoder layer or decoder step once this reads false
    const std::atomic<bool> *keep_going = nullptr;
};

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("recognition cancelled") {}
};

struct StreamState;
struct StreamStateDeleter {
    void operator()(StreamState *p) const;
};
using StreamPtr = std::unique_ptr<StreamState, StreamStateDeleter>;

namespace detail {
// The tensor directory is cold during the kernels. Keep internal RAM
// contiguous for shared activation batches, including when two models
// are mapped. Names are views into the immutable, owned CHAS image.
#ifdef ESP_PLATFORM
template<class T>
struct DirectoryAllocator {
    using value_type = T;
    using is_always_equal = std::true_type;
    DirectoryAllocator() = default;
    template<class U> DirectoryAllocator(const DirectoryAllocator<U> &) {}
    T *allocate(size_t n) {
        if (n > SIZE_MAX/sizeof(T)) throw std::bad_alloc();
        auto *p = heap_caps_malloc(n*sizeof(T),MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
        if (!p) throw std::bad_alloc();
        return static_cast<T *>(p);
    }
    void deallocate(T *p, size_t) noexcept { heap_caps_free(p); }
    bool operator==(const DirectoryAllocator &) const { return true; }
    bool operator!=(const DirectoryAllocator &) const { return false; }
};
using Directory = std::unordered_map<std::string_view, TensorView, std::hash<std::string_view>,
    std::equal_to<std::string_view>, DirectoryAllocator<std::pair<const std::string_view,TensorView>>>;
#else
using Directory = std::unordered_map<std::string_view, TensorView>;
#endif
struct ConvCache;
struct EncoderStreamCache;
struct TeacherPrefix;
struct FrontendRows;
struct ShortScores;
struct MelFilters {
    struct Band { int first, offset, count; };
    std::vector<Band> bands;
    std::vector<float> coefficients;
};
}

class Recognizer {
public:
    explicit Recognizer(ModelBuffer &&model_buf, size_t staging_bytes = 64 * 1024, bool low_memory = false);
    ~Recognizer();

    Recognizer(const Recognizer &) = delete;
    Recognizer &operator=(const Recognizer &) = delete;

    const Config &config() const { return cfg_; }
    size_t model_bytes() const { return buf_.size; }
    const uint8_t *model_data() const { return buf_.data; }
    size_t staging_bytes() const { return staging_bytes_; }
    void set_low_memory(bool en);
    bool is_low_memory() const { return low_mem_; }

    int encoder_frames(int n_samples) const;
    // Feed successive prefixes on the same task as recognize().
    void preview(const float *samples, int n_samples);
    void discard_preview();
    // Paired full-context encoder: only the rows before attention can commit.
    void preview_teacher(const float *samples, int n_samples);
    void preview_encoder(const float *samples, int n_samples);
    bool paired_model() const { return !full_.empty(); }
    bool chunk_model() const { return cfg_.stream_left == 0 && cfg_.stream_chunk > 0; }
    std::string decode_kana(const std::vector<int> &tokens) const;
    std::string decode_text(const std::vector<int> &tokens) const;

    // フル認識 (recognize): 前後 pad 秒の無音付加 -> Encoder -> Kana/Display CTC -> Decoder Beam -> 結合リスコア
    Result recognize(const float *samples, int n_samples, Timings *timings = nullptr,
                     const RecognizeOptions &opt = RecognizeOptions{});
    Result recognize_i16(const int16_t *pcm, int n_samples, Timings *timings = nullptr,
                         const RecognizeOptions &opt = RecognizeOptions{});

    // 一括ストリーミング模擬 (PyTorch rec.stream(samples) と同一出力)
    Streamed stream(const float *samples, int n_samples, Timings *timings = nullptr);

    // 増分リアルタイムストリーミング (0.64s チャンク単位で順次入力)
    StreamPtr stream_create() const;
    bool stream_push_i16(StreamState &st, const int16_t *pcm, int n_samples, Streamed *out = nullptr,
                         Timings *timings = nullptr);
    bool stream_flush(StreamState &st, Streamed *out = nullptr, Timings *timings = nullptr);

    // ステージ別デバッグ API (Stage 1 検証用)
    std::vector<float> debug_log_mel(const float *samples, int n_samples, int *out_T) const;
    std::vector<float> debug_encode(const float *samples, int n_samples, int *out_T, int chunk = 0, int left = 0);

    const TensorView &tensor(const std::string &name) const;
    bool has_tensor(const std::string &name) const;
    int8_t *staging() const { return staging_; }
    bool (*continue_decode)(void *) = nullptr;
    void *decode_context = nullptr;
    void check_cancel() const {
        if (continue_decode && !continue_decode(decode_context)) throw Cancelled();
        if (keep_going_ && !keep_going_->load(std::memory_order_relaxed)) throw Cancelled();
    }

private:
    const std::atomic<bool> *keep_going_ = nullptr;
    std::unique_ptr<detail::ConvCache> preview_;
    std::unique_ptr<detail::EncoderStreamCache> stream_cache_;
    struct TeacherScope;
    std::unique_ptr<detail::TeacherPrefix> teacher_;
    ModelBuffer buf_;
    Config cfg_;
    detail::Directory tensors_;
    detail::Directory full_;
    Result decode_once(const float *, int, Timings *, const RecognizeOptions &,
                       detail::FrontendRows *shared = nullptr, detail::ShortScores *scores = nullptr);
    std::vector<float> row_sums_storage_;
    int8_t *staging_ = nullptr;
    size_t staging_bytes_ = 0;
    size_t full_staging_bytes_ = 0;
    bool low_mem_ = false;

    // Fbank 前計算テーブル
    std::vector<float> hann_win_;
    detail::MelFilters mel_fb_;

    void parse_model();
    void parse_config(const char *data, size_t len);
    void init_fbank_tables();
};

}  // namespace chibi_asr
