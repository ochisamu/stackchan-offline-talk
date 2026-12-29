// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include "ctc.h"
// K151: use the kana head alone, without the text decoder.
#include "encoder.h"
#include "fbank.h"
#include "nn_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace chibi_asr {

using namespace detail;

namespace {

std::vector<std::string> split_tab(const std::string &line) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t pos = line.find('\t', start);
        if (pos == std::string::npos) {
            out.push_back(line.substr(start));
            break;
        }
        out.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

}  // namespace

Recognizer::Recognizer(ModelBuffer &&model_buf, size_t staging_bytes, bool low_memory)
    : buf_(std::move(model_buf)), full_staging_bytes_(staging_bytes), low_mem_(low_memory) {
    chibi_asr::set_low_memory(low_memory);
    parse_model();
    init_fbank_tables();
    // During live capture the ASR worker opens before endpoint detection.
    if (cfg_.d == 64*cfg_.heads && cfg_.rope_base == 10000.f) (void)k151_rotary();
    if (!low_mem_ && full_staging_bytes_ > 0) {
        staging_ = static_cast<int8_t *>(alloc_internal_only(full_staging_bytes_));
        staging_bytes_ = staging_ ? full_staging_bytes_ : 0;
    }
}

Recognizer::~Recognizer() {
    if (staging_) free_aligned(staging_);
}

void Recognizer::set_low_memory(bool en) {
    low_mem_ = en;
    chibi_asr::set_low_memory(en);
    if (en) {
        if (staging_) { free_aligned(staging_); staging_ = nullptr; }
        staging_bytes_ = 0;
    } else if (!staging_ && full_staging_bytes_ > 0) {
        staging_ = static_cast<int8_t *>(alloc_internal_only(full_staging_bytes_));
        staging_bytes_ = staging_ ? full_staging_bytes_ : 0;
    }
}

void Recognizer::parse_config(const char *data, size_t len) {
    std::istringstream iss(std::string(data, len));
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto cols = split_tab(line);
        if (cols.size() < 2) continue;
        const std::string &k = cols[0];
        if (k == "name") cfg_.name = cols[1];
        else if (k == "version") cfg_.version = cols[1];
        else if (k == "sample_rate") cfg_.sample_rate = std::stoi(cols[1]);
        else if (k == "n_fft") cfg_.n_fft = std::stoi(cols[1]);
        else if (k == "hop") cfg_.hop = std::stoi(cols[1]);
        else if (k == "window") cfg_.window = std::stoi(cols[1]);
        else if (k == "n_mels") cfg_.n_mels = std::stoi(cols[1]);
        else if (k == "f_min") cfg_.f_min = std::stof(cols[1]);
        else if (k == "f_max") cfg_.f_max = std::stof(cols[1]);
        else if (k == "log_floor") cfg_.log_floor = std::stof(cols[1]);
        else if (k == "d") cfg_.d = std::stoi(cols[1]);
        else if (k == "heads") cfg_.heads = std::stoi(cols[1]);
        else if (k == "ff") cfg_.ff = std::stoi(cols[1]);
        else if (k == "kernel") cfg_.kernel = std::stoi(cols[1]);
        else if (k == "subsample_channels") cfg_.subsample_channels = std::stoi(cols[1]);
        else if (k == "encoder_layers") cfg_.encoder_layers = std::stoi(cols[1]);
#if defined(K151_DEEP_ASR) || !defined(ESP_PLATFORM)
        else if (k == "full_layers") cfg_.full_layers = std::stoi(cols[1]);
#endif
        else if (k == "decoder_layers") cfg_.decoder_layers = std::stoi(cols[1]);
        else if (k == "rope_base") cfg_.rope_base = std::stof(cols[1]);
        else if (k == "norm_eps") cfg_.norm_eps = std::stof(cols[1]);
        else if (k == "stream_chunk") cfg_.stream_chunk = std::stoi(cols[1]);
        else if (k == "stream_left") cfg_.stream_left = std::stoi(cols[1]);
        else if (k == "pad") cfg_.pad = std::stof(cols[1]);
        else if (k == "beam") cfg_.beam = std::stoi(cols[1]);
        else if (k == "length_ratio") cfg_.length_ratio = std::stof(cols[1]);
        else if (k == "min_length") cfg_.min_length = std::stoi(cols[1]);
        else if (k == "ctc_beam") cfg_.ctc_beam = std::stoi(cols[1]);
        else if (k == "ctc_top") cfg_.ctc_top = std::stoi(cols[1]);
        else if (k == "blank_skip") cfg_.blank_skip = std::stof(cols[1]);
        else if (k == "w_ctc") cfg_.w_ctc = std::stof(cols[1]);
        else if (k == "b_len") cfg_.b_len = std::stof(cols[1]);
        else if (k == "unaligned_ctc") cfg_.unaligned_ctc = std::stof(cols[1]);
        else if (k == "unknown") cfg_.unknown = cols[1];
        else if (k == "kana_tokens") cfg_.kana_tokens.assign(cols.begin() + 1, cols.end());
        else if (k == "text_tokens") cfg_.text_tokens.assign(cols.begin() + 1, cols.end());
    }
    cfg_.text_shown.clear();
    cfg_.text_shown.reserve(cfg_.text_tokens.size());
    for (size_t i = 0; i < cfg_.text_tokens.size(); i++) {
        if (i == 0) cfg_.text_shown.push_back("");
        else if (i == 1) cfg_.text_shown.push_back(cfg_.unknown);
        else cfg_.text_shown.push_back(cfg_.text_tokens[i]);
    }
}

void Recognizer::parse_model() {
    if (!buf_.data || buf_.size < sizeof(InnerHeader))
        throw std::runtime_error("model buffer too small");
    const auto *hdr = reinterpret_cast<const InnerHeader *>(buf_.data);
    if (hdr->magic != INNER_MAGIC || hdr->version != FORMAT_VERSION)
        throw std::runtime_error("invalid CHAS inner header");
    if (hdr->total_size > buf_.size)
        throw std::runtime_error("CHAS total_size exceeds buffer");

    parse_config(reinterpret_cast<const char *>(buf_.data + hdr->config_offset), hdr->config_size);

    if (cfg_.subsample_channels != 128 || cfg_.n_mels != 80 || cfg_.d != 256 || cfg_.heads != 4)
        throw std::runtime_error("unsupported K151 model shape");
    if (hdr->toc_offset > hdr->total_size ||
        hdr->num_tensors > (hdr->total_size-hdr->toc_offset)/sizeof(TensorRecord))
        throw std::runtime_error("invalid tensor directory");
    const auto *toc = reinterpret_cast<const TensorRecord *>(buf_.data + hdr->toc_offset);
    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        const auto &r = toc[i];
        const auto len=strnlen(r.name,sizeof r.name);
        if (len==sizeof r.name) throw std::runtime_error("invalid tensor name");
        const std::string_view name(r.name,len);
        TensorView tv;
        tv.dtype = r.dtype;
#ifdef K151_FULL_Q3
        // Only encoder matrices have these two widths in the 12-layer image.
        // Share the row-affine Q4 math after expanding the three-bit tile.
        if (r.dtype == DTYPE_Q3_PACKED) {
            if ((r.cols_pad != 256 && r.cols_pad != 1024) || r.reserved != r.cols_pad ||
                r.rows_pad % 16 || r.data_offset % 16 || r.data_offset > hdr->total_size ||
                r.rows_pad > (hdr->total_size-r.data_offset)/(r.cols_pad*3/8))
                throw std::runtime_error("invalid Q3 matrix");
            tv.dtype = DTYPE_Q4_PACKED;
        } else if (r.dtype == DTYPE_Q4_PACKED && r.cols_pad != 1152 && r.cols_pad != 2432) {
            throw std::runtime_error("expected Q4 frontend");
        }
#else
        if (r.dtype == DTYPE_Q3_PACKED) throw std::runtime_error("build with K151_FULL_Q3");
#endif
        tv.rows = (int)r.rows;
        tv.cols = (int)r.cols;
        tv.rows_pad = (int)r.rows_pad;
        tv.cols_pad = (int)r.cols_pad;
        tv.group_size = (int)r.reserved;
        tv.data = buf_.data + r.data_offset;
        tv.scale = r.scale_offset ? reinterpret_cast<const float *>(buf_.data + r.scale_offset) : nullptr;

        if (r.dtype == DTYPE_Q4_PACKED &&
            (r.cols_pad == 0 || r.cols_pad > 2432 || r.cols_pad % 32 || r.data_offset % 16))
            throw std::runtime_error("unsupported K151 Q4 row shape");
        if (tv.dtype == DTYPE_Q4_PACKED && name.find(".down.weight") != std::string_view::npos)
            tv.row_sum = tv.scale + 2*tv.rows_pad;
        if (name.substr(0,5)=="full.")
            full_.emplace(name.substr(5), tv);
        else tensors_.emplace(name, tv);
    }
    if (paired_model()) {
        // distill/share.py interns identical tensors. Reject a pair with different
        // front ends instead of silently feeding student data to the teacher.
        for (const auto &entry : tensors_) {
            if (entry.first.compare(0,10,"subsample.") != 0 &&
                entry.first.compare(0,6,"fbank.") != 0) continue;
            const auto &a=entry.second, &b=full_.at(entry.first);
            if (a.data!=b.data || a.scale!=b.scale || a.dtype!=b.dtype ||
                a.rows!=b.rows || a.cols!=b.cols || a.group_size!=b.group_size ||
                a.cols_pad!=b.cols_pad || a.rows_pad!=b.rows_pad)
                throw std::runtime_error("incompatible ASR front ends");
        }
    }
}

void Recognizer::init_fbank_tables() {
    build_hann_window(cfg_.window, hann_win_);
    build_mel_filters(cfg_, mel_fb_);
}

const TensorView &Recognizer::tensor(const std::string &name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor: " + name);
    return it->second;
}

bool Recognizer::has_tensor(const std::string &name) const {
    return tensors_.find(name) != tensors_.end();
}

int Recognizer::encoder_frames(int n_samples) const {
    if (n_samples < cfg_.window) return 0;
    int m = (n_samples - cfg_.window) / cfg_.hop + 1;
    int t1 = (m >= 3) ? ((m - 3) / 2 + 1) : 0;
    return (t1 >= 3) ? ((t1 - 3) / 2 + 1) : 0;
}

std::string Recognizer::decode_kana(const std::vector<int> &tokens) const {
    std::string out;
    for (int c : tokens) {
        if (c >= 0 && c < (int)cfg_.kana_tokens.size()) out += cfg_.kana_tokens[c];
    }
    return out;
}

std::string Recognizer::decode_text(const std::vector<int> &tokens) const {
    std::string out;
    for (int c : tokens) {
        if (c >= 0 && c < (int)cfg_.text_shown.size()) out += cfg_.text_shown[c];
    }
    return out;
}

std::vector<float> Recognizer::debug_log_mel(const float *samples, int n_samples, int *out_T) const {
    int T_mel = (n_samples >= cfg_.window) ? ((n_samples - cfg_.window) / cfg_.hop + 1) : 0;
    if (out_T) *out_T = T_mel;
    if (T_mel <= 0) return {};
    std::vector<float> mel((size_t)T_mel * cfg_.n_mels);
    compute_log_mel(samples, n_samples, 0, cfg_, hann_win_.data(), mel_fb_,
                    tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
    return mel;
}

std::vector<float> Recognizer::debug_encode(const float *samples, int n_samples, int *out_T, int chunk, int left) {
    int T_enc = encoder_frames(n_samples);
    if (out_T) *out_T = T_enc;
    if (T_enc <= 0) return {};
    int T_mel = (n_samples - cfg_.window) / cfg_.hop + 1;
    AlignedBuf<float> mel((size_t)T_mel * cfg_.n_mels);
    compute_log_mel(samples, n_samples, 0, cfg_, hann_win_.data(), mel_fb_,
                    tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
    std::vector<float> x((size_t)T_enc * cfg_.d);
    run_subsample_tiled(*this, mel.data(), T_mel, x.data());
    run_conformer_encoder(*this, x.data(), T_enc, chunk, left);
    return x;
}

void Recognizer::discard_preview() {
    teacher_.reset();
    preview_.reset();
    stream_cache_.reset();
}

// Commit only complete chunks whose last 7-row convolution window is
// available. No virtual right padding is allowed until the real endpoint.
void Recognizer::preview_encoder(const float *samples, int n_samples) {
    if (!chunk_model() || !samples || n_samples <= 0) return;
    teacher_.reset();
    const int pad = int(std::lround(cfg_.pad*cfg_.sample_rate));
    const int chunk = cfg_.stream_chunk;
    const int available = encoder_frames(n_samples+pad);
    const int end = available/chunk*chunk;
    if (end <= 0 || end > EncoderStreamCache::capacity) return;
    const int64_t start = now_us();
    auto state = std::move(stream_cache_); // any exception invalidates partial history
    if (!state) state = std::make_unique<EncoderStreamCache>(cfg_);
    if (!state->retain(samples,n_samples,cfg_)) {
        state->checkpoint = state->front.count = state->prepared = state->total_frames = state->pcm_count = 0;
        for (auto &layer : state->layers) layer.kv_len = layer.conv_len = 0;
    }
    const int first = state->total_frames;
    // Between chunks, use an idle capture interval for a whole tile of
    // the next convolution. Each output depends on only seven mel rows.
    // Do this at most once per chunk to avoid reloading weights on every wake.
    int target = end;
    if (paired_model() && first==end && state->prepared==first && available-end>=8)
        target = std::min({available, end+16, EncoderStreamCache::capacity});
    const int start_frame = state->prepared;
    if (start_frame < target) {
        const int rows = target*4+3;
        const int required = (rows-1)*cfg_.hop+cfg_.window-pad;
        if (required < 0 || required > n_samples || size_t(required) > state->pcm.size()) return;
        AlignedBuf<float> mel(size_t(rows)*cfg_.n_mels);
        compute_log_mel(samples,n_samples,pad,cfg_,hann_win_.data(),mel_fb_,
                        tensor("fbank.mean").f32(),tensor("fbank.std").f32(),mel.data(),start_frame*4,rows);
        float *out = state->encoded.data()+start_frame*cfg_.d;
        run_subsample_tiled(*this,mel.data()+start_frame*4*cfg_.n_mels,rows-start_frame*4,out);
        if (paired_model()) {
            auto &front=state->front;
            if (!front.data.data()) front.data.reset(EncoderStreamCache::capacity*cfg_.d);
            std::memcpy(front.data.data()+size_t(start_frame)*cfg_.d,out,
                        size_t(target-start_frame)*cfg_.d*sizeof(float));
            front.count=target;
        }
        std::memcpy(state->pcm.data(),samples,required*sizeof(float));
        state->pcm_count = required;
        state->prepared = target;
    }
    if (first < end) {
        state->checkpoint = first;
        if (first) for (auto &layer : state->layers) {
            auto *h = layer.conv_hist.data();
            const int stride = (cfg_.kernel-1)*cfg_.d;
            std::memcpy(h+stride,h,stride*sizeof(float));
        }
        run_conformer_encoder(*this,state->encoded.data()+first*cfg_.d,end-first,chunk,0,state.get());
    }
    state->elapsed += now_us()-start;
    stream_cache_ = std::move(state);
}

void Recognizer::preview(const float *samples, int n_samples) {
    if (!samples || n_samples<=0 || n_samples>2400*(cfg_.sample_rate/1000) ||
        (preview_ && preview_->full())) return;
    const int pad=int(std::lround(cfg_.pad*cfg_.sample_rate));
    const int64_t started=now_us();
    if (!preview_) preview_=std::make_unique<ConvCache>();
    // No right padding yet. Only publish whole 7-mel-row windows.
    const int total=n_samples+pad;
    if (total<cfg_.window) return;
    const int frames=(total-cfg_.window)/cfg_.hop+1;
    struct Account {
        ConvCache &state;
        int64_t begin;
        ~Account() { state.elapsed+=now_us()-begin; }
    } account{*preview_,started};
    const int first=std::max(0,preview_->next*4);
    if (frames<first+7) return;
    AlignedBuf<float> mel((size_t)frames*cfg_.n_mels);
    compute_log_mel(samples,n_samples,pad,cfg_,hann_win_.data(),mel_fb_,
                    tensor("fbank.mean").f32(),tensor("fbank.std").f32(),mel.data(),first,frames);
    run_subsample_tiled(*this,mel.data(),frames,nullptr,preview_.get());
}

Result Recognizer::recognize_i16(const int16_t *pcm, int n_samples, Timings *timings, const RecognizeOptions &opt) {
    AlignedBuf<float> f((size_t)std::max(1, n_samples));
    constexpr float INV_32768 = 1.0f / 32768.0f;
    for (int i = 0; i < n_samples; i++) f[i] = (float)pcm[i] * INV_32768;
    return recognize(f.data(), n_samples, timings, opt);
}

// The last partial chunk can be omitted only when it is entirely room
// tone. Require a quiet pre-roll as a reference, keep 160 ms after the last
// louder frame, and never cut more than 160 ms. The teacher gets all PCM.
[[maybe_unused]] static int fast_samples(const float *x,int n,int extra) {
    constexpr int frame=320, guard=8;
    if (!x || n%frame || n<50*frame || extra<1 || extra>4) return n;
    auto energy=[&](int index) {
        float sum=0;
        for (int j=0;j<frame;++j) {
            float v=x[index*frame+j];
            sum+=v*v;
        }
        return sum;
    };
    float floor=0;
    for (int i=0;i<16;++i) floor+=energy(i);
    floor/=16;
    if (floor>frame*.005f*.005f) return n;
    const float ceiling=std::min(frame*.005f*.005f,3.24f*floor);
    for (int i=1;i<=guard+2*extra;++i)
        if (energy(n/frame-i)>ceiling) return n;
    return n-2*extra*frame;
}

// The single ASR worker owns both tensor directories. Unwind to the
// student on cancellation, failed allocation, and successful return.
struct Recognizer::TeacherScope {
    Recognizer &rec;
    int layers;
    explicit TeacherScope(Recognizer &r) : rec(r), layers(r.cfg_.encoder_layers) {
        if (!rec.paired_model()) return;
        rec.tensors_.swap(rec.full_);
        rec.cfg_.encoder_layers = rec.cfg_.full_layers;
    }
    ~TeacherScope() {
        if (!rec.paired_model()) return;
        rec.tensors_.swap(rec.full_);
        rec.cfg_.encoder_layers = layers;
    }
};

// Extra zeros only. Never trim microphone samples. A changed left pad
// changes the mel origin, so invalidate the entire speculative prefix.
static int context_pad(const Config &cfg, int n) {
#ifdef K151_FULL_Q3
    (void)n;
    return cfg.sample_rate*14/100;
#else
    (void)n;
    return int(std::lround(cfg.pad*cfg.sample_rate));
#endif
}

void Recognizer::preview_teacher(const float *samples, int n) {
#ifdef K151_FULL_Q3
    if (!samples || n <= 0) return;
#else
    if (!paired_model() || !samples || n <= cfg_.sample_rate*5/2) return;
#endif
    stream_cache_.reset();
    const int pad = context_pad(cfg_,n);
    const int end = std::min(TeacherPrefix::capacity,encoder_frames(n+pad));
    if (!teacher_) teacher_ = std::make_unique<TeacherPrefix>(cfg_);
    auto &state = *teacher_;
    if (state.pad_samples != pad) {
        state.pad_samples=pad;
        state.front.count=state.samples=0;
    }
    auto &front = state.front;
    state.retain(samples,n,cfg_);
    if (end <= front.count) return;

    TeacherScope scope(*this);
    constexpr int tile = 16;
    // Complete 7-mel windows only. Commit one tile at a time so an
    // endpoint can interrupt a long catch-up without losing earlier tiles.
    while (front.count < end) {
        check_cancel();
        const int start = front.count, count = std::min(tile,end-start);
        const int rows = count*4+3;
        const int offset = start*4*cfg_.hop;
        const int required = offset + (rows-1)*cfg_.hop + cfg_.window - pad;
        if (required<=0 || required>n || size_t(required)>state.pcm.size()) return;
        AlignedBuf<float> mel(size_t(rows)*cfg_.n_mels);
        const int skip = std::max(0,offset-pad);
        compute_log_mel(samples+skip,n-skip,pad-offset+skip,cfg_,hann_win_.data(),mel_fb_,
                        tensor("fbank.mean").f32(),tensor("fbank.std").f32(),mel.data(),0,rows);
        auto *out = front.data.data()+size_t(start)*cfg_.d;
        run_subsample_tiled(*this,mel.data(),rows,out);
        conformer_ff(*this,"blocks.0.ff1",out,out,count,0.5f);
        preview_attention(*this,front,count);
        std::memcpy(state.pcm.data()+state.samples,samples+state.samples,
                    size_t(required-state.samples)*sizeof(float));
        state.samples = required;
        front.count += count;
    }
}

Result Recognizer::recognize(const float *samples, int n_samples, Timings *timings, const RecognizeOptions &opt) {
#ifdef K151_FULL_Q3
    // Reuse only complete rows preceding global self-attention. The exact
    // PCM prefix must still match after endpoint detection and gain changes.
    FrontendRows prepared;
    if (teacher_ && samples && teacher_->pad_samples==context_pad(cfg_,n_samples) &&
        teacher_->retain(samples,n_samples,cfg_))
        prepared=std::move(teacher_->front);
    discard_preview();
    return decode_once(samples,n_samples,timings,opt,&prepared);
#else
    if (!paired_model() || !opt.streaming_enc)
        return decode_once(samples,n_samples,timings,opt);
    if (!chunk_model()) throw std::runtime_error("paired model requires a streaming student");
    const bool long_turn = n_samples > cfg_.sample_rate*5/2;
    Timings fast;
    FrontendRows front;
    int matched_samples = 0;
    Result draft;
    bool verify_tail = false;
    ShortScores scores;
    if (!long_turn) {
        teacher_.reset();
        const int pad = int(std::lround(cfg_.pad*cfg_.sample_rate));
        const int extra = encoder_frames(n_samples+pad)%cfg_.stream_chunk;
        draft = decode_once(samples,fast_samples(samples,n_samples,extra),&fast,opt,&front,&scores);
        // Accept the fast result only when the geometric mean of the
        // peak CTC probabilities reaches 90 percent.
        if (!scores.review && !draft.kana.empty() && !fast.review_keyword && fast.frame_loss <= 0.10536052f) {
            if (!fast.tail_candidate) {
                if (timings) *timings = fast;
                return draft;
            }
            verify_tail = true;
        }
    } else if (teacher_ && samples && teacher_->retain(samples,n_samples,cfg_)) {
        matched_samples = teacher_->samples;
        front = std::move(teacher_->front);
    } else if (stream_cache_) {
        fast.preview_ms = stream_cache_->elapsed / 1000.;
        if (samples && stream_cache_->retain(samples,n_samples,cfg_))
            front=std::move(stream_cache_->front);
    }
    discard_preview();
    TeacherScope scope(*this);
    RecognizeOptions full_opt = opt;
    full_opt.streaming_enc = false;
    Timings slow;
#ifdef ASR6_TEST_ENCODER
    if (opt.independent_frontend) front = {};
#endif
    Result result;
    try {
        result=decode_once(samples,n_samples,&slow,full_opt,&front,
                           long_turn || verify_tail || fast.review_keyword ? nullptr : &scores);
    } catch (const Cancelled &) {
        // A pause can start a provisional decode. If speech resumes,
        // rebuild the PCM guard from the still-borrowed matching input.
        // Keep the large guard out of memory during full attention.
        if (matched_samples && front.after_ff1) {
            auto state = std::make_unique<TeacherPrefix>();
            state->pcm.reset(TeacherPrefix::capacity*4*cfg_.hop);
            std::memcpy(state->pcm.data(),samples,size_t(matched_samples)*sizeof(float));
            state->samples = matched_samples;
            state->front = std::move(front);
            teacher_ = std::move(state);
        }
        throw;
    }
    if (verify_tail) {
        // Only promote the actual teacher transcript when both models
        // heard the same prefix and the same extra kana. A weak alternate
        // must not replace a confident word with an unrelated guess.
        const auto extension = draft.kana + cfg_.kana_tokens.at(fast.tail_candidate);
        if (result.kana.compare(0,extension.size(),extension) != 0)
            result.kana = std::move(draft.kana);
    }
    slow.full_context = long_turn ? 1 : 2;
    slow.preview_ms=fast.preview_ms;
    slow.frame_loss=fast.frame_loss;
    slow.encoded_prefix=fast.encoded_prefix;
    slow.fbank_ms+=fast.fbank_ms;
    slow.subsample_ms+=fast.subsample_ms;
    slow.encoder_ms+=fast.encoder_ms;
    slow.ctc_ms+=fast.ctc_ms;
    if (timings) *timings=slow;
    return result;
#endif
}

Result Recognizer::decode_once(const float *samples, int n_samples, Timings *timings, const RecognizeOptions &opt,
                               FrontendRows *shared, ShortScores *scores) {
    struct CancelScope {
        const std::atomic<bool> *&slot;
        ~CancelScope() { slot = nullptr; }
    } cancel_scope{keep_going_};
    keep_going_ = opt.keep_going;
    auto cache=std::move(preview_);
    auto stream=std::move(stream_cache_);
    Result res;
    Timings local_t;
    Timings &tm = timings ? *timings : local_t;
    tm = Timings{};

    // VAD normally rejects this. Direct diagnostic clips can bypass VAD,
    // and the kana head can otherwise hallucinate long runs of vowels.
    int onset = 0;
    while (onset < n_samples && std::abs(samples[onset]) <= 1.f / 32768.f) ++onset;
    if (onset >= n_samples) return res;

    // Chunked students use the actual VAD tail and only virtual left padding.
    const int pad_n = context_pad(cfg_,n_samples);
    // For short nine-layer reviews keep 240 ms of virtual right silence.
    // This saves four encoder frames; never discard any captured samples.
#if defined(K151_DEEP_ASR) || !defined(ESP_PLATFORM)
    const int right = opt.streaming_enc && chunk_model() ? 0 :
        (cfg_.encoder_layers == 9 && n_samples <= 57600 ? std::max(0,pad_n-2560) : pad_n);
#else
    const int right = opt.streaming_enc && chunk_model() ? 0 : pad_n;
#endif
    const int total_n = n_samples + pad_n + right;
    const int T_enc = encoder_frames(total_n);
    if (T_enc <= 0) return res;
    res.frames = T_enc;

    int first = 0;
    if (stream) {
        tm.preview_ms = stream->elapsed/1000.0;
        if (opt.streaming_enc && T_enc <= EncoderStreamCache::capacity &&
            stream->total_frames <= stream->prepared && stream->retain(samples,n_samples,cfg_) &&
            stream->prepared <= T_enc) {
            first = stream->total_frames;
            tm.encoded_prefix = first;
        } else stream.reset();
    }
    // Student rows are valid through the last *complete* 7-mel window,
    // even when the teacher includes more PCM or virtual right padding.
    // Only its front end can resume there: attention needs the entire turn.
    const bool teacher = shared && !opt.streaming_enc;
    const int prepared = teacher ? shared->count : (stream ? stream->prepared : 0);
    if (prepared > T_enc) throw std::runtime_error("invalid ASR feature prefix");
    if (teacher) tm.shared_frames=prepared;
    const int ff1_prefix = teacher && shared->after_ff1 ? prepared : 0;
    // 1. Log-Mel
    int64_t t0 = now_us();
    const int T_mel = (total_n - cfg_.window) / cfg_.hop + 1;
    AlignedBuf<float> mel;
    if (prepared < T_enc) {
        mel.reset((size_t)T_mel * cfg_.n_mels);
        compute_log_mel(samples, n_samples, pad_n, cfg_, hann_win_.data(), mel_fb_,
                        tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data(),prepared*4,T_mel);
    }
    int64_t t1 = now_us();
    tm.fbank_ms = (t1 - t0) / 1000.0;

    // 2. Subsample (tiled)
    AlignedBuf<float> enc_out(size_t(T_enc)*cfg_.d);
    if (prepared) {
        const float *prefix = teacher ? shared->data.data() : stream->encoded.data();
        std::memcpy(enc_out.data(),prefix,size_t(prepared)*cfg_.d*sizeof(float));
    }
    if (teacher && !ff1_prefix) *shared = {};
    if (prepared < T_enc)
        run_subsample_tiled(*this, mel.data()+prepared*4*cfg_.n_mels, T_mel-prepared*4,
                            enc_out.data()+prepared*cfg_.d,cache.get());
    if (cache) {
        tm.preview_rows=(cache->next-cache->start)*ConvCache::bins;
        tm.reused_rows=cache->reused;
        tm.preview_ms=cache->elapsed/1000.0;
        cache.reset();
    }
    mel.reset(0);  // free mel immediately
    if (shared && !teacher) {
        if (stream) *shared=std::move(stream->front);
        if (!shared->data.data()) shared->data.reset(size_t(T_enc)*cfg_.d);
        if (first < T_enc)
            std::memcpy(shared->data.data()+size_t(first)*cfg_.d,
                        enc_out.data()+size_t(first)*cfg_.d,size_t(T_enc-first)*cfg_.d*sizeof(float));
        shared->count=T_enc;
    }
    int64_t t2 = now_us();
    tm.subsample_ms = (t2 - t1) / 1000.0;

    // 3. Conformer encoder
    int chunk = opt.streaming_enc ? cfg_.stream_chunk : 0;
    int left = opt.streaming_enc ? cfg_.stream_left : 0;
    if (first < T_enc) run_conformer_encoder(*this, enc_out.data()+first*cfg_.d, T_enc-first, chunk, left, stream.get(), ff1_prefix ? shared : nullptr);
    stream.reset();
    int64_t t3 = now_us();
    tm.encoder_ms = (t3 - t2) / 1000.0;

    // 4. K151 kana CTC
    // Only bias short conversational turns. Measure real input before model padding.
    const bool short_clip = n_samples <= 5 * cfg_.sample_rate / 2;  // 2.5 seconds
#ifdef ASR6_TEST_ENCODER
    // The host smoke test compares both passes if the student defers.
    extern void check_encoder_output(const float *, size_t);
    check_encoder_output(enc_out.data(),size_t(T_enc)*cfg_.d);
#endif
    auto kana_toks = run_kana_ctc(*this, enc_out.data(), T_enc, short_clip,
                                  paired_model() && opt.streaming_enc ? &tm : nullptr, scores);
    res.kana = decode_kana(kana_toks);

    tm.ctc_ms = (now_us()-t3) / 1000.0;
    return res;
}
} // namespace chibi_asr
