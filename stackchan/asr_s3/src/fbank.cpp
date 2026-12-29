// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "fbank.h"
#include "chibi_asr/fast_math.h"
#include "chibi_asr/kernels.h"
#include "matmul_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace chibi_asr {
namespace detail {

namespace {
constexpr double PI = 3.14159265358979323846;

// In-place radix-2 DIT FFT (N = 512, complex interleaved [re, im])
struct Fft512Plan {
    int bitrev[512];
    float tw_re[512];
    float tw_im[512];

    Fft512Plan() {
        for (int i = 0; i < 512; i++) {
            int r = 0, x = i;
            for (int b = 0; b < 9; b++) { r = (r << 1) | (x & 1); x >>= 1; }
            bitrev[i] = r;
        }
        int off = 0;
        for (int len = 1; len < 512; len <<= 1) {
            for (int k = 0; k < len; k++) {
                double ang = -PI * (double)k / (double)len;
                tw_re[off + k] = (float)std::cos(ang);
                tw_im[off + k] = (float)std::sin(ang);
            }
            off += len;
        }
    }
};

const Fft512Plan &fft512_plan() {
    static const Fft512Plan plan;
    return plan;
}

void rfft512_power(const float *in, int len, float *power_out) {
    const auto &p = fft512_plan();
    alignas(16) float re[512];
    alignas(16) float im[512];
    // Fold the two real-input butterfly stages into bit-reversal.
    // Keep the plan's actual cos(-pi/2), including its tiny residual.
    for (int i=0; i<512; i+=4) {
        const int j=p.bitrev[i];
        const float a=j<len ? in[j] : 0.f;
        const float b=j+256<len ? in[j+256] : 0.f;
        const float c=j+128<len ? in[j+128] : 0.f;
        const float d=j+384<len ? in[j+384] : 0.f;
        const float x=a+b, y=a-b, z=c+d;
        const float tr=(c-d)*p.tw_re[2], ti=(c-d)*p.tw_im[2];
        re[i]=x+z; re[i+1]=y+tr; re[i+2]=x-z; re[i+3]=y-tr;
        im[i]=im[i+2]=0.f; im[i+1]=ti; im[i+3]=-ti;
    }
    int tw_off = 3;
    for (int half = 4; half < 512; half <<= 1) {
        int step = half << 1;
        const float *wr = p.tw_re + tw_off;
        const float *wi = p.tw_im + tw_off;
        for (int i = 0; i < 512; i += step) {
            for (int k = 0; k < half; k++) {
                float br = re[i + half + k], bi = im[i + half + k];
                float tr = br * wr[k] - bi * wi[k];
                float ti = br * wi[k] + bi * wr[k];
                float ar = re[i + k], ai = im[i + k];
                re[i + k]        = ar + tr;
                im[i + k]        = ai + ti;
                re[i + half + k] = ar - tr;
                im[i + half + k] = ai - ti;
            }
        }
        tw_off += half;
    }
    for (int k = 0; k <= 256; k++) {
        power_out[k] = re[k] * re[k] + im[k] * im[k];
    }
}

}  // namespace

void build_hann_window(int window, std::vector<float> &out) {
    out.resize(window);
    // Construct the shared plan during model open, before the two workers.
    (void)fft512_plan();
    // Matches torch.hann_window(window, periodic=True)
    for (int i = 0; i < window; i++) {
        out[i] = (float)(0.5 - 0.5 * std::cos(2.0 * PI * (double)i / (double)window));
    }
}

void build_mel_filters(const Config &cfg, MelFilters &out) {
    const int n_bins = cfg.n_fft / 2 + 1;
    const int n_mels = cfg.n_mels;
    out.bands.resize(n_mels);
    out.coefficients.clear();
    out.coefficients.reserve(2*n_bins);

    auto hz_to_mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
    auto mel_to_hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };

    double m_min = hz_to_mel(cfg.f_min);
    double m_max = hz_to_mel(cfg.f_max);
    std::vector<double> pts(n_mels + 2);
    for (int i = 0; i < n_mels + 2; i++) {
        pts[i] = mel_to_hz(m_min + (m_max - m_min) * (double)i / (double)(n_mels + 1));
    }

    // A frequency bin contributes to at most two triangular filters.
    // Keep the original double-precision coefficient formula and bin order.
    std::vector<double> freq(n_bins);
    for (int k=0; k<n_bins; ++k)
        freq[k]=((double)cfg.sample_rate*0.5)*(double)k/(double)(n_bins-1);
    int first=0;
    for (int m=0; m<n_mels; ++m) {
        const double lo=pts[m], mid=pts[m+1], hi=pts[m+2];
        while (first<n_bins && freq[first]<=lo) ++first;
        auto &band=out.bands[m];
        band={first, int(out.coefficients.size()), 0};
        for (int k=first; k<n_bins && freq[k]<hi; ++k) {
            const double f=freq[k];
            out.coefficients.push_back((float)std::min((f-lo)/(mid-lo),(hi-f)/(hi-mid)));
            ++band.count;
        }
    }
}

int compute_log_mel(const float *samples, int n_samples, int pad, const Config &cfg,
                    const float *hann_win, const MelFilters &mel_fb,
                    const float *mean, const float *std_dev,
                    float *out, int first_frame, int end_frame) {
    const int padded = n_samples + 2 * pad;
    if (padded < cfg.window) return 0;
    const int T = (padded - cfg.window) / cfg.hop + 1;
    const int n_mels = cfg.n_mels;
    const float log_floor = cfg.log_floor;
    float inv_std[128];
    for (int m = 0; m < n_mels; m++) {
        inv_std[m] = 1.0f / std_dev[m];
    }

    // K151: virtual padding. Avoid a second copy of the complete utterance
    // and reuse the exact normalized floor for all fully silent pad frames.
    float floor_frame[128];
    for (int m = 0; m < n_mels; ++m)
        floor_frame[m] = (fast_logf(log_floor) - mean[m]) * inv_std[m];
    if (first_frame<0) return 0;
    const int count=(end_frame<0 ? T : std::min(T,end_frame))-first_frame;
    if (count<=0) return 0;
    parallel_for_chunks(count, balanced_chunk(count, 16), [&](int t0, int t1) {
        t0+=first_frame;
        t1+=first_frame;
        alignas(16) float windowed[512];
        alignas(16) float power[260];
        for (int t = t0; t < t1; t++) {
            float *dst = out + (size_t)t * n_mels;
            const int start = t * cfg.hop - pad;
            if (start + cfg.window <= 0 || start >= n_samples) {
                std::memcpy(dst, floor_frame, n_mels * sizeof(float));
                continue;
            }
            const int first = std::max(0, -start);
            const int last = std::min(cfg.window, n_samples - start);
            std::fill(windowed, windowed + first, 0.f);
            for (int i = first; i < last; ++i) windowed[i] = samples[start+i] * hann_win[i];
            std::fill(windowed + last, windowed + cfg.window, 0.f);
            rfft512_power(windowed, cfg.window, power);
            for (int m = 0; m < n_mels; m++) {
                const auto &band = mel_fb.bands[m];
                const float *fb = mel_fb.coefficients.data()+band.offset;
                float acc = 0.0f;
                for (int k=0; k<band.count; ++k) acc += power[band.first+k]*fb[k];
                dst[m] = (fast_logf(acc + log_floor) - mean[m]) * inv_std[m];
            }
        }
    });

    return T;
}

}  // namespace detail
}  // namespace chibi_asr

// Reuse the ASR FFT plan. No ASR weights are needed in standby.
extern "C" void wakeSpectrum(const float *in,float *power){
    chibi_asr::detail::rfft512_power(in,320,power);
}
