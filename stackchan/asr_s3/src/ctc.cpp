// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// SPDX-License-Identifier: Apache-2.0
// K151 kana head based on @nnn112358's Chibi-ASR_for_M5CoreP4X.
// Use a bounded prefix beam on the intermediate kana CTC output.
#include "ctc.h"
#include "nn_ops.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>

namespace chibi_asr::detail {
namespace {
constexpr int beam = 5, choices = 5, max_frames = 320;
#include "kana_prior.inc"
static_assert(std::size(kana_offsets) == 88 && kana_offsets[87] == std::size(kana_keys));

struct Path {
    uint8_t ids[max_frames];
    int length;
    float blank, voiced;
    float score() const { return blank + voiced; }
};
struct Candidate {
    int from, token;
    float blank, voiced;
    float score() const { return blank + voiced; }
};
// Model IDs 1 and 86 are boundary and question markers, not kana.
bool is_kana(int id) { return id > 1 && id < 86; }

bool known_triple(int a, int b, int tok) {
    return std::binary_search(kana_keys + kana_offsets[a], kana_keys + kana_offsets[a+1],
                              uint16_t((b << 8) | tok));
}

#include "keywords.inc"

// Each classifier sees all four quarters of the utterance. Use a single
// 256-float row on the stack, shared across time bins. The decoder still
// decides the first kana and handles all low-confidence or longer phrases.
template<size_t N, size_t K>
bool matches(const Path &best, const uint8_t (&tokens)[N], const int8_t (&weights)[K],
             float scale, float threshold, const float *enc, int frames) {
    static_assert(K == 4*256);
    if (!best.length || best.ids[0] != tokens[0] || best.length > N+1) return false;
    // Do not turn a longer, already recognized phrase into its prefix.
    if (best.length >= N && !std::memcmp(best.ids, tokens, N)) return false;
    float dot = 0.f, norm = 0.f;
    alignas(16) float row[256];
    for (int bin=0; bin<4; ++bin) {
        int begin = (frames*bin+3)/4, end = (frames*(bin+1)+3)/4;
        std::memcpy(row, enc+256*begin, sizeof(row));
        for (int t=begin+1; t<end; ++t)
            for (int i=0; i<256; ++i) row[i] += enc[256*t+i];
        const float inv = 1.f/(end-begin);
        for (int i=0; i<256; ++i) {
            float v = row[i]*inv;
            norm += v*v;
            dot += v*weights[256*bin+i];
        }
    }
    return norm > 0.f && dot*scale > threshold*std::sqrt(norm);
}

// A missing kana (often a short closure) can still have a very confident
// CTC path. Ask the full encoder for a second opinion, never insert a token.
template<size_t N>
bool one_missing(const Path &path, const uint8_t (&word)[N]) {
    if (path.length != int(N)-1) return false;
    int i=0;
    for (uint8_t token : word)
        if (i<path.length && token==path.ids[i]) ++i;
    return i==path.length;
}

bool is_extension(const Path &base, const Path &next, int tok) {
    return next.length == base.length+1 && next.ids[base.length] == tok &&
           !std::memcmp(base.ids,next.ids,base.length);
}
} // namespace

std::vector<int> run_kana_ctc(const Recognizer &rec, const float *enc_out, int T, bool short_clip, Timings *gate) {
    const auto &hw = rec.tensor("head.weight");
    const int V = hw.rows;
    if (V!=87 || T<=0 || T>max_frames) return {};
    AlignedBuf<float> logits((size_t)T*V);
    linear_f32(enc_out,T,hw,rec.tensor("head.bias").f32(),logits.data(),rec.staging(),rec.staging_bytes());
#if defined(ASR6_TRAIN_TRACE) && !defined(ESP_PLATFORM)
    // Optional host export for tools/train_asr6_keywords.py.
    static FILE *trace=std::fopen("asr6-traces.bin","wb");
    if (!trace || std::fwrite(&T,sizeof(T),1,trace)!=1 ||
        std::fwrite(logits.data(),sizeof(float),T*V,trace)!=size_t(T*V) ||
        std::fwrite(enc_out,sizeof(float),T*256,trace)!=size_t(T*256)) std::abort();
#endif
    int first=T, end=0;
    Path paths[2][beam]{};
    int active=1, bank=0;
    paths[0][0].blank=1.f;
    for (int t=0;t<T;++t) {
        float *row=logits.data()+t*V;
        row[0]-=.25f;
        int top[choices]{};
        for (int k=1;k<V;k++) {
            if (top[choices-1] && row[k]<=row[top[choices-1]]) continue;
            int j=choices;
            while(j && (!top[j-1] || row[k]>row[top[j-1]])) {
                if(j<choices) top[j]=top[j-1];
                --j;
            }
            if(j<choices) top[j]=k;
        }
        if (short_clip) {
            // Find the first and last acoustic frames near a kana peak.
            // Blank was lowered by 0.25 above. Ignore both punctuation IDs.
            for (int j=0; j<choices; ++j) {
                if (!is_kana(top[j])) continue;
                if (row[top[j]] >= row[0]-5.f) {
                    first=std::min(first,t);
                    end=t+1;
                }
                break;
            }
        }
        const float high=std::max(row[0],row[top[0]]);
        if (gate) {
            // Negative log posterior of the best symbol, including blank.
            // The sum of terms below exp(-16) is bounded by 87*exp(-16).
            float mass = 0.f;
            for (int k=0; k<V; ++k) {
                float delta = row[k]-high;
                if (delta >= -16.f) mass += expf(delta);
            }
            gate->frame_loss += logf(mass)/T;
        }
        const auto prob=[&](int k){ return expf((row[k]-high)*(1.f/1.9f)); };
        Path *cur=paths[bank],*next=paths[1-bank];
        const float blank=prob(0);
        float pr[choices];
        for(int j=0;j<choices;j++) pr[j]=prob(top[j]);
        if(blank>.999f && pr[0]<.0001f) {
            for(int i=0;i<active;i++){ cur[i].blank=cur[i].score(); cur[i].voiced=0; }
            continue;
        }
        Candidate candidates[beam*(1+choices)];
        int n=active;
        for(int i=0;i<active;i++) {
            auto &p=cur[i];
            float stay=p.length ? p.voiced*prob(p.ids[p.length-1]) : 0.f;
            candidates[i]={i,0,p.score()*blank,stay};
        }
        for(int i=0;i<active;i++) {
            auto &p=cur[i];
            int a=0, b=0;
            if (short_clip) {
                for (int k=p.length-1; k>=0; --k) {
                    const int id=p.ids[k];
                    if (!is_kana(id)) continue;
                    if (b) { a=id; break; }
                    b=id;
                }
            }
            int last=p.length ? p.ids[p.length-1] : 0;
            for(int j=0;j<choices && pr[j]>.00005f;j++) {
                const int tok=top[j];
                float mass=(last==tok ? p.blank : p.score()) * pr[j];
                if(mass<=0) continue;
                // Apply exp(0.25) only on new kana, never on CTC stays or blanks.
                if (short_clip && is_kana(tok) && known_triple(a,b,tok)) mass*=1.2840254f;
                // Distinct extensions can only collide with an existing prefix.
                int k=0;
                while(k<active && !is_extension(p,cur[k],tok)) ++k;
                if(k<active) candidates[k].voiced+=mass;
                else candidates[n++]={i,tok,0,mass};
            }
        }
        active=std::min(beam,n);
        std::partial_sort(candidates,candidates+active,candidates+n,
                          [](auto &a,auto &b){return a.score()>b.score();});
        const float norm=candidates[0].score();
        if(!(norm>0)) return {};
        for(int i=0;i<active;i++) {
            auto &dst=next[i];
            const auto &c=candidates[i];
            const auto &src=cur[c.from];
            dst.length=src.length;
            std::memcpy(dst.ids,src.ids,src.length);
            if(c.token) dst.ids[dst.length++]=uint8_t(c.token);
            dst.blank=c.blank/norm;
            dst.voiced=c.voiced/norm;
        }
        bank=1-bank;
    }
    auto &best=paths[bank][0];
    const int span=end-first;
    if (span>=6 && span<=32 && rec.config().d==256) {
        const float *speech=enc_out+first*256;
        if (matches(best,morning_tokens,morning_weights,morning_scale,0.38f,speech,span))
            return {std::begin(morning_tokens),std::end(morning_tokens)};
        if (matches(best,name_tokens,name_weights,name_scale,0.48f,speech,span))
            return {std::begin(name_tokens),std::end(name_tokens)};
    }
    if (gate) {
        gate->review_keyword = one_missing(best,morning_tokens) || one_missing(best,name_tokens);
        // Silence can dominate the mean confidence even when the last
        // mora is undecided. Keep the strongest one-kana extension for
        // a check against the full-context model, never append it here.
        for (int i=1; best.length>=2 && i<active; ++i) {
            const auto &alt=paths[bank][i];
            if (alt.score() < .80f*best.score()) break;
            if (alt.length != best.length+1) continue;
            const int tok=alt.ids[best.length];
            if (is_kana(tok) && is_extension(best,alt,tok)) {
                gate->tail_candidate=tok;
                break;
            }
        }
    }
    return std::vector<int>(best.ids,best.ids+best.length);
}
} // namespace chibi_asr::detail
