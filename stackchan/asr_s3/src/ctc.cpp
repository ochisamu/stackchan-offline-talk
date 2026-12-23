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
    // Normalized history is separate from the acoustic IDs used by CTC.
    uint8_t previous=0, last=0;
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

// Multiplication by an odd number is bijective modulo 2^28. The bucket
// supplies 12 bits, so a 16-bit comparison tests the entire context.
template<size_t N>
inline bool context_contains(const uint16_t (&offsets)[4097], const uint16_t (&keys)[N],
                             uint32_t key) {
    const uint32_t hash = key * 0x9e3779b9u;
    const int bucket = (hash >> 16) & 4095;
    const int end = offsets[bucket+1];
    for (int i=offsets[bucket]; i<end; ++i)
        if (keys[i] == uint16_t(hash)) return true;
    return false;
}
inline bool known_context(uint32_t key) {
    return context_contains(kana_four_offsets, kana_four_keys, key);
}

#include "long_prior.inc"
static_assert(std::size(long_offsets)==87*87+1 && long_offsets[87*87]==std::size(long_entries));

// Use only acoustic candidates. Normalize long vowels for lookup, but
// leave the output IDs untouched. Lookup scores in 1/40 log units.
inline int normalized_kana(int b, int tok) {
    if (tok==82) return 11;
    if (tok==5 || tok==7 || tok==85)
        return long_vowels[3*b+(tok==5 ? 0 : tok==7 ? 1 : 2)];
    return tok;
}
constexpr int room_min_frames=170;
inline float long_weight(int a, int b, int tok, const float *gain) {
    const int c=normalized_kana(b,tok);
    int row=87*a+b;
    int lo=long_offsets[row], hi=long_offsets[row+1];
    while (lo<hi) {
        int mid=(lo+hi)/2;
        int entry=long_entries[mid];
        if ((entry>>8)==c) return gain[entry&255];
        if ((entry>>8)<c) lo=mid+1;
        else hi=mid;
    }
    return gain[26+std::clamp(long_base[b*87+c]+long_backoff[row],-26,26)];
}

#ifndef K151_DEEP_ASR
#include "head_delta.inc"
static_assert(std::size(delta_scales)==71 && std::size(delta_packed)==71*128);

namespace room {
#include "room_delta.inc"
static_assert(std::size(delta_scales)==71 && std::size(delta_packed)==71*128);
}

// Fold signed 4-bit adjustments into a temporary FP32 head after the
// encoder releases its workspace. The mapped base is shared with the
// student. Never change it in place, including on an interrupted turn.
void expand_long_head(const float *base, float *out, int frames) {
    // Keep the clean projection on conversational turns. Select just one
    // set of weights before expanding the head, with no second inference.
    const float *scales = frames >= room_min_frames ? room::delta_scales : delta_scales;
    const uint8_t *packed = frames >= room_min_frames ? room::delta_packed : delta_packed;
    parallel_for_chunks(87, 6, [&](int begin, int end) {
        for (int row=begin; row<end; ++row) {
            const float *src=base+row*256;
            float *dst=out+row*256;
            // Preserve blank, vowels, small tsu, wo and punctuation.
            if (row<12 || row==36 || row==82 || row>=85) {
                std::memcpy(dst,src,256*sizeof(float));
                continue;
            }
            const int i=row-12-(row>36)-(row>82);
            float levels[16];
            for (int j=0;j<16;++j) levels[j]=scales[i]*(j-7);
            for (int k=0;k<128;++k) {
                const int pair=packed[i*128+k];
                dst[2*k]=src[2*k]+levels[pair&15];
                dst[2*k+1]=src[2*k+1]+levels[pair>>4];
            }
        }
    });
}
#endif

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

// Only compare alternatives that actually disagree on a spoken kana.
// CTC boundaries and question marks do not count. Protect both directions
// of a prefix pair: changing a weak ending is the full encoder's job.
bool disagree(const Path &a, const Path &b) {
    int i=0, j=0;
    while (i<a.length && j<b.length) {
        if (!is_kana(a.ids[i])) { ++i; continue; }
        if (!is_kana(b.ids[j])) { ++j; continue; }
        if (a.ids[i++] != b.ids[j++]) return true;
    }
    return false;
}

int context_hits(const Path &path) {
    uint32_t key=0;
    int hits=0;
    for (int i=0; i<path.length; ++i) {
        const int id=path.ids[i];
        if (!is_kana(id)) continue;
        key=((key<<7) | id) & 0x0fffffffu;
        if (known_context(key)) ++hits;
    }
    return hits;
}

// Score the final five hypotheses only. Never create a new transcript or
// request an extra inference. Sorted paths allow a cheap early exit.
const Path &rerank(const Path *paths, int active) {
    const Path *pick=paths;
    if (active<2 || paths[1].score()<.25f*paths[0].score()) return paths[0];
    constexpr float bonus=.60f;
    float high=logf(paths[0].score())+bonus*context_hits(paths[0]);
    for (int i=1; i<active; ++i) {
        const Path &alt=paths[i];
        if (alt.score()<.25f*paths[0].score()) break;
        if (!disagree(paths[0],alt)) continue;
        const float score=logf(alt.score())+bonus*context_hits(alt);
        if (score>high) { pick=&alt; high=score; }
    }
    return *pick;
}
} // namespace

#ifdef ASR6_TEST_ENCODER
bool check_kana_ranking() {
    // アリガドウ vs アリガトウ. The latter is allowed to win a close
    // contest, never to override a large acoustic margin.
    Path pair[] = {{{3,75,13,42,7},5,1.f,0.f}, {{3,75,13,41,7},5,.9f,0.f}};
    if (&rerank(pair,2)!=pair+1 || &rerank(pair,1)!=pair) return false;
    pair[1].blank=.24f;
    if (&rerank(pair,2)!=pair) return false;
    // The boundary and question symbols cannot turn a truncated prefix
    // into a disagreement, nor should they contribute a context hit.
    Path prefix{{1,3,75,1,13,41,86},7,1.f,0.f};
    Path longer{{3,75,13,41,7},5,.99f,0.f};
    Path bare{{3,75,13,41},4,1.f,0.f};
    Path ends[]{prefix,longer};
    return !disagree(prefix,longer) && !disagree(longer,prefix)
        && context_hits(prefix)==context_hits(bare) && &rerank(ends,2)==ends;
}
#endif

std::vector<int> run_kana_ctc(const Recognizer &rec, const float *enc_out, int T, bool short_clip, Timings *gate, ShortScores *scores) {
    const auto &hw = rec.tensor("head.weight");
    const int V = hw.rows;
    if (V!=87 || T<=0 || T>max_frames) return {};
    AlignedBuf<float> logits((size_t)T*V);
    const bool long_clip=!short_clip && T>=135;
    const bool room_history=long_clip && T>=room_min_frames;
    const float *gain=room_history ? room_gain : long_gain;
    {
        TensorView head=hw;
#if !defined(K151_DEEP_ASR) && (!defined(ASR6_TRAIN_TRACE) || defined(ESP_PLATFORM))
        // Host training traces must always come from the original head.
        AlignedBuf<float> tuned;
        if (long_clip && !gate && rec.paired_model() && rec.config().encoder_layers==6 &&
            hw.cols==256 && hw.dtype==DTYPE_F32) {
            tuned.reset(87*256);
            expand_long_head(hw.f32(),tuned.data(),T);
            head.data=tuned.data();
        }
#endif
        linear_f32(enc_out,T,head,rec.tensor("head.bias").f32(),logits.data(),rec.staging(),rec.staging_bytes());
    }
#if defined(ASR6_TRAIN_TRACE) && !defined(ESP_PLATFORM)
    // Optional host export for tools/train_asr6_keywords.py.
    static FILE *trace=std::fopen("asr6-traces.bin","wb");
    if (!trace || std::fwrite(&T,sizeof(T),1,trace)!=1 ||
        std::fwrite(logits.data(),sizeof(float),T*V,trace)!=size_t(T*V) ||
        std::fwrite(enc_out,sizeof(float),T*256,trace)!=size_t(T*256)) std::abort();
#endif
    // Same left pad and hop in both models. The full-context encoder has
    // extra right context: keep those rows entirely teacher-derived.
    const bool fuse = short_clip && !gate && scores && scores->student.size();
    if (fuse) {
        const size_t n = std::min(scores->student.size(), logits.size());
        for (size_t i=0; i<n; ++i)
            logits[i] = .65f*logits[i] + .35f*scores->student[i];
    }
    int first=T, end=0, lastPeak=-1;
    float peakLoss=0;
    Path paths[2][beam]{};
    int active=1, bank=0;
    paths[0][0].blank=1.f;
    for (int t=0;t<T;++t) {
        float *row=logits.data()+t*V;
        // Never modify the student's original scores before fusion.
        const float blankScore = row[0] - (fuse ? (scores->gap >= 9 ? 1.55f : .85f) : .25f);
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
                if (row[top[j]] >= blankScore-5.f) {
                    first=std::min(first,t);
                    end=t+1;
                }
                break;
            }
        }
        const float high=std::max(blankScore,row[top[0]]);
        if (gate) {
            // Negative log posterior of the best symbol, including blank.
            // The sum of terms below exp(-16) is bounded by 87*exp(-16).
            float mass = 0.f;
            for (int k=0; k<V; ++k) {
                float delta = (k ? row[k] : blankScore)-high;
                if (delta >= -16.f) mass += expf(delta);
            }
            const float loss = logf(mass);
            gate->frame_loss += loss/T;
            peakLoss = std::max(peakLoss,loss);
            if (scores && is_kana(top[0]) && row[top[0]] > blankScore) {
                if (lastPeak >= 0) scores->gap = std::max(scores->gap, t-lastPeak);
                lastPeak = t;
            }
        }
        const auto prob=[&](int k){ return expf((row[k]-high)*(1.f/1.9f)); };
        Path *cur=paths[bank],*next=paths[1-bank];
        // At least one of blank and the top label has log probability 0
        // after centering. Avoid expf(0) while keeping both thresholds.
        const float blank=blankScore==high ? 1.f : expf((blankScore-high)*(1.f/1.9f));
        float pr[choices];
        pr[0]=row[top[0]]==high ? 1.f : prob(top[0]);
        if(blank>.999f && pr[0]<.0001f) {
            for(int i=0;i<active;i++){ cur[i].blank=cur[i].score(); cur[i].voiced=0; }
            continue;
        }
        // Only a sorted prefix can pass the extension threshold.
        int viable=0;
        while (viable<choices) {
            if (viable) pr[viable]=prob(top[viable]);
            if (pr[viable]<=.00005f) break;
            ++viable;
        }
        Candidate candidates[beam*(1+choices)];
        int n=active;
        for(int i=0;i<active;i++) {
            auto &p=cur[i];
            // Repeated labels often share the top probability. A blank-only
            // path cannot stay voiced, so it needs no exponentiation.
            float stay=0.f;
            if (p.length && p.voiced>0.f) {
                const int last=p.ids[p.length-1];
                stay=p.voiced*(last==top[0] ? pr[0] : prob(last));
            }
            candidates[i]={i,0,p.score()*blank,stay};
        }
        for(int i=0;i<active;i++) {
            auto &p=cur[i];
            int a=0, b=0, c=0;
            if (long_clip) {
                a=p.previous;
                b=p.last;
            } else if (short_clip) {
                for (int k=p.length-1; k>=0; --k) {
                    const int id=p.ids[k];
                    if (!is_kana(id)) continue;
                    if (a) { c=id; break; }
                    if (b) { a=id; continue; }
                    b=id;
                }
            }
            int last=p.length ? p.ids[p.length-1] : 0;
            for(int j=0;j<viable;j++) {
                const int tok=top[j];
                float mass=(last==tok ? p.blank : p.score()) * pr[j];
                if(mass<=0) continue;
                // Bias only new kana, never CTC stays or blanks. From the
                // third kana on, keep likely continuations in the beam.
#ifdef K151_FULL_Q3
                // Small ya/yu/yo form one mora with the preceding kana.
                // A context bonus here and again at the following kana
                // can overwhelm the acoustic voicing evidence (cho/jo).
                const auto glide=[](int id){return id==68 || id==70 || id==72;};
                const bool use_prior=short_clip && !glide(tok) && !glide(b);
#else
                const bool use_prior=short_clip;
#endif
                if (use_prior && is_kana(tok)) {
                    if (known_triple(a,b,tok)) mass*=fuse ? 1.4190675f : 1.2840254f; // exp(.35/.25)
                    const uint32_t key=(c<<21)|(a<<14)|(b<<7)|tok;
                    if (a && known_context(key)) mass*=fuse ? 2.5857097f : 1.733253f; // exp(.95/.55)
                }
                else if (long_clip && is_kana(tok)) {
                    mass*=long_weight(a,b,tok,gain);
                }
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
            if (long_clip) {
                dst.previous=src.previous;
                dst.last=src.last;
                if (is_kana(c.token)) {
                    dst.previous=src.last;
                    // A stay, blank or separator cannot advance the history.
                    dst.last=room_history ? normalized_kana(src.last,c.token)
                                          : (c.token==82 ? 11 : c.token);
                }
            }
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
        if (scores) {
            // A quiet prefix can hide a missing middle in the mean loss.
            // Also test internal gaps, local ambiguity and loss per kana.
            int kana=0;
            for (int i=0; i<best.length; ++i) kana+=is_kana(best.ids[i]);
            scores->review = scores->gap >= 6 || peakLoss > .90f ||
                gate->frame_loss > .082f || (kana >= 5 && gate->frame_loss*T > .65f*kana);
            scores->student = std::move(logits);
        }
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
    // A tail check must compare against the exact original prefix.
    const auto &chosen = short_clip && (!gate || !gate->tail_candidate)
                       ? rerank(paths[bank],active) : best;
    return std::vector<int>(chosen.ids,chosen.ids+chosen.length);
}
} // namespace chibi_asr::detail
