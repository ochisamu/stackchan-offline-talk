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

bool is_extension(const Path &base, const Path &next, int tok) {
    return next.length == base.length+1 && next.ids[base.length] == tok &&
           !std::memcmp(base.ids,next.ids,base.length);
}
} // namespace

std::vector<int> run_kana_ctc(const Recognizer &rec, const float *enc_out, int T, bool short_clip) {
    const auto &hw = rec.tensor("head.weight");
    const int V = hw.rows;
    if (V!=87 || T<=0 || T>max_frames) return {};
    AlignedBuf<float> logits((size_t)T*V);
    linear_f32(enc_out,T,hw,rec.tensor("head.bias").f32(),logits.data(),rec.staging(),rec.staging_bytes());
    Path paths[2][beam]{};
    int active=1, bank=0;
    paths[0][0].blank=1.f;
    for (int t=0;t<T;++t) {
        float *row=logits.data()+t*V;
        row[0]-=.25f;
        int top[choices]{};
        for (int k=1;k<V;k++) {
            int j=choices;
            while(j && (!top[j-1] || row[k]>row[top[j-1]])) {
                if(j<choices) top[j]=top[j-1];
                --j;
            }
            if(j<choices) top[j]=k;
        }
        const float high=std::max(row[0],row[top[0]]);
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
    return std::vector<int>(best.ids,best.ids+best.length);
}
} // namespace chibi_asr::detail
