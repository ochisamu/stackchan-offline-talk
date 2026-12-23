// Independent oracle for the S3 row layout. Run on a little-endian host.
#include "src/s3_tile.h"
#include "src/repeated_edges.h"
#include "reading.h"
#include "../main/asr_edges.hpp"
#include <cassert>
#include <random>
#include <cstdio>

int main() {
    std::mt19937 rng(531);
    alignas(16) int8_t x[80*2432],w[16*2432],tile[s3_tile_bytes];
    alignas(16) uint8_t packed[16*2432/2]{};
    int32_t out[80*16];
    int checked=0;
    for(int k : {128,256,512,768,1024,1152,2432}) {
        for(int j=0;j<80*k;j++) x[j]=int(rng()%255)-127;
        const bool three = asr_block_bytes(k)==size_t(6*k);
        for(int j=0;j<16*k;j++) w[j]=rng()%(three ? 8 : 16);
        if (three) {
            // Pack per lane independently of the SIMD extraction code.
            for (int j=0;j<16*k;j+=128) for (int lane=0;lane<16;++lane) {
                const auto *v=w+j+lane;
                auto *b=packed+j*3/8+lane;
                b[0] = v[0]+8*v[16]+64*(v[96]%4);
                b[16] = v[32]+8*v[48]+64*(v[112]%4);
                b[32] = v[64]+8*v[80]+64*(v[96]/4)+128*(v[112]/4);
            }
        } else {
            for(int j=0;j<16*k;j+=8)
                for(int a=0;a<4;a++) packed[j/2+a]=w[j+a]|(w[j+a+4]<<4);
        }
        for(int frames=1;frames<=80;frames++) {
            if(frames>16 && frames!=21 && frames!=24 && frames!=74 && frames!=80) continue;
            s3_rows(x,packed,k,frames,out,tile);
            for(int t=0;t<frames;t++)for(int c=0;c<16;c++) {
                int ref=0;
                for(int j=0;j<k;j++) ref+=x[t*k+j]*w[c*k+j];
                assert(ref==out[16*t+c]);
                checked++;
            }
        }
    }
    // Exhaustively cover equal, unequal and overlapping runs of edge rows.
    for (int n=1; n<=10; ++n) {
        for (int mask=0; mask<(1<<n); ++mask) {
            float data[10]{}, copy[20]{};
            for (int i=0; i<n; ++i) data[i]=float((mask>>i)&1);
            const chibi_asr::detail::RepeatedEdges span(n,data,1,1);
            assert(span.size()>=1 && span.end<=n);
            for (int i=span.first; i<span.end; ++i) {
                copy[2*i]=data[i]+3; copy[2*i+1]=data[i]+7;
            }
            span.restore(copy,2);
            for (int i=0; i<n; ++i)
                assert(copy[2*i]==data[i]+3 && copy[2*i+1]==data[i]+7);
        }
    }
    float audio[60*320]{};
    assert(asrSpan(audio,60*320).samples==25*320);
    audio[28*320]=.01f;
    auto span=asrSpan(audio,60*320);
    assert(span.data==audio+20*320 && span.samples==25*320);
    audio[0]=audio[60*320-1]=.01f;
    assert(asrSpan(audio,60*320).samples==60*320);
    char buf[64];
    assert(to_hiragana("ゲンキ_デスカ？",buf,sizeof buf));
    assert(std::string(buf)=="げんきですか");
    assert(to_hiragana("キョーワ",buf,13) && std::string(buf)=="きょーわ");
    assert(!to_hiragana("キョーワ",buf,12));
    assert(!to_hiragana("_？",buf,sizeof buf));
    assert(!to_hiragana("x",buf,sizeof buf));
    printf("%d integer dots and kana checks OK\n",checked);
}
