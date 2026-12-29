// Looped CNN from satoru-net/kome-tts and shunmoridev/mame-tts.
// Only one voice. Tensor strides include zeros for S3 SIMD alignment.
struct KBlock { int g,b,dw; Dense up,down; };
struct KLayout { int emb,pit,dur,bias,v,pos; KBlock enc,dec; Dense out; };
#include "kweights.inc"

extern "C" void kome_select(int v){compareFull=v==1;}
template<int D> void knorm(float *x,float *y,int n,const float *g=nullptr,const float *bias=nullptr){
 constexpr int P=(D+15)&~15;
 both([&](int cpu){
    for(int i=cpu*n/2;i<(cpu+1)*n/2;i++){
        float *a=x+i*P,*b=y+i*P;
        float ss=0;
        for(int j=0;j<D;j++)ss+=a[j]*a[j];
        float inv=1.f/sqrtf(ss*(1.f/D)+1.2e-7f);
        if(g)for(int j=0;j<D;j++)b[j]=a[j]*inv*g[j]+bias[j];
        else for(int j=0;j<D;j++)b[j]=a[j]*inv;
        for(int j=D;j<P;j++)b[j]=0;
    }
 });
}

// Kome-30k's two projections AND the convolution fit in one vocoder
// tile per core. Stage once for all eight layers, then finish each row
// before moving to the next. Keep the original scalar rounding order.
struct alignas(16) KCache {
    int8_t up[12800],down[12800];
    float ub[160],us[160],db[80],ds[80],dw[7*76],mid[160];
    alignas(16) int8_t q[160];
    void init(const KBlock& b){
        copyAligned(up,model+b.up.w,12800);
        copyAligned(down,model+b.down.w,12800);
        memcpy(ub,fp(b.up.b),sizeof ub);
        memcpy(us,fp(b.up.scale),sizeof us);
        memcpy(db,fp(b.down.b),sizeof db);
        memcpy(ds,fp(b.down.scale),sizeof ds);
        memcpy(dw,fp(b.dw),sizeof dw);
    }
    inline void row(const float *in,float *x){
        const float a=quantize(in,q,80);
#pragma GCC unroll 2
        for(int i=0;i<160;i++){
            const int v=dot<80>(q,up+i*80);
            mid[i]=std::max(ub[i]+float(v)*(a*us[i]),0.f);
        }
        const float b=quantize(mid,q,160);
#pragma GCC unroll 2
        for(int i=0;i<80;i++){
            const int v=dot<160>(q,down+i*160);
            x[i]+=db[i]+float(v)*(b*ds[i]);
        }
    }
};
static_assert(sizeof(KCache)<=sizeof(Tile));


template<int D> void kloop(const KBlock& b,float *x,int n,int loops){
 constexpr int P=(D+15)&~15,H=(D*2+15)&~15;
 static_assert(P*2<=288 && H<=288 && P<=Hop);
 float *z=s->source[1], *conv=D==76?nullptr:z+F*P,*mid=s->source[0];
 knorm<D>(x,x,n);
 if constexpr(D==76) both([&](int cpu){reinterpret_cast<KCache*>(local[cpu])->init(b);});
 for(int l=0;l<loops;l++){
    knorm<D>(x,z,n,fp(b.g)+D*l,fp(b.b)+D*l);
    const float *w=fp(b.dw);
    int dilation=1<<(l%3);
    both([&](int cpu){
        auto &cache=*reinterpret_cast<KCache*>(local[cpu]);
        const float *w=D==76?cache.dw:fp(b.dw);
        for(int t=cpu*n/2;t<(cpu+1)*n/2;t++){
            float acc[P]={};
            for(int k=0;k<7;k++){
                int src=t+(k-3)*dilation;
                if(src<0 || src>=n)continue;
                const float *a=z+src*P,*b=w+k*D;
                #pragma GCC unroll 4
                for(int j=0;j<D;j++)acc[j]+=a[j]*b[j];
            }
            if constexpr(D==76)cache.row(acc,x+t*P);else memcpy(conv+t*P,acc,sizeof(acc));
        }
    });
    if constexpr(D!=76) dense<P,Relu>(conv,mid,n,b.up);
    if constexpr(D!=76) dense<H,Add>(mid,x,n,b.down);
 }
 knorm<D>(x,x,n);
}
template<int D> int kencode(const char *line,int n,int *id,int *counts){
 constexpr int P=(D+15)&~15;
 auto &k=kModels[0];
 float *x=s->wave;
 for(int i=0;i<n;i++){
    const float *a=fp(k.emb)+id[i]*D,*p=fp(k.pit)+(hex(line[2*i+1])&3)*D;
    for(int j=0;j<D;j++)x[i*P+j]=a[j]+p[j];
 }
 kloop<D>(k.enc,x,n,4);
 int frames=0;
 for(int i=0;i<n;i++){
    float a=fp(k.bias)[0],b=fp(k.bias)[1];
    for(int j=0;j<D;j++){a+=x[i*P+j]*fp(k.dur)[j];b+=x[i*P+j]*fp(k.dur)[j+D];}
    int u=id[i];
    int len=(u==1||u==2||u==4||u>=8||b>0)?std::max(1,nearest(expm1f(std::clamp(a,0.f,6.f))/rate)):0;
    counts[i]=len;frames+=len;
 }
 return frames;
}
template<int D> void kdecode(int n,int *counts,int frames,int64_t& predicted){
 constexpr int P=(D+15)&~15;
 const auto &k=kModels[0];
 float *x=s->wave,*buf=s->source[0];
 memcpy(buf,x,n*P*sizeof(float));
 int at=0;
 const float *o=fp(k.pos);
 for(int i=0;i<n;i++){
    int size=counts[i];float v=log1pf(size)*.25f;
    for(int f=0;f<size;f++,at++){
        float a=(f+.5f)/size,b=std::min(8,std::min(f,size-1-f))*.125f;
        for(int j=0;j<D;j++)x[at*P+j]=buf[i*P+j]+fp(k.v)[j]+a*o[j]+(1-a)*o[j+D]+v*o[j+D*2]+b*o[j+D*3];
    }
 }
 predicted=now();
 kloop<D>(k.dec,x,frames,8);
 dense<P,Set>(x,buf,frames,k.out);
 for(int i=0;i<frames;i++){
    float *v=buf+i*135;
    s->pitch[i]=std::clamp(200*fastExp(v[0]),50.f,1100.f);
    memcpy(s->h+98*i,v+1,98*4);
    memcpy(s->g+36*i,v+99,36*4);
 }
}


// Stream exact decoder rows by layer. Inspired by kyoro/kome-tts-esp32.
// Keep each residual in place. A row only moves to the next layer once
// all neighbours are available. All positions are absolute, even at EOF.
struct KStream {
 static constexpr int P=80, D=76, R=51, B=62, Offset=inputFloats;
 // Source 0: at most B new rows plus R of context OR the projection.
 // Source 1: the decoder histories, two radii per layer.
 static_assert(Offset+(B+R)*P<=windowFloats && Offset+B*135<=windowFloats);
 static_assert(Offset+2*R*P<=windowFloats);
 static_assert((F*Hop-F*P)>=MaxTokens*P);
 // x[t] lives above the vocoder's committed prefix until it is consumed:
 // (F-t)*(Hop-P) >= 0. Bank tails never overlap padded oscillator inputs.
 float *x=s->wave+F*(Hop-P);
 float *z=s->source[0]+Offset;

 int frames=0,done=0,origin=0;
 // Keep the left neighbour and both decoder look-ahead rows.
 void slide(int first) {
    if(!first || !s->compact) return;
    int keep=first-1, n=done-keep;
    memmove(s->h,s->h+98*(keep-origin),98*n*sizeof(float));
    memmove(s->g,s->g+36*(keep-origin),36*n*sizeof(float));
    memmove(s->pitch,s->pitch+keep-origin,n*sizeof(float));
    origin=keep;
 }
 void start(int n,int *counts,int total,int64_t& predicted){
    frames=total;
    const auto &k=kModels[0];
    const float *buf=s->wave;
    const float *o=fp(k.pos);
    int at=0;
    for(int i=0;i<n;i++){
        int size=counts[i];float v=log1pf(size)*.25f;
        for(int f=0;f<size;f++,at++){
            float a=(f+.5f)/size,b=std::min(8,std::min(f,size-1-f))*.125f;
            for(int j=0;j<D;j++)x[at*P+j]=buf[i*P+j]+fp(k.v)[j]+a*o[j]+(1-a)*o[j+D]+v*o[j+D*2]+b*o[j+D*3];
        }
    }
    predicted=now();
    knorm<D>(x,x,total);
 }
 void advance(int target){
    const auto &k=kModels[0];
    const auto &b=k.dec;
    both([&](int core){ reinterpret_cast<KCache*>(local[core])->init(b); });
    float *hist=s->source[1]+Offset;
    int future=R;
    for(int l=0;l<8;l++){
        const int dl=1<<(l%3),r=3*dl;
        future-=r;
        const int lo=done?std::min(frames,done+future):0, hi=std::min(frames,target+future);
        const int n=hi-lo;
        if(n>0){
            const int left=std::max(0,lo-r),right=std::min(frames,hi+r);
            const int prev=done?std::min(frames,lo+r):0;
            if(prev>left)memcpy(z,hist,(prev-left)*P*sizeof(float));
            if(right>prev)knorm<D>(x+prev*P,z+(prev-left)*P,right-prev,fp(b.g)+D*l,fp(b.b)+D*l);
            if(hi<frames){
                const int keep=std::max(0,hi-r);
                memcpy(hist,z+(keep-left)*P,(right-keep)*P*sizeof(float));
            }
            both([&](int cpu){
                auto &cache=*reinterpret_cast<KCache*>(local[cpu]);
                const float *w=cache.dw;
                for(int i=cpu*n/2;i<(cpu+1)*n/2;i++){
                    float acc[P]={};
                    for(int j=0;j<7;j++){
                        const int at=lo+i+(j-3)*dl;
                        if(at<0||at>=frames)continue;
                        const float *u=z+(at-left)*P,*v=w+j*D;
                        #pragma GCC unroll 4
                        for(int h=0;h<D;h++)acc[h]+=u[h]*v[h];
                    }
                    cache.row(acc,x+(lo+i)*P);
                }
            });


        }
        hist+=2*r*P;
    }
    const int m=target-done;
    knorm<D>(x+done*P,x+done*P,m);
    dense<P,Set>(x+done*P,z,m,k.out);
    for(int i=0;i<m;i++){
        float *v=z+i*135;
        s->pitch[i+done-origin]=std::clamp(200*fastExp(v[0]),50.f,1100.f);
        memcpy(s->h+98*(i+done-origin),v+1,98*4);
        memcpy(s->g+36*(i+done-origin),v+99,36*4);
    }
    done=target;
 }
 void ensure(int end){
    int target=std::min(frames,end+2);
    while(done<target)advance(std::min(target,done+B));
 }
};

