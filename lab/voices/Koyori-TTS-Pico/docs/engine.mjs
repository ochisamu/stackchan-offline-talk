// SPDX-License-Identifier: Apache-2.0
// Koyori-TTS Pico, KYR4. No voice data is embedded in this runtime.
import {readKana} from './kana.mjs';
export const RATE=24000;
const HOP=128, FFT=512, TAU=2*Math.PI;
const {sin,cos,tanh,exp,sqrt}=Math;
const list=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
const clip=(x,lo=0,hi=1)=>Math.max(lo,Math.min(hi,x));
const bands=list(32,i=>2010*Math.pow(13400/2010,i/31)-1800);
const zeros=n=>new Float64Array(n);
function even(x) {
  const k=Math.floor(x);
  return x-k===.5 ? k+(k&1) : Math.round(x);
}
function half(u) {
  const e=u>>10, f=u&1023;
  if(e>=31 || !u) throw Error('モデルのスケールが不正です。');
  return e ? (1+f/1024)*2**(e-15) : f*2**-24;
}
export function unpack(bytes) {
  if (bytes.length!==996 || String.fromCharCode(...bytes.slice(0,4))!=='KYR4')
    throw Error('996バイトのKYR4モデルを指定してください。');
  const data=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  let k=0;
  return [560,288,16,256,16,608,38,144,6,12].map((n,i)=>{
    const scale=half(data.getUint16(4+2*i,true)), w=zeros(n);
    for(let j=0;j<n;j++,k++) w[j]=(((bytes[24+(k>>1)]>>((k&1)*4))&15)-8)*scale;
    return w;
  });
}

function linear(x,w,b,n) {
  const out=zeros(n);
  for(let i=0,k=0;i<n;i++) {
    let sum=b?.[i]??0;
    for(let j=0;j<x.length;j++) sum+=x[j]*w[k++];
    out[i]=sum;
  }
  return out;
}
function network([emb,w,b,r,c,o,z,p,q,t],{ids,features:a},phase) {
  const [left,mid,right]=ids.map(i=>emb.subarray(i*16,i*16+16));
  const l=exp(-(1+phase)*13/7), h=exp(-(1-phase)*13/7);
  const ctx=[...left.slice(0,6).map(v=>v*(.35+l)),...right.slice(0,6).map(v=>v*(.35+h)),
    phase,l,h,a[10],a[11],a[4]];
  const u=linear(ctx,w,b,16);
  for(let j=0;j<16;j++)
    u[j]=tanh(u[j]+mid[j]+.48*(l*(left[j]-mid[j])+h*(right[j]-mid[j])));
  for(let pass=0;pass<4;pass++) {
    const v=linear(u,r,c,16);
    for(let j=0;j<16;j++) u[j]+=.5*tanh(v[j]);
  }
  const y=linear(u,o,z,38);
  const prosody=[...left.slice(0,3),...mid.slice(0,3),...right.slice(0,3),...a,phase];
  const pitch=linear(linear(prosody,p,q,6).map(tanh),t,null,2);
  y[0]=.36*y[0]+pitch[0]; y[1]=.36*y[1]+pitch[1];
  const env=y.slice(6);
  for(let j=0;j<32;j++) y[j+6]=.58*env[j]+.21*(env[Math.max(0,j-1)]+env[Math.min(31,j+1)]);
  return y;
}
export function predict(params,text) {
  const seq=readKana(text);
  const durations=seq.map(x=>clip(even(exp(2.6+.5*network(params,x,0)[0])),2,130));
  if (durations.reduce((sum,v)=>sum+v,0)>6800) throw Error('音声が長すぎます。文章を分けてください。');
  const frames=[];
  seq.forEach((x,i)=>{
    const d=durations[i];
    for(let j=0;j<d;j++) frames.push(network(params,x,2*(j+.5)/d-1).slice(1));
  });
  return {durations,frames};
}

const kernels=new Map();
function smooth(values,width) {
  if(!kernels.has(width)) kernels.set(width,list(width,j=>(1-cos(TAU*(j+1)/(width+1)))/(width+1)));
  const h=kernels.get(width), out=zeros(values.length);
  for(let i=0;i<out.length;i++)
    for(let j=0;j<width;j++) out[i]+=h[j]*values[clip(i+j-(width>>1),0,values.length-1)];
  return out;
}
function controls(frames) {
  const col=j=>Float64Array.from(frames,f=>f[j]);
  const raw=col(0), f17=smooth(raw,17), f31=smooth(raw,31);
  const mean=raw.reduce((s,x)=>s+x,0)/raw.length;
  const target=raw.map((v,i)=>.4*v+.6*f17[i]+.15*(f31[i]-mean));
  const f0=smooth(raw.map((v,i)=>.6*v+.4*target[i]),11).map(v=>300*exp(.2*clip(v,-3.6,2.8)));
  const mix=list(4,j=>col(j+1).map(v=>(v+1)/2));
  const periodic=smooth(mix[0].map(x=>clip(x)),5);
  const gates=mix.map((m,j)=>smooth(m.map((v,i)=>.6*v+.4*clip(v)*(j?1-.16*periodic[i]:1)),5).map(x=>clip(x)));
  const env=frames.map((fr,i)=>{
    const a=fr.slice(5).map(v=>2*v-1), avg=smooth(a,7), hz=300*exp(.2*target[i]);
    return a.map((v,j)=>v+.35*clip(v-avg[j],-1,1)+.66*periodic[i]*exp(-.5*((bands[j]-hz)/175)**2));
  });
  const levels=list(32,j=>{
    const x=Float64Array.from(env,f=>f[j]), avg=smooth(x,11);
    const adjusted=x.map((v,i)=>{
      const goal=v+.30*clip(v-avg[i],-1,1)+.40*(1-periodic[i])*bands[j]/(bands[j]+3000)
        -.17*periodic[i]*Number(bands[j]>800);
      return .6*(frames[i][j+5]*2-1)+.4*goal;
    });
    return smooth(adjusted,3).map(x=>clip(x,-8,6));
  });
  return {f0,gates,levels};
}

// Radix-2 complex FFT, packed into two reusable planes.
const ct=list(256,i=>cos(TAU*i/FFT)), st=list(256,i=>sin(TAU*i/FFT));
const rev=list(FFT,i=>{
  let v=0;
  for(let j=0;j<9;j++,i>>=1) v=(v<<1)|(i&1);
  return v;
});
function fft(re,im,inverse) {
  for(let i=0;i<FFT;i++) {
    const j=rev[i];
    if(i<j) {
      let v=re[i]; re[i]=re[j]; re[j]=v;
      v=im[i]; im[i]=im[j]; im[j]=v;
    }
  }
  for(let n=1;n<FFT;n*=2) {
    const stride=FFT/(2*n);
    for(let i=0;i<FFT;i+=n*2) for(let j=0;j<n;j++) {
      const a=i+j,b=a+n, u=ct[j*stride],v=(inverse?1:-1)*st[j*stride];
      const x=re[b]*u-im[b]*v, y=re[b]*v+im[b]*u;
      re[b]=re[a]-x; im[b]=im[a]-y; re[a]+=x; im[a]+=y;
    }
  }
}
function bins(knots) {
  return list(257,k=>{
    const f=k*RATE/FFT;
    let j=0;
    while(j<knots.length-2 && knots[j+1]<f) j++;
    return [j,clip((f-knots[j])/(knots[j+1]-knots[j]))];
  });
}
const envBins=bins(bands), voiceBins=bins([350,1550,3900,9000]);
const window256=list(256,j=>.5-.5*cos(TAU*j/256));
function interp(cols,[j,t],i) {
  return (1-t)*cols[j][i]+t*cols[j+1][i];
}
// Reproduce the reference's deterministic noise stream (NumPy PCG64, seed 27).
function noise(n) {
  let state=79953272964930821035593616496449541442n;
  const a=47026247687942121848144207491837523525n, inc=218250142745413522186470865394637724367n;
  const buf=zeros(n);
  for(let j=0;j<n;j++) {
    state=BigInt.asUintN(128,state*a+inc);
    const x=BigInt.asUintN(64,state^(state>>64n)), r=state>>122n;
    const val=BigInt.asUintN(64,(x>>r)|(x<<(64n-r)));
    buf[j]=Number(val>>11n)/4503599627370496-1;
  }
  return buf;
}
export function render(frames) {
  const {f0,gates,levels}=controls(frames), length=f0.length*HOP;
  const audio=zeros(length+768), air=noise(length+FFT);
  const voiced=zeros(257), unvoiced=zeros(257), re=zeros(FFT), im=zeros(FFT);
  let phase=.5;
  for(let i=0;i<f0.length;i++) {
    const start=i*HOP, hz=f0[i];
    for(let k=0;k<=256;k++) {
      const mag=exp(interp(levels,envBins[k],i))*Math.min(1,k*RATE/FFT/200);
      voiced[k]=mag*interp(gates,voiceBins[k],i);
      unvoiced[k]=mag-voiced[k];
    }
    const end=phase+HOP*hz/RATE;
    for(let j=1;j<=end;j++) {
      const t=(j-phase)*RATE/hz, center=even(t), delta=TAU*(center-t)/FFT;
      for(let k=0;k<=256;k++) {
        re[k]=voiced[k]*cos(delta*k); im[k]=voiced[k]*sin(delta*k);
        if(k>0 && k<256) {re[FFT-k]=re[k]; im[FFT-k]=-im[k];}
      }
      im[256]=0; fft(re,im,true);
      const gain=1/(FFT*sqrt(hz));
      for(let k=0;k<FFT;k++) audio[start+center+k]+=re[(k+256)&511]*gain;
    }
    phase=end%1;
    re.set(air.subarray(start,start+FFT)); im.fill(0); fft(re,im,false);
    for(let k=0;k<FFT;k++) {
      const gain=unvoiced[k<=256?k:FFT-k];
      re[k]*=gain; im[k]*=gain;
    }
    fft(re,im,true);
    for(let j=0;j<256;j++) audio[start+128+j]+=re[j+128]*window256[j]/(FFT*sqrt(RATE));
  }
  const pcm=audio.subarray(256,256+length);
  let sum=0,peak=0;
  for(const x of pcm) {sum+=x*x; peak=Math.max(peak,Math.abs(x));}
  if(!Number.isFinite(sum)||sum<1e-12) throw Error('音声を合成できませんでした。');
  const gain=Math.min(.105/sqrt(sum/length),.95/peak);
  return Float32Array.from(pcm,v=>v*gain);
}
export function synthesize(bytes,text) {
  return render(predict(unpack(bytes),text).frames);
}
export function wav(pcm) {
  const bytes=new Uint8Array(44+pcm.length*2), dv=new DataView(bytes.buffer);
  const tag=(i,s)=>bytes.set(new TextEncoder().encode(s),i);
  tag(0,'RIFF'); dv.setUint32(4,bytes.length-8,true); tag(8,'WAVEfmt ');
  dv.setUint32(16,16,true); dv.setUint16(20,1,true); dv.setUint16(22,1,true);
  dv.setUint32(24,RATE,true); dv.setUint32(28,2*RATE,true);
  dv.setUint16(32,2,true); dv.setUint16(34,16,true); tag(36,'data');
  dv.setUint32(40,pcm.length*2,true);
  for(let i=0;i<pcm.length;i++) dv.setInt16(44+2*i,even(pcm[i]*32767),true);
  return bytes;
}
