// Float PCM at 16 kHz, exactly 20 ms per message, regardless of hardware rate.
class Capture extends AudioWorkletProcessor {
 constructor(){
  super();this.data=new Float32Array(320);this.n=this.frac=this.sum=this.num=0
 }
 process(inputs){
  const x=inputs[0]?.[0]
  if(!x)return true
  for(let i=0;i<x.length;i++){
   this.sum+=x[i];this.num++
   this.frac+=16000
   if(this.frac>=sampleRate){
    this.frac-=sampleRate
    this.data[this.n++]=this.sum/this.num;this.sum=this.num=0
    if(this.n===320){
     this.port.postMessage(this.data,[this.data.buffer])
     this.n=0;this.data=new Float32Array(320)
    }
   }
  }
  return true
 }
}
registerProcessor('stack-mic',Capture)
