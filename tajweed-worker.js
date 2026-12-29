'use strict';
/* مستمع التجويد: يعمل في خيط منفصل على الجهاز، ولا يخرج الصوت منه.
   النموذج: HisnLabs Tajweed v2 (رخصة Apache-2.0) https://huggingface.co/Hisnlabs/tajweed-v2
   يستقبل صوتًا 16k، ويعيد الرموز الصوتية المسموعة. الحكم نفسه في nutq.js */
const ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/';
// نسخة ثابتة من الملف، ونتأكد من بصمته قبل استعماله
const URL8='https://huggingface.co/Hisnlabs/tajweed-v2/resolve/b3b0503d32b4d9a8a0447880b4564fd3e9d69c15/onnx/model-int8.onnx',SHA='79cca1a2fc7ef81e325a3071a5f26cfec69203ef2c63177549065cdc1022c373',SIZE=23173931;
const SYM=[...'ءبتثجحخدذرزسشصضطظعغفقكلمنهويا','ۦ','ۥ','َ','ُ','ِ','۪','ـ','ٲ','ڇ','ں','۾','ۜ','ؙ'];
let S=null,F=null;
const good=async b=>b.byteLength===SIZE&&[...new Uint8Array(await crypto.subtle.digest('SHA-256',b))].map(x=>x.toString(16).padStart(2,'0')).join('')===SHA;
async function get(){let c=null;try{c=await caches.open('mm-model-v1');}catch(e){}const h=c&&await c.match(URL8);if(h){const b=await h.arrayBuffer();if(await good(b))return b;await c.delete(URL8);}
  const r=await fetch(URL8);if(!r.ok)throw new Error('HTTP '+r.status);const rd=r.body.getReader(),ch=[];let n=0;while(true){const {done,value}=await rd.read();if(done)break;ch.push(value);n+=value.length;postMessage({p:Math.min(1,n/SIZE)});}
  const b=await new Blob(ch).arrayBuffer();if(!await good(b))throw new Error('sha');if(c)try{await c.put(URL8,new Response(b));}catch(e){}return b;}
// ملف التشغيل نفسه نتأكد من بصمته أيضًا
const ORTS='faece07e84faa9001f5104bbe4e5c70861d06cb2376a0dea1fa0ad33a67adc81';
async function ortGet(){const r=await fetch(ORT+'ort.wasm.min.js');if(!r.ok)throw new Error('HTTP '+r.status);const b=await r.arrayBuffer();if([...new Uint8Array(await crypto.subtle.digest('SHA-256',b))].map(x=>x.toString(16).padStart(2,'0')).join('')!==ORTS)throw new Error('sha');
  const u=URL.createObjectURL(new Blob([b],{type:'text/javascript'}));importScripts(u);URL.revokeObjectURL(u);}
async function load(){await ortGet();ort.env.wasm.wasmPaths=ORT;ort.env.wasm.numThreads=1;S=await ort.InferenceSession.create(new Uint8Array(await get()),{executionProviders:['wasm']});}
// ملامح Whisper: ٨٠ نطاقًا، نافذة ٤٠٠ وخطوة ١٦٠
function mel(x){const N=400,H=160,B=201,M=80;if(!F){const cs=new Float32Array(B*N),sn=new Float32Array(B*N);for(let k=0;k<B;k++)for(let i=0;i<N;i++){const w=.5-.5*Math.cos(2*Math.PI*i/N);cs[k*N+i]=w*Math.cos(2*Math.PI*k*i/N);sn[k*N+i]=w*Math.sin(2*Math.PI*k*i/N);}
    const lg=Math.log(6.4)/27,mx=15+Math.log(8)/lg,p=Array.from({length:M+2},(_,i)=>{const m=mx*i/(M+1);return m<15?m*200/3:1000*Math.exp(lg*(m-15));});
    F={cs,sn,f:Array.from({length:M},(_,m)=>{const o=[];for(let k=0;k<B;k++){const f=k*40,v=Math.max(0,Math.min((f-p[m])/(p[m+1]-p[m]),(p[m+2]-f)/(p[m+2]-p[m+1])))*2/(p[m+2]-p[m]);if(v>0)o.push([k,v]);}return o;})};}
  const L=x.length,y=new Float32Array(L+N);for(let i=0;i<L+N;i++){let j=i-200;if(j<0)j=-j;if(j>=L)j=2*L-2-j;y[i]=x[j];}
  const T=Math.min(3000,Math.floor(L/H)>>1<<1),out=new Float32Array(M*T),P=new Float32Array(B);let mx=-1e9;
  for(let t=0;t<T;t++){const o=t*H;for(let k=0;k<B;k++){let r=0,q=0;const z=k*N;for(let i=0;i<N;i++){const v=y[o+i];r+=v*F.cs[z+i];q+=v*F.sn[z+i];}P[k]=r*r+q*q;}
    for(let m=0;m<M;m++){let e=0;for(const [k,v] of F.f[m])e+=v*P[k];e=Math.log10(Math.max(e,1e-10));out[m*T+t]=e;if(e>mx)mx=e;}}
  for(let i=0;i<out.length;i++)out[i]=(Math.max(out[i],mx-8)+4)/4;return {T,d:out};}
async function hear(a){const L=6400,x=new Float32Array(a.length+2*L);x.set(a,L);const m=mel(x),r=await S.run({mel:new ort.Tensor('float32',m.d,[1,80,m.T]),riwaya:new ort.Tensor('int64',BigInt64Array.from([0n]),[1])}),o=r[Object.keys(r)[0]],V=o.dims[2],out=[];
  let p=0;for(let t=0;t<o.dims[1];t++){let b=0;for(let i=1;i<V;i++)if(o.data[t*V+i]>o.data[t*V+b])b=i;if(b!==p&&b)out.push({k:SYM[b-1],t});p=b;}return out;}
let Q=Promise.resolve();
onmessage=e=>{const m=e.data;Q=Q.then(async()=>{try{if(m.load){await load();postMessage({ready:1});}else postMessage({id:m.id,h:await hear(m.a)});}catch(x){postMessage(m.load?{err:String(x)}:{id:m.id,h:null});}});};
