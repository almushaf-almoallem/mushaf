'use strict';
/* ===== المصحّح الدقيق: حروف وتشكيل (يعمل على الجهاز، الصوت مابيخرجش منه) =====
   النموذج: Muno459/zipformer_p-arabic-v2 (نسخة swaraadam/quran-phoneme-zipformer) — رخصة Quran-Lab No-Profit 1.1:
   مسموح للتطبيقات المجانية فقط (ممنوع إعلانات أو اشتراكات أو بيع).
   1) ميكروفون 16k -> مقاطع كلام  2) النموذج -> رموز صوتية بالحركات  3) مقارنة بالنطق المتوقّع من نص المصحف */
// الملفات من نسخة ثابتة (rev)، ونتأكد من بصمتها قبل استعمالها. base اسمها في المحفوظ فقط، حتى لا يعيد من حمّلها من قبل التحميل
const PHR={rev:'2193d07a7d02761f6177ed12a56ecaf30658d123',sha:{'model-io.json':'1d6591c0a89622fb895ef152890ca73e17c2a229717fc2311394c7c0920bebf4','tokens.txt':'252c10687e442aa9291973065fae19fa39bcd681c4f5612ec496a647e20b43a1','model.int8.onnx':'97da4c2fcaa192bfd1e0deb79f2a76cc30882dfc5f077ffa41ac9fe87f80f667'}};
const phOk=async(name,b)=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',b))].map(x=>x.toString(16).padStart(2,'0')).join('')===PHR.sha[name];
const PH={base:'https://huggingface.co/swaraadam/quran-phoneme-zipformer/resolve/main/',sess:null,io:null,tok:null};
function fbankInit(){const N=512,SRt=16000,M=80,lo=20,hi=SRt/2-400;const mel=f=>1127*Math.log(1+f/700);
  const w=new Float32Array(400);for(let i=0;i<400;i++)w[i]=Math.pow(.5-.5*Math.cos(2*Math.PI*i/399),.85);
  const ml=mel(lo),mh=mel(hi),d=(mh-ml)/(M+1),bins=[];
  for(let m=0;m<M;m++){const l=ml+m*d,c=l+d,r=c+d,b=[];for(let k=0;k<N/2;k++){const x=mel(k*SRt/N);if(x>l&&x<r)b.push([k,x<=c?(x-l)/(c-l):(r-x)/(r-c)]);}bins.push(b);}
  const cs=new Float32Array(N/2),sn=new Float32Array(N/2);for(let i=0;i<N/2;i++){cs[i]=Math.cos(2*Math.PI*i/N);sn[i]=-Math.sin(2*Math.PI*i/N);}
  return {N,M,w,bins,cs,sn};}
const FB=fbankInit();
function fft(re,im){const n=re.length;for(let i=1,j=0;i<n;i++){let b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t;}}
  for(let len=2;len<=n;len<<=1){const h=len>>1,s=n/len;for(let i=0;i<n;i+=len)for(let k=0;k<h;k++){const c=FB.cs[k*s],q=FB.sn[k*s],a=i+k,b=a+h;const xr=re[b]*c-im[b]*q,xi=re[b]*q+im[b]*c;re[b]=re[a]-xr;im[b]=im[a]-xi;re[a]+=xr;im[a]+=xi;}}}
// خصائص كالدي fbank: snip_edges=false
function fbank(x,scale){const S=160,W=400,T=Math.floor((x.length+S/2)/S),out=new Float32Array(T*FB.M),re=new Float32Array(FB.N),im=new Float32Array(FB.N),L=x.length;
  for(let t=0;t<T;t++){const st=t*S+S/2-W/2;let mean=0;re.fill(0);im.fill(0);
    for(let i=0;i<W;i++){let j=st+i;while(j<0||j>=L){if(j<0)j=-j-1;else j=2*L-1-j;}re[i]=x[j]*scale;mean+=re[i];}mean/=W;
    for(let i=0;i<W;i++)re[i]-=mean;for(let i=W-1;i>0;i--)re[i]-=.97*re[i-1];re[0]-=.97*re[0];for(let i=0;i<W;i++)re[i]*=FB.w[i];
    fft(re,im);for(let m=0;m<FB.M;m++){let e=0;for(const [k,c] of FB.bins[m])e+=c*(re[k]*re[k]+im[k]*im[k]);out[t*FB.M+m]=Math.log(Math.max(e,1.1920929e-7));}}
  return {T,d:out};}
const ORTV='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const phScript=u=>new Promise((res,rej)=>{const s=document.createElement('script');s.src=u;s.crossOrigin='anonymous';s.integrity='sha384-viYmIzsXdPb1ErOTdWrs+j0B4FjltSSGeHvt08cedBpoO5xvp3qMRSo05NZTuuzh';s.onload=res;s.onerror=()=>rej(new Error('script'));document.head.appendChild(s);});
async function phGet(name,onp){const u=PH.base+name,c=self.caches?await caches.open('mm-model-v1').catch(()=>null):null;const hit=c&&await c.match(u);if(hit){const h=await hit.arrayBuffer();if(await phOk(name,h))return h;await c.delete(u);}
  const r=await fetch(u.replace('/main/',`/${PHR.rev}/`));if(!r.ok)throw new Error('HTTP '+r.status);const tot=+r.headers.get('content-length')||72705392,rd=r.body.getReader(),ch=[];let n=0;
  while(true){const {done,value}=await rd.read();if(done)break;ch.push(value);n+=value.length;onp&&onp(Math.min(1,n/tot));}
  const b=await new Blob(ch).arrayBuffer();if(!await phOk(name,b))throw new Error('sha');if(c)try{await c.put(u,new Response(b));}catch(e){}return b;}
async function phHas(){try{return !!(await (await caches.open('mm-model-v1')).match(PH.base+'model.int8.onnx'));}catch(e){return false;}}
async function phLoad(onp){if(PH.sess)return;if(PH.loading)return PH.loading;
  return PH.loading=(async()=>{if(!self.ort){await phScript(ORTV+'ort.min.js');ort.env.wasm.wasmPaths=ORTV;ort.env.wasm.numThreads=1;try{ort.env.wasm.proxy=true;}catch(e){}}
    const td=new TextDecoder();const io=JSON.parse(td.decode(await phGet('model-io.json')));PH.tok=[];
    td.decode(await phGet('tokens.txt')).split('\n').forEach(l=>{const m=/^(\S+)\s+(\d+)$/.exec(l.trim());if(m)PH.tok[+m[2]]=m[1];});
    const buf=await phGet('model.int8.onnx',onp);PH.io=io;PH.sess=await ort.InferenceSession.create(new Uint8Array(buf),{executionProviders:['wasm'],graphOptimizationLevel:'all'});})()
    .finally(()=>{PH.loading=null;});}
// النظرة المبكرة تتوقّف وحدها على الأجهزة البطيئة (ms متوسط زمن التشغيل الواحد)
const PEEK={on:true,ms:60,max:110,step:16};
// مقطع كلام واحد: بيتغذّى بالصوت وهو بيتسجّل، والنتيجة بتطلع أول ما القارئ يسكت
class PhSeg{constructor(){this.n=0;this.x=new Float32Array(16000*20);this.fr=[];this.fd=0;this.rows=[];this.q=Promise.resolve();this.st={};
    for(const s of PH.io.states){const n=s.shape.reduce((a,b)=>a*b,1);this.st[s.input]=new ort.Tensor(s.dtype,s.dtype==='int64'?new BigInt64Array(n):new Float32Array(n),s.shape);}
    this.push(new Float32Array(3200));}
  push(y){if(this.n+y.length>this.x.length){const z=new Float32Array((this.n+y.length)*2);z.set(this.x.subarray(0,this.n));this.x=z;}this.x.set(y,this.n);this.n+=y.length;this.pump(false);}
  pump(end){const T=end?Math.floor((this.n+80)/160):Math.max(0,Math.floor((this.n-280)/160)+1);
    if(T>this.fr.length){const a=this.fr.length,off=Math.max(0,a-3),f=fbank(this.x.subarray(off*160,this.n),1);for(let t=a;t<T;t++)this.fr.push(f.d.slice((t-off)*FB.M,(t-off+1)*FB.M));}
    const C=PH.io.chunkFrames,H=PH.io.chunkShift;while(this.fd+C<=this.fr.length||(end&&this.fd<this.fr.length)){const at=this.fd;this.fd+=H;this.q=this.q.then(()=>this.run(at));}
    if(!end&&this.onrows&&!this.pb&&PEEK.on&&PEEK.ms<PEEK.max){const k=Math.floor((this.fr.length-this.fd-13)/PEEK.step);if(k>0&&(this.pf!==this.fd||k>this.pk)){this.pf=this.fd;this.pk=k;this.pb=true;const at=this.fd;this.q=this.q.then(()=>this.peek(at)).finally(()=>{this.pb=false;});}}}
  // نظرة مبكرة: نشغّل النموذج على جزء من المقطع قبل أن يكتمل، من غير أن نغيّر ذاكرته، فنكشف الخطأ أسرع
  async peek(at){if(this.fin||at!==this.fd)return;const n=this.fr.length-at,m=Math.floor((n-13)/4);if(m<1)return;const L=this.rows.length,{o,V}=await this.infer(at,true);if(this.fin||this.rows.length!==L)return;
    const R=this.rows.slice();for(let i=0;i<m&&i<o.dims[1];i++)R.push(o.data.slice(i*V,(i+1)*V));try{this.onrows(this,R);}catch(e){}}
  async infer(at,copy){const io=PH.io,C=io.chunkFrames,M=io.featureDim,b=new Float32Array(C*M).fill(Math.log(1.1920929e-7));for(let i=0;i<C&&at+i<this.fr.length;i++)b.set(this.fr[at+i],i*M);
    let st=this.st;if(copy){st={};for(const k in this.st){const q=this.st[k];st[k]=new ort.Tensor(q.type,q.data.slice(),q.dims);}} // التشغيل ينقل الذاكرة إلى الخيط الآخر، فالنظرة المبكرة تأخذ نسخة
    const z=performance.now(),r=await PH.sess.run({[io.featureInput]:new ort.Tensor('float32',b,[1,C,M]),...st});PEEK.ms=PEEK.ms*.7+(performance.now()-z)*.3;return {r,o:r[io.logProbOutput],V:io.vocabSize};}
  async run(at){const io=PH.io,{r,o,V}=await this.infer(at);
    for(let i=0;i<o.dims[1];i++)this.rows.push(o.data.slice(i*V,(i+1)*V));const ns={};for(const s of io.states)ns[s.input]=r[s.output];this.st=ns;if(this.onrows&&!this.fin)try{this.onrows(this,this.rows);}catch(e){}}
  async end(){this.fin=true;this.push(new Float32Array(8000));this.pump(true);await this.q;const H=heardUnits(phGreedy(this.rows));H.rows=this.rows;H.seg=this;return H;}}
function phGreedy(rows){let p=-1,out=[];rows.forEach((r,t)=>{let b=0;for(let i=1;i<r.length;i++)if(r[i]>r[b])b=i;if(b!==p&&b!==PH.io.blankId)out.push({k:PH.tok[b],t,p:Math.exp(r[b])});p=b;});return out;}
/* الميكروفون وتقطيع الكلام بالسكوت */
const MIC={on:false,ctx:null,st:null,node:null,cb:null,seg:null,id:0};
// k: ترتيب المحاولة. إذا لم يصل أي صوت (صمت تام) جرّبنا إعدادًا آخر، ثم أبلغنا القارئ
async function micStart(cb,k=0){micStop();const id=++MIC.id;MIC.cb=cb;const od=micOrder(),kc=od[k];
  const st=await micOpen([MICC[kc],...od.filter(x=>x!==kc).map(x=>MICC[x])]);
  if(id!==MIC.id){st.getTracks().forEach(t=>t.stop());return;}
  const ctx=new (window.AudioContext||window.webkitAudioContext)();await Promise.race([ctx.resume().catch(()=>{}),new Promise(r=>setTimeout(r,500))]);
  if(id!==MIC.id){st.getTracks().forEach(t=>t.stop());ctx.close();return;}
  const src=ctx.createMediaStreamSource(st),node=ctx.createScriptProcessor(4096,1,1),V=micVad(cb,ctx.sampleRate,()=>id===MIC.id);
  let mx=0,told=false;node.onaudioprocess=e=>{if(id!==MIC.id)return;const d=e.inputBuffer.getChannelData(0);if(mx<.02){for(const v of d)if(v>mx)mx=v;if(mx>=.02){store.set('micK',kc);if(told)cb.alive&&cb.alive();}}V(d);};src.connect(node);node.connect(ctx.destination);
  setTimeout(()=>{if(id!==MIC.id||mx>1e-4)return;if(k<2)micStart(cb,k+1).catch(()=>{told=true;cb.dead&&cb.dead();});else{told=true;cb.dead&&cb.dead();}},k?2500:3500);
  Object.assign(MIC,{on:true,ctx,st,node});}
// تقطيع: بداية كلام لما الصوت يعلى عن الدوشة، ونهاية بعد سكوت ٠٫٩ ثانية
function micVad(cb,sr,alive){let noise=.004,pre=[],seg=null,quiet=0,voiced=0,ch=Promise.resolve(),carry=new Float32Array(0);const k=sr/16000;
  return d=>{ // إعادة عيّنة لـ16k (متوسط بسيط بيقلل التداخل)
    const a=new Float32Array(carry.length+d.length);a.set(carry);a.set(d,carry.length);const N=Math.floor((a.length-1)/k);const y=new Float32Array(Math.max(0,N));
    for(let i=0;i<N;i++){const s=i*k,e=Math.min(a.length,s+k);let v=0,c=0;for(let j=Math.floor(s);j<e;j++){v+=a[j];c++;}y[i]=v/c;}carry=a.slice(Math.floor(N*k));
    let e=0;for(const v of y)e+=v*v;e=Math.sqrt(e/(y.length||1));const dt=y.length/16000;const loud=e>Math.max(.006,noise*3);cb.level&&cb.level(Math.min(1,e*8));
    if(!loud&&!seg)noise=noise*.95+e*.05;
    if(!seg){pre.push(y);while(pre.length>3)pre.shift();if(loud){seg=new PhSeg();if(cb.part)seg.onrows=(g,R)=>{if(alive())cb.part(g,R);};pre.forEach(p=>seg.push(p));pre=[];quiet=0;voiced=dt;cb.start&&cb.start();}return;}
    seg.push(y);if(loud){quiet=0;voiced+=dt;}else quiet+=dt;
    if(quiet>=.9||seg.n>16000*45){const s=seg,vd=voiced;seg=null;if(vd>=.25){cb.busy&&cb.busy(true);const pr=s.end();ch=ch.then(()=>pr).then(H=>{if(alive()){cb.busy&&cb.busy(false);cb.seg(H);}}).catch(()=>{if(alive())cb.busy&&cb.busy(false);});}else cb.drop&&cb.drop();}};}
function micStop(){MIC.id++;MIC.on=false;try{MIC.node&&(MIC.node.onaudioprocess=null,MIC.node.disconnect());}catch(e){}try{MIC.st&&MIC.st.getTracks().forEach(t=>t.stop());}catch(e){}try{MIC.ctx&&MIC.ctx.close();}catch(e){}MIC.node=MIC.st=MIC.ctx=null;}

/* ===== النطق المتوقّع من نص المصحف (رواية حفص) ===== */
const MUQ={'ا':'ءَلِف','ل':'لَام','م':'مِيم','ص':'صَاد','ر':'رَا','ك':'كَاف','ه':'هَا','ي':'يَا','ى':'يَا','ع':'عَين','ط':'طَا','س':'سِين','ح':'حَا','ق':'قَاف','ن':'نُون'};
const MUQ1=new Set([2,3,7,10,11,12,13,14,15,19,20,26,27,28,29,30,31,32,36,38,40,41,42,43,44,45,46,50,68]);
const isMuq=(s,a,wi)=>wi===0&&((a===1&&MUQ1.has(s))||(s===42&&a===2));
const V3={'َ':'a','ُ':'u','ِ':'i'},TAN={'ً':'a','ٌ':'u','ٍ':'i'};
const HAM='ءأإؤئ';
function pLetters(w){const o=[];let c=null;w=w.replace(/آ/g,'آ');
  for(const ch of w){if(/[ء-غف-يٱ]/.test(ch)){c={b:ch,m:''};o.push(c);}
    else if(ch==='ـ'){c={b:'ـ',m:''};o.push(c);}else if(c)c.m+=ch;}
  // ألف خنجرية أو همزة على كشيدة
  return o.filter(x=>x.b!=='ـ'||/[َٰٕٔ-ِۥۦۧ]/.test(x.m));}
// كل وحدة: c حرف، v حركة (a/u/i أو '')، L مد، w رقم الكلمة، opt اختياري
function expectUnits(wordsArr,s,a){const U=[];const W=wordsArr.map(pLetters);let lastV='';
  const push=(c,v,L,w,x)=>{U.push(Object.assign({c,v,L:!!L,w,sh:false},x||{}));lastV=v;};
  const longPrev=w=>{const u=U[U.length-1];if(u&&u.v)u.L=true;};
  W.forEach((ls,wi)=>{
    if(isMuq(s,a,wi)){ls.forEach(l=>{const n=MUQ[l.b];if(!n)return;let k=0;const p=[...n];while(k<p.length){const c=p[k++];let v='',L=false;if(V3[p[k]]){v=V3[p[k++]];if((v==='a'&&p[k]==='ا')||(v==='i'&&p[k]==='ي')||(v==='u'&&p[k]==='و')){L=true;k++;}}push(c,v,L,wi,{muq:true});}});return;}
    ls.forEach((l,i)=>{const m=l.m,nx=ls[i+1]||null,nw=W[wi+1]&&W[wi+1][0],fin=i===ls.length-1;
      const sh=m.includes('ّ');let v='',tan='';for(const ch of m){if(V3[ch])v=V3[ch];if(TAN[ch])tan=TAN[ch];}
      const dag=m.includes('ٰ'),sil=m.includes('۟'),sk=/[ْۡ]/.test(m);
      let c=l.b;
      if(sil&&!v)return;                                   // حرف لا ينطق
      if(c==='ٱ'){if(U.length===0){ // بداية الكلام بهمزة وصل
          let hv='i';if(nx&&nx.b==='ل'&&!V3[[...nx.m].find(x=>V3[x])||''])hv='a';else{const t=ls.filter((x,q)=>q>0&&[...x.m].some(y=>V3[y]));const f=t[0]?[...t[0].m].find(y=>V3[y]):'';if(V3[f]==='u')hv='u';}
          if(nx&&nx.b==='ل'&&nx.m.includes('ّ'))hv='a';
          push('ء',hv,false,wi,{wasl:true,opt:true});}
        else{const u=U[U.length-1];if(u.tn){u.v='i';u.opt=true;u.tn=false;u.any=true;}else if(u.L){u.L=false;u.Lopt=true;}}
        return;}
      if(c==='ـ'){if(dag){longPrev();return;}if(/[ٕٔ]/.test(m))c='ء';else if(/[ۥۦۧ]/.test(m)){longPrev();return;}else return;}
      if(/[ٕٔ]/.test(m)&&'اوىي'.includes(c))c='ء';
      if(HAM.includes(c)){c='ء';}
      else if(c==='ا'){if(v||tan){if(tan){return;}c='ء';}else{if(lastV==='a')longPrev();return;}}
      else if(c==='ى'||c==='ي'){if(dag&&!v&&!sh){if(lastV==='a')longPrev();else if(lastV==='i')longPrev();return;}
        if(!v&&!sh&&!tan&&!sk){if(lastV==='a'||lastV==='i'){if(lastV==='a'&&c==='ي'){push('ي','',false,wi,{soft:true});return;}longPrev();}return;}c='ي';}
      else if(c==='و'){if(dag&&!v&&!sh){if(lastV==='a')longPrev();return;}
        if(!v&&!sh&&!tan&&!sk){if(lastV==='u')longPrev();else if(lastV==='a')push('و','',false,wi,{soft:true});return;}}
      if(c==='ة')c='ت';
      // حرف بلا أي علامة قبل حرف مشدّد: مدغم
      const nxt=nx||nw;const nxSh=nxt&&nxt.m.includes('ّ');
      if(!v&&!tan&&!sh&&!sk&&!dag&&nxSh&&c!=='م'&&c!=='ن'){return;}
      if(c==='ل'&&!v&&!sh&&!sk&&!dag&&nx&&nx.b==='ل')return;
      const ex={sh};if(l.b==='ة')ex.ta=true;
      if(c==='ن'&&!v&&!tan&&!sh){ex.nun=true;ex.opt=!!(nxt&&(nxSh||'يرملون'.includes(nxt.b))&&!sk);}
      if(c==='م'&&!v&&!sh&&nxt&&nxSh)ex.opt=true;
      const imala=m.includes('۪')||m.includes('۫')||m.includes('۬')||m.includes('ۜ');if(imala)ex.skip=true;
      push(c,tan||v,dag||/[ۥۦ]/.test(m),wi,ex);
      if(tan){const u=U[U.length-1];u.endv=true;U.push({c:'ن',v:'',L:false,w:wi,nun:true,opt:true,tn:true});if(tan==='a')u.Lopt=true;}
      if(fin&&v)U[U.length-1].endv=true;
      if(fin&&l.b==='ة')U[U.length-1].ta=true;});
    // واو/ألف الجماعة والألف الأخيرة لا تؤثر
    lastV=U.length?U[U.length-1].v:'';
  });
  // آخر الآية: وقف
  let k=U.length-1;if(U[k]&&U[k].tn)k--;if(U[k])U[k].endv=true;
  return U;}
/* رموز النموذج -> وحدات */
function heardUnits(toks){const o=[];let c=null,lastCh='',lastC='';
  toks.forEach((tk,ti)=>{for(const ch of tk.k){
    if('ڇؙ۪ۜـ'.includes(ch)){lastCh=ch;continue;}
    if(V3[ch]){if(c&&!c.v)c.v=V3[ch];else{c={c:'?',v:V3[ch],L:false,t:tk.t,p:tk.p};o.push(c);}if(c)c.p=Math.min(c.p,tk.p),c.t2=tk.t;lastCh=ch;continue;}
    if(ch==='ا'||ch==='ۥ'||ch==='ۦ'){if(c&&c.v){c.L=true;c.t2=tk.t;}else if(c){c.v=ch==='ا'?'a':ch==='ۥ'?'u':'i';c.L=true;}lastCh=ch;continue;}
    let b=ch==='ٲ'?'ء':ch;
    if(c&&!c.v&&c.raw===b&&lastCh===ch){c.sh=true;c.t2=tk.t;continue;}
    c={c:b==='ں'?'ن':b==='۾'?'م':b,raw:b,v:'',L:false,t:tk.t,t2:tk.t,p:tk.p};o.push(c);lastCh=ch;}});
  return o;}
const NEAR=['صس','ضدظ','طت','ظذز','ثسذ','قك','حه','عءا','ذز','غخ','زس'];
function cCost(e,h){if(e.c===h.c)return 0;if(e.nun&&h.c==='م')return 0;if(e.nun&&(h.c==='و'||h.c==='ي'))return .3;if(e.ta&&h.c==='ه')return 0;
  return NEAR.some(g=>g.includes(e.c)&&g.includes(h.c))?.8:1.2;}
function vCost(e,h){if(e.v===h.v)return 0;if(!h.v&&(e.endv))return .05;if(e.any)return 0;if(!e.v&&h.v)return .6;return .7;}
// محاذاة جزئية: القارئ ممكن يرجع كام كلمة، أو يقف في أي مكان. starts: [{u: أول وحدة, pen}]
function alignSeg(E,H,starts){const n=E.length,m=H.length,I=1e9,D=[],B=[];for(let i=0;i<=n;i++){D.push(new Float32Array(m+1).fill(I));B.push(new Uint8Array(m+1));}
  const del=e=>e.opt?.05:e.soft?.6:1;starts.forEach(s=>{D[s.u][0]=Math.min(D[s.u][0],s.pen);B[s.u][0]=3;});
  for(let i=0;i<=n;i++){if(i&&D[i-1][0]+del(E[i-1])<D[i][0]){D[i][0]=D[i-1][0]+del(E[i-1]);B[i][0]=1;}
    for(let j=1;j<=m;j++){let b=D[i][j-1]+1,k=2;if(i){const e=E[i-1],h=H[j-1];const d=D[i-1][j]+del(e),s=D[i-1][j-1]+cCost(e,h)+vCost(e,h);if(d<b){b=d;k=1;}if(s<=b){b=s;k=0;}}D[i][j]=b;B[i][j]=k;}}
  let end=0,best=I;for(let i=0;i<=n;i++){const cutWord=i>0&&i<n&&E[i].w===E[i-1].w?.4:0;const c=D[i][m]+cutWord;if(c<best-1e-6){best=c;end=i;}}
  const P=[];let i=end,j=m;while(j>0||B[i][j]!==3){const b=B[i][j];if(j===0&&b===3)break;if(b===0)P.push([--i,--j]);else if(b===1)P.push([--i,-1]);else P.push([i-1,--j,1]);if(i<0)break;}
  return {cost:best,from:i,end,P:P.reverse()};}
const VN={a:'فتحة',u:'ضمة',i:'كسرة','':'سكون'},VC={a:'\u064E',u:'\u064F',i:'\u0650','':'\u0652'};
const HUMAN=['صس','ضد','طت','ظز','ذز','ثس','قك','حه','عء','ظض','ثت','ذد','غخ'];
/* الحكم على كل كلمة: ok | review | err | skipped
   غلط = النموذج متأكد جداً بس. أي شك = "راجِع" ومايوقّفش القارئ */
const TH={haraka:.95,letter:.98};
function judge(E,H,starts){const A=alignSeg(E,H,starts),W={};const get=w=>W[w]=W[w]||{n:0,hit:0,miss:0,add:0,sub:0,iss:[]};
  for(const [i,j,ins] of A.P){if(ins){if(i>=A.from&&i>=0)get(E[i].w).add++;continue;}const e=E[i],g=get(e.w);if(!e.opt)g.n++;
    if(j<0){if(!e.opt)g.miss++;continue;}g.hit++;if(e.skip)continue;const h=H[j],cc=cCost(e,h),vc=vCost(e,h);
    if(cc>.3){g.sub++;g.iss.push({k:'letter',e,h,sure:h.p>=TH.letter&&HUMAN.some(x=>x.includes(e.c)&&x.includes(h.c))});}
    else if(vc>.1)g.iss.push({k:'haraka',e,h,sure:h.p>=TH.haraka});}
  const out={};Object.keys(W).map(Number).sort((a,b)=>a-b).forEach(w=>{const g=W[w];let v='ok',is=g.iss.find(x=>x.sure)||g.iss[0]||null;
    if(!g.hit)v='skipped';else if(g.n>=2&&(g.sub+g.miss)/g.n>=.6)v='wrong';else if(is&&is.sure&&g.add<=2)v='err';else if(is||g.miss>0&&g.n>2||g.add>2)v='review';out[w]={v,is};});
  return {words:out,rel:A.cost/Math.max(1,H.length),from:A.from,end:A.end,P:A.P};}
function issueText(is){if(!is)return '';const {e,h}=is;if(is.k==='del')return `الحرف «${e.c}» لم يُسمع`;if(is.k==='suk')return `«${e.c}${VC[e.v]}» نُطق ساكنًا، والصواب: ${VN[e.v]}`;return is.k==='letter'?`الحرف «${e.c}» نُطق قريبًا من «${h.c}»`:`«${e.c}${VC[e.v]}» الصواب فيه: ${VN[e.v]}، والمسموع: ${VN[h.v]}`;}
const phStrip=w=>w.replace(/[\u06D6-\u06DB\u06DD\u06DE\u06E9\uFEFF]/g,'');

/* ===== التحقق الدقيق: كل حرف وحركة، "اللي المفروض" ضد "الغلط المحتمل" على الصوت نفسه ===== */
const GV=['','a','u','i'],GC='ءبتثجحخدذرزسشصضطظعغفقكلمنهوي';const gId=(c,v)=>1+GC.indexOf(c)*4+GV.indexOf(v),GN=1+GC.length*4;
let GMAP=null;
function gMap(){if(GMAP)return GMAP;return GMAP=PH.tok.map((k,i)=>{if(i===PH.io.blankId||k==='<blank>')return 0;let c='',v='';for(const ch of k){const b=ch==='ٲ'?'ء':ch==='ں'?'ن':ch==='۾'?'م':ch;if(!c&&GC.includes(b))c=b;if(V3[ch])v=V3[ch];if(ch==='۪')v='i';}return c?gId(c,v):0;});}
// صفوف النموذج -> احتمال (حرف+حركة) لكل إطار. المد والغنة والقلقلة مالهمش دور هنا
function gRows(rows){const m=gMap();return rows.map(r=>{const o=new Float32Array(GN).fill(1e-9);for(let i=0;i<r.length;i++)if(m[i]!==undefined)o[m[i]]+=Math.exp(r[i]);return o;});}
const NUNS=['ن','م','و','ي','ل','ر'];
function gSet(e,strictEnd){const cs=e.nun?NUNS:e.ta&&e.endv?['ت','ه']:[e.c],vs=[e.v];if(e.endv&&!strictEnd)vs.push('');if(e.any)return cs.flatMap(c=>GV.map(v=>gId(c,v)));
  if(e.c==='ء'&&e.wasl)return GV.map(v=>gId('ء',v));return cs.flatMap(c=>vs.map(v=>gId(c,v)));}
const em=(r,set)=>{let s=0;for(const i of set)s+=r[i];return Math.log(s);};
const hits=(a,b)=>a.some(x=>b.includes(x));
// محاذاة كل وحدة بزمنها (Viterbi)
function gAlign(G,E){const n=E.length,T=G.length,S=2*n+1,NI=-1e9,sets=E.map(e=>gSet(e)),cl=sets.map((s,i)=>i&&hits(s,sets[i-1]));let p=new Float64Array(S).fill(NI);const B=[];
  const start=[0,1];for(let i=0;i<n&&E[i].opt;i++)start.push(2*i+2,2*i+3);
  for(let t=0;t<T;t++){const c=new Float64Array(S).fill(NI),b=new Int16Array(S).fill(-1);const bl=Math.log(G[t][0]);
    for(let s=0;s<S;s++){let best=NI,k=-1;const tr=q=>{if(q>=0&&p[q]>best){best=p[q];k=q;}};
      if(t===0){if(start.includes(s)){best=0;k=s;}}else{tr(s);tr(s-1);if(s&1){const i=s>>1;if(i&&!cl[i])tr(s-2);let j=i-1;while(j>=0&&E[j].opt){tr(2*j);if(j&&!hits(sets[i],sets[j-1]))tr(2*j-1);j--;}}}
      if(k<0)continue;c[s]=best+(s&1?em(G[t],sets[s>>1]):bl);b[s]=k;}
    p=c;B.push(b);}
  let e=S-1,bs=p[S-1];for(let j=n-1,s=S-2;j>=0;j--,s-=2){if(p[s]>bs){bs=p[s];e=s;}if(p[2*j]>bs&&E[j].opt){bs=p[2*j];e=2*j;}if(!E[j].opt)break;}
  const at=E.map(()=>null);let s=e;for(let t=T-1;t>=0;t--){if(s&1){const i=s>>1;if(!at[i])at[i]=[t,t];at[i][0]=t;}s=B[t][s];}
  return {score:bs,at};}
// احتمال تسلسل (مجموعات) على مقطع زمني
function gFwd(G,a,b,sets){const n=sets.length,S=2*n+1,NI=-Infinity,la=(x,y)=>x===NI?y:y===NI?x:x>y?x+Math.log1p(Math.exp(y-x)):y+Math.log1p(Math.exp(x-y));const cl=sets.map((s,i)=>i&&hits(s,sets[i-1]));
  let p=null;for(let t=a;t<=b;t++){const c=new Float64Array(S).fill(NI),bl=Math.log(G[t][0]);
    for(let s=0;s<S;s++){let v=NI;if(!p){if(s<2)v=0;}else{v=p[s];if(s)v=la(v,p[s-1]);if(s&1&&s>2&&!cl[s>>1])v=la(v,p[s-2]);}if(v!==NI)c[s]=v+(s&1?em(G[t],sets[s>>1]):bl);}
    p=c;}return p?la(p[S-1],S>1?p[S-2]:NI):NI;}
const SIM={ص:'س',س:'صث',ض:'دظ',د:'ضذت',ط:'ت',ت:'طد',ظ:'زضذ',ذ:'زدظ',ز:'ذظ',ث:'ست',ق:'كغ',ك:'ق',ح:'هخ',ه:'حء',ع:'ءح',ء:'عه',غ:'خق',خ:'غح',ش:'س',ج:'شد',ل:'رن',ر:'لغ',ن:'م',م:'ن',ب:'',ف:'',و:'',ي:''};
/* لكل وحدة: أقوى غلط محتمل ودرجته (كل ما زادت = النموذج شايف الغلط أقرب من الصح) */
function gCheck(G,E){const A=gAlign(G,E);const act=E.map((e,i)=>i).filter(i=>A.at[i]);const out=[];
  act.forEach((ui,k)=>{const e=E[ui];if(e.skip||e.opt||e.wasl||e.muq)return;const lo=Math.max(0,k-2),hi=Math.min(act.length-1,k+2);
    const a=lo?Math.min(A.at[act[lo]][0],A.at[act[lo-1]][1]+1):0,b=hi<act.length-1?Math.max(A.at[act[hi]][1],A.at[act[hi+1]][0]-1):G.length-1;
    const nx=act[k+1],gap=nx===undefined?99:A.at[nx][0]-A.at[ui][1];
    const sets=act.slice(lo,hi+1).map(i=>gSet(E[i])),q=k-lo;const base=gFwd(G,a,b,sets);const tr=(m)=>{const s=sets.slice();if(m===null)s.splice(q,1);else s[q]=m;return (s.length?gFwd(G,a,b,s):gFwd(G,a,b,[]))-base;};
    const cs=e.nun?['ن']:e.ta&&e.endv?['ت','ه']:[e.c],r={c:e.c+e.v,u:ui,w:e.w,gap,t:A.at[ui][0]};
    r.h=-99;for(const v of GV){if(v===e.v||(v===''&&e.endv))continue;if(e.any)continue;const x=tr(cs.map(c=>gId(c,v)));if(x>r.h){r.h=x;r.hv=v;}}
    if(e.endv&&e.v){const s=sets.slice();s[q]=gSet(e,true);const st=gFwd(G,a,b,s);r.s=tr(cs.map(c=>gId(c,'')))+base-st;} // آخر حركة اتسكّنت
    r.l=-99;if(!e.nun)for(const c of SIM[e.c]||''){if(cs.includes(c))continue;const x=tr([...new Set([gId(c,e.v),...(e.endv?[gId(c,'')]:[])])]);if(x>r.l){r.l=x;r.lc=c;}}
    r.d=e.nun&&!e.v?-99:tr(null);out.push(r);});
  return {A,out};}
/* ===== الحكم النهائي على الكلمة =====
   شجر قرار صغير (nutq-gb.json) متدرّب على ١٥٣٣ تسجيل فيها أخطاء حقيقية (QuranMB.v2، رخصة غير تجارية) + تلاوات مشايخ صحيحة */
let GB=null;const GBT={red:.77,red2:.45,org:.3};
const gbTree=(t,x)=>{while(typeof t!=='number')t=x[t[0]]<t[1]?t[2]:t[3];return t;};
const gbPred=x=>{let s=GB.b0;for(const t of GB.trees)s+=gbTree(t,x);return 1/(1+Math.exp(-s));};
// خصائص كل كلمة (نفس الترتيب اللي اتدرّب عليه — ماتغيّروش من غير تدريب جديد)
function wordFeats(G,E,base,H,C){const A=alignSeg(E,H,[{u:0,pen:0}]),W={},ws=[...new Set(E.map(e=>e.w))],cnt={};const gc=w=>cnt[w]=cnt[w]||{s:0,m:0,a:0};
  for(const [i,j,ins] of A.P){if(ins){if(i>=0&&E[i])gc(E[i].w).a++;continue;}if(j<0){if(!E[i].opt)gc(E[i].w).m++;}else if(cCost(E[i],H[j])>.3)gc(E[i].w).s++;}
  const z=v=>v===undefined?-20:v;
  ws.forEach((w,q)=>{const us=C.out.filter(u=>u.w===w),top=k=>us.map(u=>Math.max(-20,z(u[k]))).sort((a,b)=>b-a),h=top('h'),l=top('l'),d=top('d'),s=us.filter(u=>u.gap<8).map(u=>Math.max(-20,z(u.s))).sort((a,b)=>b-a),cs=[];
    E.forEach((e,i)=>{if(e.w!==w||!C.A.at[i]||e.opt||e.wasl)return;const [a,b]=C.A.at[i],st=gSet(e);let m=0;for(let t=a;t<=b;t++){let p=0;for(const y of st)p+=G[t][y];if(p>m)m=p;}cs.push(m);});
    const c=cnt[w]||{s:0,m:0,a:0},b=base[w]||{v:'skipped'},is=b.is;
    W[w]=[z(h[0]),z(l[0]),z(d[0]),z(s[0]),z(h[1]),z(l[1]),c.s,c.m,c.a,is&&is.k==='letter'?1:0,is&&is.k==='haraka'?1:0,is?is.h.p:0,b.v==='review'?1:0,['err','wrong','skipped'].includes(b.v)?1:0,cs.length?Math.min(...cs):0,cs.length?cs.reduce((x,y)=>x+y,0)/cs.length:0,us.length,q===0?1:0,q===ws.length-1?1:0,0,0,E.some(e=>e.w===w&&'ضظذثصطقحعغ'.includes(e.c))?1:0,0,0];});
  ws.forEach((w,q)=>{const p=W[ws[q-1]],n=W[ws[q+1]];W[w][22]=Math.max(p?p[0]:-20,n?n[0]:-20);W[w][23]=Math.max(p?p[1]:-20,n?n[1]:-20);});
  return W;}
// يعيد الحكم على كلمات R باستخدام الصوت نفسه. لو حصلت أي مشكلة يفضل الحكم الأول
function refine(R,E,H,rows){if(!GB||!rows||R.end-R.from<2)return R;try{const t0=Math.max(0,H[0].t-3),G=gRows(rows.slice(t0)),E2=E.slice(R.from,R.end),b=judge(E2,H,[{u:0,pen:0}]).words,C=gCheck(G,E2),W=wordFeats(G,E2,b,H,C);
  for(const k in R.words){const r=R.words[k],w=+k;if(!W[w]||r.v==='skipped'||r.v==='wrong'||E2.some(e=>e.w===w&&e.muq))continue;const p=gbPred(W[w]);r.p=p;const was=r.v;r.v=p>=GBT.red||(was==='err'&&p>=GBT.red2)?'err':p>=GBT.org?'review':'ok';
    if(r.v==='ok'){r.is=null;continue;}let m=r.is?0:-1e9,is=r.is;for(const u of C.out)if(u.w===w){const e=E2[u.u];for(const [s,x] of [[u.h,{k:'haraka',e,h:{v:u.hv}}],[u.l,{k:'letter',e,h:{c:u.lc}}],[u.d-2,{k:'del',e}],[u.gap<8&&u.s!==undefined?u.s-2:-99,{k:'suk',e}]])if(s>m){m=s;is=x;}}r.is=is;}
  }catch(e){}return R;}

/* ===== المتابعة أثناء القراءة: يحكم على الكلمة بعد كلمة أو كلمتين منها، ولا ينتظر السكوت =====
   النافذة صغيرة: كل كلمة تُحسم (صحيحة) نبدأ بعدها، فلا نرجع إلى أول المقطع مرة أخرى.
   o: {w الكلمة الحالية، lo، hi، exp(from,to)، head(w)، thr حد الإيقاف} */
const goodP=(E,H,[i,j,ins])=>!ins&&j>=0&&cCost(E[i],H[j])<=.3;
// f1/f2: احتمال الخطأ الذي يكفي للإيقاف بعد حرف أو حرفين فقط من الكلمة التالية، n1: يكفي للإيقاف من أول مرة، sil: سكتة (إطارات) تعني أن الكلمة انتهت
const LIVE={look:3,commit:5,rel:.45,min:4,far:10,n:2,af1:.2,af2:.35,look0:1,f0:.6,f1:.7,f2:.6,n1:.6,sil:8,fs:3};
function liveHead(H,fat){for(const ws of fat?[LIVE.A]:[LIVE.A,LIVE.B]){const X=expectUnits(ws,0,0);if(H.length<X.length+3){if(H.length&&alignSeg(X,H,[{u:0,pen:0}]).cost/H.length<.38)return null;}
    const a=alignSeg(X,H.slice(0,X.length),[{u:0,pen:0}]);if(a.cost/X.length<.3)H=H.slice(Math.min(H.length,a.P.filter(p=>p[1]>=0).length));}return H;}
LIVE.A=['أَعُوذُ','بِٱللَّهِ','مِنَ','ٱلشَّيْطَٰنِ','ٱلرَّجِيمِ'];LIVE.B=['بِسْمِ','ٱللَّهِ','ٱلرَّحْمَٰنِ','ٱلرَّحِيمِ'];
// ثواني الصوت المسموع بين إطارين في مقطع الميكروفون (للتفريق بين كلمة تُركت وكلمة لم يلتقطها النموذج)
function segVoiced(g,a,b){const x=g.x,F=320;let pk=0,c=0;const s=Math.max(3200,Math.round(a*640)),e=Math.min(g.n,Math.round(b*640)),en=i=>{let v=0;for(let k=i;k<i+F;k++)v+=x[k]*x[k];return Math.sqrt(v/F);};
  for(let i=Math.max(3200,s-32000);i+F<=e;i+=F)pk=Math.max(pk,en(i));let z=0,af=-1;
  for(let i=s;i+F<=e;i+=F)if(en(i)>pk*.12){c++;if(z>=10)af=0;z=0;if(af>=0)af++;}else z++;return {v:c*.02,after:af*.02};} // after: الصوت بعد آخر وقفة
// هل النقص في الكلمة w مكانه صوت مسموع بلا حروف؟ إذن النموذج لم يلتقطه، ولا نتّهم القارئ
function dropGap(P,E,H,w,vo,pt=-1){if(!vo)return false;const k0=P.findIndex(p=>!p[2]&&p[0]>=0&&E[p[0]].w===w&&!E[p[0]].opt&&!goodP(E,H,p));if(k0<0)return false;let a=-1,b=-1,m=0;for(let k=k0-1;k>=0;k--)if(goodP(E,H,P[k])){a=P[k][1];break;}
  for(let k=k0;k<P.length;k++){if(goodP(E,H,P[k])){b=P[k][1];break;}if(!P[k][2]&&!E[P[k][0]].opt)m++;}if(b<0||(a<0&&pt<0))return false;
  for(let q=Math.max(a,0);q<b;q++)if(H[q+1].t-H[q].t>=15&&vo((H[q].t2||H[q].t)+3,H[q+1].t-1).v>=.45)return true;const n=H[b],to=n.t2-n.t>=15?n.t2:n.t;const A=H[a],fr=a<0?pt:A.t2-A.t>=15?A.t:A.t2||A.t;return vo(fr,to).after>=(m>1?LIVE.af2:LIVE.af1);}
class NqLive{constructor(o){Object.assign(this,{t0:-1,cand:null,off:0,head1:true,thr:.45},o);}
  tick(rows){const out={marks:[],stop:null};let H=heardUnits(phGreedy(rows));const lu=H[H.length-1],quiet=!!(LIVE.sil&&lu&&rows.length-1-lu.t2>=LIVE.sil);if(!quiet)H.pop();H=H.filter(h=>h.t>=this.t0);if(H.length<LIVE.min)return out;
    const hd=this.head1&&this.head&&this.head(this.w);if(hd){H=liveHead(H,hd.fat);if(!H||H.length<LIVE.min)return out;}
    const E=this.exp(Math.max(this.lo,this.w-12),Math.min(this.hi,this.w+Math.ceil(H.length/2)+6));if(!E.length)return out;
    const st=[];E.forEach((u,i)=>{if((i===0||E[i-1].w!==u.w)&&u.w<=this.w)st.push({u:i,pen:u.w===this.w?0:.6});});const R=judge(E,H,st);
    // نهاية النص، أو «صدق الله العظيم»
    if(H.length>=4&&alignSeg(NQ_ENDU(),H.slice(-Math.min(H.length,8)),[{u:0,pen:0}]).cost/Math.min(H.length,8)<.25)return out;
    const flag=(w,type,is,now)=>{const key=type==='far'?'far':w;if(this.cand&&this.cand.w===key)this.cand.n++;else this.cand={w:key,n:1};if(now||this.cand.n>=LIVE.n)out.stop={w,type,is};return out;};
    if(R.rel>LIVE.rel){if(H.length<10)return out;if(this.voiced)for(let q=0;q+1<H.length;q++)if(H[q+1].t-H[q].t>=45&&this.voiced((H[q].t2||H[q].t)+3,H[q+1].t-1).v>=1.8)return out;if(this.back(E,H,-1,this.w))return out;
      const F=this.exp(this.w,Math.min(this.hi,this.w+60)),a=alignSeg(F,H,F.map((u,i)=>({u:i,pen:0})).filter(x=>x.u&&F[x.u-1].w!==F[x.u].w&&F[x.u].w>this.w));
      if(a.cost/H.length<.28)return flag(this.w,'skip',null);if(H.length<LIVE.far)return out;let f=this.w;while(f<this.hi-1&&R.words[f]&&['ok','review'].includes(R.words[f].v))f++;return flag(f,'far',null);}
    const last={},first={},good=[];let g=0;for(let k=R.P.length-1;k>=0;k--){const p=R.P[k];if(p[2]||p[0]<0)continue;const w=E[p[0]].w;if(!(w in last))last[w]=g;if(p[1]>=0)first[w]=p[1];if(goodP(E,H,p))g++;}
    const ks=Object.keys(R.words).map(Number).sort((a,b)=>a-b).filter(w=>w>=this.w&&last[w]>=(quiet?0:LIVE.look0||LIVE.look));if(!ks.length)return out;
    refine(R,E,H,rows);
    for(const w of ks){const r=R.words[w],g=last[w],pr=r.v==='skipped'||r.v==='wrong'?(g>=LIVE.fs?1:0):r.p||0;
      if(g<LIVE.look){const pt=R.P.filter(p=>!p[2]&&p[0]>=0&&E[p[0]].w===w).pop(),full=!E.some((u,i)=>i>pt[0]&&u.w===w&&!u.opt);if(!full||!(pr>=(g>=2?LIVE.f2:g>=1?LIVE.f1:LIVE.f0||9)))break;}
      const bad=!(this.same&&this.same(E,H,R.P,w))&&(['err','wrong','skipped'].includes(r.v)||((r.p||0)>=this.thr&&!(this.seen&&this.seen(w)))); // same: أعاد كلمة صُحّحت، ونطقها مطابق
      if(bad&&(r.v==='skipped'||r.v==='wrong'||(r.is&&r.is.k==='del'))&&dropGap(R.P,E,H,w,this.voiced,this.pt)){r.v='review';out.marks.push({w,v:'review',is:null});}
      else if(bad){let lj=-1;for(const p of R.P)if(!p[2]&&p[0]>=0&&E[p[0]].w===w)lj=Math.max(lj,p[1]);if(this.back(E,H,lj,w))return out;
        return flag(w,r.v==='skipped'?'skip':r.v==='review'?'doubt':'wrong',r.v==='wrong'?null:r.is,pr>=LIVE.n1);}
      if(last[w]<LIVE.commit)break;const nx=first[w+1];if(nx===undefined)continue; // الكلمة التالية لم تُسمع: نفحصها قبل أن نتقدّم
      out.marks.push({w,v:r.v,is:r.is});this.w=w+1;this.t0=H[nx].t;{const z=H[nx-1];if(z)this.pt=z.t2-z.t>=15?z.t:z.t2||z.t;}this.head1=false;this.cand=null;}
    return out;}
  // رجع القارئ وأعاد من عند الكلمة أو قبلها (تصحيح لنفسه): نتابعه من مكان الإعادة
  back(E,H,lj,w){const n=8;if(H.length-lj-1<n)return false;const h=H.slice(-n),st=[];E.forEach((u,i)=>{if((i===0||E[i-1].w!==u.w)&&u.w<=w)st.push({u:i,pen:0});});if(lj<0&&H.length<=n+2)return false;
    const a=alignSeg(E,h,st);if(a.cost/n>=.2)return false;this.t0=h[0].t;this.w=Math.min(this.w,E[a.from]?E[a.from].w:this.w);this.cand=null;this.head1=false;return true;}}
const NQ_ENDU=()=>NQ_ENDU.u||(NQ_ENDU.u=expectUnits(['صَدَقَ','ٱللَّهُ','ٱلْعَظِيمُ'],0,0));

/* ===== أحكام التجويد بالزمن: مد وغنّة وقلقلة (ملاحظات فقط، لا توقف القراءة) =====
   أماكن الأحكام من tajweed.json (مرجع مشروع tilawa، رخصة MIT). النموذج يعطينا متى بدأ كل حرف (٤٠ مللي للإطار)،
   فنقيس طول المد والغنّة مقسومًا على سرعة القارئ نفسه. الحدود من تلاوات المشايخ، والاختبار على متعلّمين (qdat_bench). */
let TJR=null;const TJV={'\u064E':'a','\u0650':'i','\u064F':'u'},TJT={g:2.7,k:2.75,m3:4.1,m4:5.5,q:.5,z:2.8};
async function tjLoad(){if(!TJR)TJR=(await (await fetch('tajweed.json')).json()).a;return TJR;}
// رموز النموذج -> [صوت، بداية، نهاية]؛ حرف المد يطيل الحركة السابقة
function tjToks(tk){const o=[];for(const {k,t} of tk){let b='';for(const c of k){if('ڇؙ۪ۜـ'.includes(c))continue;const v=TJV[c];if(v){o.push([v,b?t+1:t,t+1]);b='';}
      else if('اۥۦ'.includes(c)){const l=o[o.length-1];if(l&&'aiuAIU'.includes(l[0])){l[0]=l[0].toUpperCase();l[2]=t;}}
      else{const s=c==='ٲ'?'ء':c==='۾'?'م':c;if(s!==b){o.push([s,t,t]);b=s;}}}}return o;}
// مرجع آيات متتابعة: [{c صوت، k حكم، w رقم الكلمة}]
function tjRef(list){const R=[];for(const {s,a,w0,n} of list){const r=TJR&&TJR[s]&&TJR[s][a];if(!r||r[2]!==n)return null;const rule={};let p=0;if(r[1])r[1].split(' ').forEach(x=>{p+=parseInt(x.slice(0,-1),36);rule[p]=x.slice(-1);});
    let w=w0;[...r[0]].forEach((c,i)=>{if(c==='|'){w++;return;}R.push({c,k:rule[i]||'',w});});}return R;}
function tjAlign(R,h){const n=R.length,m=h.length,V='aiuAIU',N='نںم',D=[],B=[];const sub=(r,x)=>r===x?0:V.includes(r)&&V.includes(x)?(r.toLowerCase()===x.toLowerCase()?.3:.7):N.includes(r)&&N.includes(x)?.3:V.includes(r)!==V.includes(x)?1.6:.9;
  for(let i=0;i<=n;i++){D.push(new Float32Array(m+1));B.push(new Uint8Array(m+1));B[i][0]=3;for(let j=1;j<=m;j++){let b=D[i][j-1]+1,k=2;if(i){const d=D[i-1][j]+1,s=D[i-1][j-1]+sub(R[i-1].c,h[j-1][0]);if(d<b){b=d;k=1;}if(s<=b){b=s;k=0;}}D[i][j]=b;B[i][j]=k;}}
  let e=0;for(let i=1;i<=n;i++)if(D[i][m]<D[e][m])e=i;const at=Array(n).fill(-1);let i=e,j=m;while(j>0&&i>=0){const k=B[i][j];if(k===3)break;if(k===0)at[--i]=--j;else if(k===1)i--;else j--;}return {at,cost:D[e][m]/Math.max(1,m)};}
// قياس كل موضع حكم. لو المحاذاة غير واضحة أو وقف القارئ بين الكلمتين فلا قياس
function tjMeasure(R,h,q){const O=[];if(h.length<8)return O;const {at,cost}=tjAlign(R,h);if(cost>.3)return O;const T=(h[h.length-1][1]-h[0][1])/h.length;if(!(T>1.5))return O;
  R.forEach((r,i)=>{let j=at[i];if(!r.k||r.k==='1')return;const last=i===R.length-1;if(r.k==='Q'&&j<0&&last&&at[i-1]>=0&&at[i-1]>=h.length-2)j=at[i-1]+(h.length-1-at[i-1]);if(j<0)return;const nx=h[j+1],pv=h[j-1],okN=nx&&at[i+1]===j+1,okP=pv&&at[i-1]===j-1;
    if('347'.includes(r.k)){if(okN)O.push({k:'m'+r.k,w:r.w,i,r:(nx[1]-h[j][1])/T});return;}
    if(r.k==='q'||r.k==='Q'){/* الحرف الأخير الخافت بلا قلقلة يُسمع أحيانًا حرفًا آخر */if(r.k==='q'&&(!okN||h[j][0]!==r.c))return;const a=h[j][1],b=nx?Math.min(nx[1],a+6):a+6;let m=0;for(let t=Math.max(0,a-2);t<=b&&t<q.length;t++)m=Math.max(m,q[t]);O.push({k:r.k,w:r.w,i,r:m,c:r.c});return;}
    if(!okN||!okP||!'aiuAIU'.includes(pv[0])||!'نںم'.includes(h[j][0]))return;const x=(nx[1]-pv[1])/T;if(R[i+1].w!==r.w&&x>9)return;
    O.push({k:r.k,w:r.w,i,r:x,h:h[j][0],long:pv[0]<='Z',c:r.c});});return O;}
const tjBad=z=>z.k==='m3'||z.k==='m7'?z.r<TJT.m3:z.k==='m4'?z.r<TJT.m4:z.k==='g'?z.r<TJT.g:z.k==='k'?z.r<TJT.k:z.k==='z'?false/* الإظهار لم يُختبر على أخطاء حقيقية */:z.r<TJT.q;
const tjText=f=>f.k==='m3'||f.k==='m7'?'المد المتصل يبدو قصيرًا، والمطلوب ٤ أو ٥ حركات':f.k==='m4'?'المد اللازم يبدو قصيرًا، والمطلوب ٦ حركات':f.k==='g'?'غنّة الحرف المشدّد تبدو ناقصة، ومقدارها حركتان'
  :f.k==='k'?'الغنّة تبدو ناقصة (إخفاء أو إدغام أو إقلاب)، ومقدارها حركتان':f.k==='z'?'النون تبدو فيها غنّة زائدة، والصواب إظهارها':`لم تظهر قلقلة «${f.c}» الساكنة`;
function tjCheck(list,rows,t0){const R=tjRef(list);if(!R)return null;const qi=PH.tok.map((k,i)=>k&&k.includes('ڇ')?i:-1).filter(i=>i>=0),q=rows.map(r=>{let s=0;for(const i of qi)s+=Math.exp(r[i]);return s;});
  return tjMeasure(R,tjToks(phGreedy(rows).filter(x=>x.t>=t0)),q).map(z=>({...z,bad:tjBad(z)}));}

/* ===== مستمع التجويد (اختياري): نموذج ثانٍ صغير يسمع القلقلة وطول الغنّة =====
   يعمل في tajweed-worker.js، ويضيف إلى ملاحظات القياس بالزمن ولا يحذف منها. رمز القلقلة «ڇ»، والغنّة الكاملة نون أو ميم مكرّرة ٤ مرات */
const T2={w:null,ok:false,id:0,wait:new Map(),max:29};
function t2Load(onp){if(T2.ok)return Promise.resolve();if(T2.loading)return T2.loading;return T2.loading=new Promise((res,rej)=>{const w=new Worker('tajweed-worker.js');T2.w=w;const bad=e=>{w.terminate();T2.w=null;T2.ok=false;T2.wait.forEach(f=>f(null));T2.wait.clear();rej(e);};
    w.onerror=e=>bad(new Error(e.message||'worker'));w.onmessage=({data:m})=>{if(m.p)onp&&onp(m.p);else if(m.ready){T2.ok=true;res();}else if(m.err)bad(new Error(m.err));else{const f=T2.wait.get(m.id);T2.wait.delete(m.id);f&&f(m.h);}};w.postMessage({load:1});}).finally(()=>{T2.loading=null;});}
// صوت المقطع من بداية القراءة. المقاطع الأطول من ٢٩ ثانية تُترك، ويكفيها القياس بالزمن
function t2Hear(seg,t0){if(!T2.ok||!seg)return Promise.resolve(null);const a=seg.x.slice(Math.max(3200,t0*640-4800),seg.n-8000);if(a.length<8000||a.length>T2.max*16000||T2.wait.size>2)return Promise.resolve(null);
  return new Promise(r=>{const id=++T2.id;T2.wait.set(id,r);T2.w.postMessage({id,a},[a.buffer]);});}
function t2Toks(g){const o=[];for(const {k,t} of g){const l=o[o.length-1],v=TJV[k]||(k==='۪'?'i':'');if(k==='ڇ'){if(l)l.q=1;continue;}if('ؙۜـ'.includes(k))continue;if(v){o.push(Object.assign([v,t,t],{n:1,raw:k}));continue;}
    if('اۥۦ'.includes(k)){if(l&&'aiuAIU'.includes(l[0])){l[0]=l[0].toUpperCase();l[2]=t;}continue;}const s=k==='ٲ'?'ء':k==='۾'?'م':k;if(l&&l.raw===k){l.n++;l[2]=t;}else o.push(Object.assign([s,t,t],{n:1,raw:k}));}return o;}
function t2Check(list,toks){const R=tjRef(list),h=t2Toks(toks||[]),O=[];if(!R||h.length<8)return O;const {at,cost}=tjAlign(R,h);if(cost>.3)return O;
  R.forEach((r,i)=>{const j=at[i],put=bad=>O.push({k:r.k,w:r.w,i,c:r.c,bad,h2:1});
    if(r.k==='Q'&&i===R.length-1){const p=at[i-1];if(p>=0&&p>=h.length-3)put(!h.slice(p+1).some(x=>x.q));return;}
    if(j<0||!h[j+1]||at[i+1]!==j+1)return;if(r.k==='q'){if(h[j][0]===r.c)put(!h[j].q);return;}
    if(r.k==='g'&&j&&at[i-1]===j-1&&'نم'.includes(h[j][0]))put(h[j].n<=2);});return O;}
// أخطاء الحروف والحركات كما سمعها المستمع الثاني: حرف متشابه بدل حرف، أو حركة بدل حركة فقط (الناقص والساكن لا يُعتمد عليه فيهما)
// القياس على تسجيلات قارئة مصرية (٥٥ خطأ مقصودًا، ٣٣١ كلمة صحيحة) وعلى ١٣٦ تلاوة لمشايخ: القسم ٣٥ في CLAUDE.md
function t2Words(E,toks,fat){let H=heardUnits((toks||[]).map(z=>({k:z.k,t:z.t,p:1})));const O=[];
  for(const X of (fat?[LIVE.A]:[LIVE.A,LIVE.B]).map(w=>expectUnits(w,0,0)))if(H.length>=X.length*.7){const a=alignSeg(X,H.slice(0,X.length),[{u:0,pen:0}]);if(a.cost/Math.min(H.length,X.length)<.3)H=H.slice(Math.min(H.length,a.P.filter(p=>p[1]>=0).length));}
  if(H.length<3||!E.length)return O;const j=judge(E,H,[{u:0,pen:0}]),seen=new Set();if(j.rel>.3)return O;
  for(const [i,k,ins] of j.P){if(ins||i<0||k<0)continue;const e=E[i],h=H[k];if(e.skip||seen.has(e.w))continue;let is=null;
    if(cCost(e,h)>.3){if(HUMAN.some(x=>x.includes(e.c)&&x.includes(h.c)))is={k:'letter',e,h};}else if(vCost(e,h)>.1&&h.v&&e.v)is={k:'haraka',e,h};
    if(is){seen.add(e.w);O.push({w:e.w,is});}}return O;}
