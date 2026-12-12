'use strict';
/* ===== المصحّح الدقيق: حروف وتشكيل (يعمل على الجهاز، الصوت مابيخرجش منه) =====
   النموذج: Muno459/zipformer_p-arabic-v2 (نسخة swaraadam/quran-phoneme-zipformer) — رخصة Quran-Lab No-Profit 1.1:
   مسموح للتطبيقات المجانية فقط (ممنوع إعلانات أو اشتراكات أو بيع).
   1) ميكروفون 16k -> مقاطع كلام  2) النموذج -> رموز صوتية بالحركات  3) مقارنة بالنطق المتوقّع من نص المصحف */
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
const phScript=u=>new Promise((res,rej)=>{const s=document.createElement('script');s.src=u;s.onload=res;s.onerror=()=>rej(new Error('script'));document.head.appendChild(s);});
async function phGet(name,onp){const u=PH.base+name,c=self.caches?await caches.open('mm-model-v1').catch(()=>null):null;const hit=c&&await c.match(u);if(hit)return hit.arrayBuffer();
  const r=await fetch(u);if(!r.ok)throw new Error('HTTP '+r.status);const tot=+r.headers.get('content-length')||72705392,rd=r.body.getReader(),ch=[];let n=0;
  while(true){const {done,value}=await rd.read();if(done)break;ch.push(value);n+=value.length;onp&&onp(Math.min(1,n/tot));}
  const b=new Blob(ch);if(c)try{await c.put(u,new Response(b));}catch(e){}return b.arrayBuffer();}
async function phHas(){try{return !!(await (await caches.open('mm-model-v1')).match(PH.base+'model.int8.onnx'));}catch(e){return false;}}
async function phLoad(onp){if(PH.sess)return;if(PH.loading)return PH.loading;
  return PH.loading=(async()=>{if(!self.ort){await phScript(ORTV+'ort.min.js');ort.env.wasm.wasmPaths=ORTV;ort.env.wasm.numThreads=1;try{ort.env.wasm.proxy=true;}catch(e){}}
    const td=new TextDecoder();const io=JSON.parse(td.decode(await phGet('model-io.json')));PH.tok=[];
    td.decode(await phGet('tokens.txt')).split('\n').forEach(l=>{const m=/^(\S+)\s+(\d+)$/.exec(l.trim());if(m)PH.tok[+m[2]]=m[1];});
    const buf=await phGet('model.int8.onnx',onp);PH.io=io;PH.sess=await ort.InferenceSession.create(new Uint8Array(buf),{executionProviders:['wasm'],graphOptimizationLevel:'all'});})()
    .finally(()=>{PH.loading=null;});}
// مقطع كلام واحد: بيتغذّى بالصوت وهو بيتسجّل، والنتيجة بتطلع أول ما القارئ يسكت
class PhSeg{constructor(){this.n=0;this.x=new Float32Array(16000*20);this.fr=[];this.fd=0;this.rows=[];this.q=Promise.resolve();this.st={};
    for(const s of PH.io.states){const n=s.shape.reduce((a,b)=>a*b,1);this.st[s.input]=new ort.Tensor(s.dtype,s.dtype==='int64'?new BigInt64Array(n):new Float32Array(n),s.shape);}
    this.push(new Float32Array(3200));}
  push(y){if(this.n+y.length>this.x.length){const z=new Float32Array((this.n+y.length)*2);z.set(this.x.subarray(0,this.n));this.x=z;}this.x.set(y,this.n);this.n+=y.length;this.pump(false);}
  pump(end){const T=end?Math.floor((this.n+80)/160):Math.max(0,Math.floor((this.n-280)/160)+1);
    if(T>this.fr.length){const a=this.fr.length,off=Math.max(0,a-3),f=fbank(this.x.subarray(off*160,this.n),1);for(let t=a;t<T;t++)this.fr.push(f.d.slice((t-off)*FB.M,(t-off+1)*FB.M));}
    const C=PH.io.chunkFrames,H=PH.io.chunkShift;while(this.fd+C<=this.fr.length||(end&&this.fd<this.fr.length)){const at=this.fd;this.fd+=H;this.q=this.q.then(()=>this.run(at));}}
  async run(at){const io=PH.io,C=io.chunkFrames,M=io.featureDim,b=new Float32Array(C*M).fill(Math.log(1.1920929e-7));for(let i=0;i<C&&at+i<this.fr.length;i++)b.set(this.fr[at+i],i*M);
    const r=await PH.sess.run({[io.featureInput]:new ort.Tensor('float32',b,[1,C,M]),...this.st});const o=r[io.logProbOutput],V=io.vocabSize;
    for(let i=0;i<o.dims[1];i++)this.rows.push(o.data.slice(i*V,(i+1)*V));const ns={};for(const s of io.states)ns[s.input]=r[s.output];this.st=ns;}
  async end(){this.push(new Float32Array(8000));this.pump(true);await this.q;return heardUnits(phGreedy(this.rows));}}
function phGreedy(rows){let p=-1,out=[];rows.forEach((r,t)=>{let b=0;for(let i=1;i<r.length;i++)if(r[i]>r[b])b=i;if(b!==p&&b!==PH.io.blankId)out.push({k:PH.tok[b],t,p:Math.exp(r[b])});p=b;});return out;}
/* الميكروفون وتقطيع الكلام بالسكوت */
const MIC={on:false,ctx:null,st:null,node:null,cb:null,seg:null,id:0};
async function micStart(cb){micStop();const id=++MIC.id;MIC.cb=cb;
  const st=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:false,autoGainControl:true,channelCount:1}});
  if(id!==MIC.id){st.getTracks().forEach(t=>t.stop());return;}
  const ctx=new (window.AudioContext||window.webkitAudioContext)();await ctx.resume().catch(()=>{});
  if(id!==MIC.id){st.getTracks().forEach(t=>t.stop());ctx.close();return;}
  const src=ctx.createMediaStreamSource(st),node=ctx.createScriptProcessor(4096,1,1),V=micVad(cb,ctx.sampleRate,()=>id===MIC.id);
  node.onaudioprocess=e=>{if(id===MIC.id)V(e.inputBuffer.getChannelData(0));};src.connect(node);node.connect(ctx.destination);
  Object.assign(MIC,{on:true,ctx,st,node});}
// تقطيع: بداية كلام لما الصوت يعلى عن الدوشة، ونهاية بعد سكوت ٠٫٩ ثانية
function micVad(cb,sr,alive){let noise=.004,pre=[],seg=null,quiet=0,voiced=0,ch=Promise.resolve(),carry=new Float32Array(0);const k=sr/16000;
  return d=>{ // إعادة عيّنة لـ16k (متوسط بسيط بيقلل التداخل)
    const a=new Float32Array(carry.length+d.length);a.set(carry);a.set(d,carry.length);const N=Math.floor((a.length-1)/k);const y=new Float32Array(Math.max(0,N));
    for(let i=0;i<N;i++){const s=i*k,e=Math.min(a.length,s+k);let v=0,c=0;for(let j=Math.floor(s);j<e;j++){v+=a[j];c++;}y[i]=v/c;}carry=a.slice(Math.floor(N*k));
    let e=0;for(const v of y)e+=v*v;e=Math.sqrt(e/(y.length||1));const dt=y.length/16000;const loud=e>Math.max(.006,noise*3);cb.level&&cb.level(Math.min(1,e*8));
    if(!loud&&!seg)noise=noise*.95+e*.05;
    if(!seg){pre.push(y);while(pre.length>3)pre.shift();if(loud){seg=new PhSeg();pre.forEach(p=>seg.push(p));pre=[];quiet=0;voiced=dt;cb.start&&cb.start();}return;}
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
  return {words:out,rel:A.cost/Math.max(1,H.length),from:A.from,end:A.end};}
function issueText(is){if(!is)return '';const {e,h}=is;return is.k==='letter'?`الحرف «${e.c}» طلع قريب من «${h.c}»`:`«${e.c}${VC[e.v]}» لازم ${VN[e.v]}، واتسمعت ${VN[h.v]}`;}
const phStrip=w=>w.replace(/[\u06D6-\u06DB\u06DD\u06DE\u06E9\uFEFF]/g,'');
