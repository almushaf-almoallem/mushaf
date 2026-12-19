const C='mm-v12', DATA='mm-data-v1', MODEL='mm-model-v1';
const SHELL=['./','./index.html','./manifest.json','./adhkar.json','./quizdata.json','./qbank.json','./nutq.js','./nutq-gb.json','./nasheeds.json','./stories.json','./icon-192.png','./icon-512.png'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(SHELL)).catch(()=>{}));self.skipWaiting();});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==C&&k!==DATA&&k!==MODEL).map(k=>caches.delete(k)))));self.clients.claim();});
self.addEventListener('fetch',e=>{
  const r=e.request;if(r.method!=='GET')return;const u=new URL(r.url);
  // نص المصحف والتفاسير وصفحات المصحف وخطوطها: من المحفوظ أولاً (بيشتغل من غير نت)، وإلا من النت ويتحفظ
  const data=(u.hostname==='api.alquran.cloud'&&!u.pathname.includes('/search/'))||(u.hostname==='api.quran.com'&&u.pathname.includes('/verses/by_page/'))||(u.hostname==='verses.quran.foundation'&&u.pathname.startsWith('/fonts/'))||(u.origin===location.origin&&/\/hadith-[bm]\.json$/.test(u.pathname));
  if(data){
    e.respondWith(caches.open(DATA).then(c=>c.match(r).then(m=>m||fetch(r).then(res=>{if(res.ok)c.put(r,res.clone());return res;}))));return;}
  if(u.origin!==location.origin)return;
  // ملفات التطبيق: الأحدث من النت، والمحفوظ لو النت مقطوع
  e.respondWith(fetch(r).then(res=>{const cp=res.clone();caches.open(C).then(c=>c.put(r,cp));return res;}).catch(()=>caches.match(r)));
});
