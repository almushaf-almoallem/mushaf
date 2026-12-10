const C='mm-v3', DATA='mm-data-v1';
const SHELL=['./','./index.html','./manifest.json','./adhkar.json','./quizdata.json','./icon-192.png','./icon-512.png'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(SHELL)).catch(()=>{}));self.skipWaiting();});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==C&&k!==DATA).map(k=>caches.delete(k)))));self.clients.claim();});
self.addEventListener('fetch',e=>{
  const r=e.request;if(r.method!=='GET')return;const u=new URL(r.url);
  // نص المصحف والتفاسير: من المحفوظ أولاً (بيشتغل من غير نت)، وإلا من النت ويتحفظ
  if(u.hostname==='api.alquran.cloud'&&!u.pathname.includes('/search/')){
    e.respondWith(caches.open(DATA).then(c=>c.match(r).then(m=>m||fetch(r).then(res=>{if(res.ok)c.put(r,res.clone());return res;}))));return;}
  if(u.origin!==location.origin)return;
  // ملفات التطبيق: الأحدث من النت، والمحفوظ لو النت مقطوع
  e.respondWith(fetch(r).then(res=>{const cp=res.clone();caches.open(C).then(c=>c.put(r,cp));return res;}).catch(()=>caches.match(r)));
});
