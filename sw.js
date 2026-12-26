const C='mm-v33', DATA='mm-data-v1', MODEL='mm-model-v1', PAGES='mm-pages-v1';
const SHELL=['./','./index.html','./manifest.json','./adhkar.json','./pages.json','./quizdata.json','./qbank.json','./nutq.js','./tajweed-worker.js','./nutq-gb.json','./tajweed.json','./nasheeds.json','./nufais.json','./stories.json','./amer.json','./sheikh.json','./icon-192.png','./icon-512.png'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(SHELL)).catch(()=>{}));self.skipWaiting();});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==C&&k!==DATA&&k!==MODEL&&k!==PAGES).map(k=>caches.delete(k)))));self.clients.claim();
  // الخطوط والصفحات القديمة (كان فيها كلمات غلط) تتمسح من جهاز المستخدم
  e.waitUntil(caches.open(DATA).then(c=>c.keys().then(ks=>Promise.all(ks.filter(r=>/quran\.com|quran\.foundation/.test(r.url)).map(r=>c.delete(r))))));});
self.addEventListener('fetch',e=>{
  const r=e.request;if(r.method!=='GET')return;const u=new URL(r.url);
  // نص المصحف والتفاسير وصفحات المصحف وخطوطها: من المحفوظ أولاً (بيشتغل من غير نت)، وإلا من النت ويتحفظ
  const data=(u.hostname==='api.alquran.cloud'&&!u.pathname.includes('/search/'))||(u.origin===location.origin&&/\/hadith-[bm]\.json$/.test(u.pathname));
  if(data){
    e.respondWith(caches.open(DATA).then(c=>c.match(r).then(m=>m||fetch(r).then(res=>{if(res.ok)c.put(r,res.clone());return res;}))));return;}
  if(u.origin!==location.origin)return;
  // ملفات التطبيق: الأحدث من النت، والمحفوظ لو النت مقطوع
  e.respondWith(fetch(r).then(res=>{const cp=res.clone();caches.open(C).then(c=>c.put(r,cp));return res;}).catch(()=>caches.match(r)));
});
// دوسة على إشعار الورد: يفتح التطبيق على الورد
self.addEventListener('notificationclick',e=>{e.notification.close();e.waitUntil(clients.matchAll({type:'window'}).then(L=>{const c=L[0];if(c){if(e.notification.tag!=='fajr')c.postMessage('wird');return c.focus();}return clients.openWindow(e.notification.data||'./?wird=1');}));});
