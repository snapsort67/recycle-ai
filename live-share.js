// ===== 一拍就知道：糾正即時共享（Firebase Realtime Database） =====
// 一台裝置按「❌ 不對」糾正後，其他裝置幾秒內也學會（例如：評審用手機糾正，展示電腦馬上答對）。
//
// 只傳「特徵向量」（MobileNet 算出的 1280 個數字，每張約 1.7 KB），不傳照片，也看不出照片內容。
// 不用安裝 Firebase SDK：直接用 Firebase 官方的 REST 網址
//   ・送出：fetch POST
//   ・接收：EventSource（瀏覽器內建的「伺服器推播」，Firebase 有新資料就馬上推過來）
// Firebase 沒設定、連不上或出錯時，網站照常運作，只用這台裝置自己的記憶。
//
// 防亂教（三層）：
//   ① 有時效：共享的糾正只算 CONFIG.LIVE_SHARE.ttlHours 小時，過了就自動不用；
//      要永久學會，還是要團隊在審核區「確認」（走原本 Google 試算表＋自動重訓的路）。
//   ② 多人一致：minDevices 設 2 以上時，要「不同裝置」把很像的東西教成同一類，其他裝置才會採用。
//   ③ 安全規則：Firebase 只准「新增」、不准改或刪別人的資料，而且檢查格式、大小（見 README）。
//   另外每台裝置每小時最多送 maxPerHour 次；展示時若被亂教，儀表板可按「忽略目前的共享糾正」。

const LIVE = {
  on: false,          // 有沒有設定、啟用
  es: null,           // EventSource 連線
  status: "未設定",
  entries: {},        // Firebase 上的共享糾正：id → { id, device, label, time, vecs:[Float32Array] }
  frames: [],         // 通過防亂教檢查、可以拿來比對的畫面：{ id, label, vec, live: true }
  received: 0,        // 這次打開網站後收到幾筆其他裝置的糾正
  initial: true,      // 第一批（舊資料）不跳通知
};

function liveCfg() { return CONFIG.LIVE_SHARE || {}; }
function liveUrl() { return (liveCfg().DATABASE_URL || "").trim().replace(/\/+$/, ""); }
function liveDevice() {
  let d = localStorage.getItem("deviceId");
  if (!d) { d = Math.random().toString(36).slice(2, 12); localStorage.setItem("deviceId", d); }
  return d;
}
const liveTtl = () => (liveCfg().ttlHours || 24) * 3600 * 1000;
const liveRecv = () => localStorage.getItem("liveRecv") !== "off";   // 這台裝置要不要接收
const liveIgnoreBefore = () => +(localStorage.getItem("liveIgnoreBefore") || 0);

function liveSetStatus(s) {
  LIVE.status = s;
  const el = document.getElementById("live-status"); if (el) el.textContent = s;
}

// ---------- 1. 連線：接收其他裝置的糾正 ----------
function liveStart() {
  if (LIVE.started) return;
  LIVE.started = true;
  if (!liveCfg().enabled || !liveUrl()) { liveSetStatus("未設定（只用這台裝置的記憶）"); return; }
  if (typeof EventSource === "undefined") { liveSetStatus("這個瀏覽器不支援即時共享"); return; }
  LIVE.on = true;
  if (!liveRecv()) { liveSetStatus("這台裝置已關閉接收（仍會分享自己的糾正）"); return; }
  liveConnect();
}

function liveConnect() {
  if (LIVE.es) LIVE.es.close();
  LIVE.initial = true;
  const since = Math.max(Date.now() - liveTtl(), liveIgnoreBefore());
  const url = `${liveUrl()}/corrections.json?orderBy=${encodeURIComponent('"time"')}&startAt=${since}`;
  liveSetStatus("連線中…");
  let es;
  try { es = new EventSource(url); } catch (e) { liveSetStatus("連線失敗：" + e.message); return; }
  LIVE.es = es;
  const onData = (e) => {
    let msg; try { msg = JSON.parse(e.data); } catch { return; }
    if (!msg || typeof msg.path !== "string") return;
    if (msg.path === "/") {                                   // 整批資料
      if (e.type === "put") LIVE.entries = {};
      Object.entries(msg.data || {}).forEach(([id, d]) => liveAdd(id, d));
    } else {                                                  // 一筆：/id
      const id = msg.path.split("/")[1];
      if (msg.path.split("/").length === 2) { if (msg.data) liveAdd(id, msg.data); else delete LIVE.entries[id]; }
    }
    liveRebuild();
    LIVE.initial = false; LIVE.connected = true;
    liveSetStatus(`已連線・目前共享 ${Object.keys(LIVE.entries).length} 筆糾正（${liveCfg().ttlHours || 24} 小時內）`);
  };
  es.addEventListener("put", onData);
  es.addEventListener("patch", onData);
  es.addEventListener("cancel", () => { LIVE.connected = false; liveSetStatus("Firebase 拒絕讀取（請檢查安全規則）"); es.close(); });
  es.onerror = () => { LIVE.connected = false; if (es.readyState !== 1) liveSetStatus("連不上 Firebase，會自動重試（目前只用這台裝置的記憶）"); };
}

// 檢查並加入一筆（格式不對就丟掉）
function liveAdd(id, d) {
  if (!d || typeof d.label !== "string" || typeof d.v !== "string" || typeof d.time !== "number") return;
  if (d.device === liveDevice()) return;                      // 自己的糾正已經在本機記憶裡了
  if (rtIndexOf(d.label) < 0) return;                         // 模型沒有這個類別
  let vecs;
  try { vecs = d.v.split(",").slice(0, 5).map(rtUnpack); } catch { return; }
  if (!vecs.length || vecs.some((v) => v.length !== 1280)) return;
  const isNew = !LIVE.entries[id] && !LIVE.initial;
  LIVE.entries[id] = { id, device: String(d.device || ""), label: classOf(d.label).key, time: d.time, vecs };
  if (isNew) {
    LIVE.received++;
    liveToast(`📡 別台裝置剛教了：${classOf(d.label).name}`);
  }
}

// ---------- 2. 防亂教：決定哪些共享糾正可以用 ----------
function liveRebuild() {
  const cfg = liveCfg(), need = Math.max(1, cfg.minDevices || 1), sim = CONFIG.MEMORY.minSimilarity;
  const now = Date.now(), cut = Math.max(now - liveTtl(), liveIgnoreBefore());
  const list = Object.values(LIVE.entries).filter((e) => e.time >= cut);
  const frames = [];
  for (const e of list) {
    if (need > 1) {
      // 數一數：有幾台「不同裝置」把很像的東西教成同一類
      const devs = new Set([e.device]);
      for (const o of list) {
        if (o.device !== e.device && o.label === e.label && liveSimilar(e.vecs, o.vecs) >= sim) devs.add(o.device);
      }
      const myVecs = RT.memory.filter((m) => m.label === e.label && +new Date(m.time) >= cut).map((m) => m.vec);
      if (myVecs.length && liveSimilar(e.vecs, myVecs) >= sim) devs.add(liveDevice());   // 這台裝置自己的糾正也算一票
      if (devs.size < need) continue;
    }
    e.vecs.forEach((vec, i) => frames.push({ id: e.id + "#" + i, entry: e.id, label: e.label, time: e.time, vec, live: true }));
  }
  LIVE.frames = frames;
  recent = []; recentSrc = [];                                // 換新記憶，下一次辨識馬上用
  if (document.getElementById("live-box")) renderLive();
}
function liveSimilar(a, b) { let best = 0; for (const x of a) for (const y of b) best = Math.max(best, rtDot(x, y)); return best; }

// 給 retrain.js 的 rtRecall 用：目前可用的共享畫面（過期的會在這裡被拿掉）
function liveFrames() {
  if (!LIVE.on || !liveRecv() || !LIVE.frames.length) return [];
  const cut = Math.max(Date.now() - liveTtl(), liveIgnoreBefore());
  if (Object.values(LIVE.entries).some((e) => e.time < cut)) {
    Object.values(LIVE.entries).forEach((e) => { if (e.time < cut) delete LIVE.entries[e.id]; });
    liveRebuild();
  }
  return LIVE.frames;
}

// ---------- 3. 送出：這台裝置的糾正分享給其他裝置 ----------
async function liveSend(label, vecs) {
  if (!LIVE.on || !vecs || !vecs.length) return false;
  // 每台裝置每小時最多送幾次
  const hour = Date.now() - 3600 * 1000, sent = load("liveSent").filter((t) => t > hour);
  if (sent.length >= (liveCfg().maxPerHour || 20)) { console.warn("這小時分享太多次了，先只存在這台裝置"); return false; }
  try {
    const body = { label: classOf(label).key, v: vecs.map(rtPack).join(","), device: liveDevice(), time: { ".sv": "timestamp" } };
    const r = await fetch(`${liveUrl()}/corrections.json`, { method: "POST", body: JSON.stringify(body) });
    if (!r.ok) throw new Error("HTTP " + r.status);
    sent.push(Date.now()); store("liveSent", sent);
    return true;
  } catch (e) {
    console.warn("即時共享送出失敗（這台裝置仍然學會了）", e);
    return false;
  }
}

// 這台裝置的記憶有變（自己糾正）→ 多人一致的票數可能改變
function liveMemoryChanged() { if (LIVE.on && (liveCfg().minDevices || 1) > 1) liveRebuild(); }

// ---------- 4. 畫面 ----------
function liveToast(text) {
  let t = document.getElementById("live-toast");
  if (!t) { t = document.createElement("div"); t.id = "live-toast"; t.className = "live-toast"; document.body.appendChild(t); }
  t.textContent = text; t.classList.add("show");
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), 4000);
}

function renderLive() {
  if (!document.getElementById("live-box")) return;
  const cfg = liveCfg(), cnt = {}, usedIds = new Set(LIVE.frames.map((f) => f.entry));
  usedIds.forEach((id) => { const l = LIVE.entries[id]?.label; if (l) cnt[l] = (cnt[l] || 0) + 1; });
  const total = Object.keys(LIVE.entries).length, used = usedIds.size;
  document.getElementById("live-status").textContent = LIVE.status;
  document.getElementById("live-detail").innerHTML = !LIVE.on ? "" :
    `其他裝置的糾正：收到 ${total} 筆，採用 ${used} 筆` +
    (used ? `（${Object.entries(cnt).map(([k, n]) => `${nameOf(k)} ${n}`).join("、")}）` : "") +
    `<br><span class="muted">防亂教設定：${(cfg.minDevices || 1) > 1 ? `要 ${cfg.minDevices} 台不同裝置教成同一類才採用` : "一台裝置糾正就立即共享（展示用）"}・只算 ${cfg.ttlHours || 24} 小時・每台每小時最多送 ${cfg.maxPerHour || 20} 次</span>`;
  document.getElementById("live-recv").checked = liveRecv();
  document.getElementById("live-box").hidden = false;
  if (typeof renderLearnSteps === "function") renderLearnSteps();
}

document.getElementById("live-recv").onchange = (e) => {
  localStorage.setItem("liveRecv", e.target.checked ? "on" : "off");
  if (!LIVE.on) return;
  if (e.target.checked) liveConnect();
  else { if (LIVE.es) LIVE.es.close(); LIVE.es = null; LIVE.entries = {}; liveRebuild(); liveSetStatus("這台裝置已關閉接收（仍會分享自己的糾正）"); }
  renderLive();
};
document.getElementById("live-ignore").onclick = () => {
  if (!confirm("這台裝置要忽略目前收到的所有共享糾正嗎？（只影響這台；之後新的糾正還是會收到）")) return;
  localStorage.setItem("liveIgnoreBefore", String(Date.now()));
  LIVE.entries = {}; liveRebuild(); renderLive();
};

// 模型已經載入好才讀到這個檔案時，直接開始（否則等 retrain.js 的 rtStart 叫 liveStart）
if (window.__ready) liveStart();
