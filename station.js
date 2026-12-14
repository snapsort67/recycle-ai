// ===== 一拍就知道：兩種模式＋「AI 學習循環」進度列 =====
// 📱 隨手拍模式：原本的「拍一下」（手機、平板、電腦都可以）
// ♻️ 回收站模式：鏡頭固定在回收桶上方往下拍（例如外接 USB 鏡頭），
//    東西一放進拍攝區、停穩約 1 秒，就自動辨識＋大字＋語音；東西拿走就回到「請放入物品」。
//
// 怎麼知道「有東西放進來」？（不靠 AI 模型，比較穩）
//   先按「記住空的拍攝區」存一張空畫面（縮成 40×40 黑白小圖）。
//   之後每次辨識時，把目前畫面跟空畫面比：有 6% 以上的小格子明顯不一樣 → 有東西。
//   再跟上一張比：幾乎沒在動 → 停穩了 → 自動「拍一下」。
//   每張小圖先扣掉平均亮度，所以鏡頭自動調光、燈光稍微變化不會被當成有東西。

const ST = {
  mode: localStorage.getItem("mode") || "phone",   // phone 隨手拍／station 回收站
  ref: null,          // 空拍攝區的小圖
  prev: null,         // 上一張小圖
  state: "empty",     // empty 沒東西／settling 剛放進來、等停穩／shown 已顯示結果
  since: 0,           // 開始停穩的時間
  snapped: null,      // 自動拍下那一刻的小圖（用來判斷有沒有換東西）
  goneSince: 0,       // 東西拿走多久了
};
const ST_N = 40;                 // 小圖大小 40×40
const ST_PIX = 28;               // 一格亮度差超過這個數字（0～255）才算「不一樣」
const ST_PRESENT = 0.06;         // 超過 6% 的格子不一樣 → 有東西
const ST_MOVING = 0.04;          // 跟上一張比超過 4% 不一樣 → 還在動
const ST_STEADY_MS = 900;        // 停穩多久才自動辨識
const ST_GONE_MS = 1200;         // 東西拿走多久才回到「請放入物品」

// 目前畫面 → 40×40 黑白小圖（取中間正方形，跟 AI 看的範圍一樣），並扣掉平均亮度
function stTiny() {
  const v = $("video"); if (!v.videoWidth) return null;
  const c = stTiny.c || (stTiny.c = Object.assign(document.createElement("canvas"), { width: ST_N, height: ST_N }));
  const ctx = c.getContext("2d", { willReadFrequently: true });
  const side = Math.min(v.videoWidth, v.videoHeight);
  ctx.drawImage(v, (v.videoWidth - side) / 2, (v.videoHeight - side) / 2, side, side, 0, 0, ST_N, ST_N);
  const d = ctx.getImageData(0, 0, ST_N, ST_N).data, g = new Float32Array(ST_N * ST_N);
  let mean = 0;
  for (let i = 0; i < g.length; i++) { g[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]; mean += g[i]; }
  mean /= g.length;
  for (let i = 0; i < g.length; i++) g[i] -= mean;
  return g;
}
// 兩張小圖有幾成的格子明顯不一樣（0～1）
function stDiff(a, b) {
  if (!a || !b) return 0;
  let n = 0;
  for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > ST_PIX) n++;
  return n / a.length;
}

// ---------- 切換模式 ----------
function stSetMode(mode) {
  ST.mode = mode;
  try { localStorage.setItem("mode", mode); } catch {}
  const station = mode === "station";
  document.body.classList.toggle("station", station);
  document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("btn-snap").hidden = station;
  $("st-tools").hidden = !station;
  $("st-prompt").hidden = !station;
  ST.state = "empty"; ST.snapped = null;
  if (station) {
    $("result").hidden = true; $("lowconf").hidden = true; $("nothing").hidden = true;
    stLoadRef();
  } else if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  stPrompt();
  stWait();
}

// 空拍攝區的小圖存在這台裝置，重新整理後不用再按（換位置、換燈光時再按一次就好）
function stSaveRef(g) { try { localStorage.setItem("stRef", JSON.stringify(Array.from(g, (x) => Math.round(x)))); } catch {} }
function stLoadRef() { try { const a = JSON.parse(localStorage.getItem("stRef") || "null"); if (a && a.length === ST_N * ST_N) ST.ref = Float32Array.from(a); } catch {} }

function stRecordEmpty() {
  const g = stTiny();
  if (!g) { $("st-hint").textContent = "請先開啟鏡頭"; return; }
  ST.ref = g; stSaveRef(g);
  ST.state = "empty"; ST.snapped = null;
  $("result").hidden = true; $("lowconf").hidden = true; $("nothing").hidden = true;
  $("st-hint").textContent = "✅ 已記住空的拍攝區。把回收物放進來試試看！（換位置或燈光變了，再按一次）";
  stPrompt();
}

// 大字提示
function stPrompt() {
  const el = $("st-prompt"); if (!el) return;
  if (ST.mode !== "station") return;
  if (!stream) { el.innerHTML = "先按「開啟鏡頭」，選外接鏡頭"; el.className = "st-prompt"; return; }
  if (!ST.ref) { el.innerHTML = "先把拍攝區清空，按「📷 記住空的拍攝區」"; el.className = "st-prompt warn"; return; }
  if (ST.state === "empty") { el.innerHTML = "♻️ 請把回收物放進拍攝區"; el.className = "st-prompt"; }
  else if (ST.state === "settling") { el.innerHTML = "👀 看到了，請放穩…"; el.className = "st-prompt busy"; }
  else el.hidden = true;
  if (ST.state !== "shown") el.hidden = false;
}

// 右邊的說明：回收站模式、而且還沒有結果時才顯示
function stWait() {
  const w = $("st-wait"); if (!w) return;
  w.hidden = !(ST.mode === "station" && $("result").hidden && $("lowconf").hidden && $("nothing").hidden);
}

// 每次即時辨識後呼叫（app.js 的 loop）
function stTick() {
  stWait();
  if (ST.mode !== "station" || !ST.ref) return;
  const g = stTiny(); if (!g) return;
  const now = performance.now();
  const present = stDiff(g, ST.ref) > ST_PRESENT;
  const moving = stDiff(g, ST.prev) > ST_MOVING;
  ST.prev = g;
  const choosing = !$("fb-choose").hidden || !$("lc-options").hidden;   // 使用者正在選正確類別，先不要換畫面

  if (ST.state === "empty") {
    if (present) { ST.state = "settling"; ST.since = now; stPrompt(); }
    else {
      // 沒東西時，慢慢跟著燈光變化更新空畫面
      for (let i = 0; i < g.length; i++) ST.ref[i] = 0.97 * ST.ref[i] + 0.03 * g[i];
    }
    return;
  }
  if (ST.state === "settling") {
    if (!present) { ST.state = "empty"; stPrompt(); return; }
    if (moving) { ST.since = now; return; }
    if (now - ST.since >= ST_STEADY_MS && recent.length >= 3) {
      ST.state = "shown"; ST.snapped = g; ST.goneSince = 0;
      $("st-prompt").hidden = true;
      snap();
    }
    return;
  }
  // shown：結果顯示中
  if (choosing) return;
  if (!present) {
    if (!ST.goneSince) ST.goneSince = now;
    if (now - ST.goneSince >= ST_GONE_MS) {
      ST.state = "empty"; ST.snapped = null;
      $("result").hidden = true; $("lowconf").hidden = true; $("nothing").hidden = true;
      stPrompt();
    }
    return;
  }
  ST.goneSince = 0;
  // 換了一個東西（或轉了角度）而且又停穩 → 重新辨識
  if (moving) { ST.since = now; ST.changed = true; return; }
  if (ST.changed && now - ST.since >= ST_STEADY_MS && stDiff(g, ST.snapped) > ST_PRESENT) {
    ST.changed = false; ST.state = "settling"; ST.since = now - ST_STEADY_MS; // 下一次就辨識
  } else if (now - ST.since >= ST_STEADY_MS) ST.changed = false;
}

// 糾正完「學會了」之後：回收站模式自動再辨識一次同一個東西，讓評審馬上看到答對
function stAfterLearn() {
  if (ST.mode !== "station" || ST.state !== "shown") return;
  setTimeout(() => { if (ST.state === "shown" && recent.length >= 3) { ST.snapped = stTiny(); snap(); } }, 2500);
}

// ---------- 選鏡頭（外接 USB 鏡頭） ----------
async function stListCameras() {
  const sel = $("cam-select"); if (!sel) return;
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const cur = localStorage.getItem("camId") || "";
  sel.innerHTML = `<option value="">自動（手機用後鏡頭）</option>` +
    cams.map((c, i) => `<option value="${c.deviceId}">${c.label || "鏡頭 " + (i + 1)}</option>`).join("");
  sel.value = cams.some((c) => c.deviceId === cur) ? cur : "";
  $("cam-row").hidden = cams.length < 2;
}

// ---------- 全螢幕（接投影機或大螢幕） ----------
function stFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  else document.documentElement.requestFullscreen().catch(() => {});
}

// ---------- AI 學習循環進度列 ----------
// 每一格都只顯示「真的有發生」的數字；數字變多時會閃一下，讓評審看到循環在跑
const CY = { last: {}, pending: null };
async function cyPending() {
  try {
    if (typeof fetchCloud !== "function") return;
    const cloud = await fetchCloud();
    const samples = cloud ? cloud.samples : getSamples();
    CY.pending = samples.filter((x) => x.status === "待審核" && x.photo).length;
  } catch {}
}
function cyRender() {
  const box = $("cycle"); if (!box) return;
  const hasRT = typeof RT !== "undefined";
  const live = typeof LIVE !== "undefined" ? LIVE : null;
  const scans = getScans().length;
  const mem = hasRT ? RT.memory.length : 0;
  const shared = live && live.on ? Object.keys(live.entries || {}).length : 0;
  const confirmed = hasRT ? RT.shared.length : 0;
  const info = hasRT ? RT.info : null;
  const A = CONFIG.AUTO_THRESHOLD;
  const adjusted = Object.values(thresholds || {}).filter((t) => t.auto && t.value !== CONFIG.THRESHOLD).length;

  const steps = [
    { k: "scan", icon: "📸", title: "辨識", num: `已辨識 ${scans} 次`,
      sub: A.enabled ? (adjusted ? `門檻已自動校準 ${adjusted} 類` : "信心門檻會依認錯率自動校準") : "沒把握就請你重拍", on: scans > 0, v: scans },
    { k: "mem", icon: "🧠", title: "糾正，馬上學會", num: `記住 ${mem} 張畫面`, sub: "這台裝置約 1 秒學會", on: mem > 0, v: mem },
    { k: "live", icon: "📡", title: "其他裝置也學會", num: live && live.on ? (live.connected ? `共享 ${shared} 筆糾正` : "連線中…") : "未開啟", sub: "只傳特徵數字，不傳照片", on: shared > 0, v: shared },
    { k: "review", icon: "✅", title: "團隊審核", num: `${CY.pending != null ? `待審核 ${CY.pending}・` : ""}已確認 ${confirmed} 張`, sub: "避免有人亂教", on: confirmed > 0, v: confirmed, go: true },
    { k: "train", icon: "🔁", title: "重訓，所有人變更準", go: true, v: info?.time || 0,
      num: info && !info.notEnough ? `已重訓（＋${info.photos} 張）` : `確認滿 ${CONFIG.RETRAIN.minPhotos} 張自動重訓`,
      sub: info?.test ? `小考：原本 ${info.test.oldOk}/${info.test.n} → 重訓後 ${info.test.newOk}/${info.test.n}` : "加上原本的訓練照片一起學", on: !!(info && !info.notEnough) },
  ];
  box.innerHTML = `<div class="cy-title">🔄 AI 越用越準的循環</div><ol class="cy-steps">` + steps.map((s, i) => {
    const pulse = CY.ready && CY.last[s.k] != null && s.v > CY.last[s.k];
    return `<li class="cy-step ${s.on ? "on" : ""} ${pulse ? "pulse" : ""} ${s.go ? "go" : ""}" data-go="${s.go ? 1 : ""}">
      <span class="cy-n">${i + 1}</span><span class="cy-icon">${s.icon}</span>
      <b>${s.title}</b><span class="cy-num">${s.num}</span><span class="cy-sub">${s.sub}</span></li>`;
  }).join("") + `</ol>`;
  steps.forEach((s) => (CY.last[s.k] = s.v));
  box.querySelectorAll(".cy-step.go").forEach((li) => (li.onclick = () => {
    document.querySelector('.tab[data-page="dash"]').click();
    setTimeout(() => $("review")?.scrollIntoView({ behavior: "smooth", block: "start" }), 300);
  }));
}

// ---------- 按鈕 ----------
document.querySelectorAll(".mode-btn").forEach((b) => (b.onclick = () => stSetMode(b.dataset.mode)));
$("st-empty").onclick = stRecordEmpty;
$("st-full").onclick = stFullscreen;
$("cam-select").onchange = () => {
  try { localStorage.setItem("camId", $("cam-select").value); } catch {}
  recent = []; recentSrc = [];
  if (stream) startCamera();
};
navigator.mediaDevices?.addEventListener?.("devicechange", stListCameras);
$("st-wait-icons").innerHTML = CONFIG.CLASSES.filter((c) => !c.background)
  .map((c) => `<span class="st-wait-icon">${iconOf(c.key, "40px")}<small>${c.name}</small></span>`).join("");
stSetMode(ST.mode);
cyPending(); cyRender();
setInterval(cyRender, 1500);
setTimeout(() => (CY.ready = true), 8000);   // 網站剛打開時載入資料不算「新發生」，不閃
setInterval(cyPending, 30000);
