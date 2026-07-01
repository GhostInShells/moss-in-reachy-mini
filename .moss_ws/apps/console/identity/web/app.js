// MOSS · Perception Field —— 前端。
// 灵魂球:声音驱动的形变膜面 + 反向旋转光环 + 环绕粒子 + 青×品红光谱辉光。
// 契约与后端固定对齐:WS /ws/audio → {active,rms,bins[48]};/api/identities;
// /api/enroll/{status,start,stop};媒体 /media/{pid}/{faces|voice}/{name}。

'use strict';

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// ============================================================
//  灵魂球
// ============================================================
const canvas = document.getElementById('orb');
const ctx = canvas.getContext('2d');
const orbHint = document.getElementById('orbHint');
const liveTag = document.getElementById('liveTag');
const liveText = document.getElementById('liveText');

const NBINS = 48;
let target = { active: false, rms: 0, bins: [] };
let showRms = 0;
let showBins = new Array(NBINS).fill(0);
let pulse = 0;              // 突发音量激励(粒子/辉光),自然衰减
let dpr = 1;

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
function mix(c1, c2, t) {
  return [
    Math.round(lerp(c1[0], c2[0], t)),
    Math.round(lerp(c1[1], c2[1], t)),
    Math.round(lerp(c1[2], c2[2], t)),
  ];
}
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

const AURORA = [53, 245, 216];   // 高频 → 青
const PLASMA = [255, 77, 166];   // 低频 → 品红
const EMBER  = [255, 214, 168];  // 核心暖高光

function resize() {
  dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.max(1, Math.round(w * dpr));
  canvas.height = Math.max(1, Math.round(h * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener('resize', resize);

// 环绕粒子。
const particles = [];
function spawnParticle(cx, cy, base, energetic) {
  const ang = Math.random() * Math.PI * 2;
  particles.push({
    ang,
    rad: base * (1.1 + Math.random() * 0.3),
    vr: (energetic ? 0.6 : 0.15) + Math.random() * 0.5,   // 径向漂移速度
    va: (Math.random() - 0.5) * 0.01,                     // 角速度
    size: 0.6 + Math.random() * 1.8,
    life: 1,
    decay: 0.004 + Math.random() * 0.006,
    hue: Math.random(),
  });
}

let phase = 0, ringPhase = 0;

// 频谱能量分布 → 低/高频比例,决定球体色相。
function spectralBlend(bins) {
  let lo = 0, hi = 0;
  const third = Math.floor(bins.length / 3);
  for (let i = 0; i < bins.length; i++) {
    if (i < third) lo += bins[i];
    else if (i >= bins.length - third) hi += bins[i];
  }
  const sum = lo + hi;
  return sum > 1e-4 ? hi / sum : 0.5;   // 0=品红(低频) … 1=青(高频)
}

function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);

  const active = target.active;
  // 平滑逼近目标。
  showRms = lerp(showRms, active ? target.rms : 0, 0.1);
  const tb = (target.bins && target.bins.length === NBINS && active) ? target.bins : null;
  for (let i = 0; i < NBINS; i++) {
    showBins[i] = lerp(showBins[i], tb ? tb[i] : 0, 0.2);
  }
  pulse = Math.max(pulse * 0.94, showRms);

  const cx = w / 2, cy = h / 2;
  const dt = reduceMotion ? 0 : 1;
  phase += 0.02 * dt;
  ringPhase += 0.006 * dt;

  const base = Math.min(w, h) * 0.15;
  const breatheR = base * (1 + Math.sin(phase * 0.7) * 0.03 + showRms * 0.85);
  const blend = spectralBlend(showBins);
  const orbCol = mix(PLASMA, AURORA, blend);
  const coldCol = mix(PLASMA, AURORA, clamp(blend + 0.35, 0, 1));
  const warmCol = mix(PLASMA, AURORA, clamp(blend - 0.35, 0, 1));

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';   // 加法辉光是「高级感」关键

  // -- 1. 外围反向旋转光环(3 层弧段) --
  drawHalo(cx, cy, breatheR * 1.55, ringPhase,        60, coldCol, 0.5 + showRms * 0.4, 1.4);
  drawHalo(cx, cy, breatheR * 1.9, -ringPhase * 0.6,  40, orbCol,  0.32 + showRms * 0.3, 1.0);
  drawHalo(cx, cy, breatheR * 2.35, ringPhase * 0.35, 90, warmCol, 0.2 + showRms * 0.25, 0.8);

  // -- 2. 频谱形变膜面(闭合平滑曲线) --
  drawMembrane(cx, cy, breatheR, base, showBins, orbCol, 0.7);
  // 色差重影:品红/青各偏移一点,叠加出光谱边缘。
  drawMembrane(cx + breatheR * 0.03, cy, breatheR * 0.99, base, showBins, PLASMA, 0.22);
  drawMembrane(cx - breatheR * 0.03, cy, breatheR * 0.99, base, showBins, AURORA, 0.22);

  // -- 3. 发光球体 + 核心 --
  const glow = ctx.createRadialGradient(cx, cy, breatheR * 0.1, cx, cy, breatheR * 1.4);
  glow.addColorStop(0, rgba(orbCol, 0.5 + showRms * 0.35));
  glow.addColorStop(0.5, rgba(orbCol, 0.18 + showRms * 0.18));
  glow.addColorStop(1, rgba(orbCol, 0));
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(cx, cy, breatheR * 1.4, 0, Math.PI * 2);
  ctx.fill();

  const core = ctx.createRadialGradient(
    cx - breatheR * 0.18, cy - breatheR * 0.18, 0, cx, cy, breatheR * 0.85);
  core.addColorStop(0, rgba(EMBER, 0.55 + showRms * 0.3));
  core.addColorStop(0.4, rgba(orbCol, 0.35 + showRms * 0.2));
  core.addColorStop(1, rgba(orbCol, 0));
  ctx.fillStyle = core;
  ctx.beginPath();
  ctx.arc(cx, cy, breatheR * 0.85, 0, Math.PI * 2);
  ctx.fill();

  // -- 4. 环绕粒子 --
  if (!reduceMotion) {
    const wantSpawn = active ? (2 + Math.floor(pulse * 30)) : 0;
    for (let i = 0; i < wantSpawn && particles.length < 260; i++) {
      spawnParticle(cx, cy, breatheR, pulse > 0.12);
    }
    for (let i = particles.length - 1; i >= 0; i--) {
      const p = particles[i];
      p.ang += p.va;
      p.rad += p.vr * (0.6 + pulse * 2);
      p.life -= p.decay;
      if (p.life <= 0 || p.rad > Math.min(w, h)) { particles.splice(i, 1); continue; }
      const px = cx + Math.cos(p.ang) * p.rad;
      const py = cy + Math.sin(p.ang) * p.rad;
      const pc = mix(PLASMA, AURORA, p.hue);
      ctx.fillStyle = rgba(pc, p.life * 0.7);
      ctx.beginPath();
      ctx.arc(px, py, p.size, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();

  updateLive(active);
  requestAnimationFrame(draw);
}

// 一层由多段弧组成的旋转光环。
function drawHalo(cx, cy, r, rot, segments, col, alpha, lineW) {
  const gap = (Math.PI * 2) / segments;
  const arc = gap * 0.55;
  ctx.lineWidth = lineW;
  ctx.strokeStyle = rgba(col, alpha);
  for (let i = 0; i < segments; i++) {
    const a0 = i * gap + rot;
    ctx.beginPath();
    ctx.arc(cx, cy, r, a0, a0 + arc);
    ctx.stroke();
  }
}

// 频谱形变的闭合膜面(Catmull-Rom → 平滑),填充径向渐变。
function drawMembrane(cx, cy, r, base, bins, col, alpha) {
  const n = bins.length;
  const pts = [];
  for (let i = 0; i < n; i++) {
    const ang = (i / n) * Math.PI * 2 - Math.PI / 2;
    const amp = bins[i];
    const rr = r * (1 + amp * 1.6) + amp * base * 0.8;
    pts.push([cx + Math.cos(ang) * rr, cy + Math.sin(ang) * rr]);
  }
  ctx.beginPath();
  ctx.moveTo((pts[n - 1][0] + pts[0][0]) / 2, (pts[n - 1][1] + pts[0][1]) / 2);
  for (let i = 0; i < n; i++) {
    const cur = pts[i];
    const nxt = pts[(i + 1) % n];
    const mx = (cur[0] + nxt[0]) / 2, my = (cur[1] + nxt[1]) / 2;
    ctx.quadraticCurveTo(cur[0], cur[1], mx, my);
  }
  ctx.closePath();
  const g = ctx.createRadialGradient(cx, cy, r * 0.2, cx, cy, r * 1.5);
  g.addColorStop(0, rgba(col, alpha));
  g.addColorStop(1, rgba(col, 0));
  ctx.fillStyle = g;
  ctx.fill();
}

function updateLive(active) {
  if (active) {
    orbHint.classList.remove('show');
    liveTag.classList.add('on');
    liveText.textContent = 'LISTENING';
  } else {
    orbHint.classList.add('show');
    liveTag.classList.remove('on');
    liveText.textContent = 'IDLE';
  }
}

function connectAudioWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws/audio`);
  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch (_) { return; }
    target = msg;
    if (msg.speech) renderSpeech(msg.speech);
  };
  ws.onclose = () => setTimeout(connectAudioWS, 1500);
  ws.onerror = () => { try { ws.close(); } catch (_) {} };
}

// ASR 字幕:新句从右漂入、落到左侧置灰;每来一句把旧句往下压。
const transcriptEl = document.getElementById('transcript');
let lastSpeechId = 0;
const MAX_CAPTIONS = 6;

function renderSpeech(items) {
  if (!Array.isArray(items) || !items.length) return;
  const fresh = items.filter((s) => s.id > lastSpeechId);
  if (!fresh.length) return;
  lastSpeechId = fresh[fresh.length - 1].id;
  for (const s of fresh) addCaption(s);
}

function addCaption(s) {
  const slot = document.createElement('div');
  slot.className = 'cap-slot';
  const inner = document.createElement('div');
  inner.className = 'cap-inner';
  const cap = document.createElement('div');
  cap.className = 'caption' + (s.role === 'assistant' ? ' me' : '');
  if (s.speaker) {
    const who = document.createElement('span');
    who.className = 'who';
    who.textContent = s.speaker;
    cap.appendChild(who);
  }
  const txt = document.createElement('span');
  txt.className = 'txt';
  txt.textContent = s.text;
  cap.appendChild(txt);
  inner.appendChild(cap);
  slot.appendChild(inner);

  transcriptEl.prepend(slot);           // 最新到顶
  void slot.offsetHeight;               // 强制 reflow,让 0fr→1fr 与漂入动画生效
  slot.classList.add('in');

  while (transcriptEl.children.length > MAX_CAPTIONS) {
    transcriptEl.removeChild(transcriptEl.lastChild);
  }
}

// ============================================================
//  identity 名册
// ============================================================
const peopleEl = document.getElementById('people');

async function loadIdentities() {
  let data;
  try {
    const res = await fetch('/api/identities');
    data = await res.json();
  } catch (_) {
    peopleEl.innerHTML = '<div class="empty">名册加载失败</div>';
    return;
  }
  const people = data.people || [];
  peopleEl.innerHTML = '';
  if (!people.length) {
    peopleEl.innerHTML = '<div class="empty">暂无在场身份</div>';
    applyPresence();
    return;
  }
  for (const p of people) peopleEl.appendChild(renderCard(p));
  applyPresence();
}

function renderCard(p) {
  const card = document.createElement('div');
  card.className = 'card';
  card.dataset.pid = p.person_id || '';
  card.dataset.name = p.name || p.person_id || '';

  const top = document.createElement('div');
  top.className = 'card-top';
  const name = document.createElement('div');
  name.className = 'card-name';
  name.textContent = p.name || p.person_id;
  const badge = document.createElement('span');
  if (p.has_voice) {
    badge.className = 'badge voice-yes';
    badge.innerHTML = '<span class="wv"><i></i><i></i><i></i></span> 声纹已录入';
  } else {
    badge.className = 'badge voice-no';
    badge.textContent = '未录声纹';
  }
  top.appendChild(name);
  top.appendChild(badge);
  card.appendChild(top);

  const faces = document.createElement('div');
  faces.className = 'faces';
  if (p.faces && p.faces.length) {
    for (const url of p.faces) faces.appendChild(faceThumb(url));
  } else {
    faces.innerHTML = '<span class="empty">无照片</span>';
  }
  card.appendChild(faces);

  const actions = document.createElement('div');
  actions.className = 'card-actions';
  const btn = document.createElement('button');
  btn.className = 'btn primary';
  btn.textContent = p.has_voice ? '再录一条声纹' : '录入声纹';
  btn.addEventListener('click', () => openEnroll(p.name || p.person_id));
  actions.appendChild(btn);
  card.appendChild(actions);

  return card;
}

function faceThumb(url) {
  const img = document.createElement('img');
  img.src = url;
  img.alt = '';
  img.addEventListener('click', () => openLightbox(url));
  return img;
}

document.getElementById('refreshBtn').addEventListener('click', loadIdentities);

// ---------- lightbox ----------
const lightbox = document.getElementById('lightbox');
const lightboxImg = document.getElementById('lightboxImg');
function openLightbox(url) { lightboxImg.src = url; lightbox.hidden = false; }
lightbox.addEventListener('click', () => { lightbox.hidden = true; lightboxImg.src = ''; });

// ============================================================
//  声纹录入
// ============================================================
const modal = document.getElementById('enrollModal');
const enrollName = document.getElementById('enrollName');
const enrollPrompt = document.getElementById('enrollPrompt');
const enrollStatus = document.getElementById('enrollStatus');
const startBtn = document.getElementById('enrollStartBtn');
const stopBtn = document.getElementById('enrollStopBtn');
const closeBtn = document.getElementById('enrollCloseBtn');

let enrollingName = null;
let recording = false;

function setStatus(text, cls) {
  enrollStatus.textContent = text || '';
  enrollStatus.className = 'modal-status' + (cls ? ' ' + cls : '');
}

async function openEnroll(name) {
  enrollingName = name;
  recording = false;
  enrollName.textContent = name;
  enrollPrompt.textContent = '准备就绪后点「开始」,朗读下面这句话。';
  startBtn.disabled = false;
  stopBtn.disabled = true;
  setStatus('');
  modal.hidden = false;
  try {
    const s = await (await fetch('/api/enroll/status')).json();
    if (!s.ready) setStatus('声纹模型加载中,可稍候再开始…', 'rec');
  } catch (_) {}
}

startBtn.addEventListener('click', async () => {
  if (recording) return;
  startBtn.disabled = true;
  setStatus('正在准备…', 'rec');
  let s;
  try {
    s = await (await fetch('/api/enroll/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: enrollingName }),
    })).json();
  } catch (_) {
    setStatus('无法开始录音', 'err'); startBtn.disabled = false; return;
  }
  if (!s.ok) { setStatus(s.reason || '无法开始(模型未就绪?)', 'err'); startBtn.disabled = false; return; }
  recording = true;
  enrollPrompt.textContent = s.prompt || enrollPrompt.textContent;
  const seg = (s.seg_index != null && s.total) ? ` (第 ${s.seg_index}/${s.total} 句)` : '';
  setStatus('录音中,请朗读上方句子…' + seg, 'rec');
  stopBtn.disabled = false;
});

stopBtn.addEventListener('click', async () => {
  if (!recording) return;
  stopBtn.disabled = true;
  setStatus('处理中…', 'rec');
  let s;
  try {
    s = await (await fetch('/api/enroll/stop', { method: 'POST' })).json();
  } catch (_) {
    setStatus('录入失败', 'err'); recording = false; startBtn.disabled = false; return;
  }
  recording = false;
  if (s.ok) {
    setStatus(`录入成功 ✓ 已累计 ${s.count} 条声纹`, 'ok');
    startBtn.disabled = false;
    loadIdentities();
  } else {
    setStatus(s.reason || '声音太短或无效,请重试', 'err');
    startBtn.disabled = false;
  }
});

closeBtn.addEventListener('click', () => {
  modal.hidden = true;
  enrollingName = null;
  recording = false;
  // 通知后端:弹层关闭 → 兜底解除 attention 占用,并就「录入完成」提醒大脑一次。
  fetch('/api/enroll/done', { method: 'POST' }).catch(() => {});
});

// ============================================================
//  视觉 iframe + 在场态 —— 后端探测 8088 /present:挂载画面 + 区分名册在场/离场。
// ============================================================
const visionFrame = document.getElementById('visionFrame');
const visionFrameBg = document.getElementById('visionFrameBg');
const visionFallback = document.getElementById('visionFallback');
const rosterStats = document.getElementById('rosterStats');
const strangerPill = document.getElementById('strangerPill');
const strangerText = document.getElementById('strangerText');
// 直连 MJPEG 流(multipart/x-mixed-replace),塞进 <img>。
// 不走 8088 的 HTML 页(其 body 是深色底,iframe 内嵌会露黑框)。
const VISION_URL = 'http://127.0.0.1:8088/stream';
let visionMounted = false;

// 在场态(person_id 优先、fallback name);ready=false 时不做在场判断。
let presentKeys = new Set();
let strangerCount = 0;
let visionReady = false;

function cardIsPresent(card) {
  const pid = card.dataset.pid;
  const name = card.dataset.name;
  return (pid && presentKeys.has(pid)) || (name && presentKeys.has(name));
}

// 给名册卡片打 present/absent、把在场者置顶、刷新统计与陌生人胶囊。
function applyPresence() {
  const cards = Array.from(peopleEl.querySelectorAll('.card'));
  let presentN = 0;
  for (const card of cards) {
    if (!visionReady) {
      card.classList.remove('present', 'absent');
      continue;
    }
    if (cardIsPresent(card)) {
      card.classList.add('present');
      card.classList.remove('absent');
      presentN++;
    } else {
      card.classList.add('absent');
      card.classList.remove('present');
    }
  }
  // 在场者置顶(sort 稳定 → 组内保持原顺序);仅顺序变化时才重排,避免每轮抖动。
  if (visionReady && cards.length) {
    const sorted = cards.slice().sort(
      (a, b) => (cardIsPresent(b) ? 1 : 0) - (cardIsPresent(a) ? 1 : 0)
    );
    const cur = Array.from(peopleEl.children);
    const same = cur.length === sorted.length && cur.every((c, i) => c === sorted[i]);
    if (!same) sorted.forEach((c) => peopleEl.appendChild(c));
  }
  rosterStats.textContent = visionReady
    ? `${presentN} 在场 · ${cards.length} 已录`
    : `${cards.length} 已录`;
  if (visionReady && strangerCount > 0) {
    strangerText.textContent = `画面中 · ${strangerCount} 位陌生人`;
    strangerPill.hidden = false;
  } else {
    strangerPill.hidden = true;
  }
}

async function pollVision() {
  let s = { ready: false, present: [], strangers: 0 };
  try {
    s = await (await fetch('/api/vision/status')).json();
  } catch (_) {}
  visionReady = !!s.ready;
  presentKeys = new Set((s.present || []).map((p) => p.person_id || p.name));
  strangerCount = s.strangers || 0;
  applyPresence();

  if (visionReady && !visionMounted) {
    visionFrame.src = VISION_URL;
    visionFrameBg.src = VISION_URL;
    visionMounted = true;
    visionFallback.hidden = true;
  } else if (!visionReady && visionMounted) {
    // 画面掉了 → 卸载并回到监控态。
    visionFrame.removeAttribute('src');
    visionFrameBg.removeAttribute('src');
    visionMounted = false;
    visionFallback.hidden = false;
  } else if (!visionReady) {
    visionFallback.hidden = false;
  }
}
pollVision();
setInterval(pollVision, 2500);

// ============================================================
//  自绘窗口控件(无边框 pywebview 窗口)
// ============================================================
const winCtl = document.getElementById('winCtl');
const winMin = document.getElementById('winMin');
const winClose = document.getElementById('winClose');

function bindWindowControls() {
  winCtl.hidden = false;
  winMin.addEventListener('click', () => { window.pywebview?.api?.minimize?.(); });
  winClose.addEventListener('click', () => { window.pywebview?.api?.close?.(); });
}
if (window.pywebview && window.pywebview.api) bindWindowControls();
else window.addEventListener('pywebviewready', bindWindowControls);

// ============================================================
//  启动
// ============================================================
resize();
requestAnimationFrame(draw);
connectAudioWS();
loadIdentities();
