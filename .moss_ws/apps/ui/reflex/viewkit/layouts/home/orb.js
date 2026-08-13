// 心核动画 —— 由 layout.py 读入,经 _HelmetSync(defer=False)同步注入 <head>。
//
// ⚠ 版本纪律:任何修改必须递增下方 IIFE 内的 VER,否则版本化单例守卫
//   (__mossHomeOrbVer)会让旧循环继续运行、新代码永不接管。
//
// 单例守卫 + 每帧重查 DOM:hot-reload / layout 切换后无需重启动画循环。
// mood 参数表可直接加新条目扩展状态;未知 mood 回退 idle。
// 三维轨道:canvas 轨道线与 DOM 图标共用同一组几何参数(YF / 进动角 / 半径),
// 轨道线在球后的一段被真实遮挡(canvas 内先画后段再画球体),图标靠缩放/明暗/
// 失焦表现深度,且轨道纵向半径 > 球体投影半径,后侧图标从球顶外缘经过、永不被挡。
(function () {
  // 版本化单例：Reflex 热更新不刷新页面，旧循环靠版本号检查自行退出，
  // 新代码总能接管。（首次从无版本号的旧版升级需手动刷新一次页面。）
  var VER = 45;
  if (window.__mossHomeOrbVer === VER) return;
  window.__mossHomeOrbVer = VER;
  var myVer = VER;

  // ── 焦点窗弹出起点 ──
  // 统一从「焦点 pane 的 icon 实时位置」推导，点击与自动冒头走同一条路：
  // layoutOrbit 每帧记录各 chip 屏幕坐标；浮卡点击另记点击位置（此时轨道已隐藏）。
  // win-pop 元素挂载瞬间（MutationObserver，先于首帧绘制）把起点写入 CSS 变量。
  var CHIP_POS = {};
  if (window.__mossPopClick) document.removeEventListener('click', window.__mossPopClick, true);
  window.__mossPopClick = function (e) {
    var src = e.target.closest && e.target.closest('.aux-card');
    if (!src) return;
    var r = src.getBoundingClientRect();
    window.__mossPopFrom = [r.left + r.width / 2, r.top + r.height / 2, Date.now()];
  };
  document.addEventListener('click', window.__mossPopClick, true);

  function setPopOrigin() {
    var bridge = document.getElementById('home-orb-data');
    var pane = bridge && bridge.dataset.boost;
    var from = null;
    var c = window.__mossPopFrom;
    if (c && Date.now() - c[2] < 900) from = c;
    else if (pane) {
      // 取 boost 第一个实例 id 作为弹入动画起点
      var first = pane.split('|')[0].trim().split(/\s+/)[0];
      from = CHIP_POS[first] || CHIP_POS[first.split(':')[0]] || null;
    }
    var st = document.documentElement.style;
    st.setProperty('--pop-dx', (from ? from[0] - window.innerWidth / 2 : 0) + 'px');
    st.setProperty('--pop-dy', (from ? from[1] - window.innerHeight / 2 : 0) + 'px');
  }
  if (window.__mossPopObs) window.__mossPopObs.disconnect();
  window.__mossPopObs = new MutationObserver(function (muts) {
    for (var m = 0; m < muts.length; m++) {
      var added = muts[m].addedNodes;
      for (var n = 0; n < added.length; n++) {
        var el = added[n];
        if (el.nodeType !== 1) continue;
        if (el.classList.contains('win-pop') || (el.querySelector && el.querySelector('.win-pop'))) {
          setPopOrigin();
          return;
        }
      }
    }
  });
  // observe(document.body) 必须等 body 存在：helmet 把本脚本注入 <head>，
  // SSR 页面解析期同步执行时 body 还是 null，直接 observe 会抛 TypeError
  // 杀死整个 IIFE（版本号已写入，重试被单例守卫挡掉）→ 球体与轨道全灭。

  var MOODS = {
    idle:      { a: [104, 168, 250], b: [40, 68, 170],   c: [184, 222, 252], breath: 6.0, ring: 0.05, wobble: 0.14, dust: 26, energy: 0.22, fil: 3, bias: 0 },
    listening: { a: [52, 216, 186],  b: [18, 132, 120],  c: [182, 244, 234], breath: 2.5, ring: 0.16, wobble: 0.45, dust: 54, energy: 0.60, fil: 6, bias: -0.9 },
    thinking:  { a: [158, 66, 232],  b: [78, 24, 154],   c: [232, 162, 238], breath: 4.2, ring: 0.20, wobble: 0.32, dust: 60, energy: 0.60, fil: 8, bias: -0.35 },
    speaking:  { a: [242, 174, 100], b: [158, 74, 96],   c: [248, 222, 186], breath: 2.8, ring: 0.13, wobble: 0.42, dust: 54, energy: 0.72, fil: 6, bias: 0.7 },
    executing: { a: [56, 206, 150],  b: [16, 116, 106],  c: [172, 238, 208], breath: 2.0, ring: 0.30, wobble: 0.32, dust: 40, energy: 0.75, fil: 7, bias: 0 }
  };
  var MAX_DUST = 40;
  var YF = 0.46;              // 轨道纵向压扁率（canvas 轨道线与 DOM 图标共用）
  var BALL = 0.145;           // 球体半径系数（须 < YF * 轨道半径系数，保证后侧图标不被挡）
  var SHOW_ORBIT = false;     // 透明宿主极简态:去掉轨道环与图标,只留心核(改 true 恢复)

  var cur = {
    a: MOODS.idle.a.slice(), b: MOODS.idle.b.slice(), c: MOODS.idle.c.slice(),
    breath: MOODS.idle.breath, ring: MOODS.idle.ring, wobble: MOODS.idle.wobble,
    dust: MOODS.idle.dust, energy: MOODS.idle.energy, fil: MOODS.idle.fil, bias: MOODS.idle.bias
  };
  var scale = 1, alpha = 1, pulse = 0;
  // 相位累加器:呼吸/彗星的角速度随 mood 插值变化,若用「绝对时间 × 当前速度」
  // 算相位,速度微变会被大 t 放大成相位乱跳(状态切换期球径抽搐的根因)。
  var lastNow = 0, bphase = 0, cometPh = 0;

  var _perfSamples = [];
  var _perfFps = 0;
  var _perfMs = 0;
  var _perfCanvasPx = '';

  var dust = [];
  for (var i = 0; i < MAX_DUST; i++) {
    dust.push({
      ang: Math.random() * 6.283,
      rad: 1.35 + Math.random() * 1.1,
      yf: 0.4 + Math.random() * 0.5,
      sp: (0.10 + Math.random() * 0.35) * (Math.random() < 0.5 ? 1 : -1),
      sz: 0.6 + Math.random() * 1.7,
      ph: Math.random() * 6.283,
      drift: 0
    });
  }
  var sparks = [];

  function lerp(x, y, k) { return x + (y - x) * k; }
  function lerp3(u, v, k) { u[0] = lerp(u[0], v[0], k); u[1] = lerp(u[1], v[1], k); u[2] = lerp(u[2], v[2], k); }
  function rgba(c, a) { return 'rgba(' + (c[0] | 0) + ',' + (c[1] | 0) + ',' + (c[2] | 0) + ',' + a + ')'; }
  function precess(t) { return 0.10 * Math.sin(t * 0.10) - 0.06; }

  // 倾斜椭圆轨道的半边（front=true 画前段），亮度随深度渐变。
  // stroke 批量化：按透明度分 16 档（每半边实际落 ~8 档），同档段合并进
  // 一条 path 一次 stroke——96 次 stroke/环 → ≤8 次，深度渐变肉眼无差。
  var RING_BUCKETS = 8;
  var ringSegs = [];
  for (var _rb = 0; _rb < RING_BUCKETS; _rb++) ringSegs.push([]);

  function ringPass(ctx, cx, cy, R, cosP, sinP, color, width, alphaMax, front) {
    var steps = 48, prev = null, prevD = 0;
    for (var b = 0; b < RING_BUCKETS; b++) ringSegs[b].length = 0;
    for (var i = 0; i <= steps; i++) {
      var a = (i / steps) * 6.283;
      var d = Math.sin(a);
      if ((d > 0) !== front) { prev = null; continue; }
      var px = Math.cos(a) * R, py = d * R * YF;
      var x = cx + px * cosP - py * sinP;
      var y = cy + px * sinP + py * cosP;
      if (prev) {
        // 亮度因子 f ∈ [0.30, 1.00]，映射到档位（用段中点深度）
        var f = 0.30 + 0.70 * ((d + prevD) / 2 + 1) / 2;
        var bi = ((f - 0.30) / 0.70 * RING_BUCKETS) | 0;
        if (bi >= RING_BUCKETS) bi = RING_BUCKETS - 1;
        ringSegs[bi].push(prev[0], prev[1], x, y);
      }
      prev = [x, y];
      prevD = d;
    }
    ctx.lineWidth = width;
    ctx.lineCap = 'round';
    for (var b2 = 0; b2 < RING_BUCKETS; b2++) {
      var segs = ringSegs[b2];
      if (!segs.length) continue;
      ctx.beginPath();
      var lx = NaN, ly = NaN;
      for (var k = 0; k < segs.length; k += 4) {
        // 同档连续段共享端点时省掉 moveTo，接成连续折线
        if (segs[k] !== lx || segs[k + 1] !== ly) ctx.moveTo(segs[k], segs[k + 1]);
        ctx.lineTo(segs[k + 2], segs[k + 3]);
        lx = segs[k + 2]; ly = segs[k + 3];
      }
      ctx.strokeStyle = rgba(color, alphaMax * (0.30 + 0.70 * (b2 + 0.5) / RING_BUCKETS));
      ctx.stroke();
    }
  }

  // 轨道上巡游的彗星流光（带渐亮尾迹）。
  // 尾迹 10 段合并成 3 组 stroke——尾迹全长仅 0.35 弧度，3 级宽度/亮度渐变
  // 与逐段渐变肉眼无差。组边界共享端点，round cap 自然衔接。
  var COMET_BOUNDS = [0, 4, 7, 10];

  function ringComets(ctx, cx, cy, R, cosP, sinP, color, t, front, count, speed) {
    ctx.lineCap = 'round';
    var xs = [], ys = [], ds = [];
    for (var j = 0; j < count; j++) {
      var a0 = t * speed + j * 6.283 / count;
      if ((Math.sin(a0 + 0.18) > 0) !== front) continue;
      for (var s = 0; s <= 10; s++) {
        var a = a0 + s * 0.035;
        var d = Math.sin(a);
        var px = Math.cos(a) * R, py = d * R * YF;
        xs[s] = cx + px * cosP - py * sinP;
        ys[s] = cy + px * sinP + py * cosP;
        ds[s] = d;
      }
      for (var g = 0; g < 3; g++) {
        var s0 = COMET_BOUNDS[g], s1 = COMET_BOUNDS[g + 1];
        ctx.beginPath();
        ctx.moveTo(xs[s0], ys[s0]);
        for (var s2 = s0 + 1; s2 <= s1; s2++) ctx.lineTo(xs[s2], ys[s2]);
        var sm = (s0 + s1) / 2;
        var dm = ds[sm | 0];
        ctx.lineWidth = 0.5 + sm * 0.18;
        ctx.strokeStyle = rgba(color, (sm / 10) * 0.6 * (0.3 + 0.7 * (dm + 1) / 2));
        ctx.stroke();
      }
    }
  }

  function drawDust(ctx, cx, cy, R, t, dt, front) {
    var nd = cur.dust | 0;
    var bias = cur.bias;
    for (var i = 0; i < nd && i < MAX_DUST; i++) {
      var d = dust[i];
      // 径向漂移：bias 负→内吸，正→外抛，速度跟粒子自身角速相关
      d.drift += bias * (0.15 + Math.abs(d.sp) * 1.8) * dt;
      // 漂移超界→从另一端重生，形成源源不断的流动感
      var eff = d.rad + d.drift;
      if (eff < 0.25) d.drift += 3.5;
      if (eff > 4.2) d.drift -= 3.5;
      var a = d.ang + t * d.sp;
      var dep = Math.sin(a);
      if ((dep > 0) !== front) continue;
      var r = R * (d.rad + d.drift) * (1 + 0.06 * Math.sin(t * 0.7 + d.ph));
      var x = cx + Math.cos(a) * r;
      var y = cy + dep * r * d.yf;
      var tw = 0.5 + 0.5 * Math.sin(t * 2 + d.ph * 5);
      var f = (dep + 1) / 2;
      // 靠近中心时粒子缩小（融入心核），远离时放大
      var szMod = 0.5 + 0.5 * Math.min(1, (d.rad + d.drift) / 2.0);
      ctx.beginPath();
      ctx.arc(x, y, d.sz * (0.6 + 0.5 * f) * szMod, 0, 6.283);
      ctx.fillStyle = rgba(cur.a, (0.06 + 0.20 * tw) * (0.35 + 0.65 * f));
      ctx.fill();
    }
  }

  // rAF 原生帧率驱动：不再做全局节流。重活（tickDiagram/tickChart/tickPanel）
  // 已移入独立的 slowTick interval，不跟 Canvas 绘制争抢单帧预算。
  function frame(now) {
    if (window.__mossHomeOrbVer !== myVer) return;
    // 同一帧的重复回调只跑一个且不再排队：watchdog 补挂多余循环时在此自然衰减回单循环
    if (now === window.__mossHomeOrbLastNow) return;
    window.__mossHomeOrbLastNow = now;
    requestAnimationFrame(frame);
    window.__mossHomeOrbTick = Date.now();
    // 单帧绘制异常不许杀死循环（rAF 已重排队，下一帧重试）
    var _t0 = performance.now();
    try { drawFrame(now); } catch (e) {}
    var _elapsed = performance.now() - _t0;
    _perfSamples.push(_elapsed);
    if (_perfSamples.length > 60) _perfSamples.shift();
    var _sum = 0;
    for (var _si = 0; _si < _perfSamples.length; _si++) _sum += _perfSamples[_si];
    _perfMs = _sum / _perfSamples.length;
    _perfFps = 1000 / _perfMs;
    _tickPerf();
  }

  function drawFrame(now) {
    var canvas = document.getElementById('home-orb');
    if (!canvas) return;

    var bridge = document.getElementById('home-orb-data');
    var mood = (bridge && bridge.dataset.mood) || 'idle';
    var focused = !!(bridge && bridge.dataset.focused === '1');
    var target = MOODS[mood] || MOODS.idle;

    var k = 0.035;
    lerp3(cur.a, target.a, k);
    lerp3(cur.b, target.b, k);
    lerp3(cur.c, target.c, k);
    cur.breath = lerp(cur.breath, target.breath, k);
    cur.ring = lerp(cur.ring, target.ring, k);
    cur.wobble = lerp(cur.wobble, target.wobble, k);
    cur.dust = lerp(cur.dust, target.dust, k);
    cur.energy = lerp(cur.energy, target.energy, k);
    cur.fil = lerp(cur.fil, target.fil, k);
    cur.bias = lerp(cur.bias, target.bias, k);
    // 聚焦态自压放轻:dim 遮罩已在上层统一压暗,这里压太狠会让轨道线/呼吸彻底不可见
    scale = lerp(scale, focused ? 0.78 : 1, 0.06);
    alpha = lerp(alpha, focused ? 0.72 : 1, 0.06);

    var dpr = Math.min(window.devicePixelRatio || 1, 0.75);
    var W = window.innerWidth, H = window.innerHeight;
    var _cw = W * dpr | 0, _ch = H * dpr | 0;
    if (canvas.width !== _cw || canvas.height !== _ch) {
      canvas.width = _cw;
      canvas.height = _ch;
    }
    _perfCanvasPx = _cw + "×" + _ch + " dpr" + dpr.toFixed(1);
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    var t = now / 1000;
    var dt = lastNow ? Math.min((now - lastNow) / 1000, 0.1) : 0;
    lastNow = now;
    var cx = W / 2, cy = H / 2;
    // 能量脉动：平滑整流（无 max(0,·) 折点）+ 低通，消除缩放的顿挫感
    var rawP = Math.sin(t * 4.2) * 0.6 + Math.sin(t * 2.3) * 0.4;
    rawP = (rawP + Math.sqrt(rawP * rawP + 0.16)) / 2;
    pulse = lerp(pulse, rawP * cur.energy, 0.12);
    // 呼吸：相位累加（角速度可变），主频叠加半频副波（错相）打破节拍器感
    // cur.bias 偏移振荡中心：0=对称，负值=内收(listening)，正值=外扩(speaking)
    bphase += dt * 6.283 / cur.breath;
    if (bphase > 12.566) bphase -= 12.566;   // 4π：半频副波同步回绕
    var raw = Math.sin(bphase) * 0.7 + Math.sin(bphase * 0.5 + 1.2) * 0.3;
    var breath = (raw * 0.2 + cur.bias * 2.0) * 0.10;
    cometPh += dt * cur.ring * 4;
    if (cometPh > 6.283) cometPh -= 6.283;
    var R = Math.min(W, H) * BALL * scale * (1 + breath + pulse * 0.06);
    var pr = precess(t), cosP = Math.cos(pr), sinP = Math.sin(pr);
    var orbitEl = document.getElementById('home-orbit');
    var Rt = Math.min(W, H) * 0.36 + 30;
    var Rt2 = Rt * 1.42;                 // 外环：更大半径、反向倾斜、反向公转

    ctx.globalAlpha = alpha;

    // 全屏 mood 底色：bias 越强，背景色越浓
    var moodBg = Math.abs(cur.bias);
    if (moodBg > 0.01) {
      ctx.fillStyle = rgba(cur.b, moodBg * 0.08);
      ctx.fillRect(0, 0, W, H);
    }

    // 轨道环随 bias 收扩
    var ringScale = Math.max(0.6, 1 + cur.bias * 0.30);

    // 深色衬底光晕：透明宿主下给心核一个暗部锚点，让辉光与膜面有对照
    var halo = ctx.createRadialGradient(cx, cy, R * 0.15, cx, cy, R * 1.9);
    halo.addColorStop(0, 'rgba(0,0,0,0.16)');
    halo.addColorStop(0.55, 'rgba(0,0,0,0.09)');
    halo.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = halo;
    ctx.fillRect(0, 0, W, H);

    // 外层辉光星云
    var glow = ctx.createRadialGradient(cx, cy, R * 0.2, cx, cy, R * 2.8);
    glow.addColorStop(0, rgba(cur.a, 0.34 + pulse * 0.18 + moodBg * 0.25));
    glow.addColorStop(0.5, rgba(cur.b, 0.14 + moodBg * 0.12));
    glow.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, W, H);

    // ── 后段：被球体遮住的部分先画 ──
    // ctx.globalCompositeOperation = 'lighter';  -- 试验:换默认 source-over 省 GPU
    if (SHOW_ORBIT) {
      if (orbitEl) {
        ringPass(ctx, cx, cy, Rt * ringScale, cosP, sinP, cur.a, 1.0, 0.36, false);
        ringComets(ctx, cx, cy, Rt * ringScale, cosP, sinP, cur.c, t, false, 3, 0.14);
        ringPass(ctx, cx, cy, Rt2 * ringScale, cosP, -sinP, cur.b, 0.9, 0.30, false);
        ringComets(ctx, cx, cy, Rt2 * ringScale, cosP, -sinP, cur.a, t, false, 2, -0.10);
      }
      ringPass(ctx, cx, cy, R * 1.34, cosP, sinP, cur.a, 1.4, 0.55 + pulse * 0.24, false);
      ringPass(ctx, cx, cy, R * 1.62, cosP, sinP, cur.b, 1.0, 0.42, false);
      ringComets(ctx, cx, cy, R * 1.34, cosP, sinP, cur.c, cometPh, false, 2, 1);
    }
    // ctx.globalCompositeOperation = 'source-over';
    drawDust(ctx, cx, cy, R, t, dt, false);

    // ── 球体 ──
    var wob = cur.wobble * (0.6 + pulse * 0.8);

    // 外层柔膜（加色混合、反相扰动）
    // ctx.globalCompositeOperation = 'lighter';  -- 试验:换默认 source-over 省 GPU
    ctx.beginPath();
    var STEPS = 60;
    for (var s = 0; s <= STEPS; s++) {
      var th = (s / STEPS) * 6.283;
      var rr = R * (1.10
        + wob * 0.07 * Math.sin(4 * th - t * 1.1)
        + wob * 0.04 * Math.sin(7 * th + t * 1.6));
      var px = cx + Math.cos(th) * rr;
      var py = cy + Math.sin(th) * rr;
      if (s === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = rgba(cur.b, 0.30 + pulse * 0.12);
    ctx.fill();
    // ctx.globalCompositeOperation = 'source-over';

    // 主膜：多重正弦扰动的闭合曲线
    ctx.beginPath();
    for (var s2 = 0; s2 <= STEPS; s2++) {
      var th2 = (s2 / STEPS) * 6.283;
      var rr2 = R * (1
        + wob * 0.10 * Math.sin(3 * th2 + t * 1.3)
        + wob * 0.06 * Math.sin(5 * th2 - t * 0.9)
        + wob * 0.035 * Math.sin(8 * th2 + t * 2.1));
      var px2 = cx + Math.cos(th2) * rr2;
      var py2 = cy + Math.sin(th2) * rr2;
      if (s2 === 0) ctx.moveTo(px2, py2); else ctx.lineTo(px2, py2);
    }
    ctx.closePath();
    var core = ctx.createRadialGradient(cx - R * 0.25, cy - R * 0.3, R * 0.1, cx, cy, R * 1.15);
    core.addColorStop(0, rgba(cur.a, 0.96 + pulse * 0.04));
    core.addColorStop(0.5, rgba(cur.b, 0.90));
    core.addColorStop(1, rgba(cur.b, 0.62));
    ctx.fillStyle = core;
    ctx.fill();
    ctx.lineWidth = 1.3;
    ctx.strokeStyle = rgba(cur.a, 0.80 + pulse * 0.3);
    ctx.stroke();

    // ctx.globalCompositeOperation = 'lighter';  -- 试验:换默认 source-over 省 GPU

    // 内部能量丝：从核心涌向膜面的弧线，数量/亮度随 mood 与 pulse
    var na = Math.max(1, cur.fil | 0);
    var sw = mood === 'thinking' ? 2.2 : 1;   // thinking:内部旋涡,能量丝更快环绕(思绪在转)
    for (var f2 = 0; f2 < na; f2++) {
      var base = t * (0.35 + 0.13 * (f2 % 3)) * sw + f2 * 6.283 / na;
      var a1 = base, a2 = base + 1.3 + 0.5 * Math.sin(t * 0.9 + f2 * 2);
      var r1 = R * 0.18, r2 = R * (0.52 + 0.26 * Math.sin(t * 1.7 + f2));
      var x1 = cx + Math.cos(a1) * r1, y1 = cy + Math.sin(a1) * r1;
      var x2 = cx + Math.cos(a2) * r2, y2 = cy + Math.sin(a2) * r2 * 0.9;
      var mx = cx + Math.cos((a1 + a2) / 2) * r2 * 0.75;
      var my = cy + Math.sin((a1 + a2) / 2) * r2 * 0.75;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.quadraticCurveTo(mx, my, x2, y2);
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = rgba(cur.c, 0.08 + 0.22 * pulse + 0.06 * Math.sin(t * 3 + f2));
      ctx.stroke();
    }

    // 亮核
    // thinking 专属:核心神经式闪烁(双频拍频的明暗),非 thinking 恒 1 无副作用
    var flick = mood === 'thinking'
      ? 0.58 + 0.42 * Math.abs(Math.sin(t * 9.3) * Math.sin(t * 4.7))
      : 1;
    var nuc = ctx.createRadialGradient(cx, cy, 0, cx, cy, R * (0.30 + pulse * 0.10) * (0.82 + 0.18 * flick));
    nuc.addColorStop(0, 'rgba(255,255,255,' + (0.55 + pulse * 0.35) * flick + ')');
    nuc.addColorStop(0.5, rgba(cur.c, (0.30 + pulse * 0.2) * flick));
    nuc.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = nuc;
    ctx.beginPath();
    ctx.arc(cx, cy, R * (0.32 + pulse * 0.10) * (0.82 + 0.18 * flick), 0, 6.283);
    ctx.fill();

    // 高光 + 下缘轮辉
    var spec = ctx.createRadialGradient(cx - R * 0.34, cy - R * 0.40, 0, cx - R * 0.34, cy - R * 0.40, R * 0.4);
    spec.addColorStop(0, 'rgba(255,255,255,0.35)');
    spec.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = spec;
    ctx.beginPath();
    ctx.arc(cx - R * 0.34, cy - R * 0.40, R * 0.4, 0, 6.283);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(cx, cy, R * 1.02, 0.5, 2.2);
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = rgba(cur.c, 0.16 + pulse * 0.18);
    ctx.stroke();
    // ctx.globalCompositeOperation = 'source-over';

    // ── 前段 ──
    drawDust(ctx, cx, cy, R, t, dt, true);
    // ctx.globalCompositeOperation = 'lighter';  -- 试验:换默认 source-over 省 GPU
    if (SHOW_ORBIT) {
      ringPass(ctx, cx, cy, R * 1.34, cosP, sinP, cur.a, 1.4, 0.72 + pulse * 0.30, true);
      ringPass(ctx, cx, cy, R * 1.62, cosP, sinP, cur.b, 1.0, 0.55, true);
      ringComets(ctx, cx, cy, R * 1.34, cosP, sinP, cur.c, cometPh, true, 2, 1);
      if (orbitEl) {
        ringPass(ctx, cx, cy, Rt * ringScale, cosP, sinP, cur.a, 1.0, 0.52, true);
        ringComets(ctx, cx, cy, Rt * ringScale, cosP, sinP, cur.c, t, true, 3, 0.14);
        ringPass(ctx, cx, cy, Rt2 * ringScale, cosP, -sinP, cur.b, 0.9, 0.45, true);
        ringComets(ctx, cx, cy, Rt2 * ringScale, cosP, -sinP, cur.a, t, true, 2, -0.10);
      }
    }

    // 火花：能量高（如 speaking）时从膜面喷出
    if (Math.random() < cur.energy * 0.25 + pulse * 0.35 - 0.15 && sparks.length < 60) {
      var sa = Math.random() * 6.283, sv = 0.6 + Math.random() * 1.6;
      sparks.push({
        x: cx + Math.cos(sa) * R * 0.95, y: cy + Math.sin(sa) * R * 0.95,
        vx: Math.cos(sa) * sv, vy: Math.sin(sa) * sv - 0.25,
        life: 1, sz: 0.8 + Math.random() * 1.4
      });
    }
    for (var sp = sparks.length - 1; sp >= 0; sp--) {
      var s3 = sparks[sp];
      s3.x += s3.vx; s3.y += s3.vy;
      s3.vx *= 0.985; s3.vy *= 0.985;
      s3.life -= 0.018;
      if (s3.life <= 0) { sparks.splice(sp, 1); continue; }
      ctx.beginPath();
      ctx.moveTo(s3.x - s3.vx * 4, s3.y - s3.vy * 4);
      ctx.lineTo(s3.x, s3.y);
      ctx.lineWidth = s3.sz * s3.life;
      ctx.strokeStyle = rgba(cur.c, 0.5 * s3.life);
      ctx.stroke();
    }
    // ctx.globalCompositeOperation = 'source-over';

    ctx.globalAlpha = 1;

    // 顶栏状态点着色
    var dot = document.getElementById('home-mood-dot');
    if (dot) {
      dot.style.background = rgba(cur.a, 1);
      dot.style.boxShadow = '0 0 10px ' + rgba(cur.a, 0.8);
    }

    // 轨道图标联动：mood 色写进 CSS 变量，chip-disc 的环/辉光随心情色换色
    var de = document.documentElement;
    de.style.setProperty('--mood-a', rgba(cur.a, 1));
    de.style.setProperty('--mood-ring', rgba(cur.a, 0.42));
    de.style.setProperty('--mood-glow', rgba(cur.a, 0.32));

    // 聚焦态：dim 遮罩压住背景光晕，暂停 CSS blur 动画省 GPU
    if (focused !== window.__mossHomeFocused) {
      window.__mossHomeFocused = focused;
      document.documentElement.classList.toggle('home-focused', focused);
    }

    layoutOrbit(now, t, cosP, sinP);
    layoutAux(t);
    layoutWebFrames();
    wireWebLoading();
    tickClock();
    tickTimer();
    tickScroll();
    tickPing();
  }

  function _tickPerf() {
    var el = document.getElementById('home-perf');
    if (!el) {
      el = document.createElement('span');
      el.id = 'home-perf';
      el.style.cssText = 'position:fixed;top:38px;right:30px;z-index:10;' +
        'font-size:10px;letter-spacing:0.1em;' +
        'color:rgba(160,168,230,0.55);font-variant-numeric:tabular-nums;' +
        'pointer-events:none;';
      document.body.appendChild(el);
    }
    if (el) {
      el.textContent = _perfFps.toFixed(0) + 'fps ' + _perfMs.toFixed(1) + 'ms ' + _perfCanvasPx;
    }
  }

  // ── 顶栏常驻时钟：HH:MM 变化才写 DOM ──
  function tickClock() {
    var el = document.getElementById('home-clock');
    if (!el) return;
    var d = new Date();
    var s = ('0' + d.getHours()).slice(-2) + ':' + ('0' + d.getMinutes()).slice(-2);
    if (el.textContent !== s) el.textContent = s;
  }

  // ── 面板探活：owner app 死活由客户端周期 fetch /health 感知（agenda/email/genimg 共用）──
  // 窗口开着时 app 死掉/复活都要能切换离线卡,一次性 server probe 做不到。
  // 面板可多实例同场(舞台 panel + 浮卡 panel),按 url 分别节流探活;
  // 5s 自节流 + in-flight 防重入;pane 未挂载时零探测流量。
  function tickPanel() {
    var els = document.querySelectorAll('.focus-panel');
    if (!els.length) return;
    var reg = window.__mossHomePanel;
    if (!reg || !reg.byUrl) reg = window.__mossHomePanel = { byUrl: {} };
    var now = Date.now();
    var seen = {};
    els.forEach(function (el) {
      var url = el.dataset.panelUrl;
      if (!url || seen[url]) return;
      seen[url] = true;
      var st = reg.byUrl[url] || (reg.byUrl[url] = { last: 0, busy: false });
      if (st.busy || now - st.last < 5000) return;
      st.busy = true;
      st.last = now;
      fetch(url + 'health', { mode: 'no-cors', cache: 'no-store' })
        .then(function () {
          st.busy = false;
          document.querySelectorAll('.focus-panel').forEach(function (cur) {
            if (cur.dataset.panelUrl !== url || !cur.classList.contains('panel-offline')) return;
            cur.classList.remove('panel-offline');
            // 离线期 SSE 已死,重设 src 让 iframe 重连复活
            var frame = cur.querySelector('.panel-iframe');
            if (frame) frame.src = url;
          });
        })
        .catch(function () {
          st.busy = false;
          document.querySelectorAll('.focus-panel').forEach(function (cur) {
            if (cur.dataset.panelUrl === url) cur.classList.add('panel-offline');
          });
        });
    });
  }

  // ── 倒计时：deadline 制（免疫隐藏页 setInterval 节流），状态存全局续显 ──
  function fmtRemain(ms) {
    var s = Math.max(0, Math.ceil(ms / 1000));
    var h = (s / 3600) | 0, m = ((s % 3600) / 60) | 0, ss = s % 60;
    var mm = ('0' + m).slice(-2), sss = ('0' + ss).slice(-2);
    return h > 0 ? h + ':' + mm + ':' + sss : mm + ':' + sss;
  }
  // ── 瞬时强调:一次性动画重启(remove→reflow→add)──
  // 施加前摘掉入场动画类(win-pop/win-enter 早已放完,末态即自然态,摘除无副作用;
  // React VDOM 未变不会补回),否则 animation 属性互相覆盖强调不生效。
  function emphasize(el, cls) {
    if (!el) return;
    el.classList.remove('win-pop', 'win-enter', 'emph-pulse', 'emph-glow');
    void el.offsetWidth;
    el.classList.add(cls);
  }
  // 全屏一瞬光效:#home-flash 懒创建,复发靠 reflow 重启动画
  function fireFlash() {
    var f = document.getElementById('home-flash');
    if (!f) {
      f = document.createElement('div');
      f.id = 'home-flash';
      document.body.appendChild(f);
    }
    f.classList.remove('flash-on');
    void f.offsetWidth;
    f.classList.add('flash-on');
  }

  function tickTimer() {
    var bridge = document.getElementById('home-orb-data');
    var raw = (bridge && bridge.dataset.timer) || '';
    var st = window.__mossHomeTimer;
    if (!st || st.raw !== raw) {
      if (raw) {
        var ci = raw.indexOf(':');
        var secs = parseFloat(ci >= 0 ? raw.slice(0, ci) : raw) || 0;
        st = { raw: raw, deadline: Date.now() + secs * 1000, label: ci >= 0 ? raw.slice(ci + 1) : '' };
      } else {
        st = { raw: '', deadline: 0, label: '' };
      }
      window.__mossHomeTimer = st;
    }
    // data 属性寻址:焦点窗与浮卡的显示元素全量刷(同一时刻可能各有一份)
    var disps = document.querySelectorAll('[data-timer-display]');
    if (!disps.length) return;
    var labs = document.querySelectorAll('[data-timer-label]');
    for (var li = 0; li < labs.length; li++) {
      if (labs[li].textContent !== st.label) labs[li].textContent = st.label;
    }
    var txt, cls, endgame = false;
    if (!st.raw) {
      txt = '--:--';
      cls = 'timer-display';
    } else {
      var remain = st.deadline - Date.now();
      txt = fmtRemain(remain);
      cls = 'timer-display ' + (remain <= 0 ? 'timer-done'
        : remain <= 10000 ? 'timer-danger'
        : remain <= 60000 ? 'timer-warn' : 'timer-safe');
      endgame = remain > 0 && remain <= 10000;
      // 到期一瞬全屏光效:仅在本会话见过正倒计时后触发一次
      //(armed 门槛防页面重载时残留的已过期 timer 重放光效)
      if (remain > 0) st.armed = true;
      else if (st.armed && !st.flashed) { st.flashed = true; fireFlash(); }
    }
    for (var di = 0; di < disps.length; di++) {
      if (disps[di].textContent !== txt) disps[di].textContent = txt;
      if (disps[di].className !== cls) disps[di].className = cls;
      // 末 10 秒:承载卡片整体脉冲(悬浮卡/舞台窗同款)
      var card = disps[di].closest && disps[di].closest('.glass-win');
      if (card && card.classList.contains('timer-endgame') !== endgame) {
        if (endgame) {
          card.classList.remove('win-pop', 'win-enter');
          card.classList.add('timer-endgame');
        } else {
          card.classList.remove('timer-endgame');
        }
      }
    }
  }

  // ── AI 瞬时强调命令:让任意实例窗口跳一下抓住注意力 ──
  // 桥值 "image:1 pulse#3":seq 后缀让同一命令连发也重触发;首见桥值不执行
  // (页面重载时残留的上次强调不该重放)。档位 pulse(默认跳两下)/ glow(柔光)。
  function tickPing() {
    var bridge = document.getElementById('home-orb-data');
    var raw = (bridge && bridge.dataset.ping) || '';
    var st = window.__mossHomePing;
    if (!st) { window.__mossHomePing = { raw: raw }; return; }
    if (st.raw === raw) return;
    st.raw = raw;
    var cmd = raw.split('#')[0].trim();
    if (!cmd) return;
    var sp = cmd.indexOf(' ');
    var id = sp > 0 ? cmd.slice(0, sp) : cmd;
    var mode = sp > 0 ? cmd.slice(sp + 1).trim() : 'pulse';
    var el = document.querySelector(
      '.stage-cell[data-pane="' + id + '"] .glass-win, ' +
      '.aux-slot[data-pane="' + id + '"] .glass-win');
    emphasize(el, mode === 'glow' ? 'emph-glow' : 'emph-pulse');
  }

  // ── AI 滚动命令 + 流式跟尾:无鼠标环境的长内容翻阅 ──
  // 桥值 "text:0 down#3":seq 后缀让同一命令连发也重触发;首见桥值不执行
  // (页面重载时残留的上次滚动命令不该重放)。
  // 流式跟尾:舞台文本窗内容增长且此前贴底时自动滚到底(聊天窗式);
  // AI 翻回上文后不再贴底,跟尾自动停手,与滚动命令互不打架。
  function tickScroll() {
    var bridge = document.getElementById('home-orb-data');
    var raw = (bridge && bridge.dataset.scroll) || '';
    var st = window.__mossHomeScroll;
    if (!st) st = window.__mossHomeScroll = { raw: raw, hs: new WeakMap() };
    if (st.raw !== raw) {
      st.raw = raw;
      var cmd = raw.split('#')[0];
      var sp = cmd.lastIndexOf(' ');
      if (sp > 0) {
        var id = cmd.slice(0, sp), dir = cmd.slice(sp + 1);
        var cell = document.querySelector('.stage-cell[data-pane="' + id + '"]');
        var el = cell && cell.querySelector('.text-scroll, .folder-scroll');
        if (el) {
          if (dir === 'top') el.scrollTo({ top: 0, behavior: 'smooth' });
          else if (dir === 'bottom') el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
          else if (dir === 'up') el.scrollBy({ top: -el.clientHeight * 0.8, behavior: 'smooth' });
          else if (dir === 'down') el.scrollBy({ top: el.clientHeight * 0.8, behavior: 'smooth' });
        }
      }
    }
    var scrolls = document.querySelectorAll('.stage-cell .text-scroll');
    for (var i = 0; i < scrolls.length; i++) {
      var s = scrolls[i];
      var prev = st.hs.get(s);
      if (prev !== undefined && s.scrollHeight > prev &&
          s.scrollTop + s.clientHeight >= prev - 40) {
        s.scrollTop = s.scrollHeight;
      }
      st.hs.set(s, s.scrollHeight);
    }
  }

  // 节点标签对比度修正:模型常在源码里自配浅色底(classDef/style fill),
  // 主题的 nodeTextColor(近白)压不住 → 白字浅底糊成一团。渲染后按每个
  // 节点形状的实际 fill 亮度,把标签翻成深/浅色。半透明 fill 按叠在深色
  // 玻璃底上折算。
  function fixDiagramContrast(box) {
    var nodes = box.querySelectorAll('g.node');
    for (var i = 0; i < nodes.length; i++) {
      var shape = nodes[i].querySelector('rect, polygon, circle, ellipse, path');
      if (!shape) continue;
      var m = getComputedStyle(shape).fill.match(/rgba?\(([\d.]+)[, ]+([\d.]+)[, ]+([\d.]+)(?:[, /]+([\d.]+))?\)/);
      if (!m) continue;
      var a = m[4] === undefined ? 1 : +m[4];
      var lum = (0.2126 * m[1] + 0.7152 * m[2] + 0.0722 * m[3]) * a + 18 * (1 - a);
      var color = lum > 150 ? '#181c38' : '#f2f4ff';
      var labels = nodes[i].querySelectorAll('.nodeLabel, .label span, .label p, text, tspan');
      for (var j = 0; j < labels.length; j++) {
        labels[j].style.color = color;
        if (labels[j].tagName === 'text' || labels[j].tagName === 'tspan') {
          labels[j].setAttribute('fill', color);
        }
      }
    }
  }

  // timeline 溢出修正:块宽写死 190px(width 配置无效),mermaid 的自动折行
  // 只认 ASCII 空格断词,纯 CJK 整段被当成一个"词"横向溢出块外;<br/> 在
  // timeline 里是字面文本,ZWSP 也不认。唯一有效解法:渲染前给长连续片段
  // 每 ~6 个全角宽度插一个空格,mermaid 即正常折行、块高随行数自增。
  // 已用 headless Chrome + vendored mermaid 实测:28px 字号下零溢出。
  function isTimelineSrc(src) {
    var lines = src.split('\n');
    for (var i = 0; i < lines.length; i++) {
      var t = lines[i].trim();
      if (!t || t.indexOf('%%') === 0) continue;
      return /^timeline\b/.test(t);
    }
    return false;
  }

  function chunkTimelineSrc(src) {
    return src.split('\n').map(function (line) {
      if (/^\s*(timeline\s*$|title\s|section\s|%%)/.test(line)) return line;
      return line.split(':').map(function (seg) {
        return seg.replace(/\S+/g, function (run) {
          var tokens = run.match(/[\x21-\x7e]+|[\s\S]/g) || [run];
          var out = '', units = 0;
          for (var j = 0; j < tokens.length; j++) {
            var tk = tokens[j];
            var u = /[\x21-\x7e]/.test(tk) ? tk.length * 0.5 : 1;
            // 断点不落在标点前:行首标点难看
            if (units > 0 && units + u > 6 && !/^[,。、!?;:)》」』]/.test(tk)) {
              out += ' ';
              units = 0;
            }
            out += tk;
            units += u;
          }
          return out;
        });
      }).join(':');
    }).join('\n');
  }

  // timeline 年份(period)框内文字垂直居中。mermaid 内部给 period 框统一
  // 高度时,虚拟测量在 28px 字号下把单行文字量成了两行高(实测:最简
  // timeline 无预处理也是 126px 框配 39px 文字),文字又钉在框顶,底下
  // 空出一整行,看着像多了个换行。不动框(动框要连带挪整个绝对定位布局),
  // 只按 path 与 text 的实际 bbox 把文字组平移到垂直居中。
  function fixTimelineTextCenter(box) {
    var svg = box.querySelector('svg[aria-roledescription="timeline"]');
    if (!svg) return;
    var nodes = svg.querySelectorAll('.timeline-node');
    for (var i = 0; i < nodes.length; i++) {
      var path = nodes[i].querySelector('path.node-bkg');
      var text = nodes[i].querySelector('text');
      if (!path || !text) continue;
      var g2 = text.parentNode;
      var m = /translate\(\s*([-\d.]+)[,\s]+([-\d.]+)/.exec(g2.getAttribute('transform') || '');
      if (!m) continue;
      var pb, tb;
      try { pb = path.getBBox(); tb = text.getBBox(); } catch (e) { continue; }
      if (!tb.height) continue;
      var ty = pb.y + (pb.height - tb.height) / 2 - tb.y;
      g2.setAttribute('transform', 'translate(' + m[1] + ', ' + ty + ')');
    }
  }

  // ── 结构图:Mermaid 乐观重渲染 ──
  // 流式期源码随时残缺:src 变化只记时间戳,稳定 160ms 后才重 parse;
  // parse 失败保留上一帧合法 SVG(不闪错误块),等下次 src 变化再试。
  function tickDiagram() {
    if (!window.mermaid) return;
    var st = window.__mossHomeDiagram;
    if (!st) {
      st = window.__mossHomeDiagram = { seq: 0 };
      // 测量容器:mermaid.render 不传容器时按 viewport 全宽画图(gantt/timeline
      // intrinsic 特宽扁,再被 CSS 缩到窗宽 → 字号等比缩没成细带)。传一个与窗
      // 同宽、挂在 home-root 内(字体一致)的隐藏容器,画出即所见。
      var meas = st.measure = document.createElement('div');
      meas.style.cssText = 'position:absolute;left:-99999px;top:0;visibility:hidden;';
      (document.querySelector('.home-root') || document.body).appendChild(meas);
      try {
        // fontFamily 钉具体字体栈(不用 'inherit'):mermaid 测量文本宽度的临时
        // 容器与最终显示节点若字体不一致(CJK 度量差异在 QtWebEngine 尤甚),
        // 节点框按错宽度画 → 末字被裁。测量=显示,截字消失。
        var FONT = '-apple-system, "PingFang SC", "Noto Sans SC", sans-serif';
        window.mermaid.initialize({
          startOnLoad: false,
          theme: 'dark',
          fontFamily: FONT,
          fontSize: 28,
          // gantt 少行时天然扁,调大条高/字号让 intrinsic 比例不至于razor-thin
          gantt: { barHeight: 26, barGap: 8, topPadding: 44, leftPadding: 96, fontSize: 14, sectionFontSize: 14 },
          // flowchart:间距与 28px 字号成比例;wrappingWidth 放宽让节点横向舒展,
          // 避免长标签折成窄高条、整图竖长后被格高等比压小
          flowchart: { nodeSpacing: 50, rankSpacing: 60, padding: 18, wrappingWidth: 420 },
          themeVariables: {
            darkMode: true,
            background: 'transparent',
            fontFamily: FONT,
            // 必须带单位:纯数字生成非法 CSS `font-size:24` 被浏览器忽略,
            // flowchart 等按 themeVariables 取字号的图会退回 16px 默认值
            fontSize: '28px',
            primaryColor: '#4a57b8',
            primaryTextColor: '#f2f4ff',
            primaryBorderColor: '#8c9aff',
            secondaryColor: '#5a4a99',
            tertiaryColor: '#31396e',
            lineColor: '#93a0f0',
            titleColor: '#f2f4ff',
            nodeTextColor: '#f2f4ff',
            mainBkg: '#4a57b8',
            nodeBorder: '#8c9aff',
            clusterBkg: 'rgba(60,70,140,0.35)',
            clusterBorder: '#5f6cc0',
            edgeLabelBackground: 'transparent',
            // 冷色同族调色板(靛/紫/蓝/青/teal),贴星河毛玻璃气质;
            // 旧 rainbow(含橙红绿)在 mindmap/pie 上扎眼、破坏统一感。
            cScale0: '#5865d6', cScale1: '#7b5fd0', cScale2: '#9d5cc4',
            cScale3: '#5f7fd6', cScale4: '#4f9bc4', cScale5: '#4dab9a',
            cScale6: '#6b74cc', cScale7: '#8a6cce', cScale8: '#5a8ad0',
            cScale9: '#7a5fc8', cScale10: '#4f93b8', cScale11: '#9a6fd0',
          },
        });
      } catch (e) {}
    }
    var hosts = document.querySelectorAll('[data-diagram-src]');
    for (var i = 0; i < hosts.length; i++) {
      (function (host) {
        var src = host.dataset.diagramSrc || '';
        var d = host.__diag || (host.__diag = { src: null, at: 0, done: null, busy: false });
        if (src !== d.src) { d.src = src; d.at = performance.now(); return; }
        var box = host.querySelector('.diagram-svg');
        if (!box) return;
        // done 缓存必须对着 DOM 实证:React 重排(boost 上下台换位)可能复用
        // host 节点(__diag 存活)却重建子树——SVG 是 JS 注入的,virtual DOM
        // 里没有,重排即被抹掉。盒子空了就重画,不管缓存怎么说。
        if (d.busy || (d.done === src && box.firstChild)) return;
        if (performance.now() - d.at < 160) return;
        if (!src.trim()) { d.done = src; return; }
        d.busy = true;
        var id = 'moss-diag-' + (++st.seq);
        // 测量容器设为窗宽,mermaid 按此宽度布局(gantt 不再被 viewport 撑宽)
        st.measure.style.width = (host.clientWidth || 800) + 'px';
        st.measure.innerHTML = '';
        var drawSrc = isTimelineSrc(src) ? chunkTimelineSrc(src) : src;
        window.mermaid.render(id, drawSrc, st.measure).then(function (out) {
          d.busy = false;
          d.done = src;
          if (d.src === src) {
            box.innerHTML = out.svg;
            fixDiagramContrast(box);
            fixTimelineTextCenter(box);
          }
        }).catch(function () {
          d.busy = false;
          d.done = src;
          // mermaid 失败会往 body 残留错误节点,清掉
          var junk = document.getElementById(id) || document.getElementById('d' + id);
          if (junk) junk.remove();
        });
      })(hosts[i]);
    }
  }

  // ── 数据图:ECharts 幂等挂载 ──
  // spec 整体原子投放(append_charts),无 debounce;JSON.parse 失败 warn 后
  // 保留旧图,等下次 spec 变化。尺寸>0 才 init,尺寸变化 resize,断连 dispose。
  function tickChart() {
    if (!window.echarts) return;
    var st = window.__mossHomeChart;
    if (!st) { st = window.__mossHomeChart = { live: [] }; }
      try {
        var axis = {
          axisLine: { lineStyle: { color: 'rgba(148,163,184,0.35)' } },
          axisTick: { lineStyle: { color: 'rgba(148,163,184,0.25)' } },
          axisLabel: { color: '#f1f5f9', fontSize: 20 },
          splitLine: { lineStyle: { color: 'rgba(148,163,184,0.12)' } },
        };
        window.echarts.registerTheme('moss-dark', {
          darkMode: true,
          backgroundColor: 'transparent',
          color: ['#7dd3fc', '#c4b5fd', '#86efac', '#fcd34d', '#f9a8d4', '#94a3b8'],
          textStyle: { color: '#e2e8f0', fontSize: 18 },
          title: {
            textStyle: { color: '#f1f5f9', fontSize: 24, fontWeight: 'bold' },
            subtextStyle: { color: '#cbd5e1', fontSize: 18 },
          },
          grid: { top: 90, bottom: 40, left: 50, right: 30, containLabel: true },
          barMaxWidth: 48,
          legend: { textStyle: { color: '#cbd5e1', fontSize: 17, fontWeight: 'bold' } },
          bar: {
            emphasis: {
              label: { fontSize: 22, fontWeight: 'bold', color: '#fff' },
              itemStyle: {
                borderWidth: 4,
                borderColor: '#fff',
                shadowBlur: 16,
                shadowOffsetX: 0,
                shadowOffsetY: 0,
                shadowColor: 'rgba(255,255,255,0.6)',
              },
            },
          },
          line: {
            symbol: 'circle',
            symbolSize: 8,
            emphasis: {
              symbolSize: 28,
              scale: false,
              itemStyle: { borderWidth: 3, borderColor: '#fff', shadowBlur: 0, shadowColor: 'transparent' },
              label: { show: true, fontSize: 22, fontWeight: 'bold', color: '#fff' },
            },
          },
          pie: {
            label: { color: '#e2e8f0', fontSize: 16, overflow: 'none' },
            emphasis: {
              scale: true,
              scaleSize: 12,
              label: { fontSize: 20, fontWeight: 'bold', color: '#fff' },
            },
          },
          categoryAxis: axis,
          valueAxis: axis,
          timeAxis: axis,
          logAxis: axis,
          emphasis: {
            label: { fontSize: 22, fontWeight: 'bold', color: '#fff' },
            itemStyle: { borderWidth: 3, borderColor: '#fff' },
            lineStyle: { width: 4 },
          },
        });
      } catch (e) {}
    var hosts = document.querySelectorAll('[data-chart-spec]');
    for (var i = 0; i < hosts.length; i++) {
      var host = hosts[i];
      var w = host.clientWidth, h = host.clientHeight;
      if (!(w > 0 && h > 0)) continue;
      var c = host.__ecChart;
      if (!c) {
        // QtWebEngine 6.11 GPU 加速 canvas 2D 光栅化损坏(SkSurface 初始化失败,
        // canvas 建出来但画不上屏);SVG renderer 走 DOM 路径,实机已验证可靠。
        c = host.__ecChart = window.echarts.init(host, 'moss-dark', { renderer: 'svg' });
        host.__ecSpec = null;
        st.live.push(host);
      }
      var spec = host.dataset.chartSpec || '';
      if (spec !== host.__ecSpec) {
        host.__ecSpec = spec;
        try {
          c.setOption(JSON.parse(spec), { notMerge: true });
        } catch (e) {
          console.warn('[moss-chart] bad spec:', String(e));
        }
        var opt = c.getOption();
        // 柱状图:根据柱子数量动态计算窗口宽度;饼图/折线图不收缩
        var chartType = (opt && opt.series && opt.series[0]) ? opt.series[0].type : '';
        if (chartType === 'bar') {
          var n = 0;
          if (opt && opt.series) {
            for (var si = 0; si < opt.series.length; si++) {
              var d = opt.series[si].data;
              if (d) n = Math.max(n, d.length);
            }
          }
          if (n > 0) {
            var BAR = 48, GAP = 14, MARGIN = 80;
            // 类目标签宽度估算(CJK≈fontSize px/字,拉丁≈一半):槽宽取
            // max(柱宽+间距, 标签宽);标签超过 140px 上限则靠 break 换行。
            var xa = (opt.xAxis && opt.xAxis[0]) || {};
            var cats = (xa.type !== 'value' && xa.data) ? xa.data : [];
            var maxLabelPx = 0;
            for (var ci = 0; ci < cats.length; ci++) {
              var s = String(cats[ci]), px = 0;
              for (var k = 0; k < s.length; k++) px += s.charCodeAt(k) > 255 ? 20 : 11;
              if (px > maxLabelPx) maxLabelPx = px;
            }
            var SLOT = Math.max(BAR + GAP, Math.min(maxLabelPx, 140) + 12);
            // 上限取舞台格宽度而非 host 当前宽度——host 被上次收缩过就撑不回去
            var win = host.closest('.focus-win');
            var maxW = w;
            if (win && win.parentElement) maxW = Math.max(w, win.parentElement.clientWidth - 28);
            var idealW = Math.ceil(n * SLOT + MARGIN);
            idealW = Math.max(420, Math.min(idealW, maxW));
            if (cats.length) {
              var labelW = Math.max(40, Math.floor((idealW - MARGIN) / n) - 8);
              c.setOption({ xAxis: { axisLabel: { interval: 0, width: labelW, overflow: 'break' } } });
            }
            host.style.width = idealW + 'px';
            host.__ecW = idealW;
            c.resize({ width: idealW, height: h });
            if (win) { win.style.width = (idealW + 28) + 'px'; win.style.height = 'fit-content'; }
          }
        }
      }
      if (host.__ecW !== w || host.__ecH !== h) {
        host.__ecW = w; host.__ecH = h;
        c.resize();
      }
    }
    for (var j = st.live.length - 1; j >= 0; j--) {
      var el = st.live[j];
      if (!el.isConnected) {
        try { if (el.__ecChart) el.__ecChart.dispose(); } catch (e) {}
        st.live.splice(j, 1);
      }
    }
  }

  // ── 图表交互:AI 控制 ECharts highlight/downplay/focus/reset ──
  // 标签名寻址:"chart:0 highlight 4月" → xAxis.data 精确匹配;
  // 多选逗号分隔:"chart:0 highlight 2月,4月";
  // 指定系列(series.name 精确匹配):"chart:0 highlight 4月 销售额"。
  // 系列级聚焦:"chart:0 focus 销售额" → 该系列线/点加粗+全点数值,
  // 其余系列按 pristine spec 回归原样;"chart:0 reset" → 整图还原。
  // seq 后缀让同一命令连发也重触发;首见桥值不执行(页面重载残留不重放)。
  function tickChartAction() {
    var bridge = document.getElementById('home-orb-data');
    var raw = (bridge && bridge.dataset.chartAction) || '';
    var st = window.__mossHomeChartAction;
    if (!st) { window.__mossHomeChartAction = { raw: raw }; return; }
    if (st.raw === raw) return;
    st.raw = raw;
    var cmd = raw.split('#')[0].trim();
    if (!cmd) return;
    var sp = cmd.split(' ');
    if (sp.length < 2) return;
    var id = sp[0];           // "chart:N"
    var action = sp[1];       // "highlight" | "downplay" | "focus" | "reset"
    var hosts = document.querySelectorAll('[data-chart-spec]');
    var instIdx = parseInt(id.split(':')[1]) || 0;
    if (instIdx >= hosts.length) return;
    var chart = hosts[instIdx].__ecChart;
    if (!chart) return;
    if (action === 'downplay') {
      chart.dispatchAction({ type: 'downplay' });
      return;
    }
    if (action === 'reset') {
      try {
        var pristine = hosts[instIdx].__ecSpec || hosts[instIdx].dataset.chartSpec || '';
        if (pristine) chart.setOption(JSON.parse(pristine), { notMerge: true });
      } catch (e) {}
      chart.dispatchAction({ type: 'downplay' });
      return;
    }
    if (action === 'focus') {
      if (sp.length < 3) return;
      var focusName = sp[2];
      var base = null;
      try {
        base = JSON.parse(hosts[instIdx].__ecSpec || hosts[instIdx].dataset.chartSpec || '');
      } catch (e) {}
      if (!base || !base.series) return;
      // setOption 是深合并:非聚焦系列必须显式写回默认/pristine 值,
      // 传空对象撤不掉上一次 focus 留下的加粗
      var merged = [];
      for (var fi = 0; fi < base.series.length; fi++) {
        var s0 = base.series[fi] || {};
        if (s0.name === focusName) {
          merged.push({
            lineStyle: Object.assign({}, s0.lineStyle || {}, { width: 6 }),
            symbolSize: 13,
            label: { show: true, fontSize: 20, fontWeight: 'bold', color: '#fff', position: 'top' },
            z: 5,
          });
        } else {
          merged.push({
            lineStyle: Object.assign({ width: 2 }, s0.lineStyle || {}),
            symbolSize: s0.symbolSize != null ? s0.symbolSize : 8,
            label: Object.assign({ show: false }, s0.label || {}),
            z: 2,
          });
        }
      }
      chart.setOption({ series: merged });
      chart.dispatchAction({ type: 'downplay' });
      return;
    }
    if (action !== 'highlight' || sp.length < 3) return;
    var labels = sp[2].split(',');
    var seriesIdx = 0;
    // 可选参数:系列名(精确匹配 series[].name),未指定或找不到走默认系列 0
    if (sp.length >= 4) {
      try {
        var sOpt = chart.getOption();
        if (sOpt && sOpt.series) {
          for (var si = 0; si < sOpt.series.length; si++) {
            if (sOpt.series[si].name === sp[3]) { seriesIdx = si; break; }
          }
        }
      } catch (e) {}
    }
    // 标签名 → 下标:先查 xAxis.data(柱/线图),再回退 series[].data[].name(饼图)
    var lookup = null;
    try {
      var opt = chart.getOption();
      if (opt && opt.xAxis && opt.xAxis[seriesIdx]) lookup = opt.xAxis[seriesIdx].data;
      if (!lookup && opt && opt.xAxis && opt.xAxis[0]) lookup = opt.xAxis[0].data;
      // 饼图无 xAxis,回退到 series data 的 name 字段
      if (!lookup && opt && opt.series && opt.series[seriesIdx]) {
        var sd = opt.series[seriesIdx].data;
        if (sd && sd.length) lookup = sd.map(function (d) { return d.name != null ? d.name : d; });
      }
    } catch (e) {}
    if (!lookup) return;
    for (var pi = 0; pi < labels.length; pi++) {
      var idx = lookup.indexOf(labels[pi]);
      if (idx >= 0) {
        chart.dispatchAction({ type: 'highlight', seriesIndex: seriesIdx, dataIndex: idx });
      }
    }
  }

  // iframe 加载覆盖层：load 后给宿主容器打 web-loaded（CSS 淡出遮罩）。
  // 每帧扫描 + 元素自身挂标记：src 真正变化（同一实例换 URL）时撤掉
  // web-loaded 重新遮罩；12s 兜底强制揭开（防 load 永不触发）。
  function wireWebLoading() {
    var frames = document.querySelectorAll('#home-web-layer .web-frame > iframe');
    for (var i = 0; i < frames.length; i++) {
      var f = frames[i];
      if (!f.__wlWired) {
        f.__wlWired = true;
        f.__wlT0 = Date.now();
        f.addEventListener('load', function (e) {
          var el = e.target;
          el.__wlSrc = el.src;
          if (el.parentElement) el.parentElement.classList.add('web-loaded');
        });
      }
      if (f.__wlSrc && f.src !== f.__wlSrc) {
        f.__wlSrc = null;
        f.__wlT0 = Date.now();
        f.parentElement.classList.remove('web-loaded');
      }
      if (!f.__wlSrc && Date.now() - f.__wlT0 > 12000) {
        f.__wlSrc = f.src;
        f.parentElement.classList.add('web-loaded');
      }
    }
  }

  // ── 常驻 web 层贴座位：iframe 永不卸载/换父（那是仅有的两个浏览器重载触发点）──
  // 焦点窗/浮卡只渲染空座位 [data-web-seat]，此处每帧把 #home-web-layer 里的
  // 容器 translate/resize 到座位几何上；找不到座位（全景/拒嵌）→ visibility 隐藏。
  // 座位换位置（焦点切换）只是容器移动 + iframe 重排缩放，页面绝不重载。
  // 内部按固定设计宽排版、整体缩放到座位宽：页面横向撑满、只留纵向滚动
  //（AI 无法拖横向滚动条，宽度必须一次到位）。位置/尺寸带低通，切换时平滑滑移。
  var SEAT_DESIGN = { focus: 1180, aux: 900 };
  function layoutWebFrames() {
    var layer = document.getElementById('home-web-layer');
    if (!layer) return;
    var frames = layer.children;
    for (var i = 0; i < frames.length; i++) {
      var fr = frames[i];
      var seat = document.querySelector('[data-web-seat="' + fr.getAttribute('data-web-index') + '"]');
      var r = seat ? seat.getBoundingClientRect() : null;
      if (!r || !r.width || !r.height) {
        if (fr.style.visibility !== 'hidden') fr.style.visibility = 'hidden';
        fr.__seat = null;
        continue;
      }
      var mode = seat.getAttribute('data-seat-mode') === 'aux' ? 'aux' : 'focus';
      fr.classList.toggle('wf-aux', mode === 'aux');
      var g = fr.__seat;
      if (!g || fr.style.visibility === 'hidden') {
        // 首次入座直接贴合（座位自身的入场动画已经在动，不再叠加滑移）
        g = { x: r.left, y: r.top, w: r.width, h: r.height };
      } else {
        var k = 0.35;
        g.x += (r.left - g.x) * k;
        g.y += (r.top - g.y) * k;
        g.w += (r.width - g.w) * k;
        g.h += (r.height - g.h) * k;
        if (Math.abs(r.left - g.x) + Math.abs(r.top - g.y) +
            Math.abs(r.width - g.w) + Math.abs(r.height - g.h) < 1) {
          g = { x: r.left, y: r.top, w: r.width, h: r.height };
        }
      }
      fr.__seat = g;
      if (fr.style.visibility !== 'visible') fr.style.visibility = 'visible';
      var tr = 'translate(' + g.x.toFixed(2) + 'px,' + g.y.toFixed(2) + 'px)';
      if (fr.style.transform !== tr) fr.style.transform = tr;
      var w = g.w.toFixed(1) + 'px', h = g.h.toFixed(1) + 'px';
      if (fr.style.width !== w) fr.style.width = w;
      if (fr.style.height !== h) fr.style.height = h;
      var ifr = fr.firstElementChild;
      if (ifr && ifr.tagName === 'IFRAME') {
        var s = g.w / SEAT_DESIGN[mode];
        var iw = SEAT_DESIGN[mode] + 'px';
        var ih = (g.h / s).toFixed(1) + 'px';
        var itr = 'scale(' + s.toFixed(4) + ')';
        if (ifr.style.width !== iw) ifr.style.width = iw;
        if (ifr.style.height !== ih) ifr.style.height = ih;
        if (ifr.style.transform !== itr) ifr.style.transform = itr;
      }
    }
  }

  // 三维轨道图标布局：深度→缩放/透明度/失焦/层级；几何与 canvas 轨道线一致
  // 双轨道：data-ring 分组，内环正转、外环反向公转 + 反向倾斜（镜像轨道面）
  var RING_CFG = [
    { rk: 1.0,  spin: 0.00006,   mir: 1,  phase: 0   },
    { rk: 1.42, spin: -0.000042, mir: -1, phase: 1.1 }
  ];
  function layoutOrbit(now, t, cosP, sinP) {
    var orbit = document.getElementById('home-orbit');
    if (!orbit) return;
    var kids = orbit.children;
    if (!kids.length) return;
    var groups = [[], []];
    for (var i = 0; i < kids.length; i++) {
      groups[kids[i].getAttribute('data-ring') === '1' ? 1 : 0].push(kids[i]);
    }
    var w = window.innerWidth, h = window.innerHeight;
    var cx = w / 2, cy = h / 2;
    var Rbase = Math.min(w, h) * 0.36 + 30;
    for (var g = 0; g < 2; g++) {
      var n = groups[g].length;
      if (!n) continue;
      var cfg = RING_CFG[g];
      var ringScale = Math.max(0.6, 1 + cur.bias * 0.30);
      var R = Rbase * cfg.rk * ringScale;
      var sP = sinP * cfg.mir;
      var spin = now * cfg.spin + cfg.phase;
      for (var j = 0; j < n; j++) {
        var a = spin + (j / n) * 6.283;
        var d = Math.sin(a);                 // 深度：>0 前侧
        var px = Math.cos(a) * R, py = d * R * YF;
        var x = cx + px * cosP - py * sP;
        var y = cy + px * sP + py * cosP + Math.sin(now * 0.001 + j * 2.1 + g * 3) * 5;
        var f = (d + 1) / 2;
        var kid = groups[g][j];
        var pid = kid.getAttribute('data-pane');
        if (pid) CHIP_POS[pid] = [x, y];
        kid.style.transform = 'translate(' + x + 'px,' + y + 'px) translate(-50%,-50%) scale(' + (0.62 + 0.5 * f) + ')';
        kid.style.opacity = (0.42 + 0.58 * f).toFixed(3);
        kid.style.zIndex = 120 + Math.round(d * 40);
        // 透明宿主下 filter:blur 会留白色重影,深度改用 opacity 单独表达
      }
    }
  }
  // ── 浮卡散布：舞台外围椭圆环带按角度分布 + 实例种子抖动 + 缓慢漂浮 ──
  // 四角/上/下/左右全用（底部输入条是开发临时物，不留白）；角度槽位按 DOM
  // 顺序指派、同一实例位置稳定（空间记忆）；堆叠可接受（用户拍板），
  // 超出槽位数绕圈复用，靠种子抖动与圈间错位自然散开。
  function hashSeed(s) {
    var h = 2166136261;
    for (var i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = (h * 16777619) >>> 0;
    }
    return h;
  }
  function layoutAux(t) {
    var layer = document.getElementById('home-aux');
    if (!layer) return;
    var kids = layer.children;
    if (!kids.length) return;
    var w = window.innerWidth, h = window.innerHeight;
    // 舞台矩形：优先量实际 .focus-slot（平铺/贴内容后尺寸随内容变），
    // 公式仅作 fallback（与 .focus-slot CSS 默认参数一致）
    var fw = Math.min(1080, w * 0.86), fh = Math.min(h * 0.70, 640);
    var fx0 = (w - fw) / 2, fx1 = fx0 + fw;
    var fy0 = (h - fh) / 2, fy1 = fy0 + fh;
    var slotEl = document.querySelector('.home-focus-area .focus-slot');
    if (slotEl) {
      var fr = slotEl.getBoundingClientRect();
      if (fr.width > 40 && fr.height > 40) {
        fx0 = fr.left; fx1 = fr.right; fy0 = fr.top; fy1 = fr.bottom;
      }
    }
    var M = 80;                          // 舞台与浮卡的间距
    var CW = 360;                        // 卡片兜底宽度（实宽量 offsetWidth,视频卡更宽）
    var cx = (fx0 + fx1) / 2, cy = (fy0 + fy1) / 2;
    // 角度槽位（屏幕坐标 y 向下）：右上、左上、右中、左中、正上、右下、左下、正下。
    // 下半圈垫底：屏幕下方有字幕/输入等其他 UI，尽量最后才占。
    // 槽 0 = 右上，浮卡（timer）在 DOM 前排恒占它——浮卡增减不挪浮卡。
    var ANG = [-0.85, Math.PI + 0.85, 0, Math.PI, -Math.PI / 2,
               0.85, Math.PI - 0.85, Math.PI / 2];
    // 左右带余量决定横向缩放（带越窄卡越小，不压舞台）
    var sideBand = Math.min(fx0, w - fx1);
    for (var i = 0; i < kids.length; i++) {
      var kid = kids[i];
      if (kid.style.display) kid.style.display = '';
      var id = kid.getAttribute('data-pane') || String(i);
      var seed = hashSeed(id);
      var ang = ANG[i % ANG.length]
        + ((seed & 255) / 255 - 0.5) * 0.22            // 种子角度抖动
        + Math.floor(i / ANG.length) * 0.35;           // 绕圈第二层错位
      var ph = ((seed >> 16) & 255) / 255 * 6.283;
      var cosA = Math.cos(ang), sinA = Math.sin(ang);
      var kw = kid.offsetWidth || CW;
      var kidH = kid.offsetHeight || 200;
      // 上/下带按卡高算缩放，左右带按卡宽算，斜向按角度插值取中
      var scH = sideBand < kw + M * 2 ? Math.max(0.62, (sideBand - M * 2) / kw) : 1;
      var vBand = sinA < 0 ? fy0 - 70 : h - fy1 - 20;
      var scV = vBand < kidH + M * 2
        ? Math.max(0.62, Math.max(60, vBand - M * 2) / kidH) : 1;
      var ax = Math.abs(cosA);
      var sc = Math.min(1, scH * ax + scV * (1 - ax));
      // 椭圆半轴 = 舞台半宽/半高 + 间距 + 半卡：卡心落在环带上，四周不压舞台；
      // 四角向外多拉一点（超椭圆化）：纯椭圆的对角点离舞台角太近
      var bulge = 1 + 0.12 * Math.abs(Math.sin(2 * ang));
      var RX = (fx1 - fx0) / 2 + M + kw * sc / 2;
      var RY = (fy1 - fy0) / 2 + M + kidH * sc / 2;
      var ex = cx + RX * bulge * cosA + Math.sin(t * 0.5 + ph) * 6;
      var ey = cy + RY * bulge * sinA + Math.cos(t * 0.4 + ph * 1.7) * 6;
      // 视口内收：以视觉中心钳位（transform-origin 0 0，视觉尺寸 = 设计尺寸×sc）
      ex = Math.max(10 + kw * sc / 2, Math.min(ex, w - 10 - kw * sc / 2));
      ey = Math.max(70 + kidH * sc / 2, Math.min(ey, h - 20 - kidH * sc / 2));
      var x = ex - kw * sc / 2, y = ey - kidH * sc / 2;
      kid.style.transform = 'translate(' + x + 'px,' + y + 'px)' + (sc < 1 ? ' scale(' + sc.toFixed(3) + ')' : '');
    }
  }

  // ── 自愈启动：body 就绪后才 observe + 起循环；watchdog 兜底重启停摆的循环 ──
  // QtWebEngine 陷阱：MOSHI 壳在 QStackedWidget 里后台预热 webview，页面以
  // document.hidden=true 加载，rAF 被挂起且切前台后排队的回调可能被丢弃。
  // 所以 watchdog 不看 hidden：停摆时既重挂 rAF，也直接驱动一帧 drawFrame
  //（timer 在隐藏页仍会跑），并在 visibilitychange/pageshow 时立即踢一脚。
  function boot() {
    if (window.__mossHomeOrbVer !== myVer) return;
    try {
      window.__mossPopObs.observe(document.body, { childList: true, subtree: true });
    } catch (e) {}
    requestAnimationFrame(frame);
    // 图表/面板不跟 Canvas 争抢单帧预算，独立低速 interval
    window.__mossHomeOrbSlowTick = setInterval(function () {
      if (window.__mossHomeOrbVer !== myVer) { clearInterval(window.__mossHomeOrbSlowTick); return; }
      try { tickDiagram(); } catch (e) {}
      try { tickChart(); } catch (e) {}
      try { tickChartAction(); } catch (e) {}
      try { tickPanel(); } catch (e) {}
    }, 250);
  }
  if (document.body) boot();
  else document.addEventListener('DOMContentLoaded', boot);

  function kick() {
    if (window.__mossHomeOrbVer !== myVer) return;
    requestAnimationFrame(frame);
    if (Date.now() - (window.__mossHomeOrbTick || 0) > 300) {
      try { drawFrame(performance.now()); } catch (e) {}
    }
  }
  window.__mossHomeOrbKick = kick;
  if (window.__mossHomeOrbVis) {
    document.removeEventListener('visibilitychange', window.__mossHomeOrbVis);
    window.removeEventListener('pageshow', window.__mossHomeOrbVis);
    window.removeEventListener('focus', window.__mossHomeOrbVis);
  }
  window.__mossHomeOrbVis = kick;
  document.addEventListener('visibilitychange', kick);
  window.addEventListener('pageshow', kick);
  window.addEventListener('focus', kick);

  if (window.__mossHomeOrbWatch) clearInterval(window.__mossHomeOrbWatch);
  window.__mossHomeOrbWatch = setInterval(function () {
    if (window.__mossHomeOrbVer !== myVer) { clearInterval(window.__mossHomeOrbWatch); return; }
    if (!document.body) return;
    if (Date.now() - (window.__mossHomeOrbTick || 0) <= 2500) return;
    requestAnimationFrame(frame);
    try { drawFrame(performance.now()); } catch (e) {}
  }, 1500);
})();
