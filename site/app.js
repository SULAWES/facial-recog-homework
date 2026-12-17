(() => {
  "use strict";
  const S = window.SHOWCASE;
  const NS = "http://www.w3.org/2000/svg";
  const ZH = { angry: "愤怒", disgust: "厌恶", fear: "恐惧", happy: "开心", neutral: "中性", sad: "悲伤", surprise: "惊讶" };
  const CLS = S.classes;
  const N = S.samples.length;
  const O = S.overall;

  const METHODS = [
    { id: "cn", name: "ControlNet", full: "ControlNet（分器官 512）", color: "--cn", steps: [{ key: "org_0p8", label: "s = 0.8" }, { key: "org_1", label: "s = 1.0" }] },
    { id: "gan", name: "表情约束 cGAN", full: "表情约束 cGAN", color: "--gan", steps: [["0", "0"], ["0p5", "0.5"], ["1", "1"]].map(([k, l]) => ({ key: `bal_${k}`, label: `α = ${l}` })) },
    { id: "ours", name: "ANONTOKYO", full: "ANONTOKYO", color: "--ours", steps: [{ key: "lp_fixed", label: "" }] },
  ];
  const byId = Object.fromEntries(METHODS.map(m => [m.id, m]));
  const src = (j, key) => `static/samples/${S.samples[j].id}/${key}.webp`;
  const rec = (key, j) => { const r = S.records[key]; return { probs: r.probs[j], hit: r.top1_hit ? r.top1_hit[j] : null }; };
  const argmax = a => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);
  const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
  const cname = j => ZH[CLS[S.samples[j].cls]];
  function el(tag, attrs = {}, parent) {
    const svg = tag.startsWith("svg:");
    const n = svg ? document.createElementNS(NS, tag.slice(4)) : document.createElement(tag);
    for (const k in attrs) {
      if (k === "text") n.textContent = attrs[k];
      else n.setAttribute(k, attrs[k]);
    }
    if (parent) parent.appendChild(n);
    return n;
  }
  const sv = (tag, attrs, parent) => el("svg:" + tag, attrs, parent);
  const cv = v => `var(${v})`;

  // ---------- 提示框 ----------
  const tip = document.getElementById("tip");
  function showTip(html, evt, target) {
    tip.innerHTML = html;
    tip.style.opacity = 1;
    let x, y;
    if (evt.type.startsWith("mouse")) { x = evt.clientX; y = evt.clientY; }
    else { const b = target.getBoundingClientRect(); x = b.left + b.width / 2; y = b.top; }
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let left = x + 14, top = y - th - 10;
    if (left + tw > innerWidth - 8) left = x - tw - 14;
    if (top < 8) top = y + 16;
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }
  const hideTip = () => { tip.style.opacity = 0; };
  function bindTip(node, html) {
    node.setAttribute("tabindex", "0");
    node.addEventListener("mousemove", e => showTip(html, e, node));
    node.addEventListener("mouseleave", hideTip);
    node.addEventListener("focus", e => showTip(html, e, node));
    node.addEventListener("blur", hideTip);
  }

  // ---------- 预览图 ----------
  (function teaser() {
    const box = document.getElementById("teaser");
    const pick = [];
    const seen = new Set();
    S.samples.forEach((s, j) => { if (!seen.has(s.cls)) { seen.add(s.cls); pick.push(j); } });
    S.samples.forEach((s, j) => { if (pick.length < 6 && !pick.includes(j)) pick.push(j); });
    const cols = pick.slice(0, 6);
    const row = (label, key) => {
      el("div", { class: "rl", text: label }, box);
      cols.forEach((j, c) => el("img", { src: src(j, key), alt: `${label}，原图表情${cname(j)}`, width: 256, height: 256, class: c >= 3 ? "hide-sm" : "" }, box));
    };
    row("原图", "orig");
    row("ANONTOKYO", "lp_fixed");
    el("div", {}, box);
    cols.forEach((j, c) => el("div", { class: "cl" + (c >= 3 ? " hide-sm" : ""), text: cname(j) }, box));
  })();

  // ---------- 交互浏览 ----------
  const state = { j: 0, m: "ours", step: 0, view: "split", cut: 50 };
  const thumbs = document.getElementById("thumbs");
  S.samples.forEach((s, j) => {
    const b = el("button", { type: "button", "aria-label": `样本 ${j + 1}，原图表情${cname(j)}` }, thumbs);
    el("img", { src: src(j, "orig"), alt: "", width: 256, height: 256, loading: "lazy" }, b);
    b.addEventListener("click", () => { state.j = j; render(); });
  });
  const mtabs = document.getElementById("mtabs");
  METHODS.forEach(m => {
    const b = el("button", { type: "button", "data-m": m.id, text: m.name }, mtabs);
    b.addEventListener("click", () => { state.m = m.id; state.step = m.steps.length - 1; render(); });
  });
  const stabs = document.getElementById("stabs");
  document.querySelectorAll("#vtabs button").forEach(b => b.addEventListener("click", () => { state.view = b.dataset.view; render(); }));

  function buildViewer(key, lab) {
    const v = document.getElementById("viewer");
    v.innerHTML = "";
    v.className = state.view === "split" ? "split" : "";
    if (state.view === "side") {
      const w = el("div", { class: "side" }, v);
      for (const [k, t] of [["orig", "原图"], [key, lab]]) {
        const box = el("div", { class: "imgbox" }, w);
        el("img", { src: src(state.j, k), alt: t, width: 256, height: 256 }, box);
        el("span", { class: "tag l", text: t }, box);
      }
      return;
    }
    const box = el("div", { class: "imgbox", role: "slider", tabindex: 0, "aria-label": "左右拖动对比原图与匿名图", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": Math.round(state.cut) }, v);
    const set = c => {
      state.cut = Math.min(100, Math.max(0, c));
      box.style.setProperty("--cut", state.cut + "%");
      box.setAttribute("aria-valuenow", Math.round(state.cut));
    };
    set(state.cut);
    el("img", { src: src(state.j, "orig"), alt: "原图", width: 256, height: 256 }, box);
    el("img", { class: "top", src: src(state.j, key), alt: lab, width: 256, height: 256 }, box);
    el("span", { class: "tag l", text: "原图" }, box);
    el("span", { class: "tag r", text: lab }, box);
    el("div", { class: "handle" }, box);
    let drag = null, frame = 0;
    const paint = () => {
      frame = 0;
      if (drag && box.isConnected) set(100 * (drag.x - drag.left) / drag.width);
    };
    const stop = () => {
      cancelAnimationFrame(frame);
      frame = 0;
      drag = null;
    };
    box.addEventListener("pointerdown", e => {
      if (drag || !e.isPrimary || e.button !== 0) return;
      const { left, width } = box.getBoundingClientRect();
      drag = { id: e.pointerId, left, width, x: e.clientX, y: e.clientY, pending: e.pointerType === "touch" };
      box.setPointerCapture(e.pointerId);
      if (!drag.pending) paint();
    });
    box.addEventListener("pointermove", e => {
      if (e.pointerId !== drag?.id) return;
      // 触屏确认横向拖动后再移动分界线，纵向滚动交给浏览器。
      if (drag.pending) {
        const dx = Math.abs(e.clientX - drag.x), dy = Math.abs(e.clientY - drag.y);
        if (Math.max(dx, dy) < 5) return;
        if (dy > dx) return stop();
        drag.pending = false;
      }
      drag.x = e.clientX;
      if (!frame) frame = requestAnimationFrame(paint);
    });
    box.addEventListener("pointerup", e => {
      if (e.pointerId !== drag?.id) return;
      const { left, width } = drag;
      stop();
      set(100 * (e.clientX - left) / width);
    });
    for (const type of ["pointercancel", "lostpointercapture"]) {
      box.addEventListener(type, e => { if (e.pointerId === drag?.id) stop(); });
    }
    box.addEventListener("keydown", e => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") { set(state.cut + (e.key === "ArrowLeft" ? -5 : 5)); e.preventDefault(); }
    });
  }

  function readout(key, m) {
    const o = rec("orig", state.j), a = rec(key, state.j);
    const oc = argmax(o.probs), ac = argmax(a.probs);
    const same = oc === ac;
    let idv, idTxt;
    if (a.hit === null) { idv = `<span class="v na">未记录</span>`; idTxt = "该方法的评测只保存了表情预测"; }
    else if (a.hit) { idv = `<span class="v bad">识别为原身份</span>`; idTxt = "识别为原身份"; }
    else { idv = `<span class="v good">未识别出原身份</span>`; idTxt = "识别为其他身份"; }
    let rows = `<div></div><div class="hd">原图</div><div class="hd">匿名图</div>`;
    CLS.forEach((c, i) => {
      rows += `<div class="nm${i === oc || i === ac ? " top" : ""}">${ZH[c]}</div>` +
        `<div class="bar"><i style="width:${o.probs[i] * 100}%;background:var(--gray)"></i><span>${Math.round(o.probs[i] * 100)}</span></div>` +
        `<div class="bar"><i style="width:${a.probs[i] * 100}%;background:${cv(m.color)}"></i><span>${Math.round(a.probs[i] * 100)}</span></div>`;
    });
    document.getElementById("readout").innerHTML = `
      <div class="blk">
        <h4>M1 身份识别（Top-1）${idv}</h4>
        <dl class="kv"><dt>原图</dt><dd>${o.hit ? "识别为本人" : "未识别为本人"}</dd><dt>匿名图</dt><dd>${idTxt}</dd></dl>
      </div>
      <div class="blk">
        <h4>M3 表情识别 <span class="v ${same ? "good" : "bad"}">${same ? "表情一致" : "表情改变"}</span></h4>
        <p class="small" style="margin:0 0 8px">原图 <b>${ZH[CLS[oc]]}</b> → 匿名图 <b>${ZH[CLS[ac]]}</b><span class="muted">　七类概率（%）</span></p>
        <div class="probs">${rows}</div>
      </div>`;
  }

  function render() {
    const m = byId[state.m];
    state.step = Math.min(state.step, m.steps.length - 1);
    const st = m.steps[state.step];
    const lab = st.label ? `${m.name} ${st.label}` : m.name;
    thumbs.querySelectorAll("button").forEach((b, i) => b.classList.toggle("on", i === state.j));
    mtabs.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.m === state.m));
    document.querySelectorAll("#vtabs button").forEach(b => b.classList.toggle("on", b.dataset.view === state.view));
    stabs.innerHTML = "";
    document.getElementById("srow").hidden = m.steps.length < 2;
    m.steps.forEach((s, k) => {
      const b = el("button", { type: "button", text: s.label, class: k === state.step ? "on" : "" }, stabs);
      b.addEventListener("click", () => { state.step = k; render(); });
    });
    buildViewer(st.key, lab);
    readout(st.key, m);
  }

  // ---------- 定性对比 ----------
  (function qual() {
    const g = document.getElementById("qual");
    const cols = [["orig", "原图", ""], ["gauss_31", "高斯模糊", "σ = 31"], ["mosaic_32", "马赛克", "b = 32"],
      ["org_1", "ControlNet", "分器官 512，s = 1.0"], ["bal_1", "表情约束 cGAN", "α = 1"], ["lp_fixed", "ANONTOKYO", "本文"]];
    cols.forEach(([, h, s]) => { const d = el("div", { class: "h" + (h === "ANONTOKYO" ? " ours" : "") }, g); d.append(h); el("small", { text: s || "\u00a0" }, d); });
    const order = [];
    const seen = new Set();
    S.samples.forEach((s, j) => { if (!seen.has(s.cls)) { seen.add(s.cls); order.push(j); } });
    S.samples.forEach((s, j) => { if (!order.includes(j)) order.push(j); });
    order.forEach((j, r) => cols.forEach(([k, h]) => el("img", { src: src(j, k), alt: `${h}，原图表情${cname(j)}`, width: 256, height: 256, loading: "lazy", class: r >= 6 ? "extra" : "" }, g)));
    const btn = document.getElementById("more");
    btn.addEventListener("click", () => {
      const all = g.classList.toggle("all");
      btn.textContent = all ? "收起" : `显示全部 ${N} 组`;
      btn.setAttribute("aria-expanded", all);
    });
    btn.textContent = `显示全部 ${N} 组`;
  })();

  // ---------- 隐私—表情权衡图 ----------
  function marker(g, shape, cx, cy, color, hollow) {
    const r = 5.5;
    const c = { class: "mk", fill: hollow ? "#fff" : color, stroke: hollow ? color : "#fff", "stroke-width": hollow ? 1.8 : 1.5 };
    if (shape === "square") return sv("rect", { x: cx - r, y: cy - r, width: 2 * r, height: 2 * r, ...c }, g);
    if (shape === "triangle") return sv("path", { d: `M${cx} ${cy - r - 1}L${cx + r + 1} ${cy + r - 1}L${cx - r - 1} ${cy + r - 1}Z`, ...c }, g);
    if (shape === "diamond") return sv("path", { d: `M${cx} ${cy - r - 1.5}L${cx + r + 1.5} ${cy}L${cx} ${cy + r + 1.5}L${cx - r - 1.5} ${cy}Z`, ...c }, g);
    return sv("circle", { cx, cy, r, ...c }, g);
  }
  (function tradeoff() {
    const svg = document.getElementById("chart-trade");
    const W = 460, H = 330, M = { l: 42, r: 16, t: 12, b: 40 };
    const X = v => M.l + Math.sqrt(v / 90) * (W - M.l - M.r);
    const Y = v => H - M.b - ((v - 30) / 70) * (H - M.t - M.b);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const grid = sv("g", { class: "grid" }, svg);
    for (let v = 30; v <= 100; v += 10) {
      sv("line", { x1: X(0), x2: X(90), y1: Y(v), y2: Y(v) }, grid);
      sv("text", { x: M.l - 7, y: Y(v) + 4, "text-anchor": "end", text: v }, svg);
    }
    for (const v of [0, 2, 5, 10, 20, 40, 60, 90]) sv("text", { x: X(v), y: H - M.b + 16, "text-anchor": "middle", text: v }, svg);
    sv("line", { class: "axis", x1: X(0), x2: X(90), y1: Y(30), y2: Y(30) }, svg);
    sv("text", { class: "axt", x: X(45), y: H - 4, "text-anchor": "middle", text: "原身份 Top-1 识别率（%，平方根刻度）　越低越好 ←" }, svg);
    sv("text", { class: "axt", x: 0, y: 0, "text-anchor": "middle", transform: `translate(12 ${Y(65)}) rotate(-90)`, text: "表情一致率 ECR（%）越高越好 ↑" }, svg);
    const series = [
      { name: "ControlNet（分器官 512）", color: "--cn", shape: "triangle", pts: [[O.org_0p8.top1, O.org_0p8.ecr, "s = 0.8"], [O.org_1.top1, O.org_1.ecr, "s = 1.0"]], lab: [10, 4, "start"], at: 1, off: [[-9, -7, "end"], [0, 19, "middle"]] },
      { name: "表情约束 cGAN", color: "--gan", shape: "circle", pts: [["bal_0", "α = 0"], ["bal_0p5", "α = 0.5"], ["bal_1", "α = 1"]].map(([k, l]) => [O[k].top1, O[k].ecr, l]), lab: [11, 5, "start"], at: 2 },
      { name: "ANONTOKYO", color: "--ours", shape: "diamond", pts: [[O.lp_fixed.top1, O.lp_fixed.ecr, ""]], lab: [9, -8, "start"] },
    ];
    const og = sv("g", { class: "pt", "aria-label": "原图" }, svg);
    const ox = X(O.orig.top1 * 100), oy = Y(100);
    sv("circle", { class: "mk", cx: ox, cy: oy, r: 5, fill: "#fff", stroke: "var(--ink-3)", "stroke-width": 1.6 }, og);
    sv("circle", { cx: ox, cy: oy, r: 12, fill: "transparent" }, og);
    sv("text", { x: ox - 9, y: oy + 4, "text-anchor": "end", class: "lbl", text: "原图" }, svg);
    bindTip(og, `<b>原图</b><br>Top-1 ${pct(O.orig.top1, 2)}　ECR 100%`);
    for (const s of series) {
      if (s.pts.length > 1) sv("polyline", { points: s.pts.map(p => `${X(p[0] * 100)},${Y(p[1] * 100)}`).join(" "), fill: "none", stroke: cv(s.color), "stroke-width": 2 }, svg);
      for (const p of s.pts) {
        const g = sv("g", { class: "pt", "aria-label": `${s.name} ${p[2]}` }, svg);
        marker(g, s.shape, X(p[0] * 100), Y(p[1] * 100), cv(s.color));
        sv("circle", { cx: X(p[0] * 100), cy: Y(p[1] * 100), r: 12, fill: "transparent" }, g);
        bindTip(g, `<b>${s.name}</b>${p[2] ? "　" + p[2] : ""}<br>Top-1 ${pct(p[0], 2)}　ECR ${pct(p[1], 2)}`);
        if (s.pts.length > 1 && p[2]) { const o = s.off ? s.off[s.pts.indexOf(p)] : [0, 19, "middle"]; sv("text", { x: X(p[0] * 100) + o[0], y: Y(p[1] * 100) + o[1], "text-anchor": o[2], text: p[2] }, svg); }
      }
      const e = s.pts[s.at ?? s.pts.length - 1];
      sv("text", { class: "lbl", x: X(e[0] * 100) + s.lab[0], y: Y(e[1] * 100) + s.lab[1], "text-anchor": s.lab[2], text: s.name }, svg);
    }
  })();

  // ---------- 分类别 ECR ----------
  (function perClass() {
    const svg = document.getElementById("chart-class");
    const series = [["org_1", "ControlNet s = 1.0", "--cn"], ["bal_1", "表情约束 cGAN α = 1", "--gan"], ["lp_fixed", "ANONTOKYO", "--ours"]];
    const order = ["happy", "neutral", "sad", "angry", "surprise", "fear", "disgust"];
    const W = 460, rowH = 40, M = { l: 70, r: 40, t: 4, b: 26 };
    const H = M.t + order.length * rowH + M.b;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const X = v => M.l + v * (W - M.l - M.r);
    const grid = sv("g", { class: "grid" }, svg);
    for (let v = 0; v <= 1.0001; v += 0.25) {
      sv("line", { x1: X(v), x2: X(v), y1: M.t, y2: H - M.b }, grid);
      sv("text", { x: X(v), y: H - M.b + 15, "text-anchor": "middle", text: Math.round(v * 100) + "%" }, svg);
    }
    order.forEach((c, r) => {
      const y0 = M.t + r * rowH + 3;
      const n = O.lp_fixed.per_class[c].n;
      sv("text", { class: "lbl", x: M.l - 10, y: y0 + 14, "text-anchor": "end", text: ZH[c] }, svg);
      sv("text", { x: M.l - 10, y: y0 + 28, "text-anchor": "end", text: `n = ${n}` }, svg);
      series.forEach(([k, name, col], i) => {
        const v = O[k].per_class[c].ecr;
        const y = y0 + i * 11;
        const g = sv("g", { class: "hit" }, svg);
        sv("rect", { x: M.l, y: y - 1, width: W - M.l - M.r, height: 11, fill: "transparent" }, g);
        sv("rect", { class: "b", x: M.l, y, width: Math.max(1, X(v) - M.l), height: 9, fill: cv(col) }, g);
        if (k === "lp_fixed") sv("text", { x: X(v) + 4, y: y + 8, text: pct(v, 0), style: "font-size:10.5px" }, g);
        bindTip(g, `<b>${ZH[c]}</b>（${n} 张）<br>${name}：${pct(v, 1)}`);
      });
    });
  })();

  render();
})();
