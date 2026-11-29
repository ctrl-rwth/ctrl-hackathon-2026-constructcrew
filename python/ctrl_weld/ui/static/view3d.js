// 3D view of the loaded cage (from the IFC model, cage frame, metres, z up) with
// the job status drawn on every crossing. Plain canvas 2D, no dependencies:
// bars are depth-sorted line segments, crossings are discs (painter's algorithm).
//
// Mouse: left drag = rotate, right drag / shift + drag = pan, wheel = zoom,
// double click = reset. Hover shows a crossing, click selects it (onPick).

const FOV = (40 * Math.PI) / 180;  // [rad] vertical field of view
const SEG = 0.04;                  // [m] bars are split into pieces this long for depth sorting
const LIFT = 0.015;                // [m] crossings are drawn this much closer than their bars

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const n = Math.hypot(...a) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };

export class View3D {
  constructor(canvas, { onPick = () => {}, onHover = () => {} } = {}) {
    this.cv = canvas;
    this.g = canvas.getContext("2d");
    this.onPick = onPick;
    this.onHover = onHover;
    this.segs = [];         // {a, b, r} in the cage frame
    this.points = new Map(); // crossing id -> [x, y, z]
    this.center = [0, 0, 0];
    this.size = 1;           // [m] bounding box diagonal
    this.style = { status: new Map(), current: null, highlight: null, outOfReach: new Set(), robot: null, colors: {} };
    this.projected = [];     // crossings on screen, for picking
    this.hover = null;
    this.reset();
    this._wire();
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  // -------------------------------------------------------------- data
  // keepView: same cage seen another way (step 1 -> 2): keep the camera.
  setGeometry(geo, keepView = false) {
    this.segs = [];
    this.points = new Map(Object.entries(geo.crossings || {}).map(([k, p]) => [Number(k), p]));
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const bar of geo.bars || []) {
      for (let k = 0; k + 1 < bar.pts.length; k++) {
        const a = bar.pts[k], b = bar.pts[k + 1];
        const n = Math.max(1, Math.ceil(Math.hypot(...sub(b, a)) / SEG));
        for (let s = 0; s < n; s++) {
          const f0 = s / n, f1 = (s + 1) / n;
          this.segs.push({
            a: a.map((v, i) => v + (b[i] - v) * f0),
            b: a.map((v, i) => v + (b[i] - v) * f1),
            r: bar.r,
          });
        }
      }
      for (const p of bar.pts) for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], p[i]); hi[i] = Math.max(hi[i], p[i]); }
    }
    if (this.segs.length) {
      this.center = lo.map((v, i) => (v + hi[i]) / 2);
      this.size = Math.hypot(...sub(hi, lo));
    }
    if (keepView) this.draw(); else this.reset();
  }

  // status: Map id -> status; robot: [x, y, z] in the cage frame or null
  setStyle(style) { Object.assign(this.style, style); this.draw(); }

  // -------------------------------------------------------------- camera
  reset() {
    this.target = [...this.center];
    this.yaw = (-140 * Math.PI) / 180;   // look from the robot side (-x) and a bit from -y
    this.pitch = (35 * Math.PI) / 180;
    this.dist = 1.1 * this.size;
    this.draw();
  }
  top() { this.yaw = -Math.PI / 2; this.pitch = (89 * Math.PI) / 180; this.target = [...this.center]; this.draw(); }

  _basis() {
    const cp = Math.cos(this.pitch);
    const back = [cp * Math.cos(this.yaw), cp * Math.sin(this.yaw), Math.sin(this.pitch)]; // target -> eye
    const eye = this.target.map((v, i) => v + back[i] * this.dist);
    const fwd = back.map((v) => -v);
    const right = norm(cross(fwd, [0, 0, 1]));
    const up = cross(right, fwd);
    return { eye, fwd, right, up };
  }

  // -------------------------------------------------------------- drawing
  draw() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = null; this._draw(); });
  }

  _draw() {
    const cv = this.cv, g = this.g, dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (!W || !H) return;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const css = getComputedStyle(cv);
    const C = (k) => css.getPropertyValue(`--${k}`).trim();
    g.fillStyle = C("view-bg"); g.fillRect(0, 0, W, H);

    const { eye, fwd, right, up } = this._basis();
    const f = H / 2 / Math.tan(FOV / 2);
    const near = 0.05;
    const proj = (p) => {
      const v = sub(p, eye), z = dot(v, fwd);
      return z > near ? [W / 2 + (f * dot(v, right)) / z, H / 2 - (f * dot(v, up)) / z, z] : null;
    };

    const items = [];
    for (const s of this.segs) {
      const a = proj(s.a), b = proj(s.b);
      if (a && b) items.push({ k: 0, a, b, r: s.r, z: (a[2] + b[2]) / 2 });
    }
    const st = this.style;
    for (const [id, p] of this.points) {
      const q = proj(p);
      if (!q) continue;
      items.push({ k: 1, id, q, z: q[2] - LIFT, status: st.status.get(id) || "untouched" });
    }
    items.sort((x, y) => y.z - x.z); // far first

    const zs = items.map((it) => it.z), zmin = Math.min(...zs), zmax = Math.max(...zs);
    const shade = (z) => (zmax > zmin ? (z - zmin) / (zmax - zmin) : 0); // 0 near, 1 far
    const barNear = C("bar-near"), barFar = C("bar-far");
    this.projected = [];
    g.lineCap = "round";
    for (const it of items) {
      if (it.k === 0) {
        g.strokeStyle = mix(barNear, barFar, shade(it.z));
        g.lineWidth = Math.max(1.5, (2 * it.r * f) / it.z);
        g.beginPath(); g.moveTo(it.a[0], it.a[1]); g.lineTo(it.b[0], it.b[1]); g.stroke();
      } else {
        const untouched = it.status === "untouched";
        const rad = Math.max(untouched ? 2.5 : 4, ((untouched ? 0.007 : 0.013) * f) / it.q[2]);
        g.globalAlpha = untouched ? 0.55 : 1;
        g.beginPath(); g.arc(it.q[0], it.q[1], rad, 0, 2 * Math.PI);
        g.fillStyle = C(it.status); g.fill();
        g.globalAlpha = 1;
        if (st.outOfReach.has(it.id)) { g.lineWidth = 2; g.strokeStyle = C("text"); g.stroke(); }
        this.projected.push({ id: it.id, x: it.q[0], y: it.q[1], r: rad, z: it.q[2] });
      }
    }
    // Current / selected / hovered crossing on top of everything.
    for (const [id, color, w] of [[this.hover, C("muted"), 2], [st.highlight, C("accent"), 3], [st.current, C("accent"), 3]]) {
      const p = id != null && this.projected.find((q) => q.id === id);
      if (!p) continue;
      g.lineWidth = w; g.strokeStyle = color;
      g.beginPath(); g.arc(p.x, p.y, p.r + 4, 0, 2 * Math.PI); g.stroke();
      if (id === st.current) { g.beginPath(); g.arc(p.x, p.y, p.r + 9, 0, 2 * Math.PI); g.globalAlpha = 0.5; g.stroke(); g.globalAlpha = 1; }
    }
    // Robot base (after localization) and the cage axes, for orientation.
    if (st.robot) {
      const q = proj(st.robot);
      if (q) {
        g.fillStyle = C("text"); g.fillRect(q[0] - 7, q[1] - 7, 14, 14);
        g.font = "14px system-ui, sans-serif"; g.fillText(st.robotLabel || "Robot", q[0] + 10, q[1] + 5);
      }
    }
    const o = proj(this.center.map((v, i) => (i === 2 ? 0 : v)));
    if (o) {
      const L = 0.15;
      for (const [ax, col, name] of [[[L, 0, 0], "#d33", "x"], [[0, L, 0], "#2a2", "y"], [[0, 0, L], "#36f", "z"]]) {
        const e = proj(this.center.map((v, i) => (i === 2 ? 0 : v) + ax[i]));
        if (!e) continue;
        g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); g.moveTo(o[0], o[1]); g.lineTo(e[0], e[1]); g.stroke();
        g.fillStyle = col; g.font = "12px system-ui, sans-serif"; g.fillText(name, e[0] + 3, e[1] - 3);
      }
    }
  }

  pick(x, y) {
    let best = null;
    for (const p of this.projected) {
      const d = Math.hypot(p.x - x, p.y - y);
      if (d <= p.r + 4 && (!best || p.z < best.z - 0.03 || (Math.abs(p.z - best.z) <= 0.03 && d < best.d))) best = { ...p, d };
    }
    return best;
  }

  // -------------------------------------------------------------- input
  _wire() {
    const cv = this.cv;
    let drag = null;
    cv.addEventListener("contextmenu", (e) => e.preventDefault());
    cv.addEventListener("pointerdown", (e) => {
      cv.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey, moved: false };
    });
    cv.addEventListener("pointermove", (e) => {
      const r = cv.getBoundingClientRect();
      if (!drag) {
        const hit = this.pick(e.clientX - r.left, e.clientY - r.top);
        const id = hit ? hit.id : null;
        if (id !== this.hover) { this.hover = id; this.draw(); }
        this.onHover(id, e.clientX - r.left, e.clientY - r.top);
        cv.style.cursor = id != null ? "pointer" : "grab";
        return;
      }
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) {
        const { right, up } = this._basis();
        const k = (this.dist * 2 * Math.tan(FOV / 2)) / cv.clientHeight;
        this.target = this.target.map((v, i) => v - right[i] * dx * k + up[i] * dy * k);
      } else {
        this.yaw -= dx * 0.008;
        this.pitch = Math.max(-1.5, Math.min(1.55, this.pitch + dy * 0.008));
      }
      this.onHover(null);
      this.draw();
    });
    cv.addEventListener("pointerup", (e) => {
      const r = cv.getBoundingClientRect();
      if (drag && !drag.moved) {
        const hit = this.pick(e.clientX - r.left, e.clientY - r.top);
        this.onPick(hit ? hit.id : null);
      }
      drag = null;
    });
    cv.addEventListener("pointerleave", () => { if (this.hover != null) { this.hover = null; this.draw(); } this.onHover(null); });
    cv.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.dist = Math.max(0.1 * this.size, Math.min(5 * this.size, this.dist * Math.exp(e.deltaY * 0.0012)));
      this.draw();
    }, { passive: false });
    cv.addEventListener("dblclick", () => this.reset());
  }
}

// Mix two CSS colours "#rrggbb" or "rgb(r, g, b)"; t = 0 -> a, 1 -> b.
function rgb(c) {
  if (c.startsWith("#")) { const h = c.length === 4 ? [...c.slice(1)].map((x) => x + x).join("") : c.slice(1); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); }
  return (c.match(/\d+(\.\d+)?/g) || [0, 0, 0]).slice(0, 3).map(Number);
}
function mix(a, b, t) {
  const x = rgb(a), y = rgb(b);
  return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",")})`;
}
