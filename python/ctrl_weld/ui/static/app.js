// Worker workflow UI as five guided steps: 1 load the cage (IFC) -> 2 tie the
// shape-holding crossings -> 3 the robot's weld points -> 4 localize + reach
// check -> 5 weld. State comes from /api/events (SSE), commands go out via
// POST; which buttons work comes from the executor's ALLOWED table
// (/config.json). The page follows the executor (localizing -> step 4,
// welding -> step 5, a new job -> step 2); the worker can step back any time.

import { View3D } from "./view3d.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const STATUSES = ["planned", "welded", "tie_hand", "tied", "untouched"];
const FACE_COLORS = 6; // --face0 ... --face5 in style.css

let cfg = { allowed: {} };
let T = {};             // labels of the current language
let lang = "en";
let view = null;        // last view from the server
let step = 1;           // step shown
let lastKey = null;     // job name + state of the last view (to follow the executor)
let filter = "to_tie";
let highlight = null;   // crossing selected in 3D or in the list
let view3d = null;
let shownGeometry = null; // "preview:<n>" or "job:<name>"
let preview = null;     // POST /api/job/preview result for the chosen source
let previewN = 0;       // preview generation (stale responses are dropped)
let faces = new Set();  // faces the robot works on (step 1)
let busy = false;       // a load / preview request is running
let loadedPreview = null; // previewN the current job was loaded from (null: before this page)

// ------------------------------------------------------------------ i18n
function t(key, vals = {}) {
  let s = T[key] ?? key;
  for (const [k, v] of Object.entries(vals)) s = s.replaceAll(`{${k}}`, v);
  return s;
}
async function setLang(l) {
  lang = l;
  T = await (await fetch(`/i18n/${l}.json`)).json();
  try { localStorage.setItem("lang", l); } catch {}
  document.documentElement.lang = l;
  $$("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $$(".lang button").forEach((b) => b.classList.toggle("active", b.dataset.lang === l));
  render();
}
const num = (x, d = 1) => Number(x).toLocaleString(lang, { maximumFractionDigits: d, minimumFractionDigits: d });
const faceName = (label) => {
  const [base, n] = label.split("#");
  const name = t(`face.${base}`) !== `face.${base}` ? t(`face.${base}`) : base;
  return n ? `${name} ${n}` : name;
};

// ------------------------------------------------------------------ API
async function post(path, body, type = "application/json") {
  const r = await fetch(path, { method: "POST", body, headers: body ? { "Content-Type": type } : {} });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(t(data.error || "error") + (data.detail ? `: ${data.detail}` : ""));
  return data;
}
async function command(path) {
  try { $("#message").textContent = ""; await post(path); }
  catch (e) { $("#message").textContent = e.message; }
}
const allowed = (cmd) => (cfg.allowed[view?.state] || []).includes(cmd);

// ------------------------------------------------------------------ steps
// Furthest step the worker may open now.
function maxStep() {
  const s = view?.state;
  if (!view?.job) return preview ? 2 : 1;
  if (s === "planned") return 4;
  return 5;
}
// Step the executor's state calls for, when it changes (null: leave it).
function stepFor(v) {
  if (!v.job) return 1;
  if (["localizing", "checking_reach"].includes(v.state)) return 4;
  if (["welding", "paused", "move_robot", "done"].includes(v.state)) return 5;
  return null;
}
function follow(v) {
  const key = `${v.job ? v.job.name : ""}|${v.state}`;
  if (key === lastKey) return;
  const [name, was] = (lastKey || "|").split("|");
  lastKey = key;
  if (was === "checking_reach" && step === 4 && (v.out_of_reach || []).length) filter = "out_of_reach";
  if (v.job && v.job.name !== name && v.state === "planned") { goto(2); return; }
  const s = stepFor(v);
  if (s && !(s === 1 && preview && step === 2)) goto(s);
}
function goto(n) {
  n = Math.max(1, Math.min(n, maxStep()));
  if (n !== step) {
    step = n;
    filter = { 1: "all", 2: "to_tie", 3: "planned", 4: "planned", 5: "planned" }[n];
    if (n === 4 && view?.out_of_reach?.length) filter = "out_of_reach";
    if (n === 5 && view?.state === "done") filter = "to_tie";
  }
  render();
}

// ------------------------------------------------------------------ render
function render() {
  if (!view) return;
  renderStatus();
  renderSteps();
  renderPane1(); renderPane2(); renderPane3(); renderPane4(); renderPane5();
  render3d();
  renderList();
}

function renderStatus() {
  const st = view.status || {};
  $("#mode").textContent = st.mode || "";
  $("#mode").className = `badge ${st.mode || ""}`;
  const robot = st.robot || {};
  $("#robot-dot").className = `dot ${robot.connected ? "ok" : "bad"}`;
  $("#robot-text").textContent = robot.connected ? t("robot.connected") : t("robot.offline");
  $("#state").textContent = t(`state.${view.state}`);
  const job = view.job;
  $("#job-name").textContent = job ? job.name : t("job.none");
  $("#job-meta").textContent = job
    ? `· ${t("load.scenario")} ${job.scenario} · ${job.faces.length ? job.faces.map(faceName).join(", ") : t("faces.all")}`
      + (job.localized ? "" : ` · ${t("job.not_localized")}`) : "";
}

function counts() {
  const job = view.job;
  if (!job) return null;
  const s = job.report.status, oor = new Set(view.out_of_reach || []);
  const tieTotal = job.report.role.tie_hand;
  const toTie = job.crossings.filter((c) => c.status === "tie_hand").length; // incl. robot skips
  const toTiePlan = job.crossings.filter((c) => c.status === "tie_hand" && c.reason === "plan").length;
  return {
    s, tieTotal, toTie, toTiePlan, tiedOfPlan: tieTotal - toTiePlan,
    robot: job.report.role.robot_weld,
    far: job.crossings.filter((c) => c.status === "planned" && oor.has(c.id)).length,
    // welded out of what the robot can reach from here (welded + planned not out of reach)
    get reachable() { return s.welded + s.planned - this.far; },
    get pct() { return this.reachable ? (100 * s.welded) / this.reachable : 0; },
  };
}

function renderSteps() {
  const job = view.job, k = counts(), reach = view.reach || {};
  const done = {
    1: !!job,
    2: !!job && k.toTiePlan === 0,
    3: !!job && (step > 3 || job.localized),
    4: !!job && job.localized && !!reach.done,
    5: view.state === "done",
  };
  const sum = {
    1: job ? job.name : preview ? `${preview.name} · ${t("sum.crossings", { n: preview.crossings })}` : "",
    2: job ? t("sum.tied", { n: k.tiedOfPlan, total: k.tieTotal }) : "",
    3: job ? t("sum.weld_points", { n: k.robot }) : "",
    4: !job ? "" : !job.localized ? t("sum.not_localized")
      : reach.done ? t("sum.reach", { ok: reach.total - reach.far, far: reach.far }) : t("sum.localized"),
    5: job && job.localized ? t("sum.welded", { pct: num(k.pct, 0) }) : "",
  };
  const max = maxStep();
  for (const b of $$(".step")) {
    const n = Number(b.dataset.step);
    b.classList.toggle("active", n === step);
    b.classList.toggle("done", done[n] && n !== step);
    b.disabled = n > max;
    b.querySelector(".num").textContent = done[n] && n !== step ? "✓" : n;
    $(`#sum-${n}`).textContent = sum[n];
  }
  $$(".pane").forEach((p) => p.classList.toggle("active", Number(p.dataset.pane) === step));
  // one camera stream, in the pane that shows it (the fake robot has no camera)
  const camera = (view.status || {}).mode !== "FAKE";
  $$(".camera-wrap").forEach((w) => { w.hidden = !camera; });
  for (const [n, id] of [[4, "#camera-4"], [5, "#camera-5"]]) {
    const img = $(id), want = camera && step === n ? "/camera.mjpg" : "";
    if ((img.getAttribute("src") || "") !== want) { if (want) img.src = want; else img.removeAttribute("src"); }
  }
}

// 1: load ------------------------------------------------------------------
function renderPane1() {
  $("#load-busy").hidden = !busy;
  $("#ifc-file").disabled = document.querySelector("input[name=src]:checked").value !== "file";
  const box = $("#detected");
  box.hidden = !preview;
  if (preview) {
    $("#detected-text").textContent = t("step1.found", { n: preview.crossings, bars: preview.bars, faces: preview.faces.length });
    const div = $("#faces");
    div.innerHTML = "";
    preview.faces.forEach((f, k) => {
      const l = document.createElement("label");
      l.className = "face";
      l.innerHTML = `<input type="checkbox" ${faces.has(f) ? "checked" : ""}> <span class="sw" style="--c: var(--face${k % FACE_COLORS})"></span>`
        + `${faceName(f)} <span class="muted">(${preview.face_counts[f]})</span>`;
      l.querySelector("input").onchange = (e) => {
        if (e.target.checked) faces.add(f); else faces.delete(f);
        refreshPreview(false);
      };
      div.append(l);
    });
  }
  $("#next-1").disabled = busy || !(preview && faces.size) && !view.job;
}

function source() {
  const src = document.querySelector("input[name=src]:checked").value;
  if (src === "file") {
    const f = $("#ifc-file").files[0];
    if (!f) return null;
    return { name: f.name, q: `filename=${encodeURIComponent(f.name)}`, body: f, type: "application/octet-stream" };
  }
  return { name: "ST1000", q: "", body: JSON.stringify({ cage: cfg.default_cage }), type: "application/json" };
}
// encoded: face labels like "top#2" contain "#", which would end the URL
const facesQuery = () => `faces=${encodeURIComponent([...faces].join(","))}`;

// newSource: a new file / cage -> default faces (the ones facing up).
async function refreshPreview(newSource) {
  const src = source();
  $("#load-error").textContent = "";
  if (!src) { preview = null; render(); return; }
  const n = ++previewN;
  busy = true; render();
  try {
    const q = [src.q, newSource ? "" : facesQuery()].filter(Boolean).join("&");
    const p = await post(`/api/job/preview?${q}`, src.body, src.type);
    if (n !== previewN) return;
    p.name = src.name;
    if (newSource) {
      const up = p.faces.filter((f) => f.startsWith("top"));
      faces = new Set(up.length ? up : p.faces);
      preview = p;
      if (faces.size !== p.faces.length) return refreshPreview(false); // counts for these faces
    }
    preview = p;
  } catch (e) {
    if (n === previewN) { preview = null; $("#load-error").textContent = e.message; }
  } finally {
    if (n === previewN) { busy = false; render(); }
  }
}

// 2: tie --------------------------------------------------------------------
function renderPane2() {
  const job = view.job, k = counts();
  const tb = $("#scenarios tbody");
  tb.innerHTML = "";
  const scen = preview ? preview.scenarios : job ? { [job.scenario]: { tie_hand: job.report.role.tie_hand, robot_weld: job.report.role.robot_weld } } : {};
  for (const [name, s] of Object.entries(scen)) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><b>${name}</b> <span class="muted">${t(`scenario.${name}`)}</span></td><td>${s.tie_hand}</td><td>${s.robot_weld}</td>`;
    tr.classList.toggle("sel", !!job && job.scenario === name && sameSource());
    tr.onclick = () => chooseScenario(name);
    tb.append(tr);
  }
  $("#scenarios").classList.toggle("locked", !allowed("load") && !!job);
  const box = $("#tie-box");
  box.hidden = !job;
  if (job) {
    $("#bar-tie").style.width = `${(100 * k.tiedOfPlan) / Math.max(k.tieTotal, 1)}%`;
    $("#tie-text").textContent = k.toTiePlan
      ? t("step2.progress", { n: k.tiedOfPlan, total: k.tieTotal, left: k.toTiePlan })
      : t("step2.all_done", { total: k.tieTotal });
    const b = $("#btn-all-tied");
    b.hidden = !k.toTie || !allowed("mark_all_tied");
    b.textContent = t("button.mark_all_tied", { n: k.toTie });
  }
  $("#next-2").disabled = !job || busy;
}
// The job was loaded from the cage and faces chosen now (no preview yet: assume so).
const sameSource = () => !preview || loadedPreview === previewN;

async function chooseScenario(name) {
  const job = view.job;
  if (job && job.scenario === name && sameSource()) return;
  if (!preview) { $("#tie-error").textContent = t("step2.reload"); return; }
  if (!allowed("load") && job) { $("#tie-error").textContent = t("command.rejected"); return; }
  if (job && counts().s.tied + counts().s.welded > 0 && !confirm(t("confirm.new_split"))) return;
  const src = source();
  if (!src) return;
  $("#tie-error").textContent = "";
  busy = true; render();
  try {
    const n = previewN;
    await post(`/api/job?${[src.q, facesQuery(), `scenario=${name}`].filter(Boolean).join("&")}`, src.body, src.type);
    loadedPreview = n;
  } catch (e) { $("#tie-error").textContent = e.message; }
  finally { busy = false; render(); }
}

// 3: weld points --------------------------------------------------------------
function renderPane3() {
  const job = view.job;
  if (!job) return;
  const k = counts();
  $("#weld-text").textContent = t("step3.count", { n: k.robot });
  const per = {};
  for (const c of job.crossings) if (c.role === "robot_weld") per[c.label] = (per[c.label] || 0) + 1;
  $("#weld-faces").innerHTML = Object.entries(per)
    .map(([f, n]) => `<li>${faceName(f)}: <b>${n}</b></li>`).join("");
}

// 4: localize + reach ------------------------------------------------------------
function renderPane4() {
  const job = view.job, reach = view.reach || {}, k = counts();
  $("#sim-note").hidden = (view.status || {}).mode !== "SIM";
  const btn = $("#btn-localize");
  btn.disabled = !allowed("localize");
  btn.textContent = t(job && job.localized ? "button.localize_again" : "button.localize");
  const box = $("#reach-box");
  const localizing = view.state === "localizing", checking = view.state === "checking_reach";
  box.hidden = !(localizing || checking || (job && job.localized && reach.total));
  $("#reach-busy").textContent = localizing ? t("step4.localizing")
    : checking ? t("step4.checking", { n: reach.checked, total: reach.total }) : "";
  $("#bar-reach").style.width = localizing ? "0" : `${(100 * (reach.checked || 0)) / Math.max(reach.total || 1, 1)}%`;
  const warn = $("#reach-warn");
  warn.hidden = true;
  $("#reach-text").textContent = "";
  if (job && job.localized && !localizing && !checking && reach.total) {
    const ok = reach.total - reach.far;
    $("#reach-text").textContent = reach.done
      ? t("step4.result", { ok, far: reach.far }) : t("step4.stopped", { n: reach.checked, total: reach.total });
    if (reach.done && ok === 0) { warn.hidden = false; warn.textContent = t("step4.none"); }
    else if (reach.done && reach.far) { warn.hidden = false; warn.textContent = t("step4.some_far"); }
  }
  if (view.state === "error" && step === 4) { warn.hidden = false; warn.textContent = view.message; }
  $("#next-4").disabled = !(job && job.localized) || localizing || checking;
}

// 5: weld ---------------------------------------------------------------------------
function renderPane5() {
  const job = view.job;
  if (!job) return;
  const k = counts(), s = k.s;
  $("#btn-start").disabled = !allowed("start");
  $("#btn-start").textContent = t(view.state === "paused" ? "button.resume" : "button.start");
  $("#btn-pause").disabled = !allowed("pause");
  $("#btn-stop").disabled = !allowed("stop");
  $("#action").textContent = view.action && view.action !== "idle"
    ? t(`action.${view.action}`) + (view.current != null ? ` c${view.current}` : "") : "";
  $("#bar-welded").style.width = `${k.pct}%`;
  const sp = job.report.robot_s_per_crossing;
  let txt = t("progress.robot", { pct: num(k.pct, 0), done: s.welded, total: k.reachable });
  if (sp) txt += " · " + t("progress.rate", { s: num(sp) });
  if (sp && s.planned) txt += " · " + t("progress.left", { min: num((s.planned * sp) / 60) });
  $("#progress-text").textContent = txt;
  const ul = $("#counts");
  ul.innerHTML = "";
  for (const key of STATUSES) {
    const li = document.createElement("li");
    li.style.setProperty("--c", `var(--${key})`);
    li.textContent = `${t(`status.${key}`)}: ${s[key]}`;
    ul.append(li);
  }
  $("#move-box").hidden = view.state !== "move_robot";
  $("#move-text").textContent = t("step5.move", { n: (view.out_of_reach || []).length });
  $("#btn-hand-over").disabled = !allowed("hand_over");
  $("#btn-relocalize").disabled = !allowed("localize");
  const doneBox = $("#done-box");
  doneBox.hidden = view.state !== "done";
  $("#done-text").textContent = t(k.toTie ? "step5.done_tie" : "step5.done", { n: s.welded, tie: k.toTie });
  const b5 = $("#btn-all-tied-5");
  b5.hidden = !k.toTie || !allowed("mark_all_tied");
  b5.textContent = t("button.mark_all_tied", { n: k.toTie });
  $("#message").textContent = view.state === "error" ? view.message : "";
}

// 3D view ------------------------------------------------------------------------
async function render3d() {
  const job = view.job;
  const usePreview = preview && (step === 1 || !job);
  const key = usePreview ? `preview:${previewN}` : job ? `job:${job.name}` : null;
  $("#view3d-empty").textContent = key ? "" : t("job.none_hint");
  if (key !== shownGeometry) {
    const keep = shownGeometry !== null && key !== null;
    shownGeometry = key;
    let geo = { bars: [], crossings: {} };
    if (usePreview) geo = preview.geometry;
    else if (job) geo = await (await fetch("/api/geometry")).json();
    if (shownGeometry !== key) return; // a newer view arrived meanwhile
    view3d.setGeometry(geo, keep);
  }
  if (usePreview) {
    const idx = new Map(preview.faces.map((f, k) => [f, k % FACE_COLORS]));
    const status = new Map(Object.entries(preview.crossing_faces)
      .map(([id, f]) => [Number(id), faces.has(f) ? `face${idx.get(f)}` : "untouched"]));
    $("#legend").innerHTML = preview.faces.map((f) => `<span style="--c: var(--face${idx.get(f)})">${faceName(f)}</span>`).join("")
      + `<span style="--c: var(--untouched)">${t("legend.not_selected")}</span>`;
    view3d.setStyle({ status, current: null, highlight: null, outOfReach: new Set(), robot: null });
    return;
  }
  $("#legend").innerHTML = STATUSES.map((k) => `<span style="--c: var(--${k})">${t(`status.${k}`)}</span>`).join("")
    + `<span class="ring">${t("view.current")}</span><span class="outline">${t("legend.out_of_reach")}</span>`;
  view3d.setStyle({
    status: new Map((job ? job.crossings : []).map((c) => [c.id, c.status])),
    current: view.current,
    highlight,
    outOfReach: new Set(view.out_of_reach || []),
    robot: robotInCage(view.T_world_cage),
    robotLabel: t("view.robot"),
  });
}

// Robot base (world origin) in the cage frame: R^T (0 - t).
function robotInCage(T) {
  if (!T) return null;
  const tr = [T[0][3], T[1][3], T[2][3]];
  return [0, 1, 2].map((j) => -(T[0][j] * tr[0] + T[1][j] * tr[1] + T[2][j] * tr[2]));
}

function select(id, scroll = true) {
  highlight = id;
  if (id != null && view?.job && !view.job.crossings.filter(keep).some((c) => c.id === id)) setFilter("all");
  render();
  if (id != null && scroll) document.getElementById(`row-${id}`)?.scrollIntoView({ block: "nearest" });
}

function showTip(id, x, y) {
  const tip = $("#tip");
  let html = null;
  const c = id != null && view?.job && step !== 1 && view.job.crossings.find((k) => k.id === id);
  if (c) {
    const reason = reasonText(c);
    html = `<b>c${c.id}</b> · ${faceName(c.label)} i${c.i} j${c.j}<br><span class="st" style="--c: var(--${c.status})">${t(`status.${c.status}`)}</span>`
      + (reason ? ` · ${reason}` : "");
  } else if (id != null && preview && (step === 1 || !view?.job)) {
    html = `<b>c${id}</b> · ${faceName(preview.crossing_faces[id])}`;
  }
  if (!html) { tip.hidden = true; return; }
  tip.innerHTML = html;
  tip.hidden = false;
  tip.style.left = `${x + 14}px`; tip.style.top = `${y + 14}px`;
}

// list ---------------------------------------------------------------------------
function reasonText(c) {
  if (c.status === "planned" && (view.out_of_reach || []).includes(c.id)) return t("reason.out_of_reach_here");
  if (!c.reason || c.reason === "plan") return c.reason === "plan" ? t("reason.plan") : "";
  return t(`reason.${c.reason}`) + (c.note ? ` (${c.note})` : "");
}
function keep(c) {
  switch (filter) {
    case "to_tie": return c.status === "tie_hand";
    case "skipped": return c.status === "tie_hand" && c.reason && c.reason !== "plan";
    case "planned": return c.status === "planned";
    case "out_of_reach": return c.status === "planned" && (view.out_of_reach || []).includes(c.id);
    case "welded": return c.status === "welded";
    default: return true;
  }
}
function setFilter(f) { filter = f; }

function renderList() {
  $$(".filter").forEach((b) => b.classList.toggle("active", b.dataset.filter === filter));
  const tb = $("#rows");
  tb.innerHTML = "";
  const job = view.job;
  $("#list").hidden = !job || step === 1;
  if (!job) { $("#list-count").textContent = ""; return; }
  const canTie = allowed("mark_tied");
  const rows = job.crossings.filter(keep).sort((a, b) => a.label.localeCompare(b.label) || a.j - b.j || a.i - b.i);
  $("#list-count").textContent = `${rows.length}`;
  const frag = document.createDocumentFragment();
  for (const c of rows) {
    const tr = document.createElement("tr");
    tr.id = `row-${c.id}`;
    if (c.id === view.current) tr.className = "current";
    if (c.id === highlight) tr.classList.add("hl");
    tr.onclick = (ev) => { if (ev.target.tagName !== "BUTTON") select(c.id === highlight ? null : c.id, false); };
    tr.innerHTML = `<td>c${c.id}</td><td>${faceName(c.label)}</td><td>${c.i}</td><td>${c.j}</td>`
      + `<td><span class="st" style="--c: var(--${c.status})">${t(`status.${c.status}`)}</span></td><td>${reasonText(c)}</td><td></td>`;
    if (canTie && (c.status === "tie_hand" || (c.status === "planned" && step !== 3))) {
      const b = document.createElement("button");
      b.textContent = t("button.mark_tied");
      b.onclick = () => command(`/api/crossings/${c.id}/tied`);
      tr.lastChild.append(b);
    }
    frag.append(tr);
  }
  tb.append(frag);
}

// ------------------------------------------------------------------ wiring
function connect() {
  const es = new EventSource("/api/events");
  es.addEventListener("view", (e) => { view = JSON.parse(e.data); follow(view); render(); });
  es.onerror = () => { $("#robot-dot").className = "dot bad"; $("#robot-text").textContent = t("ui.reconnecting"); };
}

function markAllTied() {
  const n = counts().toTie;
  if (confirm(t("confirm.mark_all_tied", { n }))) command("/api/crossings/tied");
}

async function main() {
  cfg = await (await fetch("/config.json")).json();
  view3d = new View3D($("#view3d"), { onPick: (id) => { if (step !== 1) select(id); }, onHover: showTip });
  let saved = null;
  try { saved = localStorage.getItem("lang"); } catch {}
  view = await (await fetch("/api/view")).json();
  view.status = await (await fetch("/api/status")).json();
  await setLang(saved || cfg.language || "en");

  $$(".lang button").forEach((b) => (b.onclick = () => setLang(b.dataset.lang)));
  $$(".step").forEach((b) => (b.onclick = () => goto(Number(b.dataset.step))));
  $$("[data-goto]").forEach((b) => (b.onclick = () => goto(Number(b.dataset.goto))));
  $$(".filter").forEach((b) => (b.onclick = () => { setFilter(b.dataset.filter); render(); }));
  $("#btn-view-reset").onclick = () => view3d.reset();
  $("#btn-view-top").onclick = () => view3d.top();

  $$("input[name=src]").forEach((r) => (r.onchange = () => refreshPreview(true)));
  $("#ifc-file").onchange = () => { $("input[name=src][value=file]").checked = true; refreshPreview(true); };
  $("#next-1").onclick = () => goto(2);
  $("#next-2").onclick = () => {
    const k = counts();
    if (k.toTiePlan && !confirm(t("confirm.untied", { n: k.toTiePlan }))) return;
    goto(3);
  };
  $("#next-3").onclick = () => goto(4);
  $("#next-4").onclick = () => goto(5);
  $("#btn-all-tied").onclick = markAllTied;
  $("#btn-all-tied-5").onclick = markAllTied;
  $("#btn-localize").onclick = () => command("/api/localize");
  $("#btn-relocalize").onclick = () => command("/api/localize");
  $("#btn-start").onclick = () => {
    if (cfg.confirm_start && !confirm(t("confirm.start"))) return;
    command("/api/start");
  };
  $("#btn-pause").onclick = () => command("/api/pause");
  $("#btn-stop").onclick = () => command("/api/stop");
  $("#btn-hand-over").onclick = () => command("/api/hand_over");
  $("#btn-new").onclick = () => { preview = null; goto(1); refreshPreview(true); };

  lastKey = `${view.job ? view.job.name : ""}|${view.state}`;
  const first = view.job ? (stepFor(view) || (view.state === "ready" ? 4 : 2)) : 1;
  step = 0;
  goto(first);
  if (!view.job) refreshPreview(true); // show the built-in cage right away
  connect();
}
main();
