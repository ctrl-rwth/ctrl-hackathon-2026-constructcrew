// Worker workflow UI: one page, state from /api/events (SSE), commands via POST.
// Button enabling comes from the executor's ALLOWED table (/config.json).

import { View3D } from "./view3d.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const STATUSES = ["planned", "welded", "tie_hand", "tied", "untouched"];

let cfg = { allowed: {} };
let T = {};            // labels of the current language
let lang = "en";
let view = null;       // last view from the server
let filter = "to_tie";
let highlight = null;  // crossing id selected in the 3D view or the list
let view3d = null;
let geometryJob;       // job name of the geometry shown in the 3D view
let preview = null;
let scenario = null;

// ------------------------------------------------------------------ i18n
function t(key, vals = {}) {
  let s = T[key] ?? key;
  for (const [k, v] of Object.entries(vals)) s = s.replace(`{${k}}`, v);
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

// ------------------------------------------------------------------ render
function reasonText(c) {
  if (!c.reason || c.reason === "plan") return c.reason === "plan" ? t("reason.plan") : "";
  return t(`reason.${c.reason}`) + (c.note ? ` (${c.note})` : "");
}

function render() {
  if (!view) return;
  const st = view.status || {};
  $("#mode").textContent = st.mode || "";
  $("#mode").className = `badge ${st.mode || ""}`;
  const robot = st.robot || {};
  $("#robot-dot").className = `dot ${robot.connected ? "ok" : "bad"}`;
  $("#robot-text").textContent = robot.connected ? t("robot.connected") : t("robot.offline");
  $("#state").textContent = t(`state.${view.state}`);
  $("#action").textContent = view.action && view.action !== "idle"
    ? t(`action.${view.action}`) + (view.current != null ? ` c${view.current}` : "") : "";
  $("#message").textContent = view.state === "error" ? view.message : "";

  const allowed = new Set(cfg.allowed[view.state] || []);
  $("#btn-load").disabled = !allowed.has("load");
  $("#btn-localize").disabled = !allowed.has("localize");
  $("#btn-start").disabled = !allowed.has("start");
  $("#btn-pause").disabled = !allowed.has("pause");
  $("#btn-stop").disabled = !allowed.has("stop");
  $("#btn-hand-over").hidden = !allowed.has("hand_over");
  $("#btn-start").textContent = t(view.state === "paused" ? "button.resume" : "button.start");

  const banner = $("#banner");
  banner.hidden = view.state !== "move_robot";
  if (!banner.hidden) banner.textContent = t("banner.move_robot", { n: view.out_of_reach.length });

  const job = view.job;
  $("#job-name").textContent = job ? job.name : t("job.none");
  $("#job-meta").textContent = job
    ? `· ${t("load.scenario")} ${job.scenario} · ${job.faces.length ? job.faces.join(", ") : t("faces.all")}`
      + (job.localized ? "" : ` · ${t("job.not_localized")}`) : "";
  renderProgress(job);
  render3d(job);
  renderList(job);
}

function renderProgress(job) {
  const ul = $("#counts");
  ul.innerHTML = "";
  if (!job) { $("#progress-text").textContent = ""; $("#bar-welded").style.width = "0"; $("#bar-tied").style.width = "0"; return; }
  const s = job.report.status;
  for (const k of STATUSES) {
    const li = document.createElement("li");
    li.style.setProperty("--c", `var(--${k})`);
    li.textContent = `${t(`status.${k}`)}: ${s[k]}`;
    ul.append(li);
  }
  const robotTotal = job.report.role.robot_weld;
  const toConnect = robotTotal + job.report.role.tie_hand;
  $("#bar-welded").style.width = `${(100 * s.welded) / Math.max(toConnect, 1)}%`;
  $("#bar-tied").style.width = `${(100 * s.tied) / Math.max(toConnect, 1)}%`;
  const sp = job.report.robot_s_per_crossing;
  let txt = t("progress.robot", { done: s.welded, total: robotTotal });
  if (sp) txt += " · " + t("progress.rate", { s: num(sp) }) + " · " + t("progress.left", { min: num((s.planned * sp) / 60) });
  $("#progress-text").textContent = txt;
}

// ------------------------------------------------------------------ 3D view
async function render3d(job) {
  $("#legend").innerHTML = STATUSES.map((k) => `<span style="--c: var(--${k})">${t(`status.${k}`)}</span>`).join("")
    + `<span class="ring">${t("view.current")}</span>`;
  $("#view3d-empty").textContent = job ? "" : t("job.none_hint");
  const name = job ? job.name : null;
  if (name !== geometryJob) {
    geometryJob = name;
    const geo = job ? await (await fetch("/api/geometry")).json() : { bars: [], crossings: {} };
    if (geometryJob !== name) return; // a newer job arrived meanwhile
    view3d.setGeometry(geo);
  }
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
  if (id != null && view?.job && !view.job.crossings.filter(keep).some((c) => c.id === id)) {
    filter = "all";
    $$(".filter").forEach((b) => b.classList.toggle("active", b.dataset.filter === "all"));
  }
  render();
  if (id != null && scroll) document.getElementById(`row-${id}`)?.scrollIntoView({ block: "nearest" });
}

function showTip(id, x, y) {
  const tip = $("#tip");
  const c = id != null && view?.job?.crossings.find((k) => k.id === id);
  if (!c) { tip.hidden = true; return; }
  const face = t(`face.${c.label}`) !== `face.${c.label}` ? t(`face.${c.label}`) : c.label;
  const reason = reasonText(c);
  tip.innerHTML = `<b>c${c.id}</b> · ${face} i${c.i} j${c.j}<br><span class="st" style="--c: var(--${c.status})">${t(`status.${c.status}`)}</span>`
    + (reason ? ` · ${reason}` : "");
  tip.hidden = false;
  tip.style.left = `${x + 14}px`; tip.style.top = `${y + 14}px`;
}

function keep(c) {
  switch (filter) {
    case "to_tie": return c.status === "tie_hand";
    case "skipped": return c.status === "tie_hand" && c.reason && c.reason !== "plan";
    case "planned": return c.status === "planned";
    case "welded": return c.status === "welded";
    default: return true;
  }
}

function renderList(job) {
  const tb = $("#rows");
  tb.innerHTML = "";
  if (!job) { $("#list-count").textContent = ""; $("#btn-all-tied").hidden = true; return; }
  const canTie = (cfg.allowed[view.state] || []).includes("mark_tied");
  const toTie = job.crossings.filter((c) => c.status === "tie_hand").length;
  const all = $("#btn-all-tied");
  all.hidden = !(toTie && (cfg.allowed[view.state] || []).includes("mark_all_tied"));
  all.textContent = t("button.mark_all_tied", { n: toTie });
  all.onclick = () => { if (confirm(t("confirm.mark_all_tied", { n: toTie }))) command("/api/crossings/tied"); };
  const rows = job.crossings.filter(keep).sort((a, b) => a.label.localeCompare(b.label) || a.j - b.j || a.i - b.i);
  $("#list-count").textContent = `${rows.length}`;
  const frag = document.createDocumentFragment();
  for (const c of rows) {
    const tr = document.createElement("tr");
    tr.id = `row-${c.id}`;
    if (c.id === view.current) tr.className = "current";
    if (c.id === highlight) tr.classList.add("hl");
    tr.onclick = (ev) => { if (ev.target.tagName !== "BUTTON") select(c.id === highlight ? null : c.id, false); };
    tr.innerHTML = `<td>c${c.id}</td><td>${c.label}</td><td>${c.i}</td><td>${c.j}</td>`
      + `<td><span class="st" style="--c: var(--${c.status})">${t(`status.${c.status}`)}</span></td><td>${reasonText(c)}</td><td></td>`;
    if (canTie && (c.status === "tie_hand" || c.status === "planned")) {
      const b = document.createElement("button");
      b.textContent = t("button.mark_tied");
      b.onclick = () => command(`/api/crossings/${c.id}/tied`);
      tr.lastChild.append(b);
    }
    frag.append(tr);
  }
  tb.append(frag);
}

// ------------------------------------------------------------------ load dialog
function loadBody() {
  const src = document.querySelector("input[name=src]:checked").value;
  const faces = $("#top-only").checked ? "top" : "";
  if (src === "file") {
    const f = $("#ifc-file").files[0];
    if (!f) throw new Error(t("ifc.empty"));
    return { q: `filename=${encodeURIComponent(f.name)}&faces=${faces}`, body: f, type: "application/octet-stream" };
  }
  return { q: `faces=${faces}`, body: JSON.stringify({ cage: cfg.default_cage }), type: "application/json" };
}
async function refreshPreview() {
  const tb = $("#preview tbody");
  tb.innerHTML = "";
  $("#load-error").textContent = "";
  $("#btn-load-ok").disabled = true;
  try {
    const { q, body, type } = loadBody();
    preview = await post(`/api/job/preview?${q}`, body, type);
  } catch (e) { $("#load-error").textContent = e.message; return; }
  scenario ??= cfg.default_scenario;
  for (const [name, s] of Object.entries(preview.scenarios)) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><b>${name}</b> <span class="muted">${t(`scenario.${name}`)}</span></td><td>${s.tie_hand}</td><td>${s.robot_weld}</td><td>${s.untouched}</td>`;
    tr.classList.toggle("sel", name === scenario);
    tr.onclick = () => { scenario = name; $$("#preview tbody tr").forEach((r) => r.classList.remove("sel")); tr.classList.add("sel"); };
    tb.append(tr);
  }
  $("#btn-load-ok").disabled = false;
}
async function confirmLoad(ev) {
  ev.preventDefault();
  try {
    const { q, body, type } = loadBody();
    await post(`/api/job?${q}&scenario=${scenario}`, body, type);
    $("#dlg-load").close();
  } catch (e) { $("#load-error").textContent = e.message; }
}

// ------------------------------------------------------------------ wiring
function connect() {
  const es = new EventSource("/api/events");
  es.addEventListener("view", (e) => { view = JSON.parse(e.data); render(); });
  es.onerror = () => { $("#robot-dot").className = "dot bad"; $("#robot-text").textContent = t("ui.reconnecting"); };
}

async function main() {
  cfg = await (await fetch("/config.json")).json();
  let saved = null;
  try { saved = localStorage.getItem("lang"); } catch {}
  await setLang(saved || cfg.language || "en");
  view3d = new View3D($("#view3d"), { onPick: (id) => select(id), onHover: showTip });
  $("#btn-view-reset").onclick = () => view3d.reset();
  $("#btn-view-top").onclick = () => view3d.top();
  $$(".lang button").forEach((b) => (b.onclick = () => setLang(b.dataset.lang)));
  $$(".filter").forEach((b) => (b.onclick = () => {
    filter = b.dataset.filter;
    $$(".filter").forEach((x) => x.classList.toggle("active", x === b));
    render();
  }));
  $("#btn-load").onclick = () => { scenario = null; $("#dlg-load").showModal(); refreshPreview(); };
  $("#form-load").addEventListener("change", refreshPreview);
  $("#btn-load-ok").onclick = confirmLoad;
  $("#btn-localize").onclick = () => command("/api/localize");
  $("#btn-start").onclick = () => {
    if (cfg.confirm_start && !confirm(t("confirm.start"))) return;
    command("/api/start");
  };
  $("#btn-pause").onclick = () => command("/api/pause");
  $("#btn-stop").onclick = () => command("/api/stop");
  $("#btn-hand-over").onclick = () => command("/api/hand_over");
  view = await (await fetch("/api/view")).json();
  view.status = await (await fetch("/api/status")).json();
  render();
  connect();
}
main();
