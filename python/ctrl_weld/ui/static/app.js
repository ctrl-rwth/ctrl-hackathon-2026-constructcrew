// Worker workflow UI: one page, state from /api/events (SSE), commands via POST.
// Button enabling comes from the executor's ALLOWED table (/config.json).

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const STATUSES = ["planned", "welded", "tie_hand", "tied", "untouched"];

let cfg = { allowed: {} };
let T = {};            // labels of the current language
let lang = "en";
let view = null;       // last view from the server
let filter = "to_tie";
let highlight = null;  // crossing id highlighted from the map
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
  renderMaps(job);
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

function renderMaps(job) {
  const box = $("#maps");
  box.innerHTML = "";
  $("#legend").innerHTML = STATUSES.map((k) => `<span style="--c: var(--${k})">${t(`status.${k}`)}</span>`).join("");
  if (!job) { box.innerHTML = `<p class="muted">${t("job.none_hint")}</p>`; return; }
  const faces = {};
  for (const c of job.crossings) (faces[c.label] ??= []).push(c);
  const css = getComputedStyle(document.documentElement);
  const color = (k) => css.getPropertyValue(`--${k}`).trim();
  for (const [label, cs] of Object.entries(faces)) {
    const ni = Math.max(...cs.map((c) => c.i)), nj = Math.max(...cs.map((c) => c.j));
    const step = Math.max(14, Math.min(34, Math.floor(560 / ni)));
    const w = (ni + 1) * step, h = (nj + 1) * step;
    const div = document.createElement("div");
    div.className = "map";
    div.innerHTML = `<h3>${t(`face.${label}`) !== `face.${label}` ? t(`face.${label}`) : label}</h3>`;
    const cv = document.createElement("canvas");
    const dpr = window.devicePixelRatio || 1;
    cv.width = w * dpr; cv.height = h * dpr; cv.style.width = `${w}px`; cv.style.height = `${h}px`;
    const g = cv.getContext("2d");
    g.scale(dpr, dpr);
    g.strokeStyle = color("line"); g.lineWidth = 1;
    for (let i = 1; i <= ni; i++) { g.beginPath(); g.moveTo(i * step, step / 2); g.lineTo(i * step, h - step / 2); g.stroke(); }
    for (let j = 1; j <= nj; j++) { g.beginPath(); g.moveTo(step / 2, h - j * step); g.lineTo(w - step / 2, h - j * step); g.stroke(); }
    const r = step * 0.3;
    for (const c of cs) {
      const x = c.i * step, y = h - c.j * step;
      g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI);
      g.fillStyle = color(c.status); g.fill();
      if (c.id === view.current || c.id === highlight) {
        g.lineWidth = 3; g.strokeStyle = color("accent"); g.stroke(); g.lineWidth = 1; g.strokeStyle = color("line");
      }
      if (view.out_of_reach.includes(c.id)) { g.lineWidth = 2; g.strokeStyle = color("text"); g.stroke(); g.lineWidth = 1; g.strokeStyle = color("line"); }
    }
    cv.addEventListener("click", (ev) => {
      const rect = cv.getBoundingClientRect();
      const i = Math.round((ev.clientX - rect.left) / step), j = Math.round((h - (ev.clientY - rect.top)) / step);
      const hit = cs.find((c) => c.i === i && c.j === j);
      if (hit) { highlight = hit.id; filter = "all"; $$(".filter").forEach((b) => b.classList.toggle("active", b.dataset.filter === "all")); render(); document.getElementById(`row-${hit.id}`)?.scrollIntoView({ block: "center" }); }
    });
    div.append(cv);
    box.append(div);
  }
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
  if (!job) { $("#list-count").textContent = ""; return; }
  const canTie = (cfg.allowed[view.state] || []).includes("mark_tied");
  const rows = job.crossings.filter(keep).sort((a, b) => a.label.localeCompare(b.label) || a.j - b.j || a.i - b.i);
  $("#list-count").textContent = `${rows.length}`;
  const frag = document.createDocumentFragment();
  for (const c of rows) {
    const tr = document.createElement("tr");
    tr.id = `row-${c.id}`;
    if (c.id === view.current) tr.className = "current";
    if (c.id === highlight) tr.classList.add("hl");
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
  if (cfg.twin_url) $("#twin").src = cfg.twin_url; else { $("#twin").hidden = true; $("#twin-missing").hidden = false; }
  $$(".lang button").forEach((b) => (b.onclick = () => setLang(b.dataset.lang)));
  $$(".tab").forEach((b) => (b.onclick = () => {
    $$(".tab").forEach((x) => x.classList.toggle("active", x === b));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${b.dataset.view}`));
  }));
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
