// Anime Mirror control panel. Frames arrive as binary JPEGs over the WebSocket; state as JSON.
// Each frame is acked after it is drawn, so the server never queues frames for a slow tab.
"use strict";

const $ = (id) => document.getElementById(id);
let ws = null;
let state = null;
let abView = false;
let prevUrl = null;
let lastMessageId = null;
let lastCompareSeq = 0;
let lastCapturesSeq = -1;
let lastGallerySeq = -1;
let toastTimer = null;
const dragging = { strength: false, blend: false };
const sendTimers = {};

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function setConn(text, cls) {
  const el = $("conn");
  el.textContent = text;
  el.className = "pill " + cls;
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "blob";
  ws.onopen = () => {
    setConn("live", "live");
    send({ cmd: "view", ab: abView });
  };
  ws.onclose = () => {
    setConn("disconnected", "down");
    showOverlay(state && state.running === false ? "Anime Mirror has stopped. You can close this tab." : "Reconnecting…", true);
    setTimeout(connect, 1500);
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const msg = JSON.parse(ev.data);
      if (msg.type === "state") applyState(msg);
      else if (msg.type === "error") toast(msg.message, true);
      return;
    }
    const url = URL.createObjectURL(ev.data);
    const img = $("video");
    img.onload = () => {
      if (prevUrl) URL.revokeObjectURL(prevUrl);
      prevUrl = url;
      send({ cmd: "ack" });
    };
    img.onerror = () => send({ cmd: "ack" });
    img.src = url;
  };
}

function showOverlay(text, spinning) {
  $("overlay").classList.remove("hidden");
  $("overlay-text").textContent = text;
  $("spinner").classList.toggle("hidden", !spinning);
}

function hideOverlay() {
  $("overlay").classList.add("hidden");
}

function toast(text, isError) {
  const el = $("toast");
  el.textContent = text;
  el.classList.toggle("error", !!isError);
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), isError ? 8000 : 3500);
}

function fmtTime(s) {
  s = Math.floor(s);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

// ---------- rendering ----------

function renderPresets(s) {
  const box = $("presets");
  const keys = s.presets.map((p) => p.key).join(",");
  if (box.dataset.keys !== keys) {
    box.innerHTML = "";
    for (const p of s.presets) {
      const b = document.createElement("button");
      b.dataset.key = p.key;
      const name = document.createElement("span");
      name.textContent = `${p.index}. ${p.key}`;
      const info = document.createElement("small");
      info.textContent = `${p.model_id.split("/").pop()} · ${p.steps} step${p.steps > 1 ? "s" : ""}`;
      b.title = `${p.model_id}, ${p.steps} step${p.steps > 1 ? "s" : ""}`;
      b.append(name, info);
      b.onclick = () => send({ cmd: "select_preset", name: p.key });
      box.appendChild(b);
    }
    box.dataset.keys = keys;
  }
  for (const b of box.children) {
    b.classList.toggle("active", b.dataset.key === s.preset);
    b.disabled = s.busy;
  }
}

function setSlider(id, value) {
  if (value == null || dragging[id]) return;
  $(id).value = value;
  $(id + "-val").textContent = Number(value).toFixed(2);
}

function renderBackgrounds(s) {
  const sel = $("background");
  const bg = s.background;
  const key = bg.scenes.join(",") + "|" + bg.generated.join(",");
  if (sel.dataset.key !== key) {
    sel.innerHTML = "";
    const off = document.createElement("option");
    off.value = "";
    off.textContent = "Off (your real background)";
    sel.appendChild(off);
    for (const name of bg.scenes) {
      const o = document.createElement("option");
      o.value = name;
      const ready = bg.generated.includes(name);
      o.textContent = name.replace(/_/g, " ") + (ready ? "" : " (not generated)");
      o.disabled = !ready;
      sel.appendChild(o);
    }
    sel.dataset.key = key;
  }
  if (document.activeElement !== sel) sel.value = bg.scene || "";
  sel.disabled = s.busy;
  $("bg-status").textContent = bg.generated.length ? "" : "Generate scenes first: python scripts/make_backgrounds.py";
}

function renderHotkeys(list) {
  const dl = $("hotkeys");
  const key = list.map((h) => h.keys).join(",");
  if (dl.dataset.key === key) return;
  dl.innerHTML = "";
  for (const h of list) {
    const dt = document.createElement("dt");
    dt.textContent = h.keys;
    const dd = document.createElement("dd");
    dd.textContent = h.action;
    dl.append(dt, dd);
  }
  if (!list.length) {
    const dd = document.createElement("dd");
    dd.textContent = "Not active (disabled or unavailable)";
    dl.append(dd);
  }
  dl.dataset.key = key;
}

function renderRecording(r, busy) {
  const active = r.active;
  $("record").textContent = active ? `⏹ Stop ${fmtTime(r.elapsed)}` : "⏺ Record";
  $("record").classList.toggle("recording", active);
  $("rec-quick").classList.toggle("recording", active);
  $("rec-quick").textContent = active ? "⏹" : "⏺";
  $("rec-badge").classList.toggle("hidden", !active);
  $("rec-time").textContent = fmtTime(r.elapsed);
  $("screenshot").disabled = busy;
  $("shot-quick").disabled = busy;
  const viewSel = $("capture-view");
  if (document.activeElement !== viewSel) viewSel.value = r.view;
  viewSel.disabled = active;
  const rs = $("rec-status");
  rs.textContent = active ? `Recording… stops by itself after ${fmtTime(r.max_seconds)}` : "Saved to the recordings/ folder";
  rs.title = r.dir;
  if (r.gallery_seq !== lastGallerySeq) {
    lastGallerySeq = r.gallery_seq;
    loadGallery();
  }
  if (r.captures_seq !== lastCapturesSeq) {
    const isNew = lastCapturesSeq !== -1; // not on first load
    lastCapturesSeq = r.captures_seq;
    if (isNew && r.last_saved) showSaved(r.last_saved);
  }
}

function flash() {
  const f = $("flash");
  f.classList.remove("on");
  void f.offsetWidth; // restart the animation
  f.classList.add("on");
}

function captureUrl(name) {
  return `/captures/${encodeURIComponent(name)}`;
}

// Pop up the capture that was just saved, with where it went and how to save it elsewhere.
function showSaved(fullPath) {
  const name = fullPath.split(/[\\/]/).pop();
  const kind = /\.(mp4|webm)$/i.test(name) ? "video" : "image";
  if (kind === "image") flash();
  openViewer(kind === "video" ? "Recording saved" : "Screenshot saved", kind, captureUrl(name), name, fullPath);
}

function applyState(s) {
  state = s;
  $("fps").textContent = s.fps.toFixed(1);
  $("latency").textContent = `${s.latency_p50_ms} ms (p95 ${s.latency_p95_ms})`;
  $("vram").textContent = s.vram_total_gb ? `${s.vram_used_gb.toFixed(1)} / ${s.vram_total_gb.toFixed(1)} GB` : "–";
  $("output").textContent = s.steps ? `${s.width}×${s.height} · ${s.steps} step${s.steps > 1 ? "s" : ""}` : "–";
  $("engine").textContent = s.acceleration ? `${s.acceleration}${s.preset ? " · " + s.preset : ""}` : "";

  renderPresets(s);
  setSlider("strength", s.strength);
  setSlider("blend", s.blend);

  $("filter").checked = s.filter;
  $("controlnet").checked = s.controlnet;
  $("controlnet").disabled = s.busy || s.base !== "sd15";
  $("controlnet").parentElement.title = s.base !== "sd15" ? "ControlNet lineart needs an SD 1.5 preset" : "";
  $("cn-cost").textContent = s.controlnet_cost_ms != null
    ? `Measured cost: ${s.controlnet_cost_ms > 0 ? "+" : ""}${s.controlnet_cost_ms.toFixed(0)} ms/frame${s.controlnet_cost_note ? " (" + s.controlnet_cost_note + ")" : ""}`
    : (s.base === "sd15" ? s.controlnet_cost_note : ""); // disabled toggle's tooltip explains why

  const v = s.virtualcam;
  $("vcam").checked = v.wanted;
  $("vcam").disabled = s.busy;
  const vs = $("vcam-status");
  if (v.running) {
    vs.textContent = `Sending to “${v.device}”`;
    vs.title = "Pick it as your camera in Meet / Discord";
    vs.className = "hint";
  }
  else if (v.error) { vs.textContent = v.error; vs.className = "hint error"; }
  else { vs.textContent = "Off"; vs.className = "hint"; }

  $("framing").checked = s.framing.enabled;
  $("framing").disabled = s.busy;
  const fs = $("framing-status");
  fs.textContent = s.framing.enabled ? (s.framing.face_found ? "● tracking" : "searching…") : "";
  fs.classList.toggle("ok", s.framing.enabled && s.framing.face_found);

  renderBackgrounds(s);
  renderRecording(s.recording, s.busy);
  renderHotkeys(s.hotkeys || []);

  $("compare").disabled = s.busy;
  $("stop").disabled = !s.running;

  if (s.error) showOverlay(`Error: ${s.error}`, false);
  else if (!s.running) showOverlay("Anime Mirror has stopped. You can close this tab.", false);
  else if (s.busy) showOverlay(s.status, true);
  else hideOverlay();

  if (lastMessageId !== null && s.message_id !== lastMessageId && s.message) {
    toast(s.message, /failed|unavailable|stopped|error|can't|stop the/i.test(s.message));
  }
  lastMessageId = s.message_id;

  if (s.compare_seq > lastCompareSeq) {
    lastCompareSeq = s.compare_seq;
    openViewer("Preset comparison", "image", `/api/compare.jpg?seq=${s.compare_seq}`, null, null);
  }
}

// ---------- gallery + viewer ----------

async function loadGallery() {
  let items = [];
  try {
    items = await (await fetch("/api/captures", { cache: "no-store" })).json();
  } catch (e) {
    return;
  }
  const box = $("gallery");
  box.innerHTML = "";
  if (!items.length) {
    const p = document.createElement("p");
    p.className = "hint";
    p.textContent = "Screenshots and recordings show up here.";
    box.appendChild(p);
    return;
  }
  for (const it of items) {
    const b = document.createElement("button");
    b.className = "item";
    b.title = it.name;
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = it.name;
    img.src = `/captures/${encodeURIComponent(it.name)}/thumb.jpg?m=${it.modified}`;
    img.onload = () => { if (img.naturalWidth > img.naturalHeight * 1.2) b.classList.add("wide"); };
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = it.kind === "video" ? "▶ video" : "image";
    b.append(img, tag);
    const dir = state && state.recording ? state.recording.dir : "";
    b.onclick = () => openViewer(it.name, it.kind, captureUrl(it.name), it.name, dir ? `${dir}\\${it.name}` : it.name);
    box.appendChild(b);
  }
}

let viewerFile = null; // capture name shown in the viewer, for "Save a copy as…"

// `name` + `fullPath` are set for captures (shows where it's saved + save options); null for the comparison grid.
function openViewer(title, kind, src, name, fullPath) {
  const body = $("viewer-body");
  body.innerHTML = "";
  const el = document.createElement(kind === "video" ? "video" : "img");
  el.src = src;
  if (kind === "video") { el.controls = true; el.autoplay = true; el.muted = true; }
  body.appendChild(el);
  $("viewer-title").textContent = title;
  viewerFile = name;
  const saved = $("viewer-saved");
  if (name) {
    $("viewer-path").textContent = fullPath;
    $("viewer-download").href = `${captureUrl(name)}?download=1`;
    $("viewer-download").setAttribute("download", name);
    saved.classList.remove("hidden");
  } else {
    saved.classList.add("hidden");
  }
  if (!$("viewer").open) $("viewer").showModal();
}

// Save a copy wherever the user picks. Chrome/Edge show a real "Save as" dialog; other browsers download it.
async function saveCopyAs() {
  if (!viewerFile) return;
  if (!window.showSaveFilePicker) {
    $("viewer-download").click();
    return;
  }
  const isVideo = /\.(mp4|webm)$/i.test(viewerFile);
  const ext = viewerFile.slice(viewerFile.lastIndexOf("."));
  try {
    const handle = await window.showSaveFilePicker({
      suggestedName: viewerFile,
      types: [{ description: isVideo ? "Video" : "Image", accept: { [isVideo ? `video/${ext.slice(1)}` : "image/png"]: [ext] } }],
    });
    const blob = await (await fetch(captureUrl(viewerFile))).blob();
    const w = await handle.createWritable();
    await w.write(blob);
    await w.close();
    toast(`Saved a copy as ${handle.name}`);
  } catch (e) {
    if (e.name !== "AbortError") toast(`Couldn't save: ${e.message}`, true);
  }
}

function closeViewer() {
  const v = $("viewer-body").querySelector("video");
  if (v) v.pause();
  $("viewer").close();
}

// ---------- controls ----------

function bindSlider(id, cmd) {
  const el = $(id);
  el.addEventListener("input", () => {
    dragging[id] = true;
    $(id + "-val").textContent = Number(el.value).toFixed(2);
    clearTimeout(sendTimers[id]);
    sendTimers[id] = setTimeout(() => send({ cmd, value: Number(el.value) }), 120);
  });
  el.addEventListener("change", () => {
    clearTimeout(sendTimers[id]);
    send({ cmd, value: Number(el.value) });
    setTimeout(() => { dragging[id] = false; }, 700); // let the engine's state catch up before syncing back
  });
}

function setAb(on) {
  abView = on;
  $("ab").checked = on;
  $("frame").classList.toggle("ab", on);
  send({ cmd: "view", ab: on });
}

function startCompare() {
  if (state && !state.busy) send({ cmd: "compare" });
}

bindSlider("strength", "set_strength");
bindSlider("blend", "set_blend");
$("ab").addEventListener("change", (e) => setAb(e.target.checked));
$("filter").addEventListener("change", (e) => send({ cmd: "set_filter", on: e.target.checked }));
$("controlnet").addEventListener("change", (e) => send({ cmd: "set_controlnet", on: e.target.checked }));
$("vcam").addEventListener("change", (e) => send({ cmd: "set_virtualcam", on: e.target.checked }));
$("framing").addEventListener("change", (e) => send({ cmd: "set_framing", on: e.target.checked }));
$("background").addEventListener("change", (e) => send({ cmd: "set_background", scene: e.target.value }));
$("capture-view").addEventListener("change", (e) => send({ cmd: "set_capture_view", view: e.target.value }));
for (const id of ["screenshot", "shot-quick"]) $(id).addEventListener("click", () => send({ cmd: "screenshot" }));
for (const id of ["record", "rec-quick"]) $(id).addEventListener("click", () => send({ cmd: "record" }));
$("open-folder").addEventListener("click", () => send({ cmd: "open_folder" }));
$("compare").addEventListener("click", startCompare);
$("viewer-close").addEventListener("click", closeViewer);
$("viewer-saveas").addEventListener("click", saveCopyAs);
$("viewer-folder").addEventListener("click", () => send({ cmd: "open_folder" }));
$("viewer-discard").addEventListener("click", () => {
  if (!viewerFile) return;
  send({ cmd: "discard_capture", name: viewerFile }); // to the Recycle Bin, so it can be restored
  closeViewer();
});
$("viewer").addEventListener("click", (e) => { if (e.target === $("viewer")) closeViewer(); });
$("stop").addEventListener("click", () => {
  if (confirm("Stop Anime Mirror? The webcam and the virtual camera will turn off.")) send({ cmd: "stop" });
});

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || !state || $("viewer").open) return;
  if (e.target instanceof HTMLInputElement && e.target.type === "range" && e.key.startsWith("Arrow")) return;
  if (e.target instanceof HTMLSelectElement) return;
  const k = e.key.toLowerCase();
  if (k >= "1" && k <= "9") {
    const p = state.presets[Number(k) - 1];
    if (p && !state.busy) send({ cmd: "select_preset", name: p.key });
  } else if (k === "a") setAb(!abView);
  else if (k === "f") send({ cmd: "set_filter", on: !state.filter });
  else if (k === "c" && state.base === "sd15" && !state.busy) send({ cmd: "set_controlnet", on: !state.controlnet });
  else if (k === "g") startCompare();
  else if (k === "z" && !state.busy) send({ cmd: "set_framing", on: !state.framing.enabled });
  else if (k === "b" && !state.busy) send({ cmd: "cycle_background" });
  else if (k === "s") send({ cmd: "screenshot" });
  else if (k === "r") send({ cmd: "record" });
});

connect();
loadGallery();
