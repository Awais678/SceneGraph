// SceneGraph AI — UI + orchestration.
//   LOCAL  : RF-DETR (onnxruntime-web) -> detections -> rule-based scene graph (works offline)
//   HYBRID : Firebase AI Logic -> Gemini Nano on-device, falls back to Gemini in the cloud
import { Detector } from './detector.js';
import { buildSceneGraph, describeScene, graphToTriples } from './scenegraph.js';
import { initFirebase, ask, nanoStatus, downloadNano, runtime } from './ai.js';

const $ = (id) => document.getElementById(id);
const IS_EXT = typeof chrome !== 'undefined' && !!chrome.runtime?.id;
const base = (p) => (IS_EXT ? chrome.runtime.getURL(p) : new URL(p, location.href).href);

const el = {
  frame: $('frame'), overlay: $('overlay'), empty: $('empty'), file: $('file'), drop: $('stage'),
  btnUpload: $('btnUpload'), btnCamera: $('btnCamera'), btnSnap: $('btnSnap'), btnLive: $('btnLive'),
  btnTab: $('btnTab'), btnTabOpen: $('btnTabOpen'), video: $('video'),
  thr: $('thr'), thrVal: $('thrVal'), showRels: $('showRels'), showBoxes: $('showBoxes'),
  chipDet: $('chipDet'), chipNano: $('chipNano'), chipFb: $('chipFb'), btnNano: $('btnNano'),
  loader: $('loader'), loaderBar: $('loaderBar'), loaderText: $('loaderText'),
  sentences: $('sentences'), triples: $('triples'), svg: $('graphSvg'),
  chat: $('chat'), q: $('q'), send: $('send'), route: $('route'), withImg: $('withImg'),
  btnExplain: $('btnExplain'), tabs: document.querySelectorAll('[data-tab]'), panes: document.querySelectorAll('[data-pane]'),
  toast: $('toast'),
};

const detector = new Detector();
const state = { w: 0, h: 0, dets: [], graph: null, focus: null, stream: null, live: false, busy: false };

// ---------- helpers ----------
const colorOf = (label) => {
  let h = 0;
  for (const ch of label) h = (h * 31 + ch.charCodeAt(0)) % 360;
  return `hsl(${h} 80% 62%)`;
};
function toast(msg, ms = 3200) {
  el.toast.textContent = msg;
  el.toast.classList.add('show');
  clearTimeout(toast.t);
  toast.t = setTimeout(() => el.toast.classList.remove('show'), ms);
}
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------- drawing ----------
function drawOverlay() {
  const { w, h, graph } = state;
  const c = el.overlay;
  c.width = w; c.height = h;
  const g = c.getContext('2d');
  g.clearRect(0, 0, w, h);
  if (!graph) return;
  const lw = Math.max(2, w / 380), fs = Math.max(12, Math.round(w / 48));
  const focus = state.focus ? new Set(state.focus) : null;

  if (el.showBoxes.checked) {
    g.font = `600 ${fs}px Inter, system-ui, sans-serif`;
    g.textBaseline = 'top';
    for (const n of graph.nodes) {
      const dim = focus && !focus.has(n.id);
      g.globalAlpha = dim ? 0.25 : 1;
      const col = colorOf(n.label);
      g.strokeStyle = col; g.lineWidth = lw;
      g.strokeRect(n.x1, n.y1, n.x2 - n.x1, n.y2 - n.y1);
      const text = `${n.name} ${Math.round(n.score * 100)}%`;
      const tw = g.measureText(text).width + 10;
      const ty = Math.max(0, n.y1 - fs - 8);
      g.fillStyle = col;
      g.fillRect(n.x1, ty, tw, fs + 8);
      g.fillStyle = '#0b0d12';
      g.fillText(text, n.x1 + 5, ty + 4);
    }
    g.globalAlpha = 1;
  }

  if (el.showRels.checked) {
    for (const e of graph.edges) {
      if (focus && !(focus.has(e.s) && focus.has(e.o))) continue;
      const a = graph.nodes[e.s], b = graph.nodes[e.o];
      const ax = (a.x1 + a.x2) / 2, ay = (a.y1 + a.y2) / 2, bx = (b.x1 + b.x2) / 2, by = (b.y1 + b.y2) / 2;
      g.strokeStyle = e.kind === 'action' ? '#ffd166' : 'rgba(255,255,255,.75)';
      g.fillStyle = g.strokeStyle;
      g.lineWidth = lw * 0.8;
      g.setLineDash(e.kind === 'spatial' ? [lw * 3, lw * 2] : []);
      g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke();
      g.setLineDash([]);
      const ang = Math.atan2(by - ay, bx - ax), ah = lw * 5;
      g.beginPath();
      g.moveTo(bx, by);
      g.lineTo(bx - ah * Math.cos(ang - 0.4), by - ah * Math.sin(ang - 0.4));
      g.lineTo(bx - ah * Math.cos(ang + 0.4), by - ah * Math.sin(ang + 0.4));
      g.closePath(); g.fill();
      g.font = `600 ${Math.round(fs * 0.9)}px Inter, system-ui, sans-serif`;
      g.textBaseline = 'middle';
      const mx = (ax + bx) / 2, my = (ay + by) / 2, tw = g.measureText(e.p).width + 10;
      g.fillStyle = 'rgba(11,13,18,.85)';
      g.fillRect(mx - tw / 2, my - fs / 2 - 2, tw, fs + 4);
      g.fillStyle = e.kind === 'action' ? '#ffd166' : '#fff';
      g.textAlign = 'center';
      g.fillText(e.p, mx, my);
      g.textAlign = 'start';
    }
  }
}

function renderGraphSvg(graph) {
  const W = 640, H = 420, cx = W / 2, cy = H / 2;
  const n = graph.nodes.length;
  if (!n) { el.svg.innerHTML = ''; return; }
  const R = Math.min(W, H) / 2 - 56;
  const pos = graph.nodes.map((_, i) => {
    const a = (i / n) * Math.PI * 2 - Math.PI / 2;
    return n === 1 ? [cx, cy] : [cx + R * 1.35 * Math.cos(a), cy + R * Math.sin(a)];
  });
  let s = `<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>`;
  for (const e of graph.edges) {
    const [x1, y1] = pos[e.s], [x2, y2] = pos[e.o];
    const d = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / d, uy = (y2 - y1) / d, r = 26;
    const sx = x1 + ux * r, sy = y1 + uy * r, ex = x2 - ux * (r + 4), ey = y2 - uy * (r + 4);
    const cls = e.kind === 'action' ? 'e act' : 'e';
    s += `<g class="${cls}" data-s="${e.s}" data-o="${e.o}"><line x1="${sx}" y1="${sy}" x2="${ex}" y2="${ey}" marker-end="url(#arr)"/>` +
      `<text x="${(sx + ex) / 2}" y="${(sy + ey) / 2 - 5}" text-anchor="middle">${esc(e.p)}</text></g>`;
  }
  graph.nodes.forEach((nd, i) => {
    const [x, y] = pos[i];
    s += `<g class="nd" data-id="${i}"><circle cx="${x}" cy="${y}" r="26" style="fill:${colorOf(nd.label)}"/>` +
      `<text x="${x}" y="${y + 4}" text-anchor="middle">${esc(nd.name.length > 9 ? nd.name.slice(0, 8) + '…' : nd.name)}</text></g>`;
  });
  el.svg.innerHTML = s;
}

function renderPanels() {
  const g = state.graph;
  if (!g) return;
  el.sentences.innerHTML = describeScene(g).map((t) => `<li>${esc(t)}</li>`).join('');
  el.triples.innerHTML = g.edges.length
    ? g.edges.map((e, i) =>
        `<tr data-i="${i}"><td>${esc(g.nodes[e.s].name)}</td><td class="p ${e.kind}">${esc(e.p)}</td><td>${esc(g.nodes[e.o].name)}</td><td class="c">${Math.round(e.conf * 100)}%</td></tr>`).join('')
    : '<tr><td colspan="4" class="muted">No relationships found.</td></tr>';
  renderGraphSvg(g);
}

function setFocus(ids) {
  state.focus = ids;
  drawOverlay();
}
el.triples.addEventListener('click', (ev) => {
  const tr = ev.target.closest('tr[data-i]');
  if (!tr || !state.graph) return;
  const e = state.graph.edges[+tr.dataset.i];
  const same = state.focus && state.focus[0] === e.s && state.focus[1] === e.o;
  setFocus(same ? null : [e.s, e.o]);
});
el.svg.addEventListener('click', (ev) => {
  const g = ev.target.closest('g.nd');
  if (g) setFocus([+g.dataset.id]); else setFocus(null);
});

// ---------- analysis pipeline ----------
async function analyzeFrame() {
  if (state.busy) return;
  state.busy = true;
  try {
    const { w, h } = state;
    state.dets = await detector.detect(el.frame, w, h, { threshold: +el.thr.value });
    state.graph = buildSceneGraph(state.dets);
    state.graph.size = { w, h };
    state.focus = null;
    drawOverlay();
    renderPanels();
    el.chipDet.textContent = `RF-DETR · ${detector.backend} · ${Math.round(detector.lastMs)} ms · ${state.dets.length} objects`;
  } catch (e) {
    console.error(e);
    toast(`Detection failed: ${e.message}`);
  } finally {
    state.busy = false;
  }
}

function setFrameFrom(source, sw, sh) {
  const max = 1600, k = Math.min(1, max / Math.max(sw, sh));
  state.w = Math.round(sw * k); state.h = Math.round(sh * k);
  el.frame.width = state.w; el.frame.height = state.h;
  el.frame.getContext('2d').drawImage(source, 0, 0, state.w, state.h);
  el.empty.hidden = true;
  el.frame.hidden = false;
  el.overlay.hidden = false;
}

async function loadBlob(blob) {
  stopCamera();
  const bmp = await createImageBitmap(blob);
  setFrameFrom(bmp, bmp.width, bmp.height);
  bmp.close?.();
  await analyzeFrame();
}

// ---------- inputs ----------
el.btnUpload.onclick = () => el.file.click();
el.file.onchange = () => el.file.files[0] && loadBlob(el.file.files[0]);
['dragover', 'dragenter'].forEach((t) => el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.add('drag'); }));
['dragleave', 'drop'].forEach((t) => el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.remove('drag'); }));
el.drop.addEventListener('drop', (e) => {
  const f = [...(e.dataTransfer?.files || [])].find((x) => x.type.startsWith('image/'));
  if (f) loadBlob(f);
});
window.addEventListener('paste', (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith('image/'));
  if (f) loadBlob(f);
});

async function startCamera() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
    el.video.srcObject = state.stream;
    await el.video.play();
    el.btnCamera.textContent = 'Stop camera';
    el.btnSnap.disabled = false; el.btnLive.disabled = false;
    grab();
  } catch (e) {
    toast(IS_EXT ? 'Camera is blocked in the side panel — use “Open in tab”.' : `Camera error: ${e.message}`, 4500);
  }
}
function stopCamera() {
  state.live = false;
  el.btnLive.classList.remove('on');
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  el.video.srcObject = null;
  el.btnCamera.textContent = 'Camera';
  el.btnSnap.disabled = true; el.btnLive.disabled = true;
}
function grab() {
  if (!state.stream) return;
  setFrameFrom(el.video, el.video.videoWidth, el.video.videoHeight);
}
el.btnCamera.onclick = () => (state.stream ? stopCamera() : startCamera());
el.btnSnap.onclick = async () => { grab(); await analyzeFrame(); };
el.btnLive.onclick = async () => {
  state.live = !state.live;
  el.btnLive.classList.toggle('on', state.live);
  while (state.live && state.stream) {
    grab();
    await analyzeFrame();
    await new Promise((r) => requestAnimationFrame(r));
  }
};

if (IS_EXT) {
  el.btnTab.hidden = false;
  el.btnTabOpen.hidden = false;
  el.btnTab.onclick = async () => {
    try {
      const dataUrl = await chrome.tabs.captureVisibleTab(undefined, { format: 'png' });
      await loadBlob(await (await fetch(dataUrl)).blob());
    } catch (e) { toast(`Could not capture tab: ${e.message}`, 4500); }
  };
  el.btnTabOpen.onclick = () => chrome.tabs.create({ url: chrome.runtime.getURL('index.html') });
}

// ---------- controls ----------
el.thr.oninput = () => { el.thrVal.textContent = (+el.thr.value).toFixed(2); };
el.thr.onchange = () => state.w && analyzeFrame();
el.showRels.onchange = drawOverlay;
el.showBoxes.onchange = drawOverlay;
el.tabs.forEach((b) => (b.onclick = () => {
  el.tabs.forEach((x) => x.classList.toggle('on', x === b));
  el.panes.forEach((p) => (p.hidden = p.dataset.pane !== b.dataset.tab));
}));

// ---------- chat (Firebase AI Logic hybrid) ----------
function addMsg(role, html = '') {
  const d = document.createElement('div');
  d.className = `msg ${role}`;
  d.innerHTML = html;
  el.chat.appendChild(d);
  el.chat.scrollTop = el.chat.scrollHeight;
  return d;
}

function frameJpeg(maxSide = 1024) {
  const k = Math.min(1, maxSide / Math.max(state.w, state.h));
  const c = document.createElement('canvas');
  c.width = Math.round(state.w * k); c.height = Math.round(state.h * k);
  c.getContext('2d').drawImage(el.frame, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.85);
}

async function runAsk(question, { route = el.route.value, includeImage = el.withImg.checked } = {}) {
  if (!state.graph) return toast('Load an image first.');
  if (!question.trim()) return;
  el.send.disabled = true; el.btnExplain.disabled = true;
  addMsg('user', esc(question));
  const bubble = addMsg('bot', '<span class="dots">…</span>');
  try {
    const r = await ask({
      question, graph: state.graph, route,
      imageDataUrl: includeImage ? frameJpeg() : null,
      onChunk: (t) => { bubble.textContent = t; el.chat.scrollTop = el.chat.scrollHeight; },
    });
    bubble.textContent = r.text;
    const tag = document.createElement('span');
    tag.className = `badge ${r.source.replace(/\W+/g, '-')}`;
    tag.textContent = r.source === 'on-device' ? '⚡ on-device · Gemini Nano'
      : r.source === 'cloud' ? '☁ cloud · Gemini'
      : r.source === 'local rules' ? '▣ local rules (Firebase unavailable)' : '⇄ hybrid';
    bubble.appendChild(tag);
  } catch (e) {
    console.error(e);
    bubble.textContent = `Request failed: ${e.message}`;
    bubble.classList.add('err');
  } finally {
    el.send.disabled = false; el.btnExplain.disabled = false;
    el.chat.scrollTop = el.chat.scrollHeight;
  }
}

el.send.onclick = () => { const v = el.q.value; el.q.value = ''; runAsk(v); };
el.q.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); el.send.click(); } });
document.querySelectorAll('[data-suggest]').forEach((b) => (b.onclick = () => runAsk(b.dataset.suggest)));
el.btnExplain.onclick = () => runAsk(
  'Explain how these objects relate to each other and what is most likely happening in this scene.',
  { route: 'cloudfirst' },
);

// ---------- status chips ----------
async function refreshNano() {
  const s = await nanoStatus();
  el.chipNano.textContent = `Gemini Nano: ${s}`;
  el.chipNano.dataset.state = s;
  el.btnNano.hidden = !['downloadable', 'downloading'].includes(s);
}
el.btnNano.onclick = async () => {
  el.btnNano.disabled = true;
  try {
    await downloadNano((p) => { el.chipNano.textContent = `Gemini Nano: downloading ${Math.round(p * 100)}%`; });
  } catch (e) { toast(`Download failed: ${e.message}`, 4500); }
  el.btnNano.disabled = false;
  refreshNano();
};

// ---------- boot ----------
function setLoader(p, text) {
  el.loader.hidden = false;
  el.loaderBar.style.width = `${Math.round(p * 100)}%`;
  el.loaderText.textContent = text;
}

(async function boot() {
  addMsg('bot', 'Load an image, then ask about it. Short questions run on-device with Gemini Nano; “Explain scene” and image-grounded questions go to the cloud.');
  const fbOk = await initFirebase();
  el.chipFb.textContent = fbOk ? 'Firebase AI Logic: ready' : 'Firebase AI Logic: not configured';
  el.chipFb.dataset.state = fbOk ? 'ok' : 'warn';
  if (!fbOk) toast(runtime.firebaseError, 6000);
  el.thr.value = runtime.scoreThreshold; el.thrVal.textContent = (+el.thr.value).toFixed(2);
  refreshNano();

  try {
    setLoader(0, 'Loading RF-DETR…');
    await detector.load(
      { modelUrl: base('models/rfdetr.onnx'), metaUrl: base('models/model_meta.json'), wasmBase: base('ort/') },
      (p) => setLoader(p, `Loading RF-DETR… ${Math.round(p * 100)}%`),
    );
    el.chipDet.textContent = `RF-DETR · ${detector.backend} · ready`;
    el.loader.hidden = true;
  } catch (e) {
    console.error(e);
    setLoader(0, `Failed to load the detector: ${e.message}`);
    el.loaderBar.style.background = '#ff6b6b';
  }
})();
