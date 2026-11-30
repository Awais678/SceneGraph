// scenegraph.js — geometry + commonsense rules that turn detections into a scene graph.
// Pure ES module (no DOM) so it runs on-device, offline, and can be unit-tested in Node.
//
// Detection: { label, score, x1, y1, x2, y2 }   (pixel coordinates)

const HOLDABLE = new Set([
  'cell phone', 'cup', 'bottle', 'wine glass', 'fork', 'knife', 'spoon', 'book', 'remote',
  'umbrella', 'toothbrush', 'scissors', 'sports ball', 'tennis racket', 'baseball bat',
  'baseball glove', 'frisbee', 'kite', 'hair drier', 'banana', 'apple', 'sandwich', 'orange',
  'donut', 'hot dog', 'pizza', 'cake', 'carrot', 'broccoli', 'teddy bear', 'mouse',
]);
const WEAR = new Set(['tie']);
const CARRY = new Set(['backpack', 'handbag', 'suitcase']);
const USE = new Set(['laptop', 'keyboard']);
const SIT = new Set(['chair', 'couch', 'bench', 'bed', 'toilet']);
const RIDE = new Set(['bicycle', 'motorcycle', 'horse', 'skateboard', 'surfboard', 'snowboard', 'skis', 'elephant']);
const ANIMALS = new Set(['cat', 'dog', 'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'teddy bear']);

// ---------- geometry helpers ----------
const w = (b) => Math.max(0, b.x2 - b.x1);
const h = (b) => Math.max(0, b.y2 - b.y1);
const area = (b) => w(b) * h(b);
const cx = (b) => (b.x1 + b.x2) / 2;
const cy = (b) => (b.y1 + b.y2) / 2;
const diag = (b) => Math.hypot(w(b), h(b));
const inter = (a, b) => {
  const iw = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const ih = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  return iw > 0 && ih > 0 ? iw * ih : 0;
};
const iou = (a, b) => {
  const i = inter(a, b);
  return i / (area(a) + area(b) - i || 1);
};
const overlapX = (a, b) => Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
const gap = (a, b) => {
  const dx = Math.max(0, Math.max(a.x1, b.x1) - Math.min(a.x2, b.x2));
  const dy = Math.max(0, Math.max(a.y1, b.y1) - Math.min(a.y2, b.y2));
  return Math.hypot(dx, dy);
};

// ---------- rules: subject a -> object b ----------
function semantic(a, b) {
  const ar = area(a), br = area(b);
  if (!ar || !br) return null;
  const ioaB = inter(a, b) / br; // how much of b lies inside a
  const relY = (cy(b) - a.y1) / (h(a) || 1); // vertical position of b within a

  if (a.label === 'person') {
    if (WEAR.has(b.label) && ioaB > 0.6) return { p: 'wearing', w: 1 };
    if (CARRY.has(b.label) && ioaB > 0.25) return { p: 'carrying', w: 0.95 };
    if (HOLDABLE.has(b.label) && ioaB > 0.5 && relY > 0.15 && relY < 0.9 && br < 0.35 * ar)
      return { p: 'holding', w: 0.95 };
    if (USE.has(b.label) && inter(a, b) > 0 && relY > 0.25) return { p: 'using', w: 0.85 };
    if (RIDE.has(b.label) && inter(a, b) / ar > 0.1 && cy(a) < cy(b)) return { p: 'riding', w: 0.95 };
    if (SIT.has(b.label)) {
      const ox = overlapX(a, b) / (w(a) || 1);
      if (ox > 0.4 && a.y2 > b.y1 + 0.3 * h(b) && a.y2 < b.y2 + 0.25 * h(a) && inter(a, b) / ar > 0.1)
        return { p: 'sitting on', w: 0.95 };
    }
  }
  if (ANIMALS.has(a.label) && SIT.has(b.label)) {
    const ox = overlapX(a, b) / (w(a) || 1);
    if (ox > 0.5 && a.y2 > b.y1 && cy(a) < cy(b) && inter(a, b) / ar > 0.2) return { p: 'sitting on', w: 0.9 };
  }
  return null;
}

function generic(a, b) {
  const ar = area(a), br = area(b);
  if (!ar || !br) return null;
  const ioaA = inter(a, b) / ar;
  if (ioaA > 0.85 && ar < 0.7 * br) return { p: 'inside', w: 0.8 };

  const ox = overlapX(a, b) / (w(a) || 1);
  if (ox > 0.5 && cy(a) < cy(b) && Math.abs(a.y2 - b.y1) < 0.25 * h(a) && w(a) <= 1.2 * w(b))
    return { p: 'on', w: 0.8 };

  const near = gap(a, b) < 0.4 * Math.min(diag(a), diag(b));
  if (!near) return null;
  if (iou(a, b) > 0.3) return { p: 'overlapping', w: 0.4 };
  const dx = cx(b) - cx(a), dy = cy(b) - cy(a);
  if (Math.abs(dx) >= Math.abs(dy)) return { p: dx > 0 ? 'to the left of' : 'to the right of', w: 0.5, spatial: true };
  return { p: dy > 0 ? 'above' : 'below', w: 0.5, spatial: true };
}

// ---------- scene graph ----------
export function buildSceneGraph(dets, { maxObjects = 12, maxEdges = 24, maxPerSubject = 3 } = {}) {
  const top = [...dets].sort((a, b) => b.score - a.score).slice(0, maxObjects);

  const counts = {};
  for (const d of top) counts[d.label] = (counts[d.label] || 0) + 1;
  const seen = {};
  const nodes = top.map((d, i) => {
    seen[d.label] = (seen[d.label] || 0) + 1;
    const uniq = counts[d.label] === 1;
    return { id: i, ...d, uniq, name: uniq ? d.label : `${d.label} ${seen[d.label]}` };
  });

  const edges = [];
  for (let i = 0; i < nodes.length; i++) {
    for (let j = i + 1; j < nodes.length; j++) {
      const a = nodes[i], b = nodes[j];
      const cands = [];
      const s1 = semantic(a, b) || generic(a, b);
      const s2 = semantic(b, a) || generic(b, a);
      if (s1) cands.push({ s: a, o: b, ...s1 });
      if (s2) cands.push({ s: b, o: a, ...s2 });
      if (!cands.length) continue;
      // semantic rules beat spatial ones; otherwise highest weight (ties -> first)
      cands.sort((x, y) => y.w - x.w);
      const best = cands[0];
      edges.push({
        s: best.s.id, o: best.o.id, p: best.p,
        conf: +(Math.min(a.score, b.score) * best.w).toFixed(3),
        kind: best.spatial || ['near', 'overlapping'].includes(best.p) ? 'spatial' : (best.w >= 0.85 ? 'action' : 'geometric'),
      });
    }
  }

  // An item that is held / carried / worn / used is "with" its owner — drop incidental geometry about it
  // (e.g. "phone on chair" when the person sitting on that chair is holding the phone).
  const owned = new Set(edges.filter((e) => ['holding', 'carrying', 'wearing', 'using'].includes(e.p)).map((e) => e.o));
  const weak = new Set(['on', 'inside', 'overlapping']);
  const filtered = edges.filter((e) => !((owned.has(e.s) || owned.has(e.o)) && weak.has(e.p)));

  filtered.sort((x, y) => y.conf - x.conf);
  const perSubject = {};
  const kept = [];
  for (const e of filtered) {
    perSubject[e.s] = perSubject[e.s] || 0;
    if (perSubject[e.s] >= maxPerSubject) continue;
    perSubject[e.s]++;
    kept.push(e);
    if (kept.length >= maxEdges) break;
  }
  return { nodes, edges: kept };
}

// ---------- text ----------
const article = (n) => (/^[aeiou]/i.test(n) ? 'an' : 'a');
const subj = (n) => (n.uniq ? `The ${n.name}` : n.name.charAt(0).toUpperCase() + n.name.slice(1));
const obj = (n) => (n.uniq ? `${article(n.name)} ${n.name}` : n.name);

export function describeScene(graph) {
  const { nodes, edges } = graph;
  if (!nodes.length) return ['No objects detected.'];
  const sentences = [];
  const bySubject = new Map();
  for (const e of edges) {
    if (!bySubject.has(e.s)) bySubject.set(e.s, []);
    bySubject.get(e.s).push(e);
  }
  for (const [sid, es] of bySubject) {
    const s = nodes[sid];
    es.sort((x, y) => (x.kind === 'action' ? -1 : 1) - (y.kind === 'action' ? -1 : 1) || y.conf - x.conf);
    const parts = es.map((e) => `${e.p} ${obj(nodes[e.o])}`);
    sentences.push(`${subj(s)} is ${parts.slice(0, 2).join(' while ')}.`);
    for (const extra of parts.slice(2)) sentences.push(`${subj(s)} is also ${extra}.`);
  }
  const linked = new Set(edges.flatMap((e) => [e.s, e.o]));
  const lone = nodes.filter((n) => !linked.has(n.id));
  if (lone.length) sentences.push(`Also visible: ${lone.map((n) => obj(n)).join(', ')}.`);
  return sentences;
}

export function graphToTriples(graph) {
  return graph.edges.map((e) => `${graph.nodes[e.s].name} --${e.p}--> ${graph.nodes[e.o].name}`);
}

// Tiny rule-based fallback so the app still answers when no LLM is reachable.
export function localAnswer(question, graph) {
  const q = question.toLowerCase();
  const m = q.match(/how many ([a-z ]+?)s?\b(?:\?|$| are| do| can)/);
  if (m) {
    const k = m[1].trim();
    const n = graph.nodes.filter((x) => x.label === k || x.label === k.replace(/s$/, '')).length;
    return `I count ${n} ${k}${n === 1 ? '' : 's'}.`;
  }
  const hit = graph.nodes.find((n) => q.includes(n.label));
  if (hit) {
    const es = graph.edges.filter((e) => e.s === hit.id || e.o === hit.id);
    if (es.length)
      return es.map((e) => `${graph.nodes[e.s].name} ${e.p} ${graph.nodes[e.o].name}`).join('; ') + '.';
  }
  return describeScene(graph).join(' ');
}
