// Pure post-processing for RF-DETR ONNX outputs (no DOM / no ORT import, so it is unit-testable in Node).
//   dets   : Float32Array [Q*4]  normalized cx, cy, w, h
//   labels : Float32Array [Q*C]  raw logits (sigmoid -> probability), C = 91 for COCO (index = COCO category id)
import { COCO } from './coco.js';

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

function iou(a, b) {
  const iw = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const ih = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (iw <= 0 || ih <= 0) return 0;
  const i = iw * ih;
  return i / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - i);
}

export function decodeDetections(
  { dets, labels, Q, C },
  { origW, origH, threshold = 0.45, classNames = null, sameClassIou = 0.7, anyClassIou = 0.92, maxDet = 40 },
) {
  const names = classNames || (C === 91 ? COCO : null);
  const found = [];

  for (let q = 0; q < Q; q++) {
    let best = -Infinity, bi = -1;
    for (let c = 0; c < C; c++) {
      if (names && !names[c]) continue; // skip unused COCO ids
      const l = labels[q * C + c];
      if (l > best) { best = l; bi = c; }
    }
    if (bi < 0) continue;
    const score = sigmoid(best);
    if (score < threshold) continue;

    const cx = dets[q * 4], cy = dets[q * 4 + 1], bw = dets[q * 4 + 2], bh = dets[q * 4 + 3];
    const x1 = Math.max(0, (cx - bw / 2) * origW), y1 = Math.max(0, (cy - bh / 2) * origH);
    const x2 = Math.min(origW, (cx + bw / 2) * origW), y2 = Math.min(origH, (cy + bh / 2) * origH);
    if (x2 - x1 < 2 || y2 - y1 < 2) continue;
    found.push({ label: names ? names[bi] : `class_${bi}`, classId: bi, score, x1, y1, x2, y2 });
  }

  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const d of found) {
    let drop = false;
    for (const k of kept) {
      const o = iou(d, k);
      if ((k.label === d.label && o > sameClassIou) || o > anyClassIou) { drop = true; break; }
    }
    if (!drop) kept.push(d);
    if (kept.length >= maxDet) break;
  }
  return kept;
}
