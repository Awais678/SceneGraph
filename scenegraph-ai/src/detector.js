// RF-DETR running fully in the browser through onnxruntime-web (WebGPU first, WASM fallback).
import * as ort from 'onnxruntime-web';
import { decodeDetections } from './decode.js';

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
  const total = +res.headers.get('content-length') || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const buf = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value, got);
    got += value.length;
    onProgress?.(got / total);
  }
  return buf;
}

export class Detector {
  constructor() {
    this.session = null;
    this.meta = null;
    this.backend = '';
    this.lastMs = 0;
    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
  }

  async load({ modelUrl, metaUrl, wasmBase }, onProgress) {
    ort.env.wasm.wasmPaths = wasmBase; // folder holding ort-wasm-*.wasm / .mjs
    ort.env.wasm.numThreads = 1; // avoids SharedArrayBuffer / cross-origin-isolation requirements
    ort.env.wasm.proxy = false;

    this.meta = await (await fetch(metaUrl)).json();
    const bytes = await fetchWithProgress(modelUrl, onProgress);

    const providers = [];
    if ('gpu' in navigator) providers.push('webgpu');
    providers.push('wasm');

    let lastErr;
    for (const ep of providers) {
      try {
        this.session = await ort.InferenceSession.create(bytes, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all',
        });
        this.backend = ep;
        break;
      } catch (e) {
        lastErr = e;
        console.warn(`[detector] ${ep} failed`, e);
      }
    }
    if (!this.session) throw lastErr || new Error('No ONNX execution provider available');

    // warm-up (compiles WebGPU shaders so the first real frame is fast)
    try { await this._run(new Float32Array(3 * this.meta.resolution ** 2)); } catch (e) { console.warn('warm-up', e); }
  }

  _preprocess(source) {
    const S = this.meta.resolution;
    this.canvas.width = S;
    this.canvas.height = S;
    this.ctx.drawImage(source, 0, 0, S, S); // plain resize (no letterbox) — matches RF-DETR training/export
    const { data } = this.ctx.getImageData(0, 0, S, S);
    const n = S * S;
    const f = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      f[i] = (data[i * 4] / 255 - MEAN[0]) / STD[0];
      f[n + i] = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
      f[2 * n + i] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
    }
    return f;
  }

  async _run(floats) {
    const S = this.meta.resolution;
    const input = new ort.Tensor('float32', floats, [1, 3, S, S]);
    const feeds = { [this.session.inputNames[0]]: input };
    const out = await this.session.run(feeds);
    // read by name, fall back to position (dets, labels)
    const dets = out.dets || out[this.session.outputNames[0]];
    const labels = out.labels || out[this.session.outputNames[1]];
    return { dets, labels };
  }

  /** source: canvas | image | video | ImageBitmap; origW/origH: size used to scale boxes */
  async detect(source, origW, origH, { threshold = 0.45 } = {}) {
    const t0 = performance.now();
    const { dets, labels } = await this._run(this._preprocess(source));
    const Q = dets.dims[1];
    const C = labels.dims[2];
    const result = decodeDetections(
      { dets: await dets.getData(), labels: await labels.getData(), Q, C },
      { origW, origH, threshold, classNames: this.meta.class_names || null },
    );
    this.lastMs = performance.now() - t0;
    return result;
  }
}
