// Firebase AI Logic — hybrid inference (Gemini Nano on-device in Chrome  <->  Gemini in the cloud).
import { initializeApp } from 'firebase/app';
import { initializeAppCheck, ReCaptchaV3Provider } from 'firebase/app-check';
import { getAI, getGenerativeModel, GoogleAIBackend, InferenceMode } from 'firebase/ai';
import { getRemoteConfig, fetchAndActivate, getValue } from 'firebase/remote-config';
import { localAnswer } from './scenegraph.js';

const cfg = window.SG_CONFIG || {};
let ai = null;
const modelCache = {};

export const runtime = {
  cloudModel: cfg.cloudModel || '', // empty -> SDK default hybrid cloud model
  scoreThreshold: cfg.scoreThreshold ?? 0.45,
  firebaseReady: false,
  firebaseError: '',
};

// route -> Firebase hybrid mode
const MODES = {
  auto: InferenceMode.PREFER_ON_DEVICE, // on-device first, cloud fallback
  cloudfirst: InferenceMode.PREFER_IN_CLOUD, // cloud first, on-device fallback
  device: InferenceMode.ONLY_ON_DEVICE,
  cloud: InferenceMode.ONLY_IN_CLOUD,
};

export async function initFirebase() {
  try {
    const fb = cfg.firebase;
    if (!fb || !fb.apiKey || /^YOUR_/.test(fb.apiKey)) {
      throw new Error('Firebase config missing — edit config.js (see README).');
    }
    // App Check is required by Firebase AI Logic. Debug tokens are fine for local use / hackathon judging.
    if (cfg.appCheckDebugToken) self.FIREBASE_APPCHECK_DEBUG_TOKEN = cfg.appCheckDebugToken;
    else if (cfg.appCheckDebug !== false) self.FIREBASE_APPCHECK_DEBUG_TOKEN = true; // SDK prints a token to register

    const app = initializeApp(fb);
    initializeAppCheck(app, {
      provider: new ReCaptchaV3Provider(cfg.recaptchaSiteKey || 'unused-when-debug-token-is-set'),
      isTokenAutoRefreshEnabled: true,
    });
    ai = getAI(app, { backend: new GoogleAIBackend() });

    // Optional: Remote Config lets you tune the cloud model / threshold without shipping a new build.
    try {
      const rc = getRemoteConfig(app);
      rc.settings.minimumFetchIntervalMillis = 3600000;
      rc.defaultConfig = { cloud_model: runtime.cloudModel, score_threshold: String(runtime.scoreThreshold) };
      await fetchAndActivate(rc);
      const m = getValue(rc, 'cloud_model').asString();
      const t = parseFloat(getValue(rc, 'score_threshold').asString());
      if (m) runtime.cloudModel = m;
      if (!Number.isNaN(t)) runtime.scoreThreshold = t;
    } catch (e) {
      console.info('[remote-config] skipped:', e.message);
    }
    runtime.firebaseReady = true;
  } catch (e) {
    runtime.firebaseError = e.message;
    console.warn('[firebase]', e);
  }
  return runtime.firebaseReady;
}

function getModel(route) {
  if (!modelCache[route]) {
    const params = { mode: MODES[route] };
    if (runtime.cloudModel) params.inCloudParams = { model: runtime.cloudModel };
    // NB: created lazily, inside a user gesture (required to start the on-device model).
    modelCache[route] = getGenerativeModel(ai, params);
  }
  return modelCache[route];
}

// ---------- on-device model status (Chrome Prompt API / Gemini Nano) ----------
const LM_OPTS = {
  expectedInputs: [{ type: 'text', languages: ['en'] }],
  expectedOutputs: [{ type: 'text', languages: ['en'] }],
};

export async function nanoStatus() {
  if (!('LanguageModel' in self)) return 'unsupported';
  try { return await self.LanguageModel.availability(LM_OPTS); } catch { /* older signature */ }
  try { return await self.LanguageModel.availability(); } catch { return 'unsupported'; }
}

export async function downloadNano(onProgress) {
  const monitor = (m) => m.addEventListener('downloadprogress', (e) => onProgress?.(e.loaded));
  try { await self.LanguageModel.create({ ...LM_OPTS, monitor }); }
  catch { await self.LanguageModel.create({ monitor }); }
}

// ---------- prompt ----------
const col = (x, W) => (x < W / 3 ? 'left' : x > (2 * W) / 3 ? 'right' : 'center');
const row = (y, H) => (y < H / 3 ? 'top' : y > (2 * H) / 3 ? 'bottom' : 'middle');

export function buildPrompt(question, graph, hasImage) {
  const { w: W, h: H } = graph.size || { w: 1, h: 1 };
  const objs = graph.nodes.map((n) => {
    const cx = (n.x1 + n.x2) / 2, cy = (n.y1 + n.y2) / 2;
    const size = Math.round((((n.x2 - n.x1) * (n.y2 - n.y1)) / (W * H)) * 100);
    return `${n.id}: ${n.name} (conf ${Math.round(n.score * 100)}%, ${row(cy, H)}-${col(cx, W)}, ${size}% of image)`;
  });
  const rels = graph.edges.map((e) => `${graph.nodes[e.s].name} ${e.p} ${graph.nodes[e.o].name}`);
  return [
    'You are SceneGraph AI, a visual-reasoning assistant.',
    hasImage
      ? 'An image is attached together with the output of an object detector and a rule-based relationship engine. Use the scene graph as a hint and verify it against the image.'
      : 'You cannot see the picture. You only receive the output of an object detector (RF-DETR) and a rule-based relationship engine. Answer ONLY from this scene graph; if the graph does not contain the answer, say so.',
    'Be concise (at most 4 sentences). Do not mention bounding boxes or coordinates.',
    '',
    'OBJECTS:',
    objs.join('\n') || '(none)',
    '',
    'RELATIONSHIPS:',
    rels.join('\n') || '(none detected)',
    '',
    `QUESTION: ${question}`,
  ].join('\n');
}

const normSource = (s) => {
  const t = String(s ?? '').toLowerCase();
  if (t.includes('device')) return 'on-device';
  if (t.includes('cloud')) return 'cloud';
  return 'hybrid';
};

/**
 * Ask a question about the scene.
 * route: auto | cloudfirst | device | cloud
 * returns { text, source }  source: on-device | cloud | hybrid | local rules
 */
export async function ask({ question, graph, imageDataUrl = null, route = 'auto', onChunk }) {
  if (!runtime.firebaseReady) {
    const text = localAnswer(question, graph);
    onChunk?.(text);
    return { text, source: 'local rules', note: runtime.firebaseError };
  }

  let r = route;
  if (imageDataUrl && (r === 'auto')) r = 'cloudfirst'; // pixels only ever go to the cloud, never silently
  if (imageDataUrl && r === 'device') imageDataUrl = null;

  const model = getModel(r);
  const parts = [buildPrompt(question, graph, !!imageDataUrl)];
  if (imageDataUrl) parts.push({ inlineData: { mimeType: 'image/jpeg', data: imageDataUrl.split(',')[1] } });

  const res = await model.generateContentStream(parts);
  let text = '';
  for await (const chunk of res.stream) {
    text += chunk.text();
    onChunk?.(text);
  }
  const final = await res.response;
  return { text: text.trim(), source: normSource(final.inferenceSource) };
}
