// Bundles src/ into dist/ (a ready-to-load unpacked Chrome extension AND a static web app).
import { build } from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';

const dist = 'dist';
fs.rmSync(dist, { recursive: true, force: true });
fs.mkdirSync(path.join(dist, 'ort'), { recursive: true });
fs.mkdirSync(path.join(dist, 'models'), { recursive: true });

await build({
  entryPoints: ['src/app.js'],
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: 'chrome120',
  outfile: path.join(dist, 'app.js'),
  minify: true,
  legalComments: 'none',
  logLevel: 'info',
});

for (const f of fs.readdirSync('public')) fs.copyFileSync(path.join('public', f), path.join(dist, f));

// onnxruntime-web runtime files (wasm + loader modules), loaded at runtime via ort.env.wasm.wasmPaths
const ortDir = path.join('node_modules', 'onnxruntime-web', 'dist');
let n = 0;
for (const f of fs.readdirSync(ortDir)) {
  if (/^ort-wasm.*\.(wasm|mjs)$/.test(f)) { fs.copyFileSync(path.join(ortDir, f), path.join(dist, 'ort', f)); n++; }
}
console.log(`copied ${n} onnxruntime-web runtime files`);

if (fs.existsSync('models')) for (const f of fs.readdirSync('models')) fs.copyFileSync(path.join('models', f), path.join(dist, 'models', f));
