// Usage: node tools/graph_cli.mjs detections.json
// detections.json = [{label, score, x1, y1, x2, y2}, ...]  (pixel coords)
// Prints the scene graph the browser app would build — handy to check Python/ONNX output against the JS rules.
import fs from 'node:fs';
import { buildSceneGraph, describeScene, graphToTriples } from '../src/scenegraph.js';

const dets = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const g = buildSceneGraph(dets);
console.log('TRIPLES');
console.log(graphToTriples(g).join('\n') || '(none)');
console.log('\nDESCRIPTION');
console.log(describeScene(g).join(' '));
