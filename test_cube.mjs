import fs from 'fs'; import { Cube, invert } from './static/cubecore.js';
const V = JSON.parse(fs.readFileSync('vectors.json')); const pal = Object.fromEntries([...'URFDLB'].map(f => [f, '#fff']));
const solved = [...'URFDLB'].map(f => f.repeat(9)).join('');
let n = 0;
for (const t of V.cases) {
  const c = new Cube(V.layout, t.facelets, pal);
  if (c.read() !== t.facelets) throw new Error('initial 3D state != facelets');
  for (const m of t.moves) { c.applyInstant(m); n++; }
  if (c.read() !== solved) throw new Error('3D cube not solved after solution');
  for (const m of [...t.moves].reverse()) c.applyInstant(invert(m));   // previous-move path
  if (c.read() !== t.facelets) throw new Error('inverse moves did not restore scramble');
}
// animated path: step through frames and compare with instant path
const t = V.cases[1], a = new Cube(V.layout, t.facelets, pal);
for (const m of t.moves) { const p = a.start(m, 300); while (a.cur) a.update(1 / 60); }
if (a.read() !== solved) throw new Error('animated solve failed');
console.log('3D OK: initial map, ' + n + ' moves, inverse, animation -> solved');
