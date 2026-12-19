import * as THREE from 'three';
export const FACES = 'URFDLB';
export const AXES = { U: [0,1,0], R: [1,0,0], F: [0,0,1], D: [0,-1,0], L: [-1,0,0], B: [0,0,-1] };
const rnd = v => v.map(x => Math.round(x));
const key = (p, n) => rnd(p).join(',') + '|' + rnd(n).join(',');
export function parseMove(m) {
  const turns = m[1] === '2' ? 2 : m[1] === "'" ? -1 : 1;
  return { face: m[0], axis: new THREE.Vector3(...AXES[m[0]]), angle: -Math.PI / 2 * turns };
}
export const invert = m => m[1] === '2' ? m : m[1] === "'" ? m[0] : m + "'";

/** Plain-English, viewer-perspective turning instructions (for users who don't know cube notation). */
export function explainMove(m, names = {}) {
  const f = m[0], mod = m[1] || '';
  const col = names[f] || f;
  if (mod === '2') {
    const layer = { U: 'Top layer', D: 'Bottom layer', R: 'Right side', L: 'Left side', F: 'Front face', B: 'Back side' }[f];
    return { layer: `${layer} (${col})`, action: 'Turn HALFWAY around (180°)', icon: '🔄' };
  }
  const map = {
    "U":  { layer: `Top layer (${col})`,     action: 'Turn the front edge to the LEFT',  icon: '⬅' },
    "U'": { layer: `Top layer (${col})`,     action: 'Turn the front edge to the RIGHT', icon: '➡' },
    "D":  { layer: `Bottom layer (${col})`,  action: 'Turn the front edge to the RIGHT', icon: '➡' },
    "D'": { layer: `Bottom layer (${col})`,  action: 'Turn the front edge to the LEFT',  icon: '⬅' },
    "R":  { layer: `Right side (${col})`,    action: 'Push UP (away from you)',          icon: '⬆' },
    "R'": { layer: `Right side (${col})`,    action: 'Pull DOWN (toward you)',           icon: '⬇' },
    "L":  { layer: `Left side (${col})`,     action: 'Pull DOWN (toward you)',           icon: '⬇' },
    "L'": { layer: `Left side (${col})`,     action: 'Push UP (away from you)',          icon: '⬆' },
    "F":  { layer: `Front face (${col})`,    action: 'Turn CLOCKWISE (top goes right)',  icon: '↻' },
    "F'": { layer: `Front face (${col})`,    action: 'Turn COUNTER-CLOCKWISE (top goes left)', icon: '↺' },
    "B":  { layer: `Back side (${col})`,     action: 'Push top edge to the LEFT',        icon: '↺' },
    "B'": { layer: `Back side (${col})`,     action: 'Push top edge to the RIGHT',       icon: '↻' },
  };
  return map[m] || { layer: col, action: m, icon: '↻' };
}

export class Cube {
  /** layout: 54x{p,n} from the server (single source of truth); facelets: 54 letters (or '?' unscanned); palette: letter->css colour */
  constructor(layout, facelets, palette) {
    this.layout = layout; this.group = new THREE.Group(); this.cubies = []; this.stickers = Array(54); this.cur = null;
    this.arrowGroup = new THREE.Group(); this.group.add(this.arrowGroup);
    this.index = new Map(layout.map((f, k) => [key(f.p, f.n), k]));
    const body = new THREE.MeshStandardMaterial({ color: 0x0b0c10, roughness: .45, metalness: .1 });
    const geo = new THREE.BoxGeometry(.96, .96, .96), sg = new THREE.PlaneGeometry(.8, .8);
    const map = new Map();
    for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) {
      const c = new THREE.Mesh(geo, body); c.position.set(x, y, z); this.group.add(c); this.cubies.push(c); map.set([x,y,z].join(), c); }
    layout.forEach((f, k) => {
      const ch = facelets[k];
      const mat = new THREE.MeshStandardMaterial({ color: palette[ch] || 0x232838, roughness: .32, metalness: 0 });
      const s = new THREE.Mesh(sg, mat);
      const n = new THREE.Vector3(...f.n);
      s.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n); s.position.copy(n).multiplyScalar(.485);
      s.userData = { letter: ch, n0: n.clone() };
      map.get(f.p.join()).add(s);
      this.stickers[k] = s;
    });
  }
  /** Update any sticker's live colour in-place (for real-time 3D preview during scanning). */
  setStickerColor(k, cssColor) {
    const s = this.stickers[k];
    if (s) s.material.color.set(cssColor);
  }
  setAllColors(colors54, fallback = '#232838') {
    for (let k = 0; k < 54; k++) this.setStickerColor(k, colors54[k] || fallback);
  }
  clearMoveArrow() {
    // Use Object3D.remove() so Three.js also clears each child's parent reference.
    for (const ch of [...this.arrowGroup.children]) {
      this.arrowGroup.remove(ch);
      ch.geometry?.dispose();
      if (Array.isArray(ch.material)) ch.material.forEach(m => m.dispose());
      else ch.material?.dispose();
    }
  }
  /** Render a curved 3D directional arrow right outside the active layer showing exact rotation direction. */
  showMoveArrow(mv) {
    this.clearMoveArrow();
    if (!mv) return;
    const { axis, angle } = parseMove(mv);
    const sign = angle >= 0 ? 1 : -1;
    const isDouble = mv.endsWith('2');
    const span = isDouble ? Math.PI * 1.15 : Math.PI * 0.72;
    const ref = Math.abs(axis.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
    const u = new THREE.Vector3().crossVectors(ref, axis).normalize();
    const v = new THREE.Vector3().crossVectors(axis, u).normalize(); // u x v = axis
    const center = axis.clone().multiplyScalar(1.66);
    const radius = 1.05;
    const startT = -sign * span * 0.45;
    const endT = startT + sign * span;
    const pts = [];
    for (let i = 0; i <= 28; i++) {
      const t = startT + (endT - startT) * (i / 28);
      pts.push(center.clone().addScaledVector(u, Math.cos(t) * radius).addScaledVector(v, Math.sin(t) * radius));
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    const mat = new THREE.MeshBasicMaterial({ color: isDouble ? 0xffd166 : 0x7c8cff });
    const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 24, 0.065, 10, false), mat);
    this.arrowGroup.add(tube);
    const tipPos = pts[pts.length - 1];
    const tangent = u.clone().multiplyScalar(-Math.sin(endT) * sign).addScaledVector(v, Math.cos(endT) * sign).normalize();
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.18, 0.38, 14), mat.clone());
    cone.position.copy(tipPos);
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
    this.arrowGroup.add(cone);
  }
  layer(face) {
    const a = new THREE.Vector3(...AXES[face]);
    return this.cubies.filter(c => Math.round(c.position.dot(a)) === 1);
  }
  rotate(cubies, axis, ang) {
    const q = new THREE.Quaternion().setFromAxisAngle(axis, ang);
    for (const c of cubies) { c.position.applyAxisAngle(axis, ang); c.quaternion.premultiply(q); }
  }
  snap() { for (const c of this.cubies) { c.position.set(...rnd(c.position.toArray())); c.quaternion.normalize(); } }
  applyInstant(mv) { const m = parseMove(mv); this.rotate(this.layer(m.face), m.axis, m.angle); this.snap(); }
  /** Animated move; call update(dt) every frame. Resolves when finished. */
  start(mv, ms) {
    const m = parseMove(mv);
    return new Promise(res => { this.cur = { ...m, cubies: this.layer(m.face), t: 0, ms: Math.max(ms, 1), done: 0, res }; });
  }
  update(dt) {
    const s = this.cur; if (!s) return;
    s.t = Math.min(1, s.t + dt * 1000 / s.ms);
    const e = s.t < .5 ? 4 * s.t ** 3 : 1 - (-2 * s.t + 2) ** 3 / 2, target = s.angle * e;
    this.rotate(s.cubies, s.axis, target - s.done); s.done = target;
    if (s.t >= 1) { this.snap(); this.cur = null; s.res(); }
  }
  /** Read the sticker letters back out of the live 3D scene, in Kociemba facelet order. */
  read() {
    const out = Array(54).fill('?'), v = new THREE.Vector3();
    for (const c of this.cubies) for (const s of c.children) {
      v.copy(s.userData.n0).applyQuaternion(c.quaternion);
      out[this.index.get(key(c.position.toArray(), v.toArray()))] = s.userData.letter;
    }
    return out.join('');
  }
}
