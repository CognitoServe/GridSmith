/**
 * GridSmith v8 shared 3D visual module (zero CDN, Three.js ES module).
 * Used by BOTH the live Home roundabout hero (docs/index.html) and the full
 * side-by-side Simulation viewer (docs/simulation.html).
 *
 * Colour language (matches notes/DESIGN_SYSTEM.md):
 *   Background / ground: #0B0B0C / #0E0E10 dark PCB trace board (NO green grass)
 *   Asphalt:             #1B1B1F matte dark slate
 *   Fixed-time identity: #8A8A90 grey rim & edge strip
 *   GridSmith identity:  #FF6A1A orange rim & edge strip
 */

import * as THREE from 'three';

/* ── 5 procedural low-poly vehicle specs (restrained palette, no neon) ────── */
export const V8_VSPECS = [
  // 0: Car (sedan)
  { id: 'car',   w: 1.82, h: 0.72, l: 4.25, color: 0xc8c8ce, cabColor: 0x202228 },
  // 1: Two-wheeler + rider
  { id: 'bike',  w: 0.72, h: 0.78, l: 2.02, color: 0x9ca0a8, cabColor: 0x35373e },
  // 2: Auto-rickshaw (curved canopy silhouette)
  { id: 'auto',  w: 1.32, h: 0.74, l: 2.75, color: 0x9ea296, cabColor: 0x272a28 },
  // 3: Bus (transit coach)
  { id: 'bus',   w: 2.52, h: 2.65, l: 10.6, color: 0xd0d0d5, cabColor: 0x1b1d22 },
  // 4: Truck (cab-over + cargo box)
  { id: 'truck', w: 2.38, h: 2.35, l: 7.45, color: 0x7e828c, cabColor: 0x22242a },
];

/* ── Minimal non-indexed BufferGeometry merger (no extra vendor file) ────── */
function boxAt(w, h, d, x, y, z) {
  const g = new THREE.BoxGeometry(w, h, d);
  g.translate(x, y, z);
  return g;
}

function cylAt(rt, rb, h, seg, x, y, z, rx = 0, ry = 0, rz = 0) {
  const g = new THREE.CylinderGeometry(rt, rb, h, seg);
  if (rx) g.rotateX(rx);
  if (ry) g.rotateY(ry);
  if (rz) g.rotateZ(rz);
  g.translate(x, y, z);
  return g;
}

function mergeNonIndexed(geoms) {
  let totalVerts = 0;
  const normed = geoms.map((raw) => {
    const g = raw.index ? raw.toNonIndexed() : raw.clone();
    if (!g.getAttribute('normal')) g.computeVertexNormals();
    totalVerts += g.getAttribute('position').count;
    raw.dispose();
    return g;
  });
  const pos = new Float32Array(totalVerts * 3);
  const nrm = new Float32Array(totalVerts * 3);
  let off = 0;
  for (const g of normed) {
    const p = g.getAttribute('position').array;
    const n = g.getAttribute('normal').array;
    pos.set(p, off);
    nrm.set(n, off);
    off += p.length;
    g.dispose();
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  out.computeBoundingSphere();
  return out;
}

/**
 * Returns { body, cab } BufferGeometries per vehicle type, centered on X/Z with
 * bottom resting at y = 0 and nose facing -Z (matching SUMO yaw convention).
 */
export function buildVehicleGeometries() {
  // 0: Car (sleek sedan profile + wheels)
  const carBody = mergeNonIndexed([
    boxAt(1.80, 0.56, 4.18, 0, 0.48, 0),          // lower chassis
    boxAt(1.66, 0.18, 1.30, 0, 0.80, -1.28),      // sloped hood
    boxAt(1.66, 0.16, 0.88, 0, 0.78, 1.48),       // rear deck
    boxAt(1.48, 0.10, 1.72, 0, 1.34, 0.12),       // roof cap
    cylAt(0.30, 0.30, 0.20, 8, -0.84, 0.30, -1.28, 0, 0, Math.PI / 2),
    cylAt(0.30, 0.30, 0.20, 8,  0.84, 0.30, -1.28, 0, 0, Math.PI / 2),
    cylAt(0.30, 0.30, 0.20, 8, -0.84, 0.30,  1.28, 0, 0, Math.PI / 2),
    cylAt(0.30, 0.30, 0.20, 8,  0.84, 0.30,  1.28, 0, 0, Math.PI / 2),
  ]);
  const carCab = mergeNonIndexed([
    boxAt(1.56, 0.52, 2.04, 0, 1.04, 0.10),       // greenhouse glass band
  ]);

  // 1: Two-wheeler + rider
  const bikeBody = mergeNonIndexed([
    boxAt(0.42, 0.56, 1.44, 0, 0.54, 0.02),       // frame/body
    boxAt(0.66, 0.10, 0.16, 0, 0.96, -0.58),      // handlebars
    cylAt(0.28, 0.28, 0.16, 8, 0, 0.28, -0.72, 0, 0, Math.PI / 2),
    cylAt(0.28, 0.28, 0.16, 8, 0, 0.28,  0.72, 0, 0, Math.PI / 2),
  ]);
  const bikeCab = mergeNonIndexed([
    boxAt(0.44, 0.52, 0.44, 0, 1.06, 0.10),       // rider torso
    cylAt(0.18, 0.19, 0.26, 8, 0, 1.46, 0.08),    // helmet
  ]);

  // 2: Auto-rickshaw (signature Chandigarh three-wheeler canopy)
  const autoBody = mergeNonIndexed([
    boxAt(1.26, 0.64, 2.48, 0, 0.52, 0.06),       // lower tub
    boxAt(0.92, 0.40, 0.56, 0, 0.66, -1.04),      // tapered nose cowling
    cylAt(0.22, 0.22, 0.18, 8, 0, 0.22, -1.02, 0, 0, Math.PI / 2),
    cylAt(0.22, 0.22, 0.18, 8, -0.58, 0.22, 0.88, 0, 0, Math.PI / 2),
    cylAt(0.22, 0.22, 0.18, 8,  0.58, 0.22, 0.88, 0, 0, Math.PI / 2),
  ]);
  const autoCab = mergeNonIndexed([
    boxAt(1.28, 0.80, 1.98, 0, 1.24, 0.24),       // curved canopy shell
    boxAt(1.06, 0.46, 0.18, 0, 1.08, -0.78),      // windshield visor
  ]);

  // 3: Bus (transit coach with roof AC units & recessed dark window band)
  const busBody = mergeNonIndexed([
    boxAt(2.50, 1.18, 10.50, 0, 0.90, 0),         // lower skirt & body
    boxAt(2.48, 0.42, 10.40, 0, 2.68, 0),         // roof deck
    boxAt(1.50, 0.24, 2.20, 0, 2.98, -1.6),       // front AC pod
    boxAt(1.50, 0.24, 1.80, 0, 2.98,  2.2),       // rear AC pod
    cylAt(0.46, 0.46, 0.30, 8, -1.16, 0.46, -3.2, 0, 0, Math.PI / 2),
    cylAt(0.46, 0.46, 0.30, 8,  1.16, 0.46, -3.2, 0, 0, Math.PI / 2),
    cylAt(0.46, 0.46, 0.30, 8, -1.16, 0.46,  3.2, 0, 0, Math.PI / 2),
    cylAt(0.46, 0.46, 0.30, 8,  1.16, 0.46,  3.2, 0, 0, Math.PI / 2),
  ]);
  const busCab = mergeNonIndexed([
    boxAt(2.53, 1.02, 9.95, 0, 1.98, -0.05),      // dark tinted panoramic glass band
  ]);

  // 4: Truck (cab-over front + chamfered cargo box)
  const truckBody = mergeNonIndexed([
    boxAt(2.36, 2.15, 5.20, 0, 1.78, 1.05),       // cargo box
    boxAt(2.26, 0.56, 7.20, 0, 0.62, 0.05),       // chassis frame
    boxAt(2.24, 1.48, 1.82, 0, 1.56, -2.74),      // cab shell
    cylAt(0.44, 0.44, 0.30, 8, -1.08, 0.44, -2.55, 0, 0, Math.PI / 2),
    cylAt(0.44, 0.44, 0.30, 8,  1.08, 0.44, -2.55, 0, 0, Math.PI / 2),
    cylAt(0.44, 0.44, 0.30, 8, -1.08, 0.44,  2.15, 0, 0, Math.PI / 2),
    cylAt(0.44, 0.44, 0.30, 8,  1.08, 0.44,  2.15, 0, 0, Math.PI / 2),
  ]);
  const truckCab = mergeNonIndexed([
    boxAt(2.14, 0.62, 0.68, 0, 1.96, -3.38),      // cab windshield
  ]);

  return [
    { body: carBody, cab: carCab },
    { body: bikeBody, cab: bikeCab },
    { body: autoBody, cab: autoCab },
    { body: busBody, cab: busCab },
    { body: truckBody, cab: truckCab },
  ];
}

/* ── Procedural dark circuit-board ground texture (original, 0 CDN) ───────── */
export function makeCircuitGroundTexture(accentHex = '#FFFFFF', accentAlpha = 0.045) {
  const S = 512;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = c.getContext('2d');

  ctx.fillStyle = '#0E0E10';
  ctx.fillRect(0, 0, S, S);

  // Subtle tile grid (64 px spacing)
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.055)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= S; i += 64) {
    ctx.moveTo(i + 0.5, 0); ctx.lineTo(i + 0.5, S);
    ctx.moveTo(0, i + 0.5); ctx.lineTo(S, i + 0.5);
  }
  ctx.stroke();

  // Deterministic PCB traces + 45° bends + tiny via pads
  const paths = [
    [[0, 96], [112, 96], [144, 128], [272, 128]],
    [[192, 0], [192, 64], [224, 96], [352, 96], [384, 128], [512, 128]],
    [[64, 224], [160, 224], [192, 256], [192, 352], [224, 384], [320, 384]],
    [[384, 0], [384, 80], [352, 112], [352, 224], [384, 256], [512, 256]],
    [[0, 320], [96, 320], [128, 288], [256, 288], [288, 320], [416, 320]],
    [[256, 512], [256, 448], [288, 416], [448, 416], [480, 384], [480, 288]],
    [[96, 512], [96, 416], [128, 384], [128, 352]],
    [[448, 160], [448, 224], [480, 256]],
  ];
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.095)';
  ctx.lineWidth = 1.5;
  for (const p of paths) {
    ctx.beginPath();
    ctx.moveTo(p[0][0], p[0][1]);
    for (let i = 1; i < p.length; i++) ctx.lineTo(p[i][0], p[i][1]);
    ctx.stroke();
    // Via pads at trace endpoints
    const [ex, ey] = p[p.length - 1];
    ctx.fillStyle = '#0E0E10';
    ctx.beginPath(); ctx.arc(ex, ey, 3.2, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.075)';
    ctx.beginPath(); ctx.arc(ex, ey, 3.2, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
  }

  // Tiny quiet highlight trace in board identity colour
  ctx.strokeStyle = hexToRgba(accentHex, accentAlpha);
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(32, 160); ctx.lineTo(128, 160); ctx.lineTo(160, 192); ctx.lineTo(288, 192);
  ctx.stroke();
  ctx.fillStyle = hexToRgba(accentHex, accentAlpha * 1.4);
  ctx.beginPath(); ctx.arc(288, 192, 2.5, 0, Math.PI * 2); ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(22, 22);
  tex.anisotropy = 4;
  return tex;
}

function hexToRgba(hex, alpha) {
  const h = hex.replace('#', '');
  const n = parseInt(h, 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

/* ── Soft radial halo sprite texture for signal bloom without postprocessing ─ */
let _haloTex = null;
export function getLampHaloTexture() {
  if (_haloTex) return _haloTex;
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 1, 32, 32, 31);
  g.addColorStop(0.0, 'rgba(255,255,255,0.95)');
  g.addColorStop(0.28, 'rgba(255,255,255,0.42)');
  g.addColorStop(0.65, 'rgba(255,255,255,0.08)');
  g.addColorStop(1.0, 'rgba(255,255,255,0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  _haloTex = new THREE.CanvasTexture(c);
  return _haloTex;
}

/* ── Shared 56BR gzip binary replay loader ─────────────────────────────────── */
export async function loadReplayBinary(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed ${url}: ${resp.status}`);
  if (typeof DecompressionStream !== 'function') {
    throw new Error('Browser lacks DecompressionStream gzip support.');
  }
  const ab = await new Response(resp.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  return parseReplayBuffer(ab);
}

export function parseReplayBuffer(ab) {
  const dv = new DataView(ab);
  if (dv.getUint32(0, true) !== 0x52423635) throw new Error('Invalid replay header');
  const hz = dv.getUint16(4, true), totalFrames = dv.getUint16(6, true);
  const frames = new Array(totalFrames);
  let off = 16;
  for (let i = 0; i < totalFrames; i++) {
    const tDs = dv.getUint16(off, true), nVeh = dv.getUint16(off + 2, true);
    const cw = dv.getUint16(off + 4, true), thru = dv.getUint16(off + 6, true);
    const stuck = dv.getUint16(off + 8, true), awDs = dv.getUint16(off + 10, true);
    const tlsLo = dv.getUint32(off + 12, true), tlsHi = dv.getUint32(off + 16, true);
    off += 20;
    frames[i] = { tDs, nVeh, cw, thru, stuck, aw: awDs / 10.0, tlsLo, tlsHi, recOffset: off };
    off += nVeh * 10;
  }
  return { hz, totalFrames, dv, frames };
}

export function tlsCodeAt(fr, idx) {
  return idx < 16 ? ((fr.tlsLo >>> (idx * 2)) & 3) : ((fr.tlsHi >>> ((idx - 16) * 2)) & 3);
}

export function computeBounds(geom) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const r of Object.values(geom.roundabouts || {})) {
    minX = Math.min(minX, r.x); maxX = Math.max(maxX, r.x);
    minY = Math.min(minY, r.y); maxY = Math.max(maxY, r.y);
  }
  if (!Number.isFinite(minX)) return { cx: 0, cz: 0, span: 2400 };
  return { cx: 0.5 * (minX + maxX), cz: -0.5 * (minY + maxY), span: Math.max(maxX - minX, maxY - minY) + 520 };
}

/**
 * Builds the dark architectural network geometry (roads, pads, dark disc islands
 * with grey/orange ring lights, stop lines, zebras, signal masts + emissive halos).
 * Returns { signalHeads, bounds }.
 */
export function populateDarkNetwork(worldGroup, geom, opts = {}) {
  const accentHex = opts.accentHex || 0x8a8a90;
  const focusJid = opts.focusJid || null;
  const boardRadius = opts.boardRadius || 0;
  const haloTex = getLampHaloTexture();

  while (worldGroup.children.length > 0) {
    const ch = worldGroup.children.pop();
    ch.traverse?.((o) => {
      if (o.geometry) o.geometry.dispose?.();
    });
  }

  const bounds = computeBounds(geom);
  const kerbMat = new THREE.MeshStandardMaterial({ color: 0x35353d, roughness: 0.86, metalness: 0.14 });
  const roadMat = new THREE.MeshStandardMaterial({ color: 0x26262e, roughness: 0.82, metalness: 0.08 });
  const padMat = new THREE.MeshStandardMaterial({ color: 0x24242b, roughness: 0.84, metalness: 0.06 });
  const dashMat = new THREE.LineBasicMaterial({ color: 0xe4e4e7, transparent: true, opacity: 0.34 });
  const edgeMat = new THREE.LineBasicMaterial({ color: accentHex, transparent: true, opacity: 0.65 });
  const stopMat = new THREE.MeshBasicMaterial({ color: 0xf2f2f0, transparent: true, opacity: 0.72 });
  const zebraMat = new THREE.MeshBasicMaterial({ color: 0xd4d4d8, transparent: true, opacity: 0.32 });

  // Optional raised dark circuit-board plinth for the Hero single-roundabout diorama
  if (focusJid && geom.roundabouts && geom.roundabouts[focusJid] && boardRadius > 0) {
    const rb = geom.roundabouts[focusJid];
    const plate = new THREE.Mesh(
      new THREE.CylinderGeometry(boardRadius, boardRadius + 4, 2.2, 64),
      new THREE.MeshStandardMaterial({ color: 0x111114, roughness: 0.72, metalness: 0.22 })
    );
    plate.position.set(rb.x, -1.25, -rb.y);
    worldGroup.add(plate);

    const rimGlow = new THREE.Mesh(
      new THREE.TorusGeometry(boardRadius + 0.6, 0.55, 8, 96),
      new THREE.MeshBasicMaterial({ color: accentHex, transparent: true, opacity: 0.78 })
    );
    rimGlow.rotation.x = Math.PI / 2;
    rimGlow.position.set(rb.x, -0.15, -rb.y);
    worldGroup.add(rimGlow);
  }

  for (const ln of geom.lanes) {
    for (let i = 0; i < ln.pts.length - 1; i++) {
      const [x1, y1] = ln.pts[i], [x2, y2] = ln.pts[i + 1];
      if (focusJid && geom.roundabouts[focusJid] && boardRadius > 0) {
        const rb = geom.roundabouts[focusJid];
        const mx = 0.5 * (x1 + x2), my = 0.5 * (y1 + y2);
        if (Math.hypot(mx - rb.x, my - rb.y) > boardRadius * 1.45) continue;
      }
      const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
      if (len < 0.25) continue;
      const yaw = Math.atan2(dx, -dy);
      if (ln.idx === 0) {
        const kb = new THREE.Mesh(new THREE.BoxGeometry(ln.w + 1.5, 0.22, len + 0.45), kerbMat);
        kb.position.set((x1 + x2) / 2, -0.05, -(y1 + y2) / 2);
        kb.rotation.y = yaw;
        worldGroup.add(kb);
      }
      const m = new THREE.Mesh(new THREE.BoxGeometry(ln.w + 0.3, 0.20, len + 0.35), roadMat);
      m.position.set((x1 + x2) / 2, 0.02, -(y1 + y2) / 2);
      m.rotation.y = yaw;
      worldGroup.add(m);
      if (ln.idx > 0 || ln.n === 1) {
        const nx = -dy / len, ny = dx / len, hw = ln.w * 0.5;
        const lg = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(x1 - nx * hw, 0.16, -(y1 - ny * hw)),
          new THREE.Vector3(x2 - nx * hw, 0.16, -(y2 - ny * hw)),
        ]);
        worldGroup.add(new THREE.Line(lg, ln.idx === 0 ? edgeMat : dashMat));
      }
    }
  }

  for (const pts of geom.pads || []) {
    if (focusJid && geom.roundabouts[focusJid] && boardRadius > 0) {
      const rb = geom.roundabouts[focusJid];
      if (Math.hypot(pts[0][0] - rb.x, pts[0][1] - rb.y) > boardRadius * 1.2) continue;
    }
    const shp = new THREE.Shape();
    shp.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) shp.lineTo(pts[i][0], pts[i][1]);
    shp.closePath();
    const pm = new THREE.Mesh(new THREE.ShapeGeometry(shp), padMat);
    pm.rotation.x = -Math.PI / 2;
    pm.position.y = 0.13;
    worldGroup.add(pm);
  }

  // Dark matte roundabout central disc island + soft glowing identity ring (NO green turf!)
  const discMat = new THREE.MeshStandardMaterial({ color: 0x1d1d22, roughness: 0.72, metalness: 0.2 });
  const rimMat = new THREE.MeshStandardMaterial({ color: 0x3b3b44, roughness: 0.65, metalness: 0.28 });
  const ringLightMat = new THREE.MeshBasicMaterial({ color: accentHex, transparent: true, opacity: 0.85 });
  const ringSubMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.08 });
  const coreMat = new THREE.MeshStandardMaterial({
    color: 0x1c1c21,
    emissive: accentHex,
    emissiveIntensity: opts.heroMode ? 0.28 : 0.14,
    roughness: 0.65,
    metalness: 0.35,
  });

  for (const [jid, rb] of Object.entries(geom.roundabouts || {})) {
    if (focusJid && jid !== focusJid) continue;
    if (!rb.island_r || rb.island_r <= 0) continue;
    const r = rb.island_r;
    const rim = new THREE.Mesh(new THREE.CylinderGeometry(r + 0.9, r + 1.2, 0.55, 56), rimMat);
    rim.position.set(rb.x, 0.24, -rb.y);
    worldGroup.add(rim);

    const disc = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 0.68, 56), discMat);
    disc.position.set(rb.x, 0.30, -rb.y);
    worldGroup.add(disc);

    // Outer thin glowing identity ring
    const outerRing = new THREE.Mesh(new THREE.TorusGeometry(r + 0.25, 0.38, 8, 64), ringLightMat);
    outerRing.rotation.x = Math.PI / 2;
    outerRing.position.set(rb.x, 0.67, -rb.y);
    worldGroup.add(outerRing);

    // Subtle concentric technical rings
    for (const frac of [0.70, 0.44]) {
      const subRing = new THREE.Mesh(new THREE.TorusGeometry(r * frac, 0.14, 6, 48), ringSubMat);
      subRing.rotation.x = Math.PI / 2;
      subRing.position.set(rb.x, 0.66, -rb.y);
      worldGroup.add(subRing);
    }

    // Subtle raised core hub
    const core = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.26, r * 0.30, 1.15, 32), coreMat);
    core.position.set(rb.x, 0.72, -rb.y);
    worldGroup.add(core);
  }

  for (const sl of geom.stop_lines || []) {
    if (focusJid && sl.j !== focusJid) continue;
    const yaw = Math.atan2(sl.ux, -sl.uy);
    const bar = new THREE.Mesh(new THREE.PlaneGeometry(sl.w, 0.62), stopMat);
    bar.rotation.x = -Math.PI / 2;
    bar.rotation.z = -yaw;
    bar.position.set(sl.x, 0.18, -sl.y);
    worldGroup.add(bar);
  }

  for (const zb of geom.zebras || []) {
    if (focusJid && geom.roundabouts[focusJid] && Math.hypot(zb.x - geom.roundabouts[focusJid].x, zb.y - geom.roundabouts[focusJid].y) > (boardRadius || 120)) continue;
    const yaw = Math.atan2(zb.ux, -zb.uy);
    const nStripes = Math.max(4, Math.floor(zb.w / 1.1));
    const px = -zb.uy, py = zb.ux;
    for (let s = 0; s < nStripes; s++) {
      const off = (s - (nStripes - 1) / 2) * (zb.w / nStripes);
      const stripe = new THREE.Mesh(new THREE.PlaneGeometry(0.50, 2.5), zebraMat);
      stripe.rotation.x = -Math.PI / 2;
      stripe.rotation.z = -yaw;
      stripe.position.set(zb.x + px * off, 0.175, -(zb.y + py * off));
      worldGroup.add(stripe);
    }
  }

  const poleMat = new THREE.MeshStandardMaterial({ color: 0x3b3b44, metalness: 0.55, roughness: 0.45 });
  const boxMat = new THREE.MeshStandardMaterial({ color: 0x101014, roughness: 0.45, metalness: 0.2 });
  const lampGeom = new THREE.SphereGeometry(0.52, 8, 8);
  const signalHeads = [];

  for (const sp of geom.signal_poles || []) {
    if (focusJid && sp.j !== focusJid) continue;
    const g = new THREE.Group();
    g.position.set(sp.x, 0, -sp.y);
    g.rotation.y = Math.atan2(-sp.ux, sp.uy);

    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.22, 6.2, 8), poleMat);
    mast.position.y = 3.1;
    g.add(mast);
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.16, 2.3), poleMat);
    arm.position.set(0, 6.0, 1.0);
    g.add(arm);
    const housing = new THREE.Mesh(new THREE.BoxGeometry(0.76, 2.38, 0.54), boxMat);
    housing.position.set(0, 5.9, 2.0);
    g.add(housing);

    const rM = new THREE.MeshBasicMaterial({ color: 0x361010 });
    const yM = new THREE.MeshBasicMaterial({ color: 0x38280b });
    const gM = new THREE.MeshBasicMaterial({ color: 0x0b3622 });
    const lR = new THREE.Mesh(lampGeom, rM); lR.position.set(0, 6.62, 2.28);
    const lY = new THREE.Mesh(lampGeom, yM); lY.position.set(0, 5.90, 2.28);
    const lG = new THREE.Mesh(lampGeom, gM); lG.position.set(0, 5.18, 2.28);

    const haloMat = new THREE.SpriteMaterial({
      map: haloTex,
      color: 0xff2222,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const halo = new THREE.Sprite(haloMat);
    halo.scale.set(4.8, 4.8, 1);
    halo.position.set(0, 6.62, 2.45);
    g.add(lR, lY, lG, halo);

    worldGroup.add(g);
    signalHeads.push({ idx: sp.idx, rM, yM, gM, halo, haloMat });
  }

  return { signalHeads, bounds };
}

/**
 * Creates a complete instanced vehicle pool (5 low-poly types, 10 draws + lights).
 */
export function createVehiclePool(scene, maxPerType = 800, maxLights = 2200) {
  const geoms = buildVehicleGeometries();
  const bodyInst = V8_VSPECS.map((sp, i) => {
    const im = new THREE.InstancedMesh(
      geoms[i].body,
      new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.42, metalness: 0.22 }),
      maxPerType
    );
    im.count = 0; im.frustumCulled = false; im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(im);
    return im;
  });
  const cabInst = V8_VSPECS.map((sp, i) => {
    const im = new THREE.InstancedMesh(
      geoms[i].cab,
      new THREE.MeshStandardMaterial({ color: sp.cabColor, roughness: 0.24, metalness: 0.35 }),
      maxPerType
    );
    im.count = 0; im.frustumCulled = false; im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(im);
    return im;
  });

  const brakeInst = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.42, 0.24, 0.16),
    new THREE.MeshBasicMaterial({ color: 0xff3b30 }),
    maxLights
  );
  const headInst = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.36, 0.20, 0.14),
    new THREE.MeshBasicMaterial({ color: 0xfef9e7 }),
    maxLights
  );
  const indLInst = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.28, 0.22, 0.18),
    new THREE.MeshBasicMaterial({ color: 0xffa01a }),
    maxLights
  );
  const indRInst = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.28, 0.22, 0.18),
    new THREE.MeshBasicMaterial({ color: 0xffa01a }),
    maxLights
  );
  for (const li of [brakeInst, headInst, indLInst, indRInst]) {
    li.count = 0; li.frustumCulled = false; li.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(li);
  }

  const dummy = new THREE.Object3D();
  const cTmp = new THREE.Color();
  const amber = new THREE.Color(0xf59e0b);
  const redWait = new THREE.Color(0xe0483a);
  const prevMap = new Map();

  function shortestAngleLerp(a0, a1, t) {
    const d = ((a1 - a0 + 540) % 360) - 180;
    return a0 + d * t;
  }

  function update(stream, fIdx0, alpha, blinkOn, trackVehIdx, signalHeads, filterCenter = null, filterR = Infinity) {
    const f0 = stream.frames[fIdx0];
    const f1 = stream.frames[Math.min(stream.totalFrames - 1, fIdx0 + 1)];
    const dv = stream.dv;

    prevMap.clear();
    let o0 = f0.recOffset;
    for (let i = 0; i < f0.nVeh; i++, o0 += 10) {
      prevMap.set(dv.getUint16(o0, true), [
        dv.getInt16(o0 + 2, true) / 10.0,
        dv.getInt16(o0 + 4, true) / 10.0,
        dv.getUint16(o0 + 6, true) * (360.0 / 65535.0),
      ]);
    }

    const counts = [0, 0, 0, 0, 0];
    let nBrake = 0, nHead = 0, nIndL = 0, nIndR = 0, tracked = null;
    let o1 = f1.recOffset;

    for (let i = 0; i < f1.nVeh; i++, o1 += 10) {
      const vid = dv.getUint16(o1, true);
      let x = dv.getInt16(o1 + 2, true) / 10.0;
      let y = dv.getInt16(o1 + 4, true) / 10.0;
      let ang = dv.getUint16(o1 + 6, true) * (360.0 / 65535.0);
      const flags = dv.getUint8(o1 + 8), spd = dv.getUint8(o1 + 9) / 10.0;
      const p = prevMap.get(vid);
      if (p) {
        x = p[0] + (x - p[0]) * alpha;
        y = p[1] + (y - p[1]) * alpha;
        ang = shortestAngleLerp(p[2], ang, alpha);
      }
      if (filterCenter && Math.hypot(x - filterCenter[0], y - filterCenter[1]) > filterR) {
        continue;
      }
      const tc = flags & 7;
      const idx = counts[tc];
      if (idx >= maxPerType) continue;
      counts[tc]++;

      const sp = V8_VSPECS[tc];
      const yawRad = -ang * Math.PI / 180.0;
      const sinY = Math.sin(yawRad), cosY = Math.cos(yawRad);
      dummy.position.set(x, 0.14, -y);
      dummy.rotation.set(0, yawRad, 0);
      dummy.updateMatrix();
      bodyInst[tc].setMatrixAt(idx, dummy.matrix);
      cabInst[tc].setMatrixAt(idx, dummy.matrix);

      cTmp.setHex(sp.color);
      if (flags & 128) cTmp.lerp(redWait, 0.72);
      else if (flags & 64) cTmp.lerp(amber, 0.45);
      bodyInst[tc].setColorAt(idx, cTmp);

      // Headlights at nose (-Z local)
      if (nHead + 2 <= maxLights) {
        const fz = -sp.l * 0.48;
        const hxOff = tc === 1 ? 0 : sp.w * 0.30;
        const sides = tc === 1 ? [0] : [-1, 1];
        for (const s of sides) {
          dummy.position.set(x + cosY * s * hxOff + sinY * fz, 0.62, -y - sinY * s * hxOff + cosY * fz);
          dummy.rotation.set(0, yawRad, 0);
          dummy.updateMatrix();
          headInst.setMatrixAt(nHead++, dummy.matrix);
        }
      }
      // Tail/brake lights at rear (+Z local)
      if ((flags & 8) && nBrake + 2 <= maxLights) {
        const rz = sp.l * 0.48;
        const rxOff = tc === 1 ? 0 : sp.w * 0.32;
        const sides = tc === 1 ? [0] : [-1, 1];
        for (const s of sides) {
          dummy.position.set(x + cosY * s * rxOff + sinY * rz, 0.64, -y - sinY * s * rxOff + cosY * rz);
          dummy.rotation.set(0, yawRad, 0);
          dummy.updateMatrix();
          brakeInst.setMatrixAt(nBrake++, dummy.matrix);
        }
      }
      if (blinkOn && (flags & 16) && nIndL + 1 <= maxLights) {
        const sx = -sp.w * 0.46;
        dummy.position.set(x + cosY * sx - sinY * (sp.l * 0.28), 0.64, -y - sinY * sx - cosY * (sp.l * 0.28));
        dummy.rotation.set(0, yawRad, 0);
        dummy.updateMatrix();
        indLInst.setMatrixAt(nIndL++, dummy.matrix);
      }
      if (blinkOn && (flags & 32) && nIndR + 1 <= maxLights) {
        const sx = sp.w * 0.46;
        dummy.position.set(x + cosY * sx - sinY * (sp.l * 0.28), 0.64, -y - sinY * sx - cosY * (sp.l * 0.28));
        dummy.rotation.set(0, yawRad, 0);
        dummy.updateMatrix();
        indRInst.setMatrixAt(nIndR++, dummy.matrix);
      }
      if (vid === trackVehIdx) {
        tracked = { x, y, ang, spd, yawRad, sinY, cosY, len: sp.l };
      }
    }

    for (let t = 0; t < 5; t++) {
      bodyInst[t].count = counts[t];
      bodyInst[t].instanceMatrix.needsUpdate = true;
      if (bodyInst[t].instanceColor) bodyInst[t].instanceColor.needsUpdate = true;
      cabInst[t].count = counts[t];
      cabInst[t].instanceMatrix.needsUpdate = true;
    }
    brakeInst.count = nBrake; brakeInst.instanceMatrix.needsUpdate = true;
    headInst.count = nHead; headInst.instanceMatrix.needsUpdate = true;
    indLInst.count = nIndL; indLInst.instanceMatrix.needsUpdate = true;
    indRInst.count = nIndR; indRInst.instanceMatrix.needsUpdate = true;

    for (const sh of signalHeads) {
      const code = tlsCodeAt(f0, sh.idx);
      sh.rM.color.setHex(code === 0 ? 0xff3b30 : 0x361010);
      sh.yM.color.setHex(code === 1 ? 0xffd60a : 0x38280b);
      sh.gM.color.setHex(code === 2 ? 0x30d158 : 0x0b3622);
      if (sh.halo && sh.haloMat) {
        if (code === 0) { sh.halo.position.y = 6.62; sh.haloMat.color.setHex(0xff3b30); }
        else if (code === 1) { sh.halo.position.y = 5.90; sh.haloMat.color.setHex(0xffd60a); }
        else { sh.halo.position.y = 5.18; sh.haloMat.color.setHex(0x30d158); }
      }
    }

    return { frame: f0, tracked };
  }

  function setDetailVisible(showCab, showLights, signalHeads, showHalos) {
    cabInst.forEach((im) => { im.visible = showCab; });
    brakeInst.visible = showLights;
    headInst.visible = showLights;
    indLInst.visible = showLights;
    indRInst.visible = showLights;
    if (signalHeads) {
      for (const sh of signalHeads) {
        if (sh.halo) sh.halo.visible = showHalos;
      }
    }
  }

  return { update, setDetailVisible, bodyInst, cabInst };
}
