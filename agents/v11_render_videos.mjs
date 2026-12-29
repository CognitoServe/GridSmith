/**
 * Deterministic frame-stepped launcher video + GIF + cover renderer.
 * Drives launch_kit/video_stage.html in headless Google Chrome via CDP WebSocket
 * (Node v24 native WebSocket — zero npm installs) and encodes with ffmpeg H.264 yuv420p.
 *
 * Outputs:
 *   - launch_kit/gridsmith_16x9_master.mp4  (1920x1080 @ 60 fps, 52 s, muted)
 *   - launch_kit/gridsmith_4x5_cut.mp4      (1080x1350 @ 30 fps, 38 s, muted)
 *   - launch_kit/loop_5s.gif                (960x540 @ 15 fps, 5 s seamless loop)
 *   - launch_kit/cover_1200x627.png         (1200x627 cover image)
 */

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OUT_DIR = path.join(ROOT, 'launch_kit');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.woff2': 'font/woff2',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.rbz': 'application/octet-stream',
};

function startServer() {
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
      const full = path.join(ROOT, urlPath);
      if (!full.startsWith(ROOT) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
        res.writeHead(404); res.end('Not found'); return;
      }
      res.writeHead(200, { 'Content-Type': MIME[path.extname(full)] || 'application/octet-stream' });
      fs.createReadStream(full).pipe(res);
    });
    srv.listen(0, '127.0.0.1', () => resolve(srv));
  });
}

async function waitForJson(url, timeoutMs = 10000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return await r.json();
    } catch {}
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error('Timed out waiting for ' + url);
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve);
      this.ws.addEventListener('error', reject);
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      }
    });
  }
  async send(method, params = {}) {
    await this.ready;
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  close() { this.ws.close(); }
}

async function grabCanvasPng(cdp, expr, w, h) {
  await cdp.send('Runtime.evaluate', { expression: expr, awaitPromise: true });
  const { data } = await cdp.send('Page.captureScreenshot', {
    format: 'png',
    clip: { x: 0, y: 0, width: w, height: h, scale: 1 },
  });
  return Buffer.from(data, 'base64');
}

async function renderSequenceToMp4(cdp, { name, w, h, fps, durS, outMp4 }) {
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
  const totalFrames = Math.round(fps * durS);
  const ff = spawn('ffmpeg', [
    '-y', '-f', 'image2pipe', '-vcodec', 'png', '-r', String(fps), '-i', '-',
    '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart', outMp4,
  ], { stdio: ['pipe', 'ignore', 'pipe'] });
  let errTxt = '';
  ff.stderr.on('data', (d) => { errTxt += d.toString(); });
  const done = new Promise((res, rej) => ff.on('close', (code) => code === 0 ? res() : rej(new Error(errTxt.slice(-800)))));

  const t0 = Date.now();
  for (let i = 0; i < totalFrames; i++) {
    const tSec = i / fps;
    const buf = await grabCanvasPng(cdp, `window.__GS_STAGE__.renderVideoFrame(${tSec.toFixed(4)}, ${w}, ${h})`, w, h);
    if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r));
    if (i > 0 && i % Math.round(totalFrames / 10) === 0) {
      console.log(`  [${name}] ${i}/${totalFrames} (${((i / totalFrames) * 100).toFixed(0)}%)  ${((Date.now() - t0) / 1000).toFixed(1)} s`);
    }
  }
  ff.stdin.end();
  await done;
  const mb = (fs.statSync(outMp4).size / (1024 * 1024)).toFixed(2);
  console.log(`DONE ${name}: ${outMp4} (${mb} MB, ${((Date.now() - t0) / 1000).toFixed(1)} s)`);
}

async function main() {
  const only = process.argv[2] || 'all';
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const srv = await startServer();
  const port = srv.address().port;
  const dbgPort = 9300 + Math.floor(Math.random() * 400);
  const chrome = spawn(CHROME, [
    '--headless=new', '--no-sandbox', '--disable-gpu-sandbox', '--disable-dev-shm-usage',
    '--hide-scrollbars', `--remote-debugging-port=${dbgPort}`, 'about:blank',
  ], { stdio: 'ignore' });

  let cdp;
  try {
    await waitForJson(`http://127.0.0.1:${dbgPort}/json/version`);
    const targets = await waitForJson(`http://127.0.0.1:${dbgPort}/json/list`);
    const page = targets.find((t) => t.type === 'page');
    cdp = new CdpClient(page.webSocketDebuggerUrl);
    await cdp.send('Page.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/launch_kit/video_stage.html` });
    await new Promise((r) => setTimeout(r, 800));
    console.log('Loading replay assets & claims.json...');
    await cdp.send('Runtime.evaluate', { expression: 'window.__GS_STAGE__.initAssets()', awaitPromise: true });
    console.log('Assets ready.');

    if (only === 'all' || only === 'cover') {
      await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1200, height: 627, deviceScaleFactor: 1, mobile: false });
      const coverBuf = await grabCanvasPng(cdp, 'window.__GS_STAGE__.renderCover(1200, 627)', 1200, 627);
      const coverPath = path.join(OUT_DIR, 'cover_1200x627.png');
      fs.writeFileSync(coverPath, coverBuf);
      console.log(`DONE cover: ${coverPath} (${(coverBuf.length / 1024).toFixed(1)} KB)`);
    }

    if (only === 'all' || only === 'gif') {
      const gifMp4 = path.join(OUT_DIR, '_loop_tmp.mp4');
      await renderSequenceToMp4(cdp, { name: 'loop_5s', w: 960, h: 540, fps: 15, durS: 5, outMp4: gifMp4 });
      const gifOut = path.join(OUT_DIR, 'loop_5s.gif');
      const gres = spawnSync('ffmpeg', [
        '-y', '-i', gifMp4,
        '-vf', 'fps=15,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3',
        '-loop', '0', gifOut,
      ], { encoding: 'utf8' });
      fs.unlinkSync(gifMp4);
      if (gres.status !== 0) throw new Error(gres.stderr.slice(-600));
      console.log(`DONE gif: ${gifOut} (${(fs.statSync(gifOut).size / 1024).toFixed(1)} KB)`);
    }

    if (only === 'all' || only === '16x9') {
      await renderSequenceToMp4(cdp, {
        name: '16x9_60fps', w: 1920, h: 1080, fps: 60, durS: 52,
        outMp4: path.join(OUT_DIR, 'gridsmith_16x9_master.mp4'),
      });
    }

    if (only === 'preview4x5') {
      const pDir = path.join(OUT_DIR, '_verify_frames', '_preview');
      fs.mkdirSync(pDir, { recursive: true });
      await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1080, height: 1350, deviceScaleFactor: 1, mobile: false });
      for (const ts of [2, 10, 18, 26, 32, 36]) {
        const buf = await grabCanvasPng(cdp, `window.__GS_STAGE__.renderVideoFrame(${ts}, 1080, 1350)`, 1080, 1350);
        fs.writeFileSync(path.join(pDir, `p4x5_${ts}s.png`), buf);
      }
      console.log('DONE preview4x5:', pDir);
    }

    if (only === 'all' || only === '4x5') {
      await renderSequenceToMp4(cdp, {
        name: '4x5_30fps', w: 1080, h: 1350, fps: 30, durS: 38,
        outMp4: path.join(OUT_DIR, 'gridsmith_4x5_cut.mp4'),
      });
    }
  } finally {
    try { cdp?.close(); } catch {}
    try { chrome.kill(); } catch {}
    srv.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
