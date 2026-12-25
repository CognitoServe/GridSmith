// v8.1 real Chrome CDP GPU benchmark (zero extra npm packages, Node 24 WebSocket).
// Serves docs/ under /GridSmith/ sub-path, measures Home hero FPS, Simulation Low/Med/High FPS,
// minimap 48/48 parity, console errors, failed requests, and external requests.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';

const DOCS = path.resolve('docs');
const MIME = {
  '.html': 'text/html', '.js': 'application/javascript', '.css': 'text/css',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.woff2': 'font/woff2', '.rbz': 'application/octet-stream', '.mp4': 'video/mp4', '.gif': 'image/gif',
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const srv = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  if (!urlPath.startsWith('/GridSmith/')) { res.writeHead(404); res.end(); return; }
  const rel = urlPath.slice('/GridSmith/'.length) || 'index.html';
  const fp = path.join(DOCS, rel);
  if (!fs.existsSync(fp) || fs.statSync(fp).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(fp)] || 'application/octet-stream' });
  fs.createReadStream(fp).pipe(res);
});

async function main() {
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  const base = `http://127.0.0.1:${port}/GridSmith/`;
  const cdpPort = 9229;
  const profile = path.join(os.tmpdir(), `v81_cdp_${Date.now()}`);
  fs.mkdirSync(profile, { recursive: true });
  const chrome = fs.existsSync('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe')
    ? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
    : 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';

  const proc = spawn(chrome, [
    '--headless=new', `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${profile}`,
    '--window-size=1440,900', '--use-gl=angle', '--use-angle=d3d11', '--enable-webgl',
    '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader=false', '--no-first-run', '--disable-extensions',
    'about:blank',
  ], { stdio: 'ignore' });

  let wsUrl = null;
  for (let i = 0; i < 40; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
      const page = list.find((x) => x.type === 'page');
      if (page && page.webSocketDebuggerUrl) { wsUrl = page.webSocketDebuggerUrl; break; }
    } catch {}
    await sleep(250);
  }
  if (!wsUrl) throw new Error('Chrome CDP unavailable');

  const ws = new WebSocket(wsUrl);
  await new Promise((r) => ws.addEventListener('open', r));
  let seq = 1;
  const pending = new Map();
  const consoleErrs = [], netFails = [], extReqs = [];
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); return; }
    if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      consoleErrs.push(msg.params.args.map((a) => a.value || a.description || '').join(' '));
    }
    if (msg.method === 'Runtime.exceptionThrown') consoleErrs.push(msg.params.exceptionDetails.text);
    if (msg.method === 'Network.loadingFailed') netFails.push(msg.params.errorText);
    if (msg.method === 'Network.requestWillBeSent') {
      const u = msg.params.request.url;
      if (u.startsWith('http') && !u.startsWith(`http://127.0.0.1:${port}`)) extReqs.push(u);
    }
  });
  const call = (method, params = {}) => new Promise((res) => {
    const id = seq++; pending.set(id, res); ws.send(JSON.stringify({ id, method, params }));
  });
  const evalJs = async (expression) => {
    const r = await call('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    return r.result?.result?.value;
  };

  await call('Runtime.enable');
  await call('Network.enable');
  await call('Page.enable');

  // 1. Home hero
  await call('Page.navigate', { url: base + 'index.html' });
  await sleep(3200);
  const gpu = await evalJs(`(() => {
    const gl = document.createElement('canvas').getContext('webgl2') || document.createElement('canvas').getContext('webgl');
    if (!gl) return 'NO_WEBGL';
    const d = gl.getExtension('WEBGL_debug_renderer_info');
    return d ? gl.getParameter(d.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  })()`);
  const heroFps = await evalJs('window.__V8_HERO__ ? window.__V8_HERO__.getFps() : -1');
  const heroText = await evalJs('document.getElementById("kpi-roundabouts")?.textContent || ""');
  console.log('GPU:', gpu);
  console.log('Home hero FPS:', heroFps, '| KPI roundabouts:', heroText);

  // 2. Simulation Low / Medium / High + minimap 48/48 parity
  await call('Page.navigate', { url: base + 'simulation.html' });
  for (let i = 0; i < 60; i++) {
    if (await evalJs('Boolean(window.__V6_DEMO__ && window.__V6_DEMO__.isReady)')) break;
    await sleep(300);
  }
  await evalJs('document.getElementById("start-btn").click()');
  await sleep(800);
  const fpsOut = {};
  for (const q of ['low', 'medium', 'high']) {
    await evalJs(`(() => { const s = document.getElementById('sel-qual'); s.value = '${q}'; s.dispatchEvent(new Event('change')); })()`);
    await sleep(2500);
    fpsOut[q] = await evalJs('window.__V6_DEMO__.getFps()');
  }
  const parity = await evalJs(`(() => {
    let ok = 0, tot = 0;
    for (const side of ['left', 'right']) {
      const mm = window.__V6_DEMO__.getMinimapState(side).tls;
      const hd = window.__V6_DEMO__.getTlsCodesAtCurrentFrame(side);
      for (const j of Object.keys(hd)) {
        for (let i = 0; i < 4; i++) { tot++; if (mm[j] && mm[j][i] === hd[j][i]) ok++; }
      }
    }
    return ok + '/' + tot;
  })()`);
  console.log('Simulation FPS:', JSON.stringify(fpsOut), '| Minimap parity:', parity);

  // 3. Research & Methodology load cleanly under /GridSmith/
  for (const pg of ['research.html', 'methodology.html']) {
    await call('Page.navigate', { url: base + pg });
    await sleep(800);
    const ok = await evalJs('document.body.innerText.length > 500');
    console.log(pg, 'loaded:', ok);
  }

  console.log('Console errors:', consoleErrs.length, consoleErrs);
  console.log('Failed requests:', netFails.length, netFails);
  console.log('External requests:', extReqs.length, extReqs);

  ws.close();
  proc.kill();
  srv.close();
  try { fs.rmSync(profile, { recursive: true, force: true }); } catch {}
}
main().catch((e) => { console.error(e); srv.close(); process.exit(1); });
