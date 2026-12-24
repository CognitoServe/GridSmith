// Real GPU-accelerated Chrome CDP benchmark (RTX 3050) + /Traffic_Management/ sub-path check.
// Uses Node.js 24 built-in WebSocket + fetch (zero extra packages).
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const URL_BASE = process.env.TEST_URL || 'http://127.0.0.1:8091/Traffic_Management/';
const CHROME = fs.existsSync('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe')
  ? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
  : 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const PORT = 9223;
const PROFILE = path.join(os.tmpdir(), `v6_gpu_cdp_${Date.now()}`);
fs.mkdirSync(PROFILE, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const TARGET_HOST = new URL(URL_BASE).host;
const proc = spawn(CHROME, [
  '--headless=new',
  `--remote-debugging-port=${PORT}`,
  `--user-data-dir=${PROFILE}`,
  '--window-size=1280,800',
  '--use-gl=angle',
  '--use-angle=d3d11',
  '--enable-webgl',
  '--ignore-gpu-blocklist',
  '--enable-unsafe-swiftshader=false',
  '--no-first-run',
  '--disable-extensions',
  URL_BASE,
], { stdio: 'ignore' });

async function getWsUrl() {
  for (let i = 0; i < 40; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/list`);
      const list = await r.json();
      const page = list.find((t) => t.type === 'page' && t.url.includes(TARGET_HOST));
      if (page?.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
    } catch {}
    await sleep(250);
  }
  throw new Error('CDP endpoint did not come up');
}

const consoleErrors = [];
const failedReqs = [];
const loadedReqs = [];

try {
  const wsUrl = await getWsUrl();
  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

  let msgId = 1;
  const pending = new Map();
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? rej(new Error(JSON.stringify(msg.error))) : res(msg.result);
    } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      consoleErrors.push(msg.params.args.map((a) => a.value ?? a.description).join(' '));
    } else if (msg.method === 'Runtime.exceptionThrown') {
      consoleErrors.push(msg.params.exceptionDetails.text + ' ' + (msg.params.exceptionDetails.exception?.description || ''));
    } else if (msg.method === 'Network.loadingFailed') {
      failedReqs.push(msg.params);
    } else if (msg.method === 'Network.responseReceived') {
      const st = msg.params.response.status;
      const u = msg.params.response.url;
      loadedReqs.push({ url: u, status: st });
      if (st >= 400) failedReqs.push({ url: u, status: st });
    }
  };

  const cdp = (method, params = {}) => new Promise((res, rej) => {
    const id = msgId++;
    pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params }));
  });
  const evalJs = async (expression) => {
    const r = await cdp('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
    return r.result?.value;
  };

  await cdp('Runtime.enable');
  await cdp('Network.enable');
  await cdp('Page.enable');
  failedReqs.length = 0; consoleErrors.length = 0; loadedReqs.length = 0;
  await cdp('Page.reload', { ignoreCache: true });

  // Wait for app ready
  let ready = false;
  for (let i = 0; i < 60; i++) {
    try {
      ready = await evalJs('Boolean(window.__V6_DEMO__ && window.__V6_DEMO__.isReady)');
      if (ready) break;
    } catch {}
    await sleep(300);
  }
  if (!ready) {
    console.log('DIAG consoleErrors:', consoleErrors);
    console.log('DIAG failedReqs:', failedReqs);
    console.log('DIAG loadedReqs:', loadedReqs.slice(0, 25));
    const html = await evalJs('document.body ? document.body.innerText.slice(0, 400) : "NO_BODY"').catch(e => String(e));
    console.log('DIAG body:', html);
    throw new Error('App never became ready');
  }

  // Inspect GPU renderer string
  const gpuInfo = await evalJs(`(() => {
    const cv = document.querySelector('#pane-left > canvas') || document.querySelector('canvas');
    const gl = cv.getContext('webgl2') || cv.getContext('webgl');
    const ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
    return {
      browser: navigator.userAgent,
      renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : (gl ? gl.getParameter(gl.RENDERER) : 'NO_WEBGL'),
      vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : 'UNKNOWN',
    };
  })()`);

  // Start replay (dismiss opening overlay)
  await evalJs("document.getElementById('start-btn').click()");
  await evalJs("document.querySelector('[data-jump=\"jam_peak\"]').click()");
  await sleep(600);

  // Measure real FPS + memory at Low / Medium / High (3.0 s sample each!)
  const perf = {};
  for (const q of ['low', 'medium', 'high']) {
    await evalJs(`(() => { const s = document.getElementById('sel-qual'); s.value='${q}'; s.dispatchEvent(new Event('change')); })()`);
    await sleep(800);
    const sample = await evalJs(`new Promise((resolve) => {
      const dts = [];
      let prev = performance.now();
      const t0 = prev;
      function tick(now) {
        dts.push(now - prev);
        prev = now;
        if (now - t0 >= 3000) {
          dts.shift();
          const avgMs = dts.reduce((a,b) => a + b, 0) / Math.max(1, dts.length);
          const sorted = [...dts].sort((a,b) => a - b);
          const p95Ms = sorted[Math.floor(sorted.length * 0.95)] || avgMs;
          const mem = performance.memory ? +(performance.memory.usedJSHeapSize / (1024*1024)).toFixed(1) : null;
          resolve({ frames: dts.length, avg_fps: +(1000 / avgMs).toFixed(1), p95_fps: +(1000 / p95Ms).toFixed(1), heap_mb: mem });
        } else {
          requestAnimationFrame(tick);
        }
      }
      requestAnimationFrame(tick);
    })`);
    perf[q] = sample;
  }

  // Test sub-path switching: Evening, Off-Peak, Roundabouts tab, Results modal + demand_sweep.svg
  await evalJs("document.querySelector('[data-sc=\"evening\"]').click()");
  await sleep(900);
  await evalJs("document.querySelector('[data-sc=\"offpeak\"]').click()");
  await sleep(900);
  await evalJs("document.getElementById('tab-roundabouts').click()");
  await sleep(1200);
  const rbBanner = await evalJs("document.getElementById('rb-banner').textContent");
  await evalJs("document.getElementById('btn-results').click()");
  await sleep(600);
  const svgOk = await evalJs("(() => { const img = document.querySelector('.sweep-img'); return { complete: img.complete, natW: img.naturalWidth, natH: img.naturalHeight }; })()");
  const rbBadges = await evalJs("Array.from(document.querySelectorAll('#tbl-roundabouts tbody tr td:last-child')).map(td => td.textContent.trim())");
  const refBadges = await evalJs("document.querySelectorAll('#tbl-refs .tag-wb, #tbl-refs .tag-loss, #tbl-refs .tag-no').length");

  const report = {
    url: URL_BASE,
    chrome_bin: CHROME,
    gpu: gpuInfo,
    perf,
    rb_banner: rbBanner,
    rb_badges: rbBadges,
    ref_badge_count_must_be_0: refBadges,
    sweep_svg: svgOk,
    total_requests: loadedReqs.length,
    console_errors: consoleErrors,
    failed_requests: failedReqs,
  };
  fs.writeFileSync('results/v6_round5/gpu_and_subpath_report.json', JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  ws.close();
} finally {
  proc.kill();
  try { fs.rmSync(PROFILE, { recursive: true, force: true }); } catch {}
}
