// v6.1 Automated verification: minimap signal parity, hover stats parity vs raw JSON,
// click-to-fly, N shortcut, real hardware GPU FPS/memory (Low/Med/High), /Traffic_Management/ sub-path,
// AND real-GPU screenshots into notes/.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const URL_BASE = process.env.TEST_URL || 'http://127.0.0.1:8092/Traffic_Management/';
const CHROME = fs.existsSync('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe')
  ? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
  : 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const PORT = 9224;
const PROFILE = path.join(os.tmpdir(), `v61_gpu_cdp_${Date.now()}`);
fs.mkdirSync(PROFILE, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const mmRaw = JSON.parse(fs.readFileSync('docs/data/minimap_stats.json', 'utf8'));

const proc = spawn(CHROME, [
  '--headless=new',
  `--remote-debugging-port=${PORT}`,
  `--user-data-dir=${PROFILE}`,
  '--window-size=1280,800',
  '--use-gl=angle',
  '--use-angle=d3d11',
  '--enable-webgl',
  '--ignore-gpu-blocklist',
  '--no-first-run',
  '--disable-extensions',
  URL_BASE,
], { stdio: 'ignore' });

async function getWsUrl() {
  for (let i = 0; i < 40; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const page = list.find((t) => t.type === 'page' && t.url.includes('127.0.0.1'));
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
  const ws = new WebSocket(await getWsUrl());
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let msgId = 1;
  const pending = new Map();
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id); pending.delete(msg.id);
      msg.error ? rej(new Error(JSON.stringify(msg.error))) : res(msg.result);
    } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      consoleErrors.push(msg.params.args.map((a) => a.value ?? a.description).join(' '));
    } else if (msg.method === 'Runtime.exceptionThrown') {
      consoleErrors.push(msg.params.exceptionDetails.text + ' ' + (msg.params.exceptionDetails.exception?.description || ''));
    } else if (msg.method === 'Network.loadingFailed' && !msg.params.canceled) {
      failedReqs.push(msg.params);
    } else if (msg.method === 'Network.responseReceived') {
      loadedReqs.push({ url: msg.params.response.url, status: msg.params.response.status });
      if (msg.params.response.status >= 400) failedReqs.push({ url: msg.params.response.url, status: msg.params.response.status });
    }
  };
  const cdp = (method, params = {}) => new Promise((res, rej) => {
    const id = msgId++; pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params }));
  });
  const evalJs = async (expression) => {
    const r = await cdp('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
    return r.result?.value;
  };
  const snap = async (outPath) => {
    const r = await cdp('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(outPath, Buffer.from(r.data, 'base64'));
  };

  await cdp('Runtime.enable'); await cdp('Network.enable'); await cdp('Page.enable');
  consoleErrors.length = 0; failedReqs.length = 0; loadedReqs.length = 0;
  await cdp('Page.reload', { ignoreCache: true });

  let ready = false;
  for (let i = 0; i < 60; i++) {
    try { ready = await evalJs('Boolean(window.__V6_DEMO__ && window.__V6_DEMO__.isReady)'); if (ready) break; } catch {}
    await sleep(300);
  }
  if (!ready) throw new Error('App never became ready');

  const gpuInfo = await evalJs(`(() => {
    const cv = document.querySelector('#pane-left > canvas');
    const gl = cv.getContext('webgl2') || cv.getContext('webgl');
    const ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
    return { renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : (gl ? gl.getParameter(gl.RENDERER) : 'NO_WEBGL') };
  })()`);

  await evalJs("document.getElementById('start-btn').click()");
  await evalJs("document.querySelector('[data-jump=\"jam_peak\"]').click()");
  await sleep(600);

  // 1. Check signal parity & hover stats parity on Crossings (3 sampled timestamps!)
  let sigChecks = 0, statChecks = 0, mismatches = [];
  for (const jumpPct of [0.2, 0.5, 0.8]) {
    await evalJs(`(() => { const s = document.getElementById('scrubber'); s.value = Math.floor(s.max * ${jumpPct}); s.dispatchEvent(new Event('input')); })()`);
    await evalJs("document.getElementById('btn-play').click()"); // pause to freeze frame cleanly for parity check
    await sleep(250);
    for (const side of ['left', 'right']) {
      const res = await evalJs(`(() => {
        window.__V6_DEMO__.setHover('${side}', 'D2');
        return {
          mm: window.__V6_DEMO__.getMinimapState('${side}'),
          head3d: window.__V6_DEMO__.getTlsCodesAtCurrentFrame('${side}'),
          tip: document.getElementById('mm-tip-${side}').textContent,
        };
      })()`);
      // Exact TLS code parity check on ALL 6 junctions x 4 approaches = 24 heads!
      for (const jid of ['D1', 'D2', 'D3', 'U1', 'U2', 'U3']) {
        sigChecks++;
        if (JSON.stringify(res.mm.tls[jid]) !== JSON.stringify(res.head3d[jid])) {
          mismatches.push(`X ${side} ${jid} sec=${res.mm.secIdx}: mm=${res.mm.tls[jid]} vs 3d=${res.head3d[jid]}`);
        }
      }
      // Exact hover stats parity vs raw minimap_stats.json!
      const [expCw, expAwDs] = mmRaw.crossings.morning[side].D2[res.mm.secIdx];
      const expTip = `D2 · Waiting: ${expCw} · Avg wait: ${(expAwDs / 10).toFixed(1)}s`;
      statChecks++;
      if (res.tip !== expTip) mismatches.push(`X TIP ${side} sec=${res.mm.secIdx}: got='${res.tip}' exp='${expTip}'`);
    }
    await evalJs("document.getElementById('btn-play').click()"); // resume
  }

  // Capture crisp Hero Crossings screenshot with minimap + D2 hover tooltip
  await evalJs("document.querySelector('[data-jump=\"jam_peak\"]').click()");
  await sleep(300);
  await evalJs("window.__V6_DEMO__.setHover('left', 'D2'); window.__V6_DEMO__.setHover('right', 'D2');");
  await sleep(200);
  await snap('notes/v61_minimap_crossings.png');

  // 2. Test N shortcut toggle
  await evalJs("window.dispatchEvent(new KeyboardEvent('keydown', { key: 'n' }))");
  const collapsedAfterN = await evalJs("window.__V6_DEMO__.getMinimapState('left').collapsed");
  await evalJs("window.dispatchEvent(new KeyboardEvent('keydown', { key: 'n' }))");
  const openAfterN2 = await evalJs("!window.__V6_DEMO__.getMinimapState('left').collapsed");

  // 3. Test click-to-fly nearest highlight (fly to U3)
  await evalJs("window.__V6_DEMO__.setCam('rb', 'U3')");
  await sleep(250);
  await evalJs("window.__V6_DEMO__.setHover('left', null); window.__V6_DEMO__.setHover('right', null);");
  const nearestU3 = await evalJs("window.__V6_DEMO__.getMinimapState('left').nearest");
  await evalJs("window.__V6_DEMO__.setCam('tilt')");
  await sleep(250);

  // 4. Real GPU FPS + memory benchmark (Low / Medium / High) with minimaps OPEN!
  const perf = {};
  for (const q of ['low', 'medium', 'high']) {
    await evalJs(`(() => { const s = document.getElementById('sel-qual'); s.value='${q}'; s.dispatchEvent(new Event('change')); })()`);
    await sleep(700);
    perf[q] = await evalJs(`new Promise((resolve) => {
      const dts = []; let prev = performance.now(); const t0 = prev;
      function tick(now) {
        dts.push(now - prev); prev = now;
        if (now - t0 >= 3000) {
          dts.shift();
          const avgMs = dts.reduce((a,b) => a + b, 0) / Math.max(1, dts.length);
          const sorted = [...dts].sort((a,b) => a - b);
          const p95Ms = sorted[Math.floor(sorted.length * 0.95)] || avgMs;
          resolve({ frames: dts.length, avg_fps: +(1000 / avgMs).toFixed(1), p95_fps: +(1000 / p95Ms).toFixed(1), heap_mb: performance.memory ? +(performance.memory.usedJSHeapSize / (1024*1024)).toFixed(1) : null });
        } else requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    })`);
  }

  // 5. Switch to Roundabouts tab, verify signal parity + hover parity + screenshot!
  await evalJs("document.getElementById('tab-roundabouts').click()");
  await sleep(1200);
  await evalJs("window.__V6_DEMO__.setCam('rb', 'D2')");
  await sleep(300);
  for (const side of ['left', 'right']) {
    const res = await evalJs(`(() => {
      window.__V6_DEMO__.setHover('${side}', 'D2');
      return { mm: window.__V6_DEMO__.getMinimapState('${side}'), head3d: window.__V6_DEMO__.getTlsCodesAtCurrentFrame('${side}'), tip: document.getElementById('mm-tip-${side}').textContent };
    })()`);
    for (const jid of ['D1', 'D2', 'D3', 'U1', 'U2', 'U3']) {
      sigChecks++;
      if (JSON.stringify(res.mm.tls[jid]) !== JSON.stringify(res.head3d[jid])) {
        mismatches.push(`RB ${side} ${jid} sec=${res.mm.secIdx}: mm=${res.mm.tls[jid]} vs 3d=${res.head3d[jid]}`);
      }
    }
    const [expCw, expAwDs] = mmRaw.roundabouts[side].D2[res.mm.secIdx];
    const expTip = `D2 · Waiting: ${expCw} · Avg wait: ${(expAwDs / 10).toFixed(1)}s`;
    statChecks++;
    if (res.tip !== expTip) mismatches.push(`RB TIP ${side} sec=${res.mm.secIdx}: got='${res.tip}' exp='${expTip}'`);
  }
  await snap('notes/v61_minimap_roundabouts.png');

  const report = {
    url: URL_BASE,
    gpu: gpuInfo,
    perf,
    sig_checks: sigChecks,
    stat_checks: statChecks,
    mismatches,
    n_shortcut_ok: collapsedAfterN && openAfterN2,
    nearest_after_fly_u3: nearestU3,
    total_requests: loadedReqs.length,
    console_errors: consoleErrors,
    failed_requests: failedReqs,
  };
  fs.writeFileSync('results/v6_round5/v61_minimap_report.json', JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  ws.close();
  if (mismatches.length || consoleErrors.length || failedReqs.length || perf.medium.avg_fps < 30 || !report.n_shortcut_ok || nearestU3 !== 'U3') {
    process.exitCode = 1;
  }
} finally {
  proc.kill();
  try { fs.rmSync(PROFILE, { recursive: true, force: true }); } catch {}
}
