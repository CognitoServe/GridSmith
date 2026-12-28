/**
 * Capture 5 clean 1920x1080 screenshots of the live GridSmith site (zero console overlays).
 * Usage: node agents/v11_capture_screenshots.mjs [baseUrl]
 */

import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OUT_DIR = path.join(ROOT, 'launch_kit', 'screenshots');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const BASE_URL = (process.argv[2] || 'https://cognitoserve.github.io/GridSmith/').replace(/\/?$/, '/');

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
    this.consoleErrors = [];
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve);
      this.ws.addEventListener('error', reject);
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.method === 'Runtime.exceptionThrown') {
        this.consoleErrors.push(msg.params?.exceptionDetails?.text || 'exception');
      }
      if (msg.method === 'Log.entryAdded' && msg.params?.entry?.level === 'error') {
        this.consoleErrors.push(msg.params.entry.text);
      }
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

async function waitReady(cdp, expr, timeoutMs = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    const r = await cdp.send('Runtime.evaluate', { expression: expr, returnByValue: true });
    if (r?.result?.value) return true;
    await new Promise((res) => setTimeout(res, 250));
  }
  return false;
}

async function shot(cdp, fileName) {
  const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
  const out = path.join(OUT_DIR, fileName);
  fs.writeFileSync(out, Buffer.from(data, 'base64'));
  console.log(`  SAVED ${fileName} (${(fs.statSync(out).size / 1024).toFixed(1)} KB)`);
}

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const dbgPort = 9400 + Math.floor(Math.random() * 400);
  const chrome = spawn(CHROME, [
    '--headless=new', '--no-sandbox', '--disable-gpu-sandbox', '--disable-dev-shm-usage',
    '--enable-webgl', '--ignore-gpu-blocklist', '--use-gl=angle', '--use-angle=swiftshader-webgl',
    '--hide-scrollbars', `--remote-debugging-port=${dbgPort}`, 'about:blank',
  ], { stdio: 'ignore' });

  let cdp;
  try {
    await waitForJson(`http://127.0.0.1:${dbgPort}/json/version`);
    const targets = await waitForJson(`http://127.0.0.1:${dbgPort}/json/list`);
    cdp = new CdpClient(targets.find((t) => t.type === 'page').webSocketDebuggerUrl);
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Log.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });

    console.log('Capturing from:', BASE_URL);

    // 1. Home hero
    await cdp.send('Page.navigate', { url: `${BASE_URL}index.html` });
    await waitReady(cdp, 'Boolean(document.getElementById("kpi-crossings")?.textContent?.includes("23"))', 15000);
    await new Promise((r) => setTimeout(r, 2200));
    await shot(cdp, '01_home_hero.png');

    // 2. Gallery section
    await cdp.send('Runtime.evaluate', { expression: 'document.getElementById("gallery")?.scrollIntoView({ behavior: "instant" });' });
    await new Promise((r) => setTimeout(r, 2800));
    await shot(cdp, '02_gallery.png');

    // 3. Simulation page (dismiss opening splash so full dual-board shows)
    await cdp.send('Page.navigate', { url: `${BASE_URL}simulation.html` });
    await waitReady(cdp, 'Boolean(window.__V6_DEMO__?.isReady)', 25000);
    await cdp.send('Runtime.evaluate', { expression: 'document.getElementById("start-btn")?.click();' });
    await new Promise((r) => setTimeout(r, 2400));
    await shot(cdp, '03_simulation.png');

    // 4. Research page
    await cdp.send('Page.navigate', { url: `${BASE_URL}research.html` });
    await new Promise((r) => setTimeout(r, 2000));
    await shot(cdp, '04_research.png');

    // 5. Methodology page
    await cdp.send('Page.navigate', { url: `${BASE_URL}methodology.html` });
    await new Promise((r) => setTimeout(r, 2000));
    await shot(cdp, '05_methodology.png');

    console.log(`Console/JS errors: ${cdp.consoleErrors.length}`);
    if (cdp.consoleErrors.length) console.log(cdp.consoleErrors);
  } finally {
    try { cdp?.close(); } catch {}
    try { chrome.kill(); } catch {}
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
