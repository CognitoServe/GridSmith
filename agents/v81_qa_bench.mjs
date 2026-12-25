// v8.1 headless Chrome QA: FPS (Low/Medium/High) on Home hero + Simulation, minimap 48/48 parity, console/net audit, /GridSmith/ sub-path check.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';

const DOCS = path.resolve('docs');
const MIME = {
  '.html': 'text/html', '.js': 'application/javascript', '.css': 'text/css',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.woff2': 'font/woff2', '.rbz': 'application/octet-stream', '.mp4': 'video/mp4', '.gif': 'image/gif',
};

const srv = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  if (!urlPath.startsWith('/GridSmith/')) { res.writeHead(404); res.end(); return; }
  let rel = urlPath.slice('/GridSmith/'.length) || 'index.html';
  const fp = path.join(DOCS, rel);
  if (!fs.existsSync(fp) || fs.statSync(fp).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(fp)] || 'application/octet-stream' });
  fs.createReadStream(fp).pipe(res);
});

async function run() {
  await new Promise(r => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  const base = `http://127.0.0.1:${port}/GridSmith/`;
  let puppeteer;
  try {
    puppeteer = (await import('puppeteer')).default;
  } catch {
    console.log('SKIP_PUPPETEER: puppeteer not installed locally; using node http sub-path check only.');
    for (const p of ['index.html', 'simulation.html', 'research.html', 'methodology.html', 'data/claims.json', 'assets/v8_scene.js']) {
      const r = await fetch(base + p);
      console.log(r.status, '/GridSmith/' + p);
    }
    srv.close();
    return;
  }
  const browser = await puppeteer.launch({
    headless: 'new',
    args: ['--no-sandbox', '--use-gl=angle', '--use-angle=d3d11', '--enable-webgl', '--ignore-gpu-blocklist'],
  });
  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1440, height: 900 });
    const errs = [], fails = [], exts = [];
    page.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
    page.on('requestfailed', r => fails.push(r.url()));
    page.on('request', r => { const u = r.url(); if (u.startsWith('http') && !u.startsWith(`http://127.0.0.1:${port}`)) exts.push(u); });

    // Home hero check + FPS
    await page.goto(base + 'index.html', { waitUntil: 'networkidle0' });
    await new Promise(r => setTimeout(r, 2500));
    const heroFps = await page.evaluate(() => window.__V8_HERO__ ? window.__V8_HERO__.getFps() : -1);
    const gpuInfo = await page.evaluate(() => {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2') || c.getContext('webgl');
      if (!gl) return 'no-webgl';
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      return dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    });
    console.log('GPU:', gpuInfo);
    console.log('Home hero FPS:', heroFps);

    // Simulation Low / Medium / High FPS + minimap 48/48 parity
    await page.goto(base + 'simulation.html', { waitUntil: 'networkidle0' });
    await page.waitForFunction(() => window.__V6_DEMO__ && window.__V6_DEMO__.isReady, { timeout: 20000 });
    await page.click('#start-btn');
    for (const q of ['low', 'medium', 'high']) {
      await page.select('#sel-qual', q);
      await new Promise(r => setTimeout(r, 2200));
      const fps = await page.evaluate(() => window.__V6_DEMO__.getFps());
      console.log(`Simulation FPS (${q}):`, fps);
    }
    const parity = await page.evaluate(() => {
      let ok = 0, tot = 0;
      for (const side of ['left', 'right']) {
        const mm = window.__V6_DEMO__.getMinimapState(side).tls;
        const head = window.__V6_DEMO__.getTlsCodesAtCurrentFrame(side);
        for (const jid of Object.keys(head)) {
          for (let i = 0; i < 4; i++) { tot++; if (mm[jid] && mm[jid][i] === head[jid][i]) ok++; }
        }
      }
      return `${ok}/${tot}`;
    });
    console.log('Minimap signal parity:', parity);

    // Research + Methodology checks
    for (const p of ['research.html', 'methodology.html']) {
      await page.goto(base + p, { waitUntil: 'networkidle0' });
      await new Promise(r => setTimeout(r, 400));
    }
    console.log('Console errors:', errs.length, errs);
    console.log('Failed requests:', fails.length, fails);
    console.log('External requests:', exts.length, exts);
  } finally {
    await browser.close();
    srv.close();
  }
}
run().catch(e => { console.error(e); srv.close(); process.exit(1); });
