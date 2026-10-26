// Regression: the UI must recover from a failed startup request and must not depend on a separately cached online.js.
// Run against the TEST stand with fake_llm.js: node tests/e2e/connection.e2e.js http://127.0.0.1:8000
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const BASE = process.argv[2] || 'http://127.0.0.1:8000';

(async () => {
  const browser = await chromium.launch(process.env.RP_TEST_CHROMIUM ? { executablePath: process.env.RP_TEST_CHROMIUM } : {});
  let passed = 0;
  try {
    for (const failure of ['none', '503', 'network', 'html', 'timeout']) {
      const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
      const errors = [];
      page.on('pageerror', e => errors.push(e.message));
      let healthRequests = 0, externalScriptRequests = 0;
      await page.route('**/assets/online.js*', route => { externalScriptRequests++; return route.abort(); });
      await page.route('**/health', route => {
        if (++healthRequests !== 1 || failure === 'none') return route.continue();
        if (failure === '503') return route.fulfill({ status: 503, contentType: 'application/json', body: '{"detail":"restarting"}' });
        if (failure === 'network') return route.abort('connectionrefused');
        if (failure === 'html') return route.fulfill({ contentType: 'text/html', body: '<h1>Proxy is starting</h1>' });
        // No response at all: the frontend must cancel this request and retry.
        if (failure === 'timeout') return new Promise(() => {});
      });
      await page.goto(BASE);
      await page.click('#coOwn');
      assert.equal(await page.getAttribute('#coOwn', 'aria-pressed'), 'true');
      assert.equal(await page.getAttribute('#coSw [data-co="ceh"]', 'aria-pressed'), 'false');
      await page.fill('#coOwnA', 'лесоруб');
      await page.fill('#coOwnR', '2000000');
      await page.waitForFunction(() => window.__RPO && __RPO.on, null, { timeout: 22000 });
      assert.equal(await page.inputValue('#coOwnA'), 'лесоруб', 'reconnect must preserve input');
      await page.click('#coOwnB');
      await page.waitForFunction(() => __RP.CO.custom && __RP.CO.ml, null, { timeout: 30000 });
      assert.match(await page.textContent('#coOwnS'), /ИНН 98/);
      assert.equal(await page.getAttribute('#coOwn', 'aria-pressed'), 'true');
      await page.fill('#gWhat', 'Пила для распиловки');
      await page.waitForFunction(() => __RP.GOAL_AI[__RP.goalKey()] && __RP.STATION_TXT[__RP.goalKey()], null, { timeout: 20000 });
      assert.equal(await page.locator('#pchips1 [data-src="ИИ"]').count(), 6);
      assert.equal(externalScriptRequests, 0, 'the critical bridge is embedded in the document');
      if (failure !== 'none') assert.ok(healthRequests >= 2, 'a transient response must not permanently disable the UI');
      assert.deepEqual(errors, []);
      console.log('PASS', failure, '→ business created, Qwen-protocol response displayed, no external bridge request');
      passed++;
      await page.close();
    }
    console.log(`Connection regressions: ${passed}/5`);
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
