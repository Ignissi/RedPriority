// Audit of every interactive element on the served screen: does touching it change what the client sees / the engine's state?
// node tests/e2e/audit.e2e.js http://localhost:8000 [scenario,…]  → per page: elements with NO visible effect, console errors
// Takes ~10 minutes: every element gets a fresh page so it is judged on its own.
const { chromium } = require('playwright');
const BASE = process.argv[2];
const HIDE = ['#rpSt', '#rpDr', '#rpq', '.toast', '#rpInn'];

const SCEN = {
  p1: { title: 'Цель (клиент Альфы)', prep: async p => {}, roots: ['#p1', 'header.nav'] },
  p1new: { title: 'Цель (пока не клиент)', prep: async p => { await p.click('.who [data-who="new"]'); }, roots: ['#p1'] },
  p2: { title: 'Маршрут (ceh, станок 3 млн)', prep: async p => { await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 2; __RP.go(2); }); }, roots: ['#p2', '#ctabar', 'header.nav'] },
  p2x: { title: 'Маршрут с пересадкой (zerno)', prep: async p => { await p.click('#coSw [data-co="zerno"]'); await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 2; __RP.go(2); }); }, roots: ['#p2', '#ctabar'] },
  p2s: { title: 'Маршрут по частям (ceh, разрыв 20 млн)', prep: async p => { await p.evaluate(() => { Object.assign(__RP.G, { type: 'gap', what: 'Зарплата и налоги', amount: 20000000, deadline: 45, why: null }); __RP.ST.intro = true; __RP.ST.unlocked = 2; __RP.go(2); }); }, roots: ['#p2', '#ctabar'] },
  p2w: { title: 'Маршрут · окно «Что нужно»', prep: async p => { await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 2; __RP.go(2); }); await p.click('.spill[data-pop="what"]'); }, roots: ['#pop'] },
  p2a: { title: 'Маршрут · окно «Сумма»', prep: async p => { await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 2; __RP.go(2); }); await p.click('.spill[data-pop="amount"]'); }, roots: ['#pop'] },
  p2d: { title: 'Маршрут · окно «Когда»', prep: async p => { await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 2; __RP.go(2); }); await p.click('.spill[data-pop="deadline"]'); }, roots: ['#pop'] },
  p2l: { title: 'Маршрут · окно «Ограничения»', prep: async p => { await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 2; __RP.go(2); }); await p.click('.spill[data-pop="limits"]'); }, roots: ['#pop'] },
  p2p: { title: 'Маршрут · меню свойства цели', prep: async p => { await p.click('#coSw [data-co="zerno"]'); await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 2; __RP.go(2); }); await p.click('#engMath .pchip'); }, roots: ['#pmenu'] },
  p1p: { title: 'Цель · меню свойства цели', prep: async p => { await p.click('#pchips1 .pchip'); }, roots: ['#pmenu'] },
  p2e: { title: 'Маршрут · карточка хода (расчёт, повести этим путём)', prep: async p => { await p.click('#coSw [data-co="zerno"]'); await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 2; __RP.go(2); }); await p.click('#p2 .eline li:nth-child(2) button'); }, roots: ['#engMath'] },
  p3: { title: 'Шаги', prep: async p => { await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 4; __RP.go(2); __RP.go(3); }); }, roots: ['#p3', '#ctabar'] },
  p4: { title: 'Деньги', prep: async p => { await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 4; __RP.go(2); __RP.go(3); __RP.go(4); }); }, roots: ['#p4', '#ctabar'] },
  pB: { title: 'Банк', prep: async p => { await p.evaluate(() => { __RP.ST.intro = true; __RP.ST.unlocked = 4; __RP.go(2); __RP.go(3); __RP.go('B'); }); await p.waitForTimeout(600); }, roots: ['#pB'] },
};

const pathOf = el => { // a CSS path stable across reloads
  const parts = [];
  while (el && el.nodeType === 1 && el !== document.body) {
    if (el.id) { parts.unshift('#' + CSS.escape(el.id)); break; }
    const sib = [...el.parentNode.children].filter(c => c.tagName === el.tagName);
    parts.unshift(el.tagName.toLowerCase() + (sib.length > 1 ? `:nth-of-type(${sib.indexOf(el) + 1})` : ''));
    el = el.parentNode;
  }
  return parts.join(' > ');
};

async function listEls(p, roots) {
  return p.evaluate(({ roots, pathOf }) => {
    const pathFn = eval('(' + pathOf + ')');
    const vis = e => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && !e.closest('[hidden]'); };
    const out = [];
    for (const root of roots) {
      const R = document.querySelector(root); if (!R) continue;
      R.querySelectorAll('button, input, select, textarea, summary, a[href], [role="button"], [tabindex="0"]').forEach(e => {
        const inDetails = e.closest('details:not([open])');
        if ((!vis(e) && !inDetails) || e.disabled) return;
        if (e.closest('#rpq, #rpDr, #rpSt')) return;   // the online layer is audited separately
        const label = (e.getAttribute('aria-label') || e.placeholder || e.innerText || e.value || e.id || '').replace(/\s+/g, ' ').trim().slice(0, 48);
        out.push({ path: pathFn(e), tag: e.tagName.toLowerCase(), type: e.type || '', id: e.id, label, pressed: e.getAttribute('aria-pressed'), checked: e.checked });
      });
    }
    return out;
  }, { roots, pathOf: pathOf.toString() });
}

const fp = () => {
  const hid = [];
  document.querySelectorAll(['#rpSt', '#rpDr', '#rpq', '.toast', '#rpInn'].join(',')).forEach(e => { hid.push([e, e.style.display]); e.style.display = 'none'; });
  const page = document.querySelector('.page.on');
  const txt = [page ? page.innerText : '', document.getElementById('ctabar').innerText, (document.getElementById('pop') || {}).innerText || '', (document.getElementById('pmenu') || {}).innerText || '',
    (document.getElementById('ov') || {}).className || ''].join('|');
  hid.forEach(([e, d]) => { e.style.display = d; });
  const G = __RP.G, ST = __RP.ST;
  return JSON.stringify([txt, G, { prio: ST.prio, op: ST.op, xi: ST.xi, pin: ST.pin, gain: ST.gain, refused: ST.refused, chosen: ST.chosen, done: [...ST.done], signed: ST.signed, page: ST.page, unlocked: ST.unlocked }, __RP.CO.id]);
};

async function interact(p, el) {
  const h = await p.$(el.path);
  if (!h) return 'gone';
  await h.evaluate(e => { let d = e.closest('details'); while (d) { d.open = true; d = d.parentElement && d.parentElement.closest('details'); } });
  const vis = await h.isVisible().catch(() => false);
  if (!vis) return 'hidden';
  if (el.tag === 'input' && el.type === 'range') {
    await h.evaluate(e => { const min = +e.min, max = +e.max, v = +e.value, step = +e.step || 1; e.value = v + step * 10 <= max ? v + step * 10 : min; e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true })); });
  } else if (el.tag === 'input' && (el.type === 'checkbox' || el.type === 'radio')) {
    await h.click({ timeout: 2000, force: true }).catch(async () => { await h.evaluate(e => e.click()); });
  } else if (el.tag === 'input' && el.type === 'number') {
    await h.fill(String((+(await h.inputValue()) || 10) + 17)); await h.dispatchEvent('change');
  } else if (el.tag === 'input' && el.type === 'date') {
    await h.evaluate(e => { const d = new Date(e.value || Date.now()); d.setDate(d.getDate() + 23); e.value = d.toISOString().slice(0, 10); e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true })); });
  } else if (el.tag === 'input' || el.tag === 'textarea') {
    const v = { gWhat: 'Печки', pWhat: 'Печки', gAmt: '7 400 000', pAmt: '7 400 000', gMaxPay: '45 000', pMaxPay: '45 000', gInn: '7812345678', gainIn: '120 000', rpqC: 'справка' }[el.id] || 'тест 42';
    await h.fill(''); await h.type(v, { delay: 5 }); await h.dispatchEvent('change');
  } else if (el.tag === 'select') {
    await h.evaluate(e => { e.selectedIndex = (e.selectedIndex + 1) % e.options.length; e.dispatchEvent(new Event('change', { bubbles: true })); });
  } else {
    await h.click({ timeout: 2000 }).catch(async () => { await h.evaluate(e => e.dispatchEvent(new MouseEvent('click', { bubbles: true }))); });
  }
  return 'ok';
}

(async () => {
  const browser = await chromium.launch();
  const report = {};
  const only = process.argv[3] ? process.argv[3].split(',') : null;
  for (const [key, S] of Object.entries(SCEN)) {
    if (only && !only.includes(key)) continue;
    const p = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const errors = [];
    p.on('pageerror', e => errors.push(e.message)); p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    await p.goto(BASE); await p.waitForFunction(() => window.__RP && window.__RPO && __RPO.on && __RPO.mlSteps, null, { timeout: 15000 });
    await S.prep(p); await p.waitForTimeout(500);
    const els = await listEls(p, S.roots);
    const rows = [];
    for (const el of els) {
      // fresh page for every element, so each one is judged on its own
      await p.goto(BASE); await p.waitForFunction(() => window.__RP && __RPO.on && __RPO.mlSteps, null, { timeout: 15000 });
      await S.prep(p); await p.waitForTimeout(400);
      const before = await p.evaluate(fp); const e0 = errors.length;
      const r = await interact(p, el);
      await p.waitForTimeout(900);
      const after = await p.evaluate(fp);
      const toast = await p.evaluate(() => { const t = document.querySelector('.toast.on'); return t ? t.innerText.trim().slice(0, 70) : ''; });
      rows.push({ ...el, r, changed: before !== after, toast, err: errors.slice(e0).join(' | ').slice(0, 120) });
    }
    report[key] = { title: S.title, rows };
    const dead = rows.filter(x => !x.changed && x.r === 'ok');
    console.log(`\n## ${S.title}: ${rows.length} elements, ${dead.length} without visible effect, errors: ${rows.filter(x => x.err).length}`);
    for (const x of dead) console.log(`   — [${x.tag}${x.type ? ':' + x.type : ''}${x.id ? ' #' + x.id : ''}] ${x.label}${x.pressed ? ' (pressed=' + x.pressed + ')' : ''}${x.toast ? ' · toast: ' + x.toast : ''}`);
    for (const x of rows.filter(x => x.err)) console.log(`   !! [${x.id || x.label}] ${x.err}`);
    for (const x of rows.filter(x => x.r !== 'ok')) console.log(`   ?? [${x.id || x.label}] ${x.r}`);
    await p.close();
  }
  require('fs').writeFileSync(require('os').tmpdir() + '/rp_audit.json', JSON.stringify(report, null, 1));
  await browser.close();
})();
