// Consistency audit of the three demo businesses: every combination of what a client can set on the screen gives ONE
// coherent answer, said the same way in every block. Three passes, each with the invariants of consistency_checks.js:
//   A · engine grid  — the full product of the risky dimensions, plan() only (company × tile × goal words × sum ×
//       deadline × payment cap × client/new/statement × a corrected goal property): the red move is allowed for this goal,
//       has a red verdict, parts add up to the goal, the cap holds, the client's pick is honoured…
//   B · screens      — a 3-wise covering array over all twelve controls (adds reason chip, limits, priority, forced move,
//       transfer card): pages «Маршрут», «Шаги», «Деньги» rendered and read — title, red station, its card, the goal-alive
//       block, review dates, sums, forbidden words, dates past the horizon;
//   C · click walks  — random sequences of real clicks and inputs (state carried between them), checked after every action;
//   D · metamorphic  — relaxing one constraint (no payment cap, a later date, no limits, a smaller sum, a bank client)
//       never turns a goal reached whole into a part.
// node tests/e2e/consistency.e2e.js [frontend/index.html] [--quick]
const { chromium } = require('playwright');
const path = require('path'), fs = require('fs');

const PAGE = 'file://' + path.resolve(process.argv[2] && !process.argv[2].startsWith('--') ? process.argv[2] : 'frontend/index.html');
const QUICK = process.argv.includes('--quick'), ONLY = (process.argv.find(a => a.startsWith('--only=')) || '--only=ABCD').slice(7);
const CHECKS = path.join(__dirname, 'consistency_checks.js');
const AI_ROWS = [
  { op: 'bottleneck', what: 'Второе рабочее место мастера', short: 'Второе место', why: 'Мастер не простаивает в часы пик.', fit: ['orders', 'speed'] },
  { op: 'rent', what: 'Аренда стола с выкупом', short: 'Аренда с выкупом', why: 'Стол работает сразу, выкуп — из выручки.', fit: ['new'] },
  { op: 'demand', what: 'Предзапись постоянных клиенток', short: 'Предзапись', why: 'Запись вперёд подтверждает спрос.', fit: ['orders'] },
];
const AI_PROPS = { form: 'asset', split: 'none', repeat: 'once', effect: 'rev', lag: '1', pledge: 'self' };
const OVER = [null, ['effect', 'keep'], ['effect', 'rev'], ['effect', 'save'], ['split', 'stages'], ['split', 'batches'], ['split', 'none'], ['repeat', 'cycle'],
  ['form', 'asset'], ['form', 'liq'], ['form', 'guar'], ['form', 'cash'], ['pledge', 'self'], ['pledge', 'none'], ['lag', '0'], ['lag', '3']];

// ---------------------------------------------------------------- a t-wise covering array (greedy, AETG-like)
function covering(sizes, t, seed = 7, cand = 60) {
  let s = seed; const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  const k = sizes.length, combos = [];
  const rec = (start, acc) => { if (acc.length === t) { combos.push(acc.slice()); return; } for (let i = start; i < k; i++) { acc.push(i); rec(i + 1, acc); acc.pop(); } };
  rec(0, []);
  const key = (c, row) => c.join(',') + ':' + c.map(i => row[i]).join(',');
  const need = new Set();
  for (const c of combos) { const tot = c.reduce((a, i) => a * sizes[i], 1); for (let n = 0; n < tot; n++) { let r = n; const row = []; for (const i of c) { row[i] = r % sizes[i]; r = Math.floor(r / sizes[i]); } need.add(key(c, row)); } }
  const rows = [];
  while (need.size) {
    let best = null, bestN = -1;
    const first = [...need][Math.floor(rnd() * Math.min(need.size, 50))];   // seed every candidate with one uncovered tuple
    for (let j = 0; j < cand; j++) {
      const row = sizes.map(n => Math.floor(rnd() * n));
      const [c, vals] = first.split(':'); c.split(',').forEach((i, q) => { row[+i] = +vals.split(',')[q]; });
      let n = 0; for (const cc of combos) if (need.has(key(cc, row))) n++;
      if (n > bestN) { bestN = n; best = row; }
    }
    for (const cc of combos) need.delete(key(cc, best));
    rows.push(best);
  }
  return rows;
}

// ---------------------------------------------------------------- set a state the way the screen's controls do
const SETUP = ({ AI_ROWS, AI_PROPS }) => {
  const R = window.__RP;
  for (const co of Object.keys(R.COMPANIES)) for (const t of ['equipment', 'working', 'expand', 'tender', 'gap']) {
    const k = co + '|' + t + '|маникюрный стол';
    R.STATION_TXT[k] = { rows: AI_ROWS, model: 'test' }; R.GOAL_AI[k] = { props: AI_PROPS, model: 'test' };
    // «Печки»: the model read the goal but named no steps (the same reading as the golden cases); other own words stay unread
    R.GOAL_AI[co + '|' + t + '|печки'] = { props: { form: 'asset', split: 'stages', repeat: 'once', effect: 'save', lag: '3', pledge: 'self' }, model: 'test' };
  }
  window.__SET = (c) => {
    R.CO = R.COMPANIES[c.co];
    const C = R.CO, chips = { equipment: ['orders', 'speed', 'new', 'replace'], working: ['season', 'bigorder', 'assort', 'bulk'], expand: ['queue', 'area', 'delivery', 'seats'],
                              tender: ['bid', 'adv', 'noadv', 'next'], gap: ['salary', 'tax', 'supplier', 'wait'] }[c.type];
    const client = c.who === 0, stmt = c.who === 2;
    Object.assign(R.G, { type: c.type, what: c.what === 0 ? C.whats[c.type][0] : c.what === 1 ? 'Печки' : 'Маникюрный стол', deadline: c.deadline, why: c.why ? chips[c.why - 1] : null,
      client, stmt, noCol: !!(c.lim & 1), noLease: !!(c.lim & 2), over: c.over ? { [c.over[0]]: c.over[1] } : {}, termM: null, touched: {} });
    R.syncGoalForm();   // applies the company's models, like the switch does
    const L = R.limitOf() || 1e6, cap = R.CAP();
    R.G.amount = Math.max(100000, Math.round([0.5 * L, L, 1.3 * L, 0.9 * cap, 1.2 * cap, 1.6 * cap, 3 * cap, 6 * cap][c.amt] / 1e5) * 1e5);
    R.G.maxPay = [null, 1, 60000, Math.round(0.02 * R.G.amount)][c.pay];
    if (c.A != null) R.G.amount = c.A;          // the metamorphic pass keeps the same rubles when it changes who the client is
    if ('MP' in c) R.G.maxPay = c.MP;
    Object.assign(R.ST, { prio: c.prio, pin: null, gain: null, refused: false, xi: 0, op: null, chosen: null, done: new Set(), signed: false, intro: true, unlocked: 4 });
  };
};
const ENGINE_RUN = (cases) => {
  const R = window.__RP, out = [];
  for (const c of cases) {
    try {
      window.__SET(c);
      const pl = R.plan();
      const v = window.__CHK_E(pl, '');
      if (v.length) out.push({ c, v, op: pl.op });
    } catch (e) { out.push({ c, v: [{ code: 'X', msg: e.message }] }); }
  }
  return out;
};

const groupPrint = (title, found) => {
  const by = {};
  for (const f of found) for (const x of f.v) { const k = x.code + ' ' + x.msg.replace(/\d[\d\s,.]*/g, '#').slice(0, 110); (by[k] = by[k] || []).push(f); }
  console.log(`\n${title}: ${found.length} состояний с нарушениями, ${Object.keys(by).length} видов`);
  Object.entries(by).sort((a, b) => b[1].length - a[1].length).forEach(([k, fs_]) => {
    const e = fs_[0];
    console.log(`  ${String(fs_.length).padStart(5)} × ${k}\n          напр.: ${JSON.stringify(e.c)} → ${e.v.find(x => (x.code + ' ' + x.msg.replace(/\d[\d\s,.]*/g, '#').slice(0, 110)) === k).msg}`);
  });
  return by;
};

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce' });
  const open = async () => {
    const p = await ctx.newPage(); p.__errors = [];
    p.on('pageerror', e => p.__errors.push(e.message));
    p.on('console', m => { if (m.type() === 'error' && !/file:\/\/\/health|Failed to load resource|ERR_FILE_NOT_FOUND|net::ERR/.test(m.text())) p.__errors.push(m.text()); });
    await p.goto(PAGE); await p.waitForFunction(() => window.__RP);
    await p.addScriptTag({ path: CHECKS });
    await p.evaluate(SETUP, { AI_ROWS, AI_PROPS });
    return p;
  };
  const report = {};
  const t0 = Date.now();

  // ---------------- A · engine grid
  const A = [];
  for (const co of ['ceh', 'zerno', 'polka']) for (const type of ['equipment', 'working', 'expand', 'tender', 'gap']) for (const what of [0, 1, 2])
    for (let amt = 0; amt < 8; amt++) for (const deadline of (QUICK ? [14, 60] : [7, 14, 30, 60, 120])) for (let pay = 0; pay < 4; pay++) for (const who of [0, 1, 2])
      for (const over of (QUICK ? OVER.slice(0, 5) : OVER)) A.push({ co, type, what, amt, deadline, pay, who, over, why: 0, lim: 0, prio: 'balance' });
  const pages = await Promise.all([0, 1, 2].map(open));
  if (!ONLY.includes('A')) A.length = 0;
  const chunks = [0, 1, 2].map(i => A.filter((_, j) => j % 3 === i));
  const resA = (await Promise.all(pages.map(async (p, i) => {
    const out = []; const ch = chunks[i];
    for (let j = 0; j < ch.length; j += 2000) out.push(...await p.evaluate(ENGINE_RUN, ch.slice(j, j + 2000)));
    return out;
  }))).flat();
  report.A = { cases: A.length, bad: resA.length, kinds: groupPrint(`A · движок: ${A.length} состояний`, resA) };
  console.log(`   (${Math.round((Date.now() - t0) / 1000)} с)`);

  // ---------------- D · metamorphic: relaxing one constraint never makes the answer worse (a whole goal stays whole)
  const D = [];
  if (ONLY.includes('D')) for (const co of ['ceh', 'zerno', 'polka']) for (const type of ['equipment', 'working', 'expand', 'tender', 'gap']) for (const what of [0, 1, 2])
    for (let amt = 0; amt < 8; amt++) for (const deadline of [7, 14, 30, 60]) for (let pay = 0; pay < 4; pay++) for (const who of [0, 1, 2]) for (const lim of [0, 3])
      for (const over of OVER.slice(0, 6)) D.push({ co, type, what, amt, deadline, pay, who, over, why: 0, lim, prio: 'balance' });
  const META = (cases) => {
    const R = window.__RP, out = [], whole = c => { window.__SET(c); const pl = R.plan(); return { full: !!pl.red && !pl.partial, op: pl.op, key: pl.red && pl.red.key, A: R.G.amount, MP: R.G.maxPay }; };
    for (const c of cases) {
      const a = whole(c); if (!a.full) continue;
      // one constraint relaxed, everything else in the same rubles: the sum and the payment cap stay absolute
      const rel = [['потолок платежа снят', { MP: null }], ['срок 180 дней', { deadline: 180 }], ['без ограничений', { lim: 0 }],
                   ['сумма меньше', { A: Math.max(100000, Math.round(0.8 * a.A / 1e5) * 1e5) }], ['клиент банка', { who: 0 }]];
      for (const [name, ch] of rel) {
        const c2 = { ...c, A: a.A, MP: a.MP, ...ch }; if (c2.A === a.A && c2.MP === a.MP && Object.keys(ch).every(k => k === 'A' || k === 'MP' || ch[k] === c[k])) continue;
        const b = whole(c2);
        if (!b.full) out.push({ c, v: [{ code: 'M1', msg: `${name}: было целиком (${a.op} ${a.key}), стало ${b.op} ${b.key || 'без пути'} частью` }] });
      }
    }
    return out;
  };
  const resD = (await Promise.all(pages.map(async (p, i) => {
    const out = [], ch = D.filter((_, j) => j % 3 === i);
    for (let j = 0; j < ch.length; j += 1500) out.push(...await p.evaluate(META, ch.slice(j, j + 1500)));
    return out;
  }))).flat();
  if (D.length) { report.D = { cases: D.length, bad: resD.length, kinds: groupPrint(`D · ослабили одно условие — ответ не хуже: ${D.length} состояний × 5 ослаблений`, resD) }; console.log(`   (${Math.round((Date.now() - t0) / 1000)} с)`); }

  // ---------------- B · screens on a 3-wise covering array
  const F = { co: ['ceh', 'zerno', 'polka'], type: ['equipment', 'working', 'expand', 'tender', 'gap'], what: [0, 1, 2], amt: [0, 1, 2, 3, 4, 5, 6, 7], deadline: [7, 14, 30, 60, 120],
    pay: [0, 1, 2, 3], why: [0, 1, 2, 3, 4], who: [0, 1, 2], lim: [0, 1, 2, 3], prio: ['balance', 'speed', 'cost', 'simple'], over: OVER, force: [0, 1, 2, 3] };
  const names = Object.keys(F), rowsB = ONLY.includes('B') ? covering(names.map(n => F[n].length), QUICK ? 2 : 3) : [];
  const B = rowsB.map(r => Object.fromEntries(names.map((n, i) => [n, F[n][r[i]]])));
  const resB = [];
  await Promise.all(pages.map(async (p, i) => {
    for (let j = i; j < B.length; j += 3) {
      const c = B[j], e0 = p.__errors.length;
      const v = await p.evaluate(async (c) => { try {
        const R = window.__RP; window.__SET(c);
        let pl = R.plan();
        if (c.force === 1 && pl.cands) { const alt = Object.keys(pl.cands).find(o => o !== pl.op); if (alt) R.ST.op = alt; }
        if (c.force >= 2 && pl.op === 'xfer' && pl.xs && pl.xs.length > c.force - 1) R.ST.xi = c.force - 1;
        const out = [];
        for (const pg of [2, 3, 4]) {
          R.go(pg); await new Promise(r => setTimeout(r, 30));
          window.__CHK().forEach(x => out.push({ ...x, code: 'p' + pg + ' ' + x.code }));
        }
        return out;
      } catch (e) { return [{ code: 'JS', msg: e.message + ' @ ' + String(e.stack).split('\n')[1] }]; } }, c);
      const errs = p.__errors.slice(e0).map(m => ({ code: 'JS', msg: m }));
      if (v.length || errs.length) resB.push({ c, v: v.concat(errs) });
    }
  }));
  report.B = { cases: B.length, bad: resB.length, kinds: groupPrint(`B · экраны: ${B.length} состояний (покрытие всех троек из ${names.length} настроек)`, resB) };
  console.log(`   (${Math.round((Date.now() - t0) / 1000)} с)`);

  // ---------------- C · random click walks
  const WALKS = !ONLY.includes('C') ? 0 : QUICK ? 6 : 45, STEPS = QUICK ? 15 : 30;
  const resC = [];
  const POOL = { gWhat: ['Станок ЧПУ', 'Печки', 'Маникюрный стол', 'Плита на сезон', 'Вторая точка', 'Зарплата', ''], gAmt: ['500 000', '1 500 000', '3 000 000', '8 000 000', '20 000 000', '60 000 000'],
    gDays: ['1', '7', '30', '90', '181', '365'], gMaxPay: ['', '0', '500', '20 000', '60 000', '300 000'], pWhat: ['Печки', 'Маникюрный стол', 'Грузовик'], pMaxPay: ['', '1', '40 000'] };
  await Promise.all(pages.map(async (p, i) => {
    let s = 1000 + i; const rnd = n => Math.floor(((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff) * n);
    for (let w = i; w < WALKS; w += 3) {
      await p.goto(PAGE); await p.waitForFunction(() => window.__RP); await p.addScriptTag({ path: CHECKS }); await p.evaluate(SETUP, { AI_ROWS, AI_PROPS });
      const trail = [];
      for (let k = 0; k < STEPS; k++) {
        const els = await p.$$eval('.page.on button, .page.on input, .page.on summary, #ctabar.on button, #pop button, #pop input, #pmenu.on button, nav button, #coSw button, .lensw button',
          es => es.filter(e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && !e.disabled && !e.closest('[hidden]') && getComputedStyle(e).visibility !== 'hidden'; })
                  .map((e, n) => { e.dataset.walk = String(n); return { n, tag: e.tagName, type: e.type || '', id: e.id, label: (e.innerText || e.value || e.getAttribute('aria-label') || '').trim().slice(0, 40) }; }));
        if (!els.length) break;
        const el = els[rnd(els.length)];
        const sel = `[data-walk="${el.n}"]`;
        try {
          if (el.tag === 'INPUT' && el.type === 'range') { await p.$eval(sel, (e, f) => { e.value = e.min * 1 + (e.max - e.min) * f; e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true })); }, rnd(100) / 100); }
          else if (el.tag === 'INPUT' && ['text', 'number', 'date', ''].includes(el.type) || (el.tag === 'INPUT' && el.type === 'search')) {
            const pool = POOL[el.id] || ['7', '30'];
            if (el.type === 'date') continue;
            await p.fill(sel, pool[rnd(pool.length)]); await p.$eval(sel, e => e.dispatchEvent(new Event('change', { bubbles: true })));
          } else await p.click(sel, { timeout: 1500 });
        } catch (e) { continue; }
        trail.push(`${el.id || el.tag}${el.label ? '«' + el.label + '»' : ''}`);
        await p.waitForTimeout(220);
        if (await p.$('#ov.on')) { await p.click('#ovClose').catch(() => {}); }
        const e0 = p.__errors.length;
        const v = await p.evaluate(() => { try { return window.__CHK(); } catch (e) { return [{ code: 'JSCHK', msg: e.message }]; } });
        const errs = p.__errors.slice(e0).map(m => ({ code: 'JS', msg: m }));
        if (v.length || errs.length) { resC.push({ c: { walk: w, trail: trail.slice(-6).join(' → ') }, v: v.concat(errs) }); break; }
      }
    }
  }));
  report.C = { walks: WALKS, steps: STEPS, bad: resC.length, kinds: groupPrint(`C · прогулки по кнопкам: ${WALKS} × до ${STEPS} действий`, resC) };
  console.log(`\nвсего ${Math.round((Date.now() - t0) / 1000)} с`);
  fs.writeFileSync(require('os').tmpdir() + '/rp_consistency.json', JSON.stringify({ A: resA.slice(0, 3000), B: resB, C: resC, D: resD.slice(0, 3000) }, null, 1));
  await browser.close();
  process.exit(resA.length + resB.length + resC.length + resD.length ? 1 : 0);
})().catch(e => { console.error(e); process.exit(2); });
