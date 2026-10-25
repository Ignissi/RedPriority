// Second audit: new inputs the experts may type — words the screen has never seen, odd sums, extreme deadlines, limits —
// and what the screen says in return: nonsense tokens, forbidden words, dates past the horizon, layout overflow, console errors.
const { chromium } = require('playwright');
const BASE = process.argv[2];
const BAD = /NaN|undefined|null\b|Infinity|\[object|(?<![−+]) -\d+ ₽|отказ|не подходит|% цели|процент[а-я]* цели/i;
const WHATS = ['Печки', 'Фура', 'Экскаватор', 'Пицца-печь для кафе', 'Витрина', 'Зерно и молоко', 'Аренда зала', 'Налоги за квартал', 'Гарантия на поставку', 'Станок б/у', 'Склад на окраине', 'Вторая точка в ТЦ', 'Ремонт крыши', 'CNC machine', '🙂', '', 'Очень длинное название цели на сорок', '12345', 'плита', 'Плита и фурнитура на сезон'];
const MONTHS = ['января', 'февраля', 'марта', 'апреля', 'мая', 'июня', 'июля', 'августа', 'сентября', 'октября', 'ноября', 'декабря'];

const checkText = (txt) => {
  const out = [];
  const m = txt.match(BAD); if (m) out.push('bad token: ' + m[0]);
  // a date is allowed only within the six-month horizon
  const now = new Date();
  for (const d of txt.matchAll(/(\d{1,2}) (января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)/g)) {
    let dt = new Date(now.getFullYear(), MONTHS.indexOf(d[2]), +d[1]);
    if (dt < now - 86400e3 * 3) dt = new Date(now.getFullYear() + 1, MONTHS.indexOf(d[2]), +d[1]);
    const days = (dt - now) / 86400e3;
    if (days > 186) out.push(`date past horizon: ${d[0]} (+${Math.round(days)}d)`);
  }
  return out;
};

(async () => {
  const browser = await chromium.launch();
  const p = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = []; p.on('pageerror', e => errors.push(e.message)); p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await p.goto(BASE); await p.waitForFunction(() => window.__RP && __RPO.on && __RP.CO.ml, null, { timeout: 15000 });
  const issues = [];
  let n = 0;
  const run = async (co, g, st, label) => {
    n++;
    const r = await p.evaluate(async ({ co, g, st }) => {
      const R = window.__RP; R.CO = R.COMPANIES[co];
      Object.assign(R.G, { type: 'equipment', what: 'x', amount: 3e6, deadline: 45, maxPay: null, noCol: false, noLease: false, why: null, client: true, stmt: false, over: {}, termM: null }, g);
      Object.assign(R.ST, { prio: 'balance', pin: null, gain: null, refused: false, xi: 0, op: null, chosen: null, done: new Set(), signed: false, intro: true, unlocked: 4 }, st);
      R.syncGoalForm();
      if (R.customWhat() && !R.GOAL_AI[R.goalKey()]) {   // own words: the screen waits for the language model — the test asks it the same way
        const ask = t => fetch('/api/ai/' + t, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ inn: { ceh: '7700000007', zerno: '772900000014', polka: '7703000011' }[co], type: R.G.type, what: R.G.what }) }).then(r => r.json());
        const [g, s] = await Promise.all([ask('goal'), ask('steps')]);
        if (g.state === 'ok') R.GOAL_AI[R.goalKey()] = { props: g.props, model: g.model, valid: g.valid !== false, fits: g.fits !== false, category: g.category || '', clarify: g.clarify || '' };
        if (s.state === 'ok') R.STATION_TXT[R.goalKey()] = { rows: s.rows, model: s.model };
      }
      const p1 = document.getElementById('p1').innerText;
      R.go(2); await new Promise(r => setTimeout(r, 120));
      const pl = R.lastPl;
      const p2 = document.getElementById('p2').innerText + '|' + document.getElementById('ctabar').innerText;
      let p3 = '', p4 = '';
      if (pl && pl.red) { R.go(3); p3 = document.getElementById('p3').innerText; R.go(4); p4 = document.getElementById('p4').innerText; }
      const W = innerWidth, over = [];
      document.querySelectorAll('.page.on *').forEach(e => { const b = e.getBoundingClientRect(); if (b.width > 0 && b.right > W + 1 && !e.closest('svg')) over.push(e.tagName + '.' + String(e.className).slice(0, 20)); });
      return { p1, p2, p3, p4, sw: document.documentElement.scrollWidth, over: over.slice(0, 3), red: pl && pl.red ? { key: pl.red.key, days: pl.red.days, P: pl.red.P, pay: pl.red.pay } : null, op: pl && pl.op, mode: pl && pl.mode, title: document.getElementById('p2Title').innerText };
    }, { co, g, st });
    const probs = [];
    for (const [k, t] of Object.entries({ p1: r.p1, p2: r.p2, p3: r.p3, p4: r.p4 })) for (const x of checkText(t)) probs.push(k + ': ' + x);
    if (r.sw > 1440) probs.push('scrollWidth ' + r.sw);
    if (r.over.length) probs.push('overflow ' + r.over.join(','));
    if (r.red && !(r.red.P > 0 && r.red.P <= 1 && r.red.days > 0)) probs.push('engine numbers ' + JSON.stringify(r.red));
    if (!r.red && !/Измените сумму|нет пути|уточните цель/i.test(r.p2)) probs.push('no red path and no honest message');
    if (g.what && !r.title.includes(g.what.slice(0, 15))) probs.push(`title does not carry the goal: «${r.title.slice(0, 60)}»`);
    if (probs.length) issues.push({ label, co, g, st, probs, op: r.op, mode: r.mode });
  };
  for (const co of ['ceh', 'zerno', 'polka'])
    for (const what of WHATS)
      for (const type of ['equipment', 'working', 'expand', 'tender', 'gap'])
        await run(co, { type, what, amount: 3e6, deadline: 45 }, {}, `word ${what}/${type}`);
  for (const co of ['ceh', 'zerno', 'polka'])
    for (const amount of [100000, 500000, 999999, 1500000, 2800001, 7400000, 19900000, 20000000, 35000000, 60000000, 500000000])
      for (const deadline of [1, 3, 14, 45, 120, 180, 181, 365])
        for (const type of ['equipment', 'working', 'gap'])
          await run(co, { type, what: 'Печки', amount, deadline }, {}, `sum ${amount}/${deadline}d/${type}`);
  for (const co of ['ceh', 'zerno', 'polka'])
    for (const maxPay of [1000, 10000, 45000, 90000, 300000])
      for (const lim of [{}, { noCol: true }, { noLease: true }, { noCol: true, noLease: true }])
        for (const who of [{ client: true }, { client: false }, { client: false, stmt: true }])
          for (const prio of ['balance', 'speed', 'cost', 'simple'])
            await run(co, { type: 'equipment', what: 'Печки', amount: 6e6, deadline: 30, maxPay, ...lim, ...who }, { prio }, `limits ${maxPay}/${JSON.stringify(lim)}/${JSON.stringify(who)}/${prio}`);
  console.log(`cases: ${n}, with issues: ${issues.length}, console errors: ${errors.length}`);
  const byProb = {};
  issues.forEach(i => i.probs.forEach(pr => { const k = pr.replace(/\d[\d ,.]*/g, '#'); (byProb[k] = byProb[k] || []).push(i.label); }));
  for (const [k, v] of Object.entries(byProb)) console.log(`\n${v.length} × ${k}\n   e.g. ${v.slice(0, 4).join(' · ')}`);
  errors.slice(0, 5).forEach(e => console.log('ERR', e.slice(0, 200)));
  require('fs').writeFileSync(require('os').tmpdir() + '/rp_inputs.json', JSON.stringify(issues, null, 1));
  await browser.close();
})();
