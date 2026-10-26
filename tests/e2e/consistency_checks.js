// Semantic invariants of the screen — not «does it render» but «does it tell the truth, the same truth everywhere».
// Injected into the page by tests/e2e/consistency.e2e.js; window.__CHK() returns the violations of the current screen.
(function () {
  'use strict';
  const MONTHS = ['января', 'февраля', 'марта', 'апреля', 'мая', 'июня', 'июля', 'августа', 'сентября', 'октября', 'ноября', 'декабря'];
  const mln = v => v >= 1e6 ? (Math.round(v / 1e5) / 10).toLocaleString('ru-RU') + ' млн ₽' : Math.round(v / 1e4) * 10 + ' тыс. ₽';
  const $ = id => document.getElementById(id);
  const tx = id => { const e = $(id); return e ? e.innerText : ''; };
  const BAD = /NaN|undefined|\bnull\b|Infinity|\[object|отказ|не подходит|\d{2} \d{3} тыс|% цели|процент[а-я]* цели|\+0 ₽|\+0 тыс|(?<![\d,])0 тыс\. ₽|(?<![−+]) -\d+ ₽/i;


  // the engine's answer is one coherent decision — checked on any plan, rendered or not
  window.__CHK_E = function (pl, text) {
    const R = window.__RP, v = [], G = R.G, A = G.amount;
    const add = (code, msg) => v.push({ code, msg: String(msg).slice(0, 220) });
    if (pl.pending) return v;   // the language model has not read the goal yet: no route is the honest answer
    const tr = R.TRACE, g = R.GP(), m = pl.red, row = tr.find(r => r.op === pl.op), xf = R.MODE === 'xfer', sp = R.MODE === 'split';
    text = text || '';
      if (pl.op) {
        if (!row) add('E1', `красный ход «${pl.op}» не в линии`);
        else if (!['pick', 'ppick'].includes(row.st)) add('E1', `красный ход «${pl.op}» с вердиктом «${row.st}» (${row.short})`);
        tr.forEach(r => { if (r.op !== pl.op && r.op !== 'watch' && ['pick', 'ppick'].includes(r.st)) add('E1b', `второй красный: ${r.op}`); });
        if (row && !!pl.partial !== (row.st === 'ppick')) add('E3', `partial=${!!pl.partial}, а вердикт «${row.st}»`);
        const w = tr.find(r => r.op === 'watch');
        if (w && pl.op !== 'direct' && w.st !== (pl.partial ? 'pick' : 'on')) add('E3w', `сопровождение «${w.st}» при partial=${!!pl.partial}`);
      }
      if (!m) { if (!/нет пути|Измените/i.test(text)) add('E2', 'нет красного пути и нет честного сообщения'); }
      else if (!(m.P > 0 && m.P <= 1) || !(m.days > 0) || !isFinite(m.days)) add('E2', `P=${m.P} days=${m.days}`);
      if ((pl.op === 'xfer') !== xf) add('E5', `ход ${pl.op}, режим ${R.MODE}`);
      if (['cycle', 'stage'].includes(pl.op) && !sp) add('E5', `ход ${pl.op} без частей`);
      // a red move must be one the goal allows
      if (pl.op === 'cycle' && !(g.repeat === 'cycle' && g.split === 'batches')) add('E10', `«По оборотам» при повторе ${g.repeat}, делимости ${g.split}`);
      if (pl.op === 'stage' && g.split !== 'stages' && !pl.fallback) add('E10', `«Очередями» при делимости «${g.split}» без пометки «этап 1 в лимит сегодня»`);
      if (pl.op === 'xfer' && g.effect === 'keep') add('E10', 'пересадка при эффекте «без сбоев»');
      if (R.ST.op && pl.cands && pl.cands[R.ST.op] && pl.op !== R.ST.op) add('E4', `клиент выбрал ${R.ST.op}, ведём ${pl.op}`);
      if (sp) {
        const S = R.SPLIT;
        if (Math.abs(S.covered + S.left - A) > 1) add('E7', `часть ${S.covered} + остаток ${S.left} ≠ цели ${A}`);
        if (!(S.now > 0) || S.now > A + 1) add('E7', `сегодня ${S.now}`);
        if (S.covered + 1 < S.now) add('E7', `за полгода ${S.covered} меньше, чем сегодня ${S.now}`);
        if (!!pl.partial !== (S.left > 0)) add('E7p', `partial=${!!pl.partial}, остаток ${S.left}`);
      }
      if (xf) {
        const X = R.XFER;
        if (!(X.a >= 1e5) || X.a > 0.6 * A + 1) add('E9', `шаг пересадки ${X.a} при цели ${A}`);
        if (!(X.pocket > 0)) add('E9', `из кармана ${X.pocket}`);
        if (!(X.up > 0 && X.lo <= X.up && X.up <= X.hi)) add('E9', `эффект ${X.lo}/${X.up}/${X.hi}`);
      }
      if (m && G.maxPay != null) {   // «платёж до» is the whole monthly payment — on every route, the transfer and the stages included
        const gp = g.form === 'liq' && g.effect === 'keep';
        if (!gp && m.pay > G.maxPay + 1) add('E6', `платёж ${Math.round(m.pay)} > потолка ${G.maxPay}`);
      }
      if (xf && (G.noLease || R.ST.refused) && m && m.loans.some(l => l.product === 'Лизинг')) add('E11', 'лизинг при «без лизинга»');
      if (xf && m && !!pl.partial === !!R.XFER.cross) add('E12', `карточка «${R.XFER.short}»: cross=${R.XFER.cross}, partial=${!!pl.partial}`);
      if (G.maxPay != null && G.maxPay < R.payFloor() - 1) add('E8', `потолок ${G.maxPay} ниже минимума ${R.payFloor()}`);
    return v;
  };

  window.__CHK = function () {
    const R = window.__RP, v = [];
    const add = (code, msg) => v.push({ code, msg: String(msg).slice(0, 220) });
    const pageEl = document.querySelector('.page.on');
    if (!pageEl) return v;
    const page = R.ST.page, G = R.G, A = G.amount;
    const cta = $('ctabar'), ctaOn = cta && cta.classList.contains('on');
    const text = pageEl.innerText + '\n' + (ctaOn ? cta.innerText : '');

    // ---- T: words and dates the client must never see
    const b = text.match(BAD); if (b) add('T1', `«${b[0]}» · …${text.slice(Math.max(0, b.index - 60), b.index + 40).replace(/\s+/g, ' ')}…`);
    const now = new Date();
    for (const d of text.matchAll(/(\d{1,2}) (января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)/g)) {
      if (d[0] === '1 сентября') continue;   // «Комплекты к 1 сентября» — a name, not a date of the route
      let dt = new Date(now.getFullYear(), MONTHS.indexOf(d[2]), +d[1]);
      if (dt < now - 86400e3 * 3) dt = new Date(now.getFullYear() + 1, MONTHS.indexOf(d[2]), +d[1]);
      if ((dt - now) / 86400e3 > 186) add('T2', `дата за горизонтом: ${d[0]}`);
    }
    if (page !== 2 && page !== 3 && page !== 4) return v;

    const pl = R.lastPl;
    if (page === 2) {
      if (!pl) { add('P0', 'нет плана'); return v; }
      window.__CHK_E(pl, text).forEach(x => v.push(x));
      const tr = R.TRACE, g = R.GP(), m = pl.red, xf = R.MODE === 'xfer', sp = R.MODE === 'split';
      // ---- R: every block says the same thing
      const redLi = document.querySelector('#engOps li.red');
      if (redLi && !$('engp').hidden && /не подходит|мимо|не про эту цель/i.test(redLi.innerText)) add('R1', `красная станция: «${redLi.innerText.replace(/\s+/g, ' ')}»`);
      const card = $('engMath');
      if (card && !$('engp').hidden && card.classList.contains('red') && /мимо|не про (неё|него)|не подходит/i.test(card.innerText)) add('R2', `карточка красного хода: «${card.innerText.replace(/\s+/g, ' ').slice(0, 160)}»`);
      const title = tx('p2Title');
      const want = { xfer: /пересадк/i, cycle: /оборот/i }[pl.op];
      if (want && !want.test(title)) add('R3', `ход ${pl.op}, заголовок «${title}»`);
      if (pl.op === 'stage' && !pl.fallback && !/очеред/i.test(title)) add('R3', `ход stage, заголовок «${title}»`);
      if (!sp && !xf && /пересадк|очеред|по оборотам|по частям/i.test(title)) add('R3', `ход ${pl.op}, заголовок «${title}»`);
      if (sp && R.SPLIT.left > 0) {
        const S = R.SPLIT, cond = tx('xCond');
        if (!cond.includes(mln(A - S.left)) || !cond.includes(mln(S.left))) add('R4', `«цель жива»: нет ${mln(A - S.left)} / ${mln(S.left)}`);
        if (/открыт сейчас/i.test(cond) && mln(A - S.left) !== mln(S.now)) add('R4', `«открыт сейчас ${mln(A - S.left)}», а сегодня ${mln(S.now)}`);
      }
      if (sp && !tx('p2Sub').includes(mln(R.SPLIT.now).split(' ')[0])) add('R4s', `подзаголовок без суммы «сегодня» ${mln(R.SPLIT.now)}`);
      const rev = [...text.matchAll(/(?:пересч[её]т[а-я]*|пересмотр[а-я]*)\s+(?:лимита\s+)?(\d{1,2} [а-я]{3})/g)].map(x => x[1]);   // «23 янв» = «23 января»
      if (new Set(rev).size > 1) add('R5', `разные даты пересчёта: ${[...new Set(rev)].join(', ')}`);
      if (m && !pl.partial) {   // the whole goal later than the client's date must be said
        const gd = xf ? R.XFER.totalDays : sp ? (R.SPLIT.kind === 'stage' ? R.SPLIT.d2 : R.SPLIT.done) : m.days;
        if (gd > G.deadline && !/Ваша дата|позже вашей даты/.test(text)) add('R9', `цель через ${gd} дн., дата клиента — ${G.deadline} дн., а экран молчит`);
      }
      // the map: after the intro every node is shown; the transfer's other platforms are the stations NOT chosen; one «limit after»
      if (!R.ST.intro || document.querySelectorAll('#stage .node.show').length) {
        const hid = [...document.querySelectorAll('#stage .node.fade')].filter(n => n.style.display !== 'none').map(n => n.dataset.id);
        if (hid.length && document.querySelectorAll('#stage .node.show').length) add('R10', `на карте скрыты узлы: ${hid.join(', ')}`);
      }
      if (xf) {
        const lab = id => { const n = document.querySelector(`#stage .node[data-id="${id}"]`); return n && n.style.display !== 'none' ? (n.querySelector('.n-label') || {}).textContent : null; };
        // each card has its own lane (1 → c1, 2 → x2, 3 → x3); the chosen card's lane is the one lit red, under its own name
        const lanes = ['c1', 'x2', 'x3'], want = lanes[R.XFER.list.indexOf(R.XFER)];
        if (lab(want) !== R.XFER.short) add('R11', `на дорожке выбранной карточки «${lab(want)}», а выбрана «${R.XFER.short}»`);
        lanes.forEach((id, i) => { const l = lab(id); if (R.XFER.list[i] && l !== R.XFER.list[i].short) add('R11', `дорожка ${i + 1} подписана «${l}», карточка ${i + 1} — «${R.XFER.list[i].short}»`); });
        const lit = [...document.querySelectorAll('#gRed .redseg:not(.prev)')].map(p => p.getAttribute('d'));
        if (R.lastPl && R.lastPl.red && R.edgeD && !lit.includes(R.edgeD('start-' + want))) add('R13', `красным не горит дорожка выбранной карточки (${want})`);
        const capW = mln(R.XFER.cap2).replace(' ₽', '');
        if (!$('xfer').hidden && !tx('xbV').includes(capW)) add('R12', `шкала лимита «${tx('xbV')}» без ${capW}`);
      }
      if (ctaOn && m) {
        const ct = tx('ctaT');
        if (xf && !/пересадк/i.test(ct)) add('R7', `ход xfer, кнопка «${ct}»`);
      }
    }
    if (page === 3 || page === 4) {   // the steps and the money belong to the route the screen computes for this goal now
      const ch = R.chosen(), cur = R.plan().red;
      if (ch && cur && ch.key !== cur.key) add('P1', `шаги/деньги от пути ${ch.key}, а для этой цели путь ${cur.key}`);
      if (!text.includes(String(G.what).slice(0, 12))) add('P2', `на странице нет цели «${G.what}»`);
    }
    if (page === 3) {
      const m = R.chosen();
      if (m) {
        const n = document.querySelectorAll('#slist > li').length;
        const want = m.steps.length;   // stage 2 behind a threshold is listed too, marked «порог»
        if (n && n !== want) add('S1', `шагов на экране ${n}, в пути ${want}`);
      }
    }
    if (page === 4) {
      const s = tx('bigSum').replace(/\D/g, ''), m = R.chosen();
      const want = R.MODE === 'split' && R.SPLIT ? R.SPLIT.now : A;
      if (m && s && Math.abs(+s - want) > 1 && Math.abs(+s - A) > 1) add('M1', `на экране ${s}, в маршруте ${want}`);
    }
    return v;
  };
})();
