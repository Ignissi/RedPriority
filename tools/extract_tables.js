// The engine’s data tables, pulled from the screen exactly as the browser sees them → app/engine/tables.json
// usage: node tools/extract_tables.js frontend/src/app.html app/engine/tables.json
// STATIONS — the demo goals’ saved words (kind of step + wording, no numbers); ML — the baked model bundle (tools/bake_ml.py);
// NEXT_SAVED — the demo’s next-goal words. Everything numeric is computed by the engine on both sides.
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const grab = (start, endMarker) => { const i = src.indexOf(start); if (i < 0) throw new Error('no ' + start); const j = src.indexOf(endMarker, i); return src.slice(i, j + endMarker.length); };
let code = '';
code += grab('const COMPANIES = {', '\n  };') + '\n';
code += grab('const PROP = [', '\n  ];') + '\n';
code += grab('const CLASS = {', '\n  };') + '\n';
code += grab('const CORPUS = `', '`;') + '\n';
code += grab('const STATIONS = {', '\n  };') + '\n';
code += grab('Object.assign(STATIONS.ceh, {', '\n  });') + '\n';
code += grab('STATIONS.polka = {', '\n  };') + '\n';
code += grab('const ML_BAKED = ', '/*/ml-baked*/;') + '\n';
code += grab('const OP_MAX = {', '};') + '\n';
code += grab('const OP_FIT = {', '};') + '\n';
code += grab('const STEP_FR = [', '];') + '\n';
code += 'module.exports = { COMPANIES, PROP, CLASS, CORPUS, STATIONS, ML: ML_BAKED, OP_MAX, OP_FIT, STEP_FR };';
const m = {}; new Function('module', code)(m);
const out = m.exports;
fs.writeFileSync(process.argv[3], JSON.stringify(out, null, 1));
console.log(Object.keys(out.STATIONS), Object.keys(out.STATIONS.ceh), out.CORPUS.trim().split('\n').length, Object.keys(out.ML));
