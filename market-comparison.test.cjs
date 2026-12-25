const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ctx = {module:{}};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'assets/market-comparison.js'),'utf8'),ctx);
const {normalizeQuote,normalizeMap,describe,symbolOK}=ctx.module.exports;
const now = Date.parse('2026-01-05T15:31:00Z');
const map = {ticker:'ABC',spot:100,totalGex:8,updated:'2026-01-05T15:25:00Z',
  callWall:105,putWall:98,flip:101,truncated:true,strikes:[{k:105,g:1}]};
const quote = {symbol:'ABC',price:104.8,as_of:now/1000-45,provider:'Test'};
const g = normalizeMap(map,'ABC',now), q=normalizeQuote(quote,'ABC',now);
test('nearby price vs separately timed options map',()=>{
  assert.equal(g.partial,true);
  assert.match(describe(q,g),/call wall at \$105.00 \(\$0.20 above\)/);
  assert.equal(g.spot,100);
  assert.equal(normalizeQuote(quote,'ABC',now+46000).old,true);
});
test('older or missing data never substitutes for a current quote',()=>{
  assert.match(describe(null,g),/snapshot price of \$100.00/);
  assert.match(describe({...q,old:true},g),/flip at \$101.00/);
  assert.match(describe(q,normalizeMap(map,'ABC',now+86400000)),/snapshot/);
  assert.match(describe(q,null),/unavailable/);
});
test('bad data and different instruments are rejected',()=>{
  for(const x of [{price:NaN},{as_of:now/1000+1},{symbol:'XYZ'},{currency:'CAD'},
    {source_symbol:'GC=F'},{cross_validation:{status:'DISAGREE'}}])
    assert.equal(normalizeQuote({...quote,...x},'ABC',now),null);
  for(const x of [{ticker:'XYZ'},{proxy:true},{spot:0},{updated:'bad'},{strikes:[]}])
    assert.equal(normalizeMap({...map,...x},'ABC',now),null);
  for(const s of ['GC=F','RY.TO','TSX:RY','', 'A&B']) assert.equal(symbolOK(s),false);
});

test('gateway outage falls through, cached map stays separate, no credentials',async()=>{
  const calls=[], ui={};
  const fixed=Date.parse('2026-01-05T15:31:00Z');
  let offline=false;
  function field(k) {
    return ui[k] ??= {value:k==='asset'?'STOCK':'NVDA',getAttribute:()=>'false',addEventListener(){}};
  }
  const root={getElementById:field,querySelector:field};
  field('market-comparison').attachShadow=()=>root;
  field('details').open=true;
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'assets/market-comparison.js'),'utf8'),{
    Date:class extends Date { static now(){return fixed;} },
    document:{getElementById:field,addEventListener(){}},
    setInterval(){},setTimeout(){},clearTimeout(){},AbortSignal,
    fetch:async (u,opt)=>{
      calls.push([u,opt.credentials]);
      const s=u.split(/[=/]/).pop();
      if (offline && u.includes('stockanalysis')) return {ok:false};
      if (u.includes('/raw/')) return {ok:true,json:async()=>({symbol:s.split('.')[0],quote:{price:90,as_of:fixed/1000-600,provider:'fixture'}})};
      if (u.includes('workers.dev')) return {ok:false};
      return {ok:true,json:async()=>u.includes('runtime-config')?
        {apiBase:'https://stock-truth-data.test.workers.dev'}:
        u.includes('algoxflow')?{...map,ticker:s,updated:new Date(fixed-10000).toISOString()}:
        {data:{symbol:s,p:104.8,ts:fixed-5000}}};
    }
  });
  await field('details').ontoggle();
  assert.match(field('meaning').textContent,/call wall/);
  assert.match(field('source').textContent,/Stock Analysis/);
  assert.match(field('gamma').textContent,/partial/);
  await field('button').onclick();
  assert.equal(calls.filter(([x])=>x.includes('algoxflow')).length,1);
  assert.equal(calls.filter(([x])=>x.includes('workers.dev')).length,2);
  assert.ok(calls.every(([,c])=>c==='omit'));
  offline=true;
  await field('button').onclick();
  assert.match(field('source').textContent,/Saved Q-State/);
  assert.match(field('price').textContent,/older quote/);
  assert.match(field('meaning').textContent,/snapshot price/);
});

test('US sessions reject stale prices and earlier maps',()=>{
  const pre=Date.parse('2026-12-23T11:00Z');
  assert.equal(normalizeQuote({...quote,as_of:pre/1000-120},'ABC',pre).old,false);
  assert.equal(normalizeQuote({...quote,as_of:pre/1000-181},'ABC',pre).old,true);
  assert.equal(normalizeMap({...map,updated:'2026-12-23T10:58:00Z'},'ABC',pre).old,true);
});
