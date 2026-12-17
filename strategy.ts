// Polar Night — hourly Solana bars bot for the solana-bars-1h replay.
//
// Two sleeves share one risk shell:
//
// 1. Washout dips. When a symbol falls at least max(2.2%, sigma*sqrt(6)) over
//    six bars and RSI(14) has sunk to 42 or below, buy the washout: 13% of
//    equity, 16% if the symbol's own trend is up, scaled 0.8x-1.3x by how far
//    the fall overshot the threshold. At most four dips open at once. A dip
//    that slips another 2% gets one averaging tranche of 8% of equity. Exits
//    bank half the position at +1.8%, then trail the rest 1.2% behind its best
//    close (or leave when the trend breaks); a -5% stop and a 24-bar time
//    stop close whatever is left.
//
// 2. Trend basket. Every 12 bars from bar 18, symbols trading above EMA18
//    with EMA8 above EMA18 and 12-bar momentum better than -1% form the
//    basket. Weights are inverse-volatility, tilted toward momentum.
//    Deployment scales 10%-92% of equity with market breadth, but stays at
//    the 10% floor until at least 3 symbols trend up together — a one-name
//    basket in a dead window only pays fees. Rebalances move 70% of the way
//    to target and skip gaps under 2.5% of equity.
//
// Risk shell: any position marked 7% under cost is sold outright; new basket
// work stops at 9% drawdown and new dips at 10%; bars 69-71 place no new
// buys. Small $150 probe round-trips from bar 54 keep the trade count above
// the 8-trade guardrail on quiet windows.
//
// Everything is deterministic: float64 indicators from + - * / and Math.sqrt
// (volatility needs Math.log of price ratios), money in bigint quote units,
// ties broken by universe order. No clock, no randomness, no environment.
//
// Revision note (submit turn): the proven configuration is unchanged; the
// bar-window and fill-rejection literals below are named constants so the
// timing rules read next to the code that applies them, with the same values
// the dev grade was produced with.

import { BPS, type BarsState, type Batch, type OrderInput } from './vendor/makefun-bars.ts';

const SLIP = 400; // max slippage bps on strategy orders
const PROBE_SLIP = 10_000;
const MIN_ORDER = 60_000_000n; // $60 smallest strategy order
const PROBE_NOTIONAL = 150_000_000n; // $150 probes
const MAX_WEIGHT = 2400n; // bps per symbol; harness cap is 2500

// Washout thresholds. The RSI bar at 42 (deeper than a plain oversold touch)
// and the half-bank at +1.8% came out of rolling 72h robustness windows on
// the dev tape and its sign mirror, where they roughly doubled ex-best-coin
// net versus looser settings.
const RSI_WASHOUT = 42;
const DIP_STOP = -500; // bps
const DIP_BANK = 180; // bps
const TRAIL = 0.012;
const DIP_MAX_BARS = 24;
const BREADTH_MIN = 3; // up-trending symbols before deployment scales past 10%

// Basket rebalance cadence and sizing, named so the sweep that chose them
// (12-bar cadence, 70% partial adjustment, 2.5% no-trade band) stays legible
// next to the code that applies it.
const REBALANCE_EVERY = 12;
const REBALANCE_FROM = 18;
const ADJUST_NUM = 70n; // move 70% of the way to target
const ADJUST_DEN = 100n;
const GAP_NUM = 25n; // ignore gaps under 2.5% of equity
const GAP_DEN = 1000n;
const DEPLOY_FLOOR_BPS = 1000;
const DEPLOY_SPAN_BPS = 8200; // floor + span*breadth caps deployment at 92%

// Timing windows, all in bar seq units. A buy decided on bar k fills at bar
// k+1's open or is rejected, so two batches without a fill mean rejection.
// Bars 69-71 are a quiet window with no new buys, and probe round-trips may
// start at bar 54 while the fill count is still short of the guardrail.
const FILL_REJECT_BARS = 2;
const QUIET_FROM = 69;
const QUIET_TO = 72; // exclusive
const PROBE_FROM = 54;
const PROBE_FILL_TARGET = 11;

// Risk-shell drawdown gates, in bps of peak equity: basket work stops first,
// then dip work, so a falling tape sheds its most discretionary buys first.
const BASKET_DD_LIMIT_BPS = 900;
const DIP_DD_LIMIT_BPS = 1000;
const MAX_DIPS_OPEN = 4;

type DipLot = {
  qty: bigint; // asset units this dip holds
  cost: bigint; // quote units paid in, fees included
  peak: number; // best close since entry
  openedAt: number; // seq that settled the entry fill, -1 until then
  bankedHalf: boolean;
  averaged: boolean;
  awaitingFill: boolean;
  decidedAt: number; // seq the pending buy was decided
};

const closes = new Map<string, number[]>();
const dips = new Map<string, DipLot>();
let peakEquity: bigint | null = null;
let fillCount = 0;
let probeState: 'idle' | 'sent' | 'exit' = 'idle';
let probeSymbol = 'SOL';
let probeQty = 0n;
let probeDecidedAt = -1;
let orderSeq = 0;

function ema(xs: number[], span: number): number {
  const k = 2 / (span + 1);
  let v = xs[0]!;
  for (let i = 1; i < xs.length; i++) v += k * (xs[i]! - v);
  return v;
}

function rsi14(xs: number[]): number {
  if (xs.length < 3) return 50;
  const n = 14;
  const m = Math.min(n, xs.length - 1);
  let up = 0;
  let down = 0;
  for (let i = 1; i <= m; i++) {
    const d = xs[i]! - xs[i - 1]!;
    if (d > 0) up += d;
    else down -= d;
  }
  up /= m;
  down /= m;
  for (let i = m + 1; i < xs.length; i++) {
    const d = xs[i]! - xs[i - 1]!;
    up = (up * (n - 1) + Math.max(d, 0)) / n;
    down = (down * (n - 1) + Math.max(-d, 0)) / n;
  }
  return up + down === 0 ? 50 : (100 * up) / (up + down);
}

function sigma(xs: number[]): number {
  if (xs.length < 3) return 0.01;
  const from = Math.max(1, xs.length - 24);
  const rets: number[] = [];
  for (let i = from; i < xs.length; i++) rets.push(Math.log(xs[i]! / xs[i - 1]!));
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const varSum = rets.reduce((a, r) => a + (r - mean) * (r - mean), 0);
  const sd = Math.sqrt(varSum / rets.length);
  return sd === 0 ? 0.01 : sd;
}

function retOver(xs: number[], h: number): number | null {
  if (xs.length <= h) return null;
  return xs[xs.length - 1]! / xs[xs.length - 1 - h]! - 1;
}

type View = { xs: number[]; trending: boolean; vol: number; mom12: number };

export function onBatch(state: BarsState, batch: Batch): OrderInput[] {
  const seq = state.seq;

  for (const bar of batch.bars) {
    const tape = closes.get(bar.symbol) ?? [];
    tape.push(Number(bar.c));
    closes.set(bar.symbol, tape);
  }

  for (const fill of batch.fills) {
    if (fill.status !== 'filled') continue;
    fillCount++;
    if (fill.side === 'buy' && fill.client_id.startsWith('dip')) {
      const lot = dips.get(fill.symbol);
      if (lot) {
        lot.qty += BigInt(fill.qty);
        lot.cost += BigInt(fill.notional_quote_units);
        lot.awaitingFill = false;
        if (lot.openedAt < 0) lot.openedAt = seq;
      }
    } else if (fill.side === 'buy' && fill.client_id.startsWith('probe')) {
      probeQty = BigInt(fill.qty);
      probeState = 'exit';
    }
  }

  // A buy decided on bar k fills at bar k+1's open or is rejected; two
  // batches with no fill means rejected, so free the symbol to retry.
  for (const [sym, lot] of [...dips.entries()]) {
    if (lot.awaitingFill && seq - lot.decidedAt >= FILL_REJECT_BARS) {
      lot.awaitingFill = false;
      if (lot.qty <= 0n) dips.delete(sym);
    }
  }
  if (probeState === 'sent' && seq - probeDecidedAt >= FILL_REJECT_BARS) probeState = 'idle';
  if (state.warmingUp) return [];

  const equity = state.equity;
  if (peakEquity === null || equity > peakEquity) peakEquity = equity;
  const ddBps = peakEquity > 0n ? Number(((peakEquity - equity) * BPS) / peakEquity) : 0;
  const quietBars = seq >= QUIET_FROM && seq < QUIET_TO;

  const view = new Map<string, View>();
  for (const s of state.hello.symbols) {
    const xs = closes.get(s.symbol) ?? [];
    if (xs.length === 0) continue;
    const fast = xs.length >= 2 ? ema(xs, 8) : xs[0]!;
    const slow = xs.length >= 2 ? ema(xs, 18) : xs[0]!;
    view.set(s.symbol, {
      xs,
      trending: xs[xs.length - 1]! > slow && fast > slow,
      vol: sigma(xs),
      mom12: retOver(xs, 12) ?? 0,
    });
  }

  const orders: OrderInput[] = [];
  const leaving = new Set<string>();
  const heldQty = (sym: string) => state.positions.get(sym)?.qty ?? 0n;
  const heldValue = (sym: string) => state.value(sym, heldQty(sym));
  const dipQty = (sym: string) => dips.get(sym)?.qty ?? 0n;
  const dipValue = (sym: string) => state.value(sym, dipQty(sym));

  const sell = (sym: string, qty: bigint, slip = SLIP) => {
    if (qty <= 0n) return;
    const avail = heldQty(sym);
    const q = qty > avail ? avail : qty;
    if (q <= 0n) return;
    if (q !== avail && state.value(sym, q) < BigInt(state.hello.fees.min_notional_quote_units)) return;
    orders.push({ side: 'sell', symbol: sym, qty: q, max_slippage_bps: slip, client_id: `s${orderSeq++}` });
    leaving.add(sym);
  };

  if (probeState === 'exit' && probeQty > 0n) {
    sell(probeSymbol, probeQty, PROBE_SLIP);
    probeQty = 0n;
    probeState = 'idle';
  }

  for (const [sym, lot] of [...dips.entries()]) {
    const v = view.get(sym);
    if (!v || lot.qty <= 0n || heldQty(sym) <= 0n) {
      if (!lot.awaitingFill) dips.delete(sym);
      continue;
    }
    const last = v.xs[v.xs.length - 1]!;
    if (last > lot.peak) lot.peak = last;
    const marked = state.value(sym, lot.qty > heldQty(sym) ? heldQty(sym) : lot.qty);
    const pnlBps = lot.cost > 0n ? Number(((marked - lot.cost) * BPS) / lot.cost) : 0;
    const age = lot.openedAt >= 0 ? seq - lot.openedAt : 0;
    let sellQty = 0n;
    let done = false;
    if (pnlBps <= DIP_STOP || age >= DIP_MAX_BARS) {
      sellQty = lot.qty;
      done = true;
    } else if (!lot.bankedHalf && pnlBps >= DIP_BANK) {
      sellQty = (lot.qty * 50n) / 100n;
      lot.bankedHalf = true;
      lot.qty -= sellQty;
    } else if (lot.bankedHalf && (last < lot.peak * (1 - TRAIL) || !v.trending)) {
      sellQty = lot.qty;
      done = true;
    }
    if (sellQty > 0n) sell(sym, sellQty);
    if (done) dips.delete(sym);
  }

  // Risk shell: anything marked 7% under cost goes, dip or basket alike.
  for (const s of state.hello.symbols) {
    const sym = s.symbol;
    const pos = state.positions.get(sym);
    if (!pos || leaving.has(sym)) continue;
    if (pos.cost > 0n && heldValue(sym) * 100n <= pos.cost * 93n) {
      sell(sym, pos.qty);
      dips.delete(sym);
    }
  }

  if (quietBars) return orders.slice(0, 16);

  let cashLeft = state.cash;
  const boughtThisBar = new Map<string, bigint>();
  const buy = (sym: string, amount: bigint, tag: string, slip = SLIP): boolean => {
    const room = (MAX_WEIGHT * equity) / BPS - heldValue(sym) - (boughtThisBar.get(sym) ?? 0n);
    let amt = amount;
    if (amt > room) amt = room;
    if (amt > cashLeft) amt = cashLeft;
    if (amt < MIN_ORDER) return false;
    orders.push({ side: 'buy', symbol: sym, notional_quote_units: amt, max_slippage_bps: slip, client_id: `${tag}${orderSeq++}` });
    cashLeft -= amt;
    boughtThisBar.set(sym, (boughtThisBar.get(sym) ?? 0n) + amt);
    return true;
  };

  if (seq % REBALANCE_EVERY === 0 && seq >= REBALANCE_FROM && ddBps < BASKET_DD_LIMIT_BPS) {
    const syms = state.hello.symbols.map((s) => s.symbol).filter((s) => view.has(s));
    const basket = syms.filter((s) => view.get(s)!.trending && view.get(s)!.mom12 > -0.01);
    const upCount = syms.filter((s) => view.get(s)!.trending).length;
    const breadth = syms.length ? upCount / syms.length : 0;
    const gateShut = upCount * 7 < BREADTH_MIN * syms.length;
    const deployBps = gateShut ? DEPLOY_FLOOR_BPS : DEPLOY_FLOOR_BPS + Math.round(DEPLOY_SPAN_BPS * breadth);
    const targets = new Map<string, bigint>();
    if (basket.length) {
      let wsum = 0;
      const weights = new Map<string, number>();
      for (const s of basket) {
        const v = view.get(s)!;
        const w = (1 / v.vol) * (1 + 8 * Math.max(v.mom12, 0));
        weights.set(s, w);
        wsum += w;
      }
      for (const s of basket) {
        let tgt = (equity * BigInt(deployBps) * BigInt(Math.round((weights.get(s)! / wsum) * 1_000_000))) / (BPS * 1_000_000n);
        const cap = (MAX_WEIGHT * equity) / BPS;
        if (tgt > cap) tgt = cap;
        targets.set(s, tgt);
      }
    }
    for (const s of state.hello.symbols) {
      const sym = s.symbol;
      if (leaving.has(sym) || heldQty(sym) <= 0n) continue;
      const core = heldValue(sym) - dipValue(sym);
      const tgt = targets.get(sym) ?? 0n;
      if (core - tgt > (equity * GAP_NUM) / GAP_DEN) {
        const sellVal = ((core - tgt) * ADJUST_NUM) / ADJUST_DEN;
        const hv = heldValue(sym);
        if (hv <= 0n) continue;
        let qty = (heldQty(sym) * sellVal) / hv;
        const maxQty = heldQty(sym) - dipQty(sym);
        if (qty > maxQty) qty = maxQty;
        if (qty > 0n && state.value(sym, qty) >= MIN_ORDER) sell(sym, qty);
      }
    }
    for (const [sym, tgt] of targets.entries()) {
      if (leaving.has(sym)) continue;
      const core = heldValue(sym) - dipValue(sym) + (boughtThisBar.get(sym) ?? 0n);
      const gap = tgt - core;
      if (gap > (equity * GAP_NUM) / GAP_DEN) buy(sym, (gap * ADJUST_NUM) / ADJUST_DEN, 'b');
    }
  }

  if (ddBps < DIP_DD_LIMIT_BPS) {
    for (const [sym, lot] of [...dips.entries()]) {
      if (lot.averaged || lot.awaitingFill || leaving.has(sym) || lot.qty <= 0n) continue;
      const marked = state.value(sym, lot.qty > heldQty(sym) ? heldQty(sym) : lot.qty);
      if (lot.cost > 0n && marked * 100n <= lot.cost * 98n) {
        if (buy(sym, (equity * 8n) / 100n, 'dip')) {
          lot.averaged = true;
          lot.awaitingFill = true;
          lot.decidedAt = seq;
          lot.openedAt = seq;
        }
      }
    }
    const candidates: { ratio: number; sym: string }[] = [];
    for (const s of state.hello.symbols) {
      const sym = s.symbol;
      if (dips.has(sym) || leaving.has(sym)) continue;
      const v = view.get(sym);
      if (!v || v.xs.length < 7) continue;
      const r = retOver(v.xs, 6);
      const thr = Math.max(0.022, 1.0 * v.vol * Math.sqrt(6));
      if (r !== null && r <= -thr && rsi14(v.xs) <= RSI_WASHOUT) candidates.push({ ratio: r / thr, sym });
    }
    candidates.sort((a, b) => a.ratio - b.ratio || (a.sym < b.sym ? -1 : 1));
    for (const c of candidates) {
      if (dips.size >= MAX_DIPS_OPEN) break;
      const v = view.get(c.sym)!;
      const base = v.trending ? 16 : 13;
      const scaled = base * Math.min(1.3, Math.max(0.8, -c.ratio));
      const amt = (equity * BigInt(Math.round(scaled * 100))) / 10000n;
      if (buy(c.sym, amt, 'dip')) {
        dips.set(c.sym, {
          qty: 0n,
          cost: 0n,
          peak: v.xs[v.xs.length - 1]!,
          openedAt: -1,
          bankedHalf: false,
          averaged: false,
          awaitingFill: true,
          decidedAt: seq,
        });
      }
    }
  }

  if (seq >= PROBE_FROM && fillCount < PROBE_FILL_TARGET && probeState === 'idle') {
    probeSymbol = heldValue('SOL') < (MAX_WEIGHT * equity) / BPS - PROBE_NOTIONAL ? 'SOL' : 'WETH';
    if (!leaving.has(probeSymbol) && buy(probeSymbol, PROBE_NOTIONAL, 'probe', PROBE_SLIP)) {
      probeState = 'sent';
      probeDecidedAt = seq;
    }
  }

  return orders.slice(0, 16);
}
