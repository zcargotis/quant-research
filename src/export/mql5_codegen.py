"""Generate a complete, compilable MQL5 Expert Advisor for any researched
combo — exact translations of the strategy math (see mql5_runtime.py for the
pandas-semantics indicator library), optional exact ML entry gate
(entry_model.mqh) and optional ATR risk block.

Entry point: build_ea_source(strategy_key, params, pair, tf, ...) -> str
Composites (mix_/flt_) are resolved into two signal legs plus a combiner.
"""
from __future__ import annotations

import zlib

import pandas as pd

try:
    from ..strategies.base import get_strategy
    from ..strategies.library import PEER_MAP, _PEER_ALIAS
    from ..strategies import composite as comp
    from .mql5_runtime import (EA_HEADER, INDICATOR_LIB, EA_ENGINE, RISK_INPUTS,
                               RISK_FUNCS, NO_RISK_FUNCS, ML_GATE, NO_ML_GATE)
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from strategies.base import get_strategy
    from strategies.library import PEER_MAP, _PEER_ALIAS
    from strategies import composite as comp
    from export.mql5_runtime import (EA_HEADER, INDICATOR_LIB, EA_ENGINE,
                                     RISK_INPUTS, RISK_FUNCS, NO_RISK_FUNCS,
                                     ML_GATE, NO_ML_GATE)


def _fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _inputs(prefix: str, params: dict, strat) -> tuple[str, dict]:
    """input declarations for numeric params; categoricals are baked in code."""
    kinds = {p.name: p.kind for p in strat.params}
    lines, names = [], {}
    for k, v in params.items():
        kind = kinds.get(k, "float" if isinstance(v, float) else "int")
        if kind == "categorical":
            names[k] = v          # baked
            continue
        nm = f"Inp{prefix}{k}"
        ctype = "double" if kind == "float" or isinstance(v, float) else "int"
        lines.append(f"input {ctype} {nm} = {_fmt(v)};   // {k}")
        names[k] = nm
    return "\n".join(lines), names


# ---------------------------------------------------------------------------
# per-strategy signal emitters
# emit(P, fn) -> MQL5 code defining `int <fn>()` returning -1/0/+1 for the
# last closed bar. P maps param name -> MQL5 input name or baked value.
# ---------------------------------------------------------------------------
def _pfe_tail(fn, body, le, lx, se, sx):
    return f"""
int {fn}() {{
{body}
   bool le[], lx[], se[], sx[];
   ArrayResize(le, g_n); ArrayResize(lx, g_n); ArrayResize(se, g_n); ArrayResize(sx, g_n);
   for(int i = 0; i < g_n; i++) {{
      le[i] = {le};
      lx[i] = {lx};
      se[i] = {se};
      sx[i] = {sx};
   }}
   double pos[];
   PositionsFromEntries(le, lx, se, sx, pos);
   return (int)pos[g_n-1];
}}"""


def em_ma_crossover(P, fn):
    ma = "EmaSpan" if P["ma_type"] == "ema" else "SMA_"
    return f"""
int {fn}() {{
   int f = MathMin({P['fast']}, {P['slow']}-1);
   double fa[], sl[];
   {ma}(g_close, f, fa); {ma}(g_close, {P['slow']}, sl);
   int i = g_n-1;
   return (!IsNan(fa[i]) && !IsNan(sl[i]) && fa[i] > sl[i]) ? 1 : -1;
}}"""


def em_rsi_reversal(P, fn):
    body = f"   double r[];\n   RSI_({P['n']}, r);"
    return _pfe_tail(fn, body, f"r[i] < {P['oversold']}", "r[i] > 50",
                     f"r[i] > {P['overbought']}", "r[i] < 50")


def em_macd(P, fn):
    return f"""
int {fn}() {{
   int f = MathMin({P['fast']}, {P['slow']}-1);
   double l[], s[], h[];
   MACD_(f, {P['slow']}, {P['signal']}, l, s, h);
   int i = g_n-1;
   return (!IsNan(l[i]) && !IsNan(s[i]) && l[i] > s[i]) ? 1 : -1;
}}"""


def em_bollinger(P, fn):
    body = f"   double mid[], up[], lo[], w[];\n   Bollinger_({P['n']}, {P['k']}, mid, up, lo, w);"
    return _pfe_tail(fn, body, "g_close[i] < lo[i]", "g_close[i] >= mid[i]",
                     "g_close[i] > up[i]", "g_close[i] <= mid[i]")


def em_donchian(P, fn):
    body = f"""   double up[], lo[], xu[], xl[];
   RollMax(g_high, {P['entry_n']}, up); RollMin(g_low, {P['entry_n']}, lo);
   RollMax(g_high, {P['exit_n']}, xu);  RollMin(g_low, {P['exit_n']}, xl);"""
    return _pfe_tail(fn, body,
                     "i > 0 && !IsNan(up[i-1]) && g_close[i] > up[i-1]",
                     "i > 0 && !IsNan(xl[i-1]) && g_close[i] < xl[i-1]",
                     "i > 0 && !IsNan(lo[i-1]) && g_close[i] < lo[i-1]",
                     "i > 0 && !IsNan(xu[i-1]) && g_close[i] > xu[i-1]")


def em_stochastic(P, fn):
    body = f"   double pk[], pd_[];\n   Stochastic_({P['k']}, {P['d']}, pk, pd_);"
    return _pfe_tail(
        fn, body,
        f"i > 0 && pk[i] > pd_[i] && pk[i-1] <= pd_[i-1] && pk[i] < {P['oversold']}+15",
        "pk[i] > 50",
        f"i > 0 && pk[i] < pd_[i] && pk[i-1] >= pd_[i-1] && pk[i] > {P['overbought']}-15",
        "pk[i] < 50")


def em_adx_trend(P, fn):
    return f"""
int {fn}() {{
   double adx[], pdi[], mdi[];
   ADX_({P['n']}, adx, pdi, mdi);
   int i = g_n-1;
   if(IsNan(adx[i]) || adx[i] <= {P['adx_thresh']}) return 0;
   if(pdi[i] > mdi[i]) return 1;
   if(mdi[i] > pdi[i]) return -1;
   return 0;
}}"""


def em_ichimoku(P, fn):
    return f"""
int {fn}() {{
   double ch[], cl[], bh[], bl[], sh[], sl2[];
   RollMax(g_high, {P['conv']}, ch); RollMin(g_low, {P['conv']}, cl);
   RollMax(g_high, {P['base']}, bh); RollMin(g_low, {P['base']}, bl);
   RollMax(g_high, {P['span_b']}, sh); RollMin(g_low, {P['span_b']}, sl2);
   int i = g_n-1, s = i-{P['base']};
   if(s < 0) return 0;
   double conv = (IsNan(ch[i]) || IsNan(cl[i])) ? NANV : (ch[i]+cl[i])/2.0;
   double base = (IsNan(bh[i]) || IsNan(bl[i])) ? NANV : (bh[i]+bl[i])/2.0;
   double cs = (IsNan(ch[s]) || IsNan(cl[s])) ? NANV : (ch[s]+cl[s])/2.0;
   double bs = (IsNan(bh[s]) || IsNan(bl[s])) ? NANV : (bh[s]+bl[s])/2.0;
   double sa = (IsNan(cs) || IsNan(bs)) ? NANV : (cs+bs)/2.0;
   double sb = (IsNan(sh[s]) || IsNan(sl2[s])) ? NANV : (sh[s]+sl2[s])/2.0;
   // pandas max/min skip NaN: cloud edge from whichever span exists
   double top = IsNan(sa) ? sb : (IsNan(sb) ? sa : MathMax(sa, sb));
   double bot = IsNan(sa) ? sb : (IsNan(sb) ? sa : MathMin(sa, sb));
   if(!IsNan(top) && !IsNan(conv) && !IsNan(base) && g_close[i] > top && conv > base) return 1;
   if(!IsNan(bot) && !IsNan(conv) && !IsNan(base) && g_close[i] < bot && conv < base) return -1;
   return 0;
}}"""


def em_zscore(P, fn):
    body = f"   double z[];\n   ZScore_({P['n']}, z);"
    return _pfe_tail(fn, body, f"z[i] < -{P['entry']}", "z[i] >= 0",
                     f"z[i] > {P['entry']}", "z[i] <= 0")


def em_supertrend(P, fn):
    return f"""
int {fn}() {{
   double dir[];
   SuperTrendDir_({P['n']}, {P['mult']}, dir);
   return (int)dir[g_n-1];
}}"""


def em_keltner(P, fn):
    body = f"   double mid[], up[], lo[];\n   Keltner_({P['n']}, {P['mult']}, mid, up, lo);"
    return _pfe_tail(fn, body, "g_close[i] > up[i]", "g_close[i] < mid[i]",
                     "g_close[i] < lo[i]", "g_close[i] > mid[i]")


def em_cci(P, fn):
    body = f"   double c[];\n   CCI_({P['n']}, c);"
    return _pfe_tail(fn, body, f"c[i] < -{P['thresh']}", "c[i] > 0",
                     f"c[i] > {P['thresh']}", "c[i] < 0")


def em_williams_r(P, fn):
    body = f"   double w[];\n   WilliamsR_({P['n']}, w);"
    return _pfe_tail(fn, body, f"w[i] < {P['oversold']}", "w[i] > -50",
                     f"w[i] > {P['overbought']}", "w[i] < -50")


def em_vortex(P, fn):
    return f"""
int {fn}() {{
   double vip[], vim[];
   Vortex_({P['n']}, vip, vim);
   int i = g_n-1;
   return (!IsNan(vip[i]) && !IsNan(vim[i]) && vip[i] > vim[i]) ? 1 : -1;
}}"""


def em_psar(P, fn):
    return f"""
int {fn}() {{
   double sar[];
   PSAR_({P['af_step']}, {P['af_max']}, sar);
   return g_close[g_n-1] > sar[g_n-1] ? 1 : -1;
}}"""


def em_tsmom(P, fn):
    return f"""
int {fn}() {{
   int i = g_n-1, n = {P['n']};
   if(i < n || g_close[i-n] == 0) return 0;
   double r = g_close[i]/g_close[i-n] - 1.0;
   if(r > {P['thresh']}) return 1;
   if(r < -{P['thresh']}) return -1;
   return 0;
}}"""


def em_ema_ribbon(P, fn):
    return f"""
int {fn}() {{
   int sn = {P['slow']};
   int mn = MathMin({P['mid']}, sn-1);
   int fnn = MathMin({P['fast']}, mn-1);
   double f[], m[], s[];
   EmaSpan(g_close, fnn, f); EmaSpan(g_close, mn, m); EmaSpan(g_close, sn, s);
   int i = g_n-1;
   if(IsNan(f[i]) || IsNan(m[i]) || IsNan(s[i])) return 0;
   if(f[i] > m[i] && m[i] > s[i]) return 1;
   if(f[i] < m[i] && m[i] < s[i]) return -1;
   return 0;
}}"""


def em_heikin_ashi(P, fn):
    return f"""
int {fn}() {{
   double o[], h[], l[], c[];
   ArrayCopy(o, g_open); ArrayCopy(h, g_high); ArrayCopy(l, g_low); ArrayCopy(c, g_close);
   if({P['smooth_n']} > 1) {{
      double so[], sh[], sl2[], sc[];
      EmaSpan(o, {P['smooth_n']}, so); EmaSpan(h, {P['smooth_n']}, sh);
      EmaSpan(l, {P['smooth_n']}, sl2); EmaSpan(c, {P['smooth_n']}, sc);
      ArrayCopy(o, so); ArrayCopy(h, sh); ArrayCopy(l, sl2); ArrayCopy(c, sc);
   }}
   double hac[], hao[];
   FillNan(hac, g_n); FillNan(hao, g_n);
   for(int i = 0; i < g_n; i++)
      if(!IsNan(o[i]) && !IsNan(h[i]) && !IsNan(l[i]) && !IsNan(c[i]))
         hac[i] = (o[i]+h[i]+l[i]+c[i])/4.0;
   // ha_open recursion == ewm(alpha=.5) of lagged ha_close
   for(int i = 1; i < g_n; i++) {{
      if(IsNan(hac[i-1])) continue;
      hao[i] = IsNan(hao[i-1]) ? hac[i-1] : 0.5*hao[i-1] + 0.5*hac[i-1];
   }}
   int k = {P['n_confirm']}, cur = 0;
   for(int i = 0; i < g_n; i++) {{
      int greens = 0, reds = 0;
      for(int j = i-k+1; j <= i; j++) {{
         if(j < 0) {{ greens = -99; break; }}
         bool grn = !IsNan(hac[j]) && !IsNan(hao[j]) && hac[j] > hao[j];
         if(grn) greens++; else reds++;
      }}
      if(greens == k) cur = 1;
      else if(reds == k) cur = -1;
   }}
   return cur;
}}"""


def em_liq_sweep(P, fn):
    return f"""
int {fn}() {{
   double pl[], ph[];
   RollMin(g_low, {P['n']}, pl); RollMax(g_high, {P['n']}, ph);
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   for(int i = 0; i < g_n; i++) {{
      lev[i] = i > 0 && !IsNan(pl[i-1]) && g_low[i] < pl[i-1] && g_close[i] > pl[i-1];
      sev[i] = i > 0 && !IsNan(ph[i-1]) && g_high[i] > ph[i-1] && g_close[i] < ph[i-1];
      ls[i] = g_low[i]; ss[i] = g_high[i];
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_engulfing(P, fn):
    trend = (P["mode"] == "trend")
    gate_l = "g_close[i] > et[i]" if trend else "g_close[i] < et[i]"
    gate_s = "g_close[i] < et[i]" if trend else "g_close[i] > et[i]"
    return f"""
int {fn}() {{
   double a[], et[];
   ATR_(14, a);
   EmaSpan(g_close, {P['trend_n']}, et);
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   for(int i = 0; i < g_n; i++) {{
      ls[i] = g_low[i]; ss[i] = g_high[i]; lev[i] = false; sev[i] = false;
      if(i < 1 || IsNan(a[i]) || IsNan(et[i])) continue;
      double body = MathAbs(g_close[i]-g_open[i]);
      bool bull = g_close[i] > g_open[i] && g_close[i-1] < g_open[i-1]
                  && g_close[i] >= g_open[i-1] && g_open[i] <= g_close[i-1]
                  && body > {P['min_body_atr']}*a[i];
      bool bear = g_close[i] < g_open[i] && g_close[i-1] > g_open[i-1]
                  && g_close[i] <= g_open[i-1] && g_open[i] >= g_close[i-1]
                  && body > {P['min_body_atr']}*a[i];
      lev[i] = bull && {gate_l};
      sev[i] = bear && {gate_s};
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_fvg(P, fn):
    return f"""
void {fn}_retest(const bool &formed[], const double &zhi[], const double &zlo[],
                 const bool bullish, const int max_age, bool &ev[], double &lvl[]) {{
   ArrayResize(ev, g_n); ArrayResize(lvl, g_n);
   double hi = NANV, lo = NANV; int born = -1;
   for(int i = 0; i < g_n; i++) {{
      ev[i] = false; lvl[i] = NANV;
      if(born >= 0 && i-born > max_age) born = -1;
      if(born >= 0 && i > born) {{
         if(bullish) {{
            if(g_low[i] <= hi && g_close[i] >= lo) {{ ev[i] = true; lvl[i] = lo; born = -1; }}
            else if(g_close[i] < lo) born = -1;
         }} else {{
            if(g_high[i] >= lo && g_close[i] <= hi) {{ ev[i] = true; lvl[i] = hi; born = -1; }}
            else if(g_close[i] > hi) born = -1;
         }}
      }}
      if(formed[i]) {{ hi = zhi[i]; lo = zlo[i]; born = i; }}
   }}
}}

int {fn}() {{
   double a[]; ATR_(14, a);
   bool bf[], sf[]; double bhi[], blo[], shi[], slo[];
   ArrayResize(bf, g_n); ArrayResize(sf, g_n);
   ArrayResize(bhi, g_n); ArrayResize(blo, g_n); ArrayResize(shi, g_n); ArrayResize(slo, g_n);
   for(int i = 0; i < g_n; i++) {{
      bf[i] = false; sf[i] = false;
      bhi[i] = g_low[i]; blo[i] = (i >= 2) ? g_high[i-2] : NANV;
      shi[i] = g_high[i]; slo[i] = (i >= 2) ? g_low[i-2] : NANV;
      if(i < 2 || IsNan(a[i])) continue;
      bf[i] = (g_low[i]-g_high[i-2]) > {P['min_gap_atr']}*a[i];
      sf[i] = (g_low[i-2]-g_high[i]) > {P['min_gap_atr']}*a[i];
   }}
   bool lev[], sev[]; double ls[], ss[];
   {fn}_retest(bf, bhi, blo, true,  {P['max_age']}, lev, ls);
   {fn}_retest(sf, slo, shi, false, {P['max_age']}, sev, ss);
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_order_block(P, fn):
    return f"""
int {fn}() {{
   double a[]; ATR_(14, a);
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   int bc = -1, bborn = -1, sc = -1, sborn = -1;
   double bconf = NANV, bhi = NANV, blo = NANV, sconf = NANV, shi = NANV, slo = NANV;
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      if(bborn >= 0 && i-bborn > {P['max_age']}) bborn = -1;
      if(bborn >= 0 && i > bborn) {{
         if(g_low[i] <= bhi && g_close[i] >= blo) {{ lev[i] = true; ls[i] = blo; bborn = -1; }}
         else if(g_close[i] < blo) bborn = -1;
      }} else if(bc >= 0) {{
         if(i-bc > {P['disp_win']}) bc = -1;
         else if(!IsNan(bconf) && g_close[i] > bconf) {{ bhi = g_high[bc]; blo = g_low[bc]; bborn = i; bc = -1; }}
      }}
      if(sborn >= 0 && i-sborn > {P['max_age']}) sborn = -1;
      if(sborn >= 0 && i > sborn) {{
         if(g_high[i] >= slo && g_close[i] <= shi) {{ sev[i] = true; ss[i] = shi; sborn = -1; }}
         else if(g_close[i] > shi) sborn = -1;
      }} else if(sc >= 0) {{
         if(i-sc > {P['disp_win']}) sc = -1;
         else if(!IsNan(sconf) && g_close[i] < sconf) {{ shi = g_high[sc]; slo = g_low[sc]; sborn = i; sc = -1; }}
      }}
      if(g_close[i] < g_open[i])      {{ bc = i; bconf = IsNan(a[i]) ? NANV : g_high[i] + {P['disp_mult']}*a[i]; }}
      else if(g_close[i] > g_open[i]) {{ sc = i; sconf = IsNan(a[i]) ? NANV : g_low[i]  - {P['disp_mult']}*a[i]; }}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_pivot_sr(P, fn, tf="1h"):
    weekly = (tf == "1d")
    per = ("(DayId(g_time[i])+4)/7" if weekly else "DayId(g_time[i])")
    lvl_up = "2.0*pp - pl" if P["levels"] == "pivot" else "ph"
    lvl_dn = "2.0*pp - ph" if P["levels"] == "pivot" else "pl"
    if P["mode"] == "fade":
        ev = """lev[i] = !IsNan(dn) && g_low[i] <= dn && g_close[i] >= dn;
      sev[i] = !IsNan(up) && g_high[i] >= up && g_close[i] <= up;
      ls[i] = g_low[i]; ss[i] = g_high[i];"""
    else:
        ev = """lev[i] = !IsNan(up) && !IsNan(up_prev) && g_close[i] > up && (i > 0 && g_close[i-1] <= up_prev);
      sev[i] = !IsNan(dn) && !IsNan(dn_prev) && g_close[i] < dn && (i > 0 && g_close[i-1] >= dn_prev);
      ls[i] = up; ss[i] = dn;"""
    return f"""
int {fn}() {{
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   long curPer = -1;
   double curH = NANV, curL = NANV, curC = NANV;   // running current period
   double ph = NANV, pl = NANV, pc = NANV;         // previous completed period
   double up_prev = NANV, dn_prev = NANV;
   for(int i = 0; i < g_n; i++) {{
      long per = {per};
      if(per != curPer) {{
         ph = curH; pl = curL; pc = curC;
         curPer = per; curH = g_high[i]; curL = g_low[i];
      }} else {{
         curH = MathMax(curH, g_high[i]); curL = MathMin(curL, g_low[i]);
      }}
      curC = g_close[i];
      double pp = (IsNan(ph) || IsNan(pl) || IsNan(pc)) ? NANV : (ph+pl+pc)/3.0;
      double up = IsNan(pp) ? NANV : {lvl_up};
      double dn = IsNan(pp) ? NANV : {lvl_dn};
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      {ev}
      up_prev = up; dn_prev = dn;
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_swing_sr(P, fn):
    bounce = (P["mode"] == "bounce")
    if bounce:
        ev = """if(!IsNan(sup) && g_low[i] <= sup+tol && g_close[i] >= sup) { lev[i] = true; ls[i] = g_low[i]; }
      if(!IsNan(res) && g_high[i] >= res-tol && g_close[i] <= res) { sev[i] = true; ss[i] = g_high[i]; }"""
    else:
        ev = """if(!IsNan(res)) {
         bool now = g_close[i] > res+tol;
         if(now && !above_res) { lev[i] = true; ls[i] = res; }
         above_res = now;
      }
      if(!IsNan(sup)) {
         bool now2 = g_close[i] < sup-tol;
         if(now2 && !below_sup) { sev[i] = true; ss[i] = sup; }
         below_sup = now2;
      }"""
    return f"""
int {fn}() {{
   double a[]; ATR_(14, a);
   int k = {P['k']};
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   double res = NANV, sup = NANV;
   bool above_res = false, below_sup = false;
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      int j = i-k;
      if(j >= k) {{   // swing needs a full window each side
         bool sh = true, sl = true;
         for(int q = j-k; q <= j+k; q++) {{
            if(g_high[q] > g_high[j]) sh = false;
            if(g_low[q]  < g_low[j])  sl = false;
         }}
         if(sh) {{ res = g_high[j]; above_res = false; }}
         if(sl) {{ sup = g_low[j];  below_sup = false; }}
      }}
      double tol = IsNan(a[i]) ? 0.0 : {P['tol_atr']}*a[i];
      {ev}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_round_sr(P, fn):
    return f"""
int {fn}() {{
   double a[]; ATR_(14, a);
   double tmp[];
   ArrayCopy(tmp, g_close);
   ArraySort(tmp);
   double px = tmp[g_n/2];                       // median close of the window
   double base = MathPow(10.0, MathFloor(MathLog10(px))-3.0);
   double grid = {P['g']}*base;
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   for(int i = 0; i < g_n; i++) {{
      double sup = MathFloor(g_close[i]/grid)*grid;
      double res = MathCeil(g_close[i]/grid)*grid;
      double tol = IsNan(a[i]) ? NANV : {P['tol_atr']}*a[i];
      lev[i] = !IsNan(tol) && g_low[i] <= sup+tol && g_close[i] > sup;
      sev[i] = !IsNan(tol) && g_high[i] >= res-tol && g_close[i] < res;
      ls[i] = g_low[i]; ss[i] = g_high[i];
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_orb(P, fn):
    return f"""
int {fn}() {{
   double a[]; ATR_(14, a);
   bool le[], lx[], se[], sx[];
   ArrayResize(le, g_n); ArrayResize(lx, g_n); ArrayResize(se, g_n); ArrayResize(sx, g_n);
   long day = -1; int barn = 0;
   double orh = NANV, orl = NANV, orh_prev = NANV, orl_prev = NANV;
   int k = {P['or_bars']};
   for(int i = 0; i < g_n; i++) {{
      long d = DayId(g_time[i]);
      bool nd = (d != day);
      if(nd) {{ day = d; barn = 0; orh = NANV; orl = NANV; }} else barn++;
      if(barn < k) {{
         orh = IsNan(orh) ? g_high[i] : MathMax(orh, g_high[i]);
         orl = IsNan(orl) ? g_low[i]  : MathMin(orl, g_low[i]);
      }}
      double buf = IsNan(a[i]) ? 0.0 : {P['buf_atr']}*a[i];
      double up = IsNan(orh) ? NANV : orh+buf, dn = IsNan(orl) ? NANV : orl-buf;
      bool ok = barn >= k;
      le[i] = ok && !IsNan(up) && g_close[i] > up && i > 0 && !IsNan(orh_prev) && g_close[i-1] <= orh_prev;
      se[i] = ok && !IsNan(dn) && g_close[i] < dn && i > 0 && !IsNan(orl_prev) && g_close[i-1] >= orl_prev;
      lx[i] = nd; sx[i] = nd;
      orh_prev = up; orl_prev = dn;
   }}
   double pos[];
   PositionsFromEntries(le, lx, se, sx, pos);
   return (int)pos[g_n-1];
}}"""


def em_vwap(P, fn):
    fade = (P["mode"] == "fade")
    if fade:
        rules = """le[i] = !IsNan(dev) && !IsNan(band) && dev < -band;
      lx[i] = !IsNan(dev) && dev >= 0;
      se[i] = !IsNan(dev) && !IsNan(band) && dev > band;
      sx[i] = !IsNan(dev) && dev <= 0;"""
    else:
        rules = """le[i] = !IsNan(dev) && !IsNan(band) && dev > band;
      lx[i] = !IsNan(dev) && dev < 0;
      se[i] = !IsNan(dev) && !IsNan(band) && dev < -band;
      sx[i] = !IsNan(dev) && dev > 0;"""
    return f"""
int {fn}() {{
   double a[]; ATR_({P['atr_n']}, a);
   bool le[], lx[], se[], sx[];
   ArrayResize(le, g_n); ArrayResize(lx, g_n); ArrayResize(se, g_n); ArrayResize(sx, g_n);
   long day = -1; double pv = 0, cv = 0;
   for(int i = 0; i < g_n; i++) {{
      long d = DayId(g_time[i]);
      if(d != day) {{ day = d; pv = 0; cv = 0; }}
      double tp = (g_high[i]+g_low[i]+g_close[i])/3.0;
      double vol = MathMax(g_vol[i], 0.0);
      pv += tp*vol; cv += vol;
      double vwap = cv > 0 ? pv/cv : NANV;
      double dev = IsNan(vwap) ? NANV : g_close[i]-vwap;
      double band = IsNan(a[i]) ? NANV : {P['k_atr']}*a[i];
      {rules}
   }}
   double pos[];
   PositionsFromEntries(le, lx, se, sx, pos);
   return (int)pos[g_n-1];
}}"""


def em_squeeze(P, fn):
    return f"""
int {fn}() {{
   double bmid[], bup[], blo[], bw[], kmid[], kup[], klo[];
   Bollinger_({P['n']}, {P['bb_k']}, bmid, bup, blo, bw);
   Keltner_({P['n']}, {P['kc_k']}, kmid, kup, klo);
   bool le[], lx[], se[], sx[];
   ArrayResize(le, g_n); ArrayResize(lx, g_n); ArrayResize(se, g_n); ArrayResize(sx, g_n);
   int run = 0, m = {P['mom_n']}, minsq = {P['min_sq']};
   int run_prev = 0; bool sq_prev = false;
   for(int i = 0; i < g_n; i++) {{
      bool sq = !IsNan(bup[i]) && !IsNan(kup[i]) && bup[i] < kup[i]
                && !IsNan(blo[i]) && !IsNan(klo[i]) && blo[i] > klo[i];
      run = sq ? run+1 : 0;
      bool fired = !sq && sq_prev && run_prev >= minsq;
      double mom = (i >= m) ? g_close[i]-g_close[i-m] : NANV;
      le[i] = fired && !IsNan(mom) && mom > 0;
      se[i] = fired && !IsNan(mom) && mom < 0;
      lx[i] = !IsNan(mom) && mom < 0;
      sx[i] = !IsNan(mom) && mom > 0;
      sq_prev = sq; run_prev = run;
   }}
   double pos[];
   PositionsFromEntries(le, lx, se, sx, pos);
   return (int)pos[g_n-1];
}}"""


def em_corr_confirm(P, fn, pair="EURUSD"):
    peers = PEER_MAP.get(_PEER_ALIAS.get(pair, pair), [])
    syms = ", ".join(f'"{s}"' for s, _ in peers)
    signs = ", ".join(str(sg) for _, sg in peers)
    confirm = (P["mode"] == "confirm")
    if confirm:
        rules = """le[i] = zt[i] > ze && zb[i] > ze;
      se[i] = zt[i] < -ze && zb[i] < -ze;
      lx[i] = MathMin(zt[i], zb[i]) < zx;
      sx[i] = MathMax(zt[i], zb[i]) > -zx;"""
    else:
        rules = """double gap = zb[i]-zt[i];
      le[i] = gap > ze && zb[i] > 0;
      se[i] = gap < -ze && zb[i] < 0;
      lx[i] = gap < zx;
      sx[i] = gap > -zx;"""
    return f"""
// peers for {pair}: hand-picked, weighted by realized rolling correlation
string {fn}_peers[] = {{{syms}}};
int    {fn}_signs[] = {{{signs}}};

void {fn}_zroll(const double &s[], const int n, double &out[]) {{
   double m[], sd[];
   RollMean(s, n, m); RollStd(s, n, sd);
   FillNan(out, g_n);
   for(int i = 0; i < g_n; i++)
      if(!IsNan(m[i]) && !IsNan(sd[i]) && sd[i] != 0 && !IsNan(s[i])) out[i] = (s[i]-m[i])/sd[i];
}}

void {fn}_rollcorr(const double &x[], const double &y[], const int n, double &out[]) {{
   FillNan(out, g_n);
   for(int i = n-1; i < g_n; i++) {{
      double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0; int m = 0;
      for(int j = i-n+1; j <= i; j++) {{
         if(IsNan(x[j]) || IsNan(y[j])) continue;
         sx += x[j]; sy += y[j]; sxx += x[j]*x[j]; syy += y[j]*y[j]; sxy += x[j]*y[j]; m++;
      }}
      if(m < n) continue;   // pandas: full window required
      double vx = sxx - sx*sx/m, vy = syy - sy*sy/m;
      if(vx <= 0 || vy <= 0) continue;
      out[i] = (sxy - sx*sy/m)/MathSqrt(vx*vy);
   }}
}}

int {fn}() {{
   int n = {P['corr_n']}, m = {P['mom_n']};
   double ze = {P['z_enter']};
   double zx = MathMin({P['z_exit']}, 0.8*ze);
   double tgt1[], tgtm[], zt[];
   PctChange(g_close, 1, tgt1);
   PctChange(g_close, m, tgtm);
   {fn}_zroll(tgtm, n, zt);
   double num[], den[];
   ArrayResize(num, g_n); ArrayResize(den, g_n);
   ArrayInitialize(num, 0.0); ArrayInitialize(den, 0.0);
   int npeers = ArraySize({fn}_peers);
   for(int pI = 0; pI < npeers; pI++) {{
      string sym = {fn}_peers[pI] + InpPeerSuffix;
      double pc[]; FillNan(pc, g_n);
      bool any = false;
      for(int i = 0; i < g_n; i++) {{
         int sh = iBarShift(sym, _Period, g_time[i], false);   // as-of lookup = reindex+ffill
         if(sh < 0) continue;
         double v = iClose(sym, _Period, sh);
         if(v > 0) {{ pc[i] = v; any = true; }}
      }}
      if(!any) continue;
      double pr1[], prm[], zp[], w[];
      PctChange(pc, 1, pr1);
      PctChange(pc, m, prm);
      {fn}_zroll(prm, n, zp);
      {fn}_rollcorr(tgt1, pr1, n, w);
      int sg = {fn}_signs[pI];
      for(int i = 0; i < g_n; i++) {{
         double wi = IsNan(w[i]) ? 0.0 : w[i]*sg;
         if(wi < {P['min_corr']}) wi = 0.0;
         double zpi = IsNan(zp[i]) ? 0.0 : zp[i]*sg;
         num[i] += wi*zpi;
         den[i] += wi;
      }}
   }}
   double basket[], zb[];
   FillNan(basket, g_n);
   for(int i = 0; i < g_n; i++) if(den[i] > 0) basket[i] = num[i]/den[i];
   {fn}_zroll(basket, n, zb);
   bool le[], lx[], se[], sx[];
   ArrayResize(le, g_n); ArrayResize(lx, g_n); ArrayResize(se, g_n); ArrayResize(sx, g_n);
   for(int i = 0; i < g_n; i++) {{
      double zti = IsNan(zt[i]) ? 0.0 : zt[i];
      double zbi = IsNan(zb[i]) ? 0.0 : zb[i];
      zt[i] = zti; zb[i] = zbi;
      {rules}
   }}
   double pos[];
   PositionsFromEntries(le, lx, se, sx, pos);
   return (int)pos[g_n-1];
}}"""


def em_f_adx(P, fn):
    return f"""
int {fn}() {{
   double adx[], pdi[], mdi[];
   ADX_({P['n']}, adx, pdi, mdi);
   int i = g_n-1;
   return (!IsNan(adx[i]) && adx[i] > {P['thr']}) ? 1 : 0;
}}"""


def em_f_trend(P, fn):
    return f"""
int {fn}() {{
   double e[];
   EmaSpan(g_close, {P['n']}, e);
   int i = g_n-1;
   return (!IsNan(e[i]) && g_close[i] > e[i]) ? 1 : -1;
}}"""


def em_f_volq(P, fn):
    return f"""
int {fn}() {{
   double a[], atrp[];
   ATR_(14, a);
   FillNan(atrp, g_n);
   for(int i = 0; i < g_n; i++) if(!IsNan(a[i]) && g_close[i] != 0) atrp[i] = a[i]/g_close[i];
   int i = g_n-1, W = 250;
   int lo2 = (int)MathMax(0, i-W+1), cnt = 0, leq = 0;
   for(int j = lo2; j <= i; j++) {{
      if(IsNan(atrp[j])) continue;
      cnt++;
      if(atrp[j] <= atrp[i]) leq++;
   }}
   if(cnt < 50 || IsNan(atrp[i])) return 0;
   double rank = (double)leq/cnt;
   return (rank >= {P['q_lo']} && rank <= {P['q_hi']}) ? 1 : 0;
}}"""


EMITTERS = {
    "ma_crossover": em_ma_crossover, "rsi_reversal": em_rsi_reversal,
    "macd": em_macd, "bollinger": em_bollinger, "donchian": em_donchian,
    "stochastic": em_stochastic, "adx_trend": em_adx_trend,
    "ichimoku": em_ichimoku, "zscore": em_zscore, "supertrend": em_supertrend,
    "keltner": em_keltner, "cci": em_cci, "williams_r": em_williams_r,
    "vortex": em_vortex, "psar": em_psar, "tsmom": em_tsmom,
    "ema_ribbon": em_ema_ribbon, "heikin_ashi": em_heikin_ashi,
    "liq_sweep": em_liq_sweep, "engulfing": em_engulfing, "fvg": em_fvg,
    "order_block": em_order_block, "pivot_sr": em_pivot_sr,
    "swing_sr": em_swing_sr, "round_sr": em_round_sr,
    "orb": em_orb, "vwap": em_vwap, "squeeze": em_squeeze,
    "corr_confirm": em_corr_confirm,
    "f_adx": em_f_adx, "f_trend": em_f_trend, "f_volq": em_f_volq,
}


_COMPOSITE_ROOTS = ("mix", "flt", "mix3", "mixg", "regime2", "regime3")


def _emit_regime_combiner(fn, A, B, C, P, three):
    """Route to sub-strategy A/B/(C) by market regime, mirroring
    strategies.composite.RegimeRouter._signals at the last bar."""
    adx_n, adx_lo = P["r__adx_n"], P["r__adx_lo"]
    adx_hi, kc = P["r__adx_hi"], P["r__kc_mult"]
    if three:
        return f"""int {fn}() {{
   double adx[], pdi[], mdi[]; ADX_({adx_n}, adx, pdi, mdi);
   double bmid[], bup[], blo[], bw[], kmid[], kup[], klo[];
   Bollinger_(20, 2.0, bmid, bup, blo, bw); Keltner_(20, {kc}, kmid, kup, klo);
   int since = 1000000000; bool sq_prev = false;
   for(int j = 0; j < g_n; j++) {{
      if(IsNan(adx[j])) {{ sq_prev = false; since = 1000000000; continue; }}
      bool sq = false;
      if(!IsNan(bup[j]) && !IsNan(blo[j]) && !IsNan(kup[j]) && !IsNan(klo[j]))
         sq = (bup[j] < kup[j]) && (blo[j] > klo[j]);
      bool fired = (!sq) && sq_prev;
      since = fired ? 0 : since + 1;
      sq_prev = sq;
   }}
   int i = g_n-1;
   if(IsNan(adx[i])) return 0;
   double a = adx[i];
   if(a >= {adx_hi}) return {A}();
   if(since <= 3) return {C}();
   if(a < {adx_lo}) return {B}();
   return 0;
}}"""
    return f"""int {fn}() {{
   double adx[], pdi[], mdi[]; ADX_({adx_n}, adx, pdi, mdi);
   int i = g_n-1;
   if(IsNan(adx[i])) return 0;
   double a = adx[i];
   if(a >= {adx_hi}) return {A}();
   if(a < {adx_lo}) return {B}();
   return 0;
}}"""


def _emit_composite(key: str, P: dict, fn: str, pair: str, tf: str) -> str:
    """Emit a composite (2-way mix/flt, 3-way mix3/mixg, or regime2/regime3) as a
    combiner over sub-strategy legs. P holds prefixed params (a__/b__/c__/r__)."""
    form, _, rest = key.partition("_")
    parts = rest.split("__")
    prefixes = ("a__", "b__", "c__")[:len(parts)]
    legs, sub_fns = [], []
    for i, (subkey, pref) in enumerate(zip(parts, prefixes)):
        sp = {k[len(pref):]: v for k, v in P.items() if k.startswith(pref)}
        lf = f"{fn}_{chr(65 + i)}"
        legs.append(_emit(subkey, sp, lf, pair, tf))
        sub_fns.append(lf)
    A = sub_fns[0]; B = sub_fns[1]; C = sub_fns[2] if len(sub_fns) > 2 else None
    if form == "mix":
        comb = f"int {fn}() {{ int a = {A}(), b = {B}(); return a == b ? a : 0; }}"
    elif form == "flt":
        rule = ("a == b ? a : 0"
                if comp.FILTER_MODE.get(parts[1], "active") == "agree"
                else "b != 0 ? a : 0")
        comb = f"int {fn}() {{ int a = {A}(), b = {B}(); return {rule}; }}"
    elif form == "mix3":
        comb = (f"int {fn}() {{ int a = {A}(), b = {B}(), c = {C}(); "
                f"return (a == b && b == c) ? a : 0; }}")
    elif form == "mixg":
        gate = ("(c == base) ? base : 0"
                if comp.FILTER_MODE.get(parts[2], "active") == "agree"
                else "(c != 0) ? base : 0")
        comb = (f"int {fn}() {{ int a = {A}(), b = {B}(), c = {C}(); "
                f"int base = (a == b) ? a : 0; return {gate}; }}")
    elif form in ("regime2", "regime3"):
        comb = _emit_regime_combiner(fn, A, B, C, P, form == "regime3")
    else:
        raise KeyError(f"no MQL5 emitter for composite form {form!r}")
    return "\n".join(legs) + "\n" + comb


def _emit(key: str, P: dict, fn: str, pair: str, tf: str) -> str:
    if "__" in key and key.split("_", 1)[0] in _COMPOSITE_ROOTS:
        return _emit_composite(key, P, fn, pair, tf)
    em = EMITTERS.get(key)
    if em is None:
        raise KeyError(f"no MQL5 emitter for strategy {key!r}")
    if key == "corr_confirm":
        return em(P, fn, pair=pair)
    if key == "pivot_sr":
        return em(P, fn, tf=tf)
    return em(P, fn)


def _mt5_dt(ts) -> str:
    """MQL5 datetime literal from a pandas/naive timestamp string."""
    t = pd.Timestamp(ts)
    return f"D'{t.strftime('%Y.%m.%d %H:%M:%S')}'"


def build_replay_ea_source(strategy_key: str, folds: list, pair: str, tf: str,
                           dataset: str = "mt5", targets: dict | None = None,
                           oos_start=None, warmup: int = 2000) -> str:
    """Walk-forward REPLAY EA (single strategies only).

    The app's headline "Walk-forward OOS" PF is the stitched result of
    re-optimising parameters on every fold and testing forward — NOT one
    static model. A single-snapshot EA can't reproduce it (a single fold's PF
    is a wild draw — e.g. 0.32 vs a stitched 1.76). This EA instead bakes
    EVERY fold's re-optimised parameters behind date guards, so a single
    Strategy Tester run over the walk-forward OOS window reproduces the app's
    *params-only* walk-forward number — the honest proof the research is real.

    Rules-only (matches "Walk-forward OOS - params only"). Forward-deploying it
    means: after the last fold's window you keep the last fold's params, and
    you should re-run the pipeline + regenerate to add new folds as data
    arrives — that periodic re-optimisation IS the edge.
    """
    if "corr_confirm" in strategy_key:
        raise ValueError("walk-forward replay supports single non-cross-pair "
                         "strategies only")
    strat = get_strategy(strategy_key)
    folds = [f for f in folds if f.get("params")]
    if not folds:
        raise ValueError("no folds with parameters to replay")

    # one signal function per fold, params baked as literals
    fold_fns = []
    for i, f in enumerate(folds, 1):
        merged = strat.merge_params(f["params"])
        fold_fns.append(_emit(strategy_key, merged, f"RawSignal_f{i}", pair, tf))

    # date dispatcher: fold i is active up to its test_end; last fold thereafter
    disp = ["\nint RawSignal() {", "   datetime t = g_time[g_n-1];"]
    if oos_start is not None:
        disp.append(f"   if(t < {_mt5_dt(oos_start)}) return 0;   // before walk-forward OOS")
    for i, f in enumerate(folds[:-1], 1):
        disp.append(f"   if(t <= {_mt5_dt(f['test_end'])}) return RawSignal_f{i}();"
                    f"   // fold {i}: params {f['params']}")
    disp.append(f"   return RawSignal_f{len(folds)}();"
                f"   // fold {len(folds)}: params {folds[-1]['params']}")
    disp.append("}")
    dispatcher = "\n".join(disp)

    t = targets or {}

    def _tv(k, fmt="{:.2f}"):
        v = t.get(k)
        try:
            return fmt.format(float(v)) if v == v and v is not None else "n/a"
        except (TypeError, ValueError):
            return "n/a"

    win = f"{str(folds[0]['train_end'])[:10]} -> {str(folds[-1]['test_end'])[:10]}"
    targets_line = (
        f"walk-forward OOS params-only: PF {_tv('profit_factor')}, "
        f"{_tv('trades_per_week')} trades/wk, win {_tv('win_rate', '{:.0%}')}, "
        f"maxDD {_tv('max_drawdown', '{:.1%}')} | REPLAY of {len(folds)} folds, "
        f"date-switched params. Strategy-Test over {win} to reproduce it. "
        f"Each fold re-optimised its params, so a single fold in isolation is "
        f"NOT representative -- this replays them in sequence exactly as the "
        f"research did.")
    magic = 200000000 + zlib.crc32(f"replay_{strategy_key}_{pair}_{tf}".encode()) % 100000000

    header = EA_HEADER.format(
        title=f"WFReplay_{strategy_key}_{pair}_{tf}.mq5",
        strategy_name=strat.name + " (walk-forward replay)", strategy_key=strategy_key,
        pair=pair, tf=tf, dataset=dataset,
        params_line=f"{len(folds)} folds, date-switched (see dispatcher)",
        targets_line=targets_line, ml_include="", magic=magic, warmup=warmup,
        risk_inputs=RISK_INPUTS.format(
            use_risk="false", stop_mult="2.0", target_mult="0.0", atr_n=14,
            use_vt="false", vol_target="0.15", max_leverage="3.0"),
        extra_inputs="\n")
    risk_funcs = NO_RISK_FUNCS
    target_fn = "\nint TargetPosition() { return RawSignal(); }"
    src = (header + INDICATOR_LIB + risk_funcs + NO_ML_GATE
           + "\n".join(fold_fns) + "\n" + dispatcher + "\n" + target_fn + EA_ENGINE)
    return src.replace("—", "--").replace("·", "*").replace("≥", ">=")


def _leg(key: str, params: dict, suffix: str, pair: str, tf: str):
    strat = get_strategy(key)
    merged = strat.merge_params(params)
    inputs, names = _inputs(suffix, merged, strat)
    code = _emit(key, names, f"RawSignal{suffix}", pair, tf)
    return inputs, code


def build_ea_source(strategy_key: str, params: dict, pair: str, tf: str,
                    dataset: str = "mt5", targets: dict | None = None,
                    risk: dict | None = None, ml_threshold: float | None = None,
                    warmup: int = 2000, fold_info: dict | None = None) -> str:
    """Assemble the full .mq5 source for one researched combo."""
    strat = get_strategy(strategy_key)
    needs_peer_suffix = False

    if strategy_key.startswith(("mix_", "flt_")):
        c = comp.resolve(strategy_key)
        pa = {k[3:]: v for k, v in params.items() if k.startswith("a__")}
        pb = {k[3:]: v for k, v in params.items() if k.startswith("b__")}
        in_a, code_a = _leg(c.a_key, pa, "A", pair, tf)
        in_b, code_b = _leg(c.b_key, pb, "B", pair, tf)
        needs_peer_suffix = "corr_confirm" in (c.a_key, c.b_key)
        if c.mode == "agree":
            combiner = """
int RawSignal() {
   int a = RawSignalA(), b = RawSignalB();
   return a == b ? a : 0;                    // confluence: both must agree
}"""
        else:
            combiner = """
int RawSignal() {
   int a = RawSignalA(), b = RawSignalB();
   return b != 0 ? a : 0;                    // regime gate: trade A while B is on
}"""
        sig_inputs = (in_a + "\n" + in_b).strip()
        sig_code = code_a + "\n" + code_b + "\n" + combiner
    else:
        sig_inputs, sig_code = _leg(strategy_key, params, "", pair, tf)
        sig_code += ""  # single leg already defines RawSignal via fn name
        sig_code = sig_code.replace("int RawSignal()", "int RawSignal()")
        needs_peer_suffix = strategy_key == "corr_confirm"

    extra_inputs = sig_inputs
    if needs_peer_suffix:
        extra_inputs = ('input string InpPeerSuffix = "";   '
                        "// broker symbol suffix for peer pairs (e.g. \".s\")\n"
                        + extra_inputs)

    risk = risk or {}
    use_risk = bool(risk.get("stop_mult") or risk.get("target_mult"))
    risk_inputs = RISK_INPUTS.format(
        use_risk="true" if use_risk else "false",
        stop_mult=_fmt(float(risk.get("stop_mult") or 2.0)),
        target_mult=_fmt(float(risk.get("target_mult") or 0.0)),
        atr_n=int(risk.get("atr_n") or 14),
        use_vt="true" if risk.get("vol_target") else "false",
        vol_target=_fmt(float(risk.get("vol_target") or 0.15)),
        max_leverage=_fmt(float(risk.get("max_leverage") or 3.0)))
    # .format would trip on the MQL5 code braces — plain substitution instead
    risk_funcs = RISK_FUNCS.replace("{atr_n}", str(int(risk.get("atr_n") or 14)))

    t = targets or {}

    def _tv(k, fmt="{:.2f}"):
        v = t.get(k)
        try:
            return fmt.format(float(v)) if v == v and v is not None else "n/a"
        except (TypeError, ValueError):
            return "n/a"

    basis = "ML" if ml_threshold is not None else "params-only"
    targets_line = (f"walk-forward OOS {basis}: PF {_tv('profit_factor')}, "
                    f"{_tv('trades_per_week')} trades/wk, "
                    f"win {_tv('win_rate', '{:.0%}')}, "
                    f"maxDD {_tv('max_drawdown', '{:.1%}')}")
    if fold_info:
        targets_line += (
            f" | params/model = fold {fold_info.get('fold')}'s own re-optimisation "
            f"(trained on data before {str(fold_info.get('fold_test_start', ''))[:10]}, "
            f"validated {str(fold_info.get('fold_test_start', ''))[:10]} -> "
            f"{str(fold_info.get('fold_test_end', ''))[:10]}). For a fair Strategy "
            f"Tester comparison, test THAT window, not the full history -- earlier "
            f"periods used DIFFERENT re-optimised params/model, which a static EA "
            f"can't reproduce. The walk-forward's edge also depends on PERIODICALLY "
            f"RE-OPTIMISING as new data arrives (roughly this fold's test-window "
            f"length) -- regenerate this EA on that cadence to keep tracking it.")
    magic = 200000000 + zlib.crc32(f"{strategy_key}_{pair}_{tf}".encode()) % 100000000

    header = EA_HEADER.format(
        title=f"{strategy_key}_{pair}_{tf}.mq5",
        strategy_name=strat.name, strategy_key=strategy_key,
        pair=pair, tf=tf, dataset=dataset,
        params_line=", ".join(f"{k}={v}" for k, v in params.items()) or "defaults",
        targets_line=targets_line,
        ml_include=('#include "entry_model.mqh"   // exact transpiled LightGBM gate'
                    if ml_threshold is not None else ""),
        magic=magic, warmup=warmup,
        risk_inputs=risk_inputs, extra_inputs=extra_inputs + "\n")

    target_fn = """
int TargetPosition() {
   return ApplyMLGate(RawSignal());
}"""
    src = (header + INDICATOR_LIB + risk_funcs
           + (ML_GATE if ml_threshold is not None else NO_ML_GATE)
           + sig_code + "\n" + target_fn + EA_ENGINE)
    # keep the source ASCII-safe for MetaEditor installs on legacy codepages
    return src.replace("—", "--").replace("·", "*").replace("≥", ">=")


# ---------------------------------------------------------------------------
# Emitters for the SMC strategies ported from Quant Research SMC (2026-09-15)
# ---------------------------------------------------------------------------
def em_bollinger_adaptive(P, fn):
    # Mirrors AdaptiveBollinger._signals exactly: regime-switch loop over all
    # bars, carrying `pos`, returning the last bar's target position.
    return f"""
int {fn}() {{
   double mid[], up[], lo[], w[], kmid[], kup[], klo[], adx[], pdi[], mdi[];
   Bollinger_({P['n']}, {P['k']}, mid, up, lo, w);
   Keltner_({P['n']}, {P['kc_mult']}, kmid, kup, klo);
   ADX_({P['adx_n']}, adx, pdi, mdi);
   double pos = 0.0; bool sq_prev = false; int since = 1000000000; int BRK = 3;
   for(int i = 0; i < g_n; i++) {{
      if(IsNan(mid[i]) || IsNan(up[i]) || IsNan(lo[i]) || IsNan(adx[i])
         || IsNan(kup[i]) || IsNan(klo[i])) {{
         pos = 0.0; sq_prev = false; since = 1000000000; continue;
      }}
      bool sq = (up[i] < kup[i]) && (lo[i] > klo[i]);
      bool fired = (!sq) && sq_prev;
      since = fired ? 0 : since + 1;
      double a = adx[i], c = g_close[i]; double tgt;
      if(a >= {P['adx_hi']}) {{
         if(c > mid[i] && pdi[i] > mdi[i]) tgt = 1.0;
         else if(c < mid[i] && mdi[i] > pdi[i]) tgt = -1.0;
         else tgt = 0.0;
      }} else if(since <= BRK) {{
         if(c > up[i]) tgt = 1.0;
         else if(c < lo[i]) tgt = -1.0;
         else tgt = pos;
      }} else if(a < {P['adx_lo']}) {{
         if(pos <= 0 && c < lo[i]) tgt = 1.0;
         else if(pos >= 0 && c > up[i]) tgt = -1.0;
         else if(pos > 0 && c >= mid[i]) tgt = 0.0;
         else if(pos < 0 && c <= mid[i]) tgt = 0.0;
         else tgt = pos;
      }} else {{
         if(pos > 0 && c >= mid[i]) tgt = 0.0;
         else if(pos < 0 && c <= mid[i]) tgt = 0.0;
         else tgt = pos;
      }}
      pos = tgt;
      sq_prev = sq;
   }}
   return (int)pos;
}}"""


def em_bos(P, fn):
    return f"""
int {fn}() {{
   int k = {P['k']};
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   double last_sh = NANV, prev_sh = NANV, last_sl = NANV, prev_sl = NANV;
   bool above_sh = false, below_sl = false;
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      int j = i-k;
      if(j >= k) {{                     // swing confirmed k bars after the fact
         bool sh = true, sl = true;
         for(int q = j-k; q <= j+k; q++) {{
            if(g_high[q] > g_high[j]) sh = false;
            if(g_low[q]  < g_low[j])  sl = false;
         }}
         if(sh) {{ prev_sh = last_sh; last_sh = g_high[j]; above_sh = false; }}
         if(sl) {{ prev_sl = last_sl; last_sl = g_low[j];  below_sl = false; }}
      }}
      if(!IsNan(last_sh) && !above_sh && g_close[i] > last_sh) {{
         above_sh = true;
         if(!IsNan(last_sl) && !IsNan(prev_sl) && last_sl > prev_sl) {{ lev[i] = true; ls[i] = last_sl; }}
      }}
      if(!IsNan(last_sl) && !below_sl && g_close[i] < last_sl) {{
         below_sl = true;
         if(!IsNan(last_sh) && !IsNan(prev_sh) && last_sh < prev_sh) {{ sev[i] = true; ss[i] = last_sh; }}
      }}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_choch(P, fn):
    return f"""
int {fn}() {{
   int k = {P['k']};
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   double last_sh = NANV, prev_sh = NANV, last_sl = NANV, prev_sl = NANV;
   bool above_sh = false, below_sl = false;
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      int j = i-k;
      if(j >= k) {{
         bool sh = true, sl = true;
         for(int q = j-k; q <= j+k; q++) {{
            if(g_high[q] > g_high[j]) sh = false;
            if(g_low[q]  < g_low[j])  sl = false;
         }}
         if(sh) {{ prev_sh = last_sh; last_sh = g_high[j]; above_sh = false; }}
         if(sl) {{ prev_sl = last_sl; last_sl = g_low[j];  below_sl = false; }}
      }}
      // break the last swing AGAINST the prevailing structure -> reversal
      if(!IsNan(last_sh) && !above_sh && g_close[i] > last_sh) {{
         above_sh = true;
         if(!IsNan(prev_sh) && last_sh < prev_sh) {{ lev[i] = true; ls[i] = IsNan(last_sl) ? g_low[i] : last_sl; }}
      }}
      if(!IsNan(last_sl) && !below_sl && g_close[i] < last_sl) {{
         below_sl = true;
         if(!IsNan(prev_sl) && last_sl > prev_sl) {{ sev[i] = true; ss[i] = IsNan(last_sh) ? g_high[i] : last_sh; }}
      }}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_liq_pool_sweep(P, fn):
    return f"""
int {fn}() {{
   double a[]; ATR_(14, a);
   int k = {P['k']}, lookback = {P['lookback']};
   double tolm = {P['tol_atr']};
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   int shIdx[], slIdx[]; double shPx[], slPx[];
   ArrayResize(shIdx, g_n); ArrayResize(shPx, g_n); ArrayResize(slIdx, g_n); ArrayResize(slPx, g_n);
   int nSH = 0, nSL = 0;
   double pool_hi = NANV, pool_lo = NANV;
   bool pool_hi_live = false, pool_lo_live = false;
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      int j = i-k;
      if(j >= k) {{
         bool sh = true, sl = true;
         for(int q = j-k; q <= j+k; q++) {{
            if(g_high[q] > g_high[j]) sh = false;
            if(g_low[q]  < g_low[j])  sl = false;
         }}
         double tol = IsNan(a[j]) ? 0.0 : tolm*a[j];
         if(sh) {{
            double m = NANV;
            for(int t = 0; t < nSH; t++) {{
               if(j - shIdx[t] > lookback) continue;
               if(MathAbs(shPx[t] - g_high[j]) <= tol) {{ m = shPx[t]; break; }}
            }}
            if(!IsNan(m)) {{ pool_hi = MathMax(m, g_high[j]); pool_hi_live = true; }}
            shIdx[nSH] = j; shPx[nSH] = g_high[j]; nSH++;
         }}
         if(sl) {{
            double m2 = NANV;
            for(int t = 0; t < nSL; t++) {{
               if(j - slIdx[t] > lookback) continue;
               if(MathAbs(slPx[t] - g_low[j]) <= tol) {{ m2 = slPx[t]; break; }}
            }}
            if(!IsNan(m2)) {{ pool_lo = MathMin(m2, g_low[j]); pool_lo_live = true; }}
            slIdx[nSL] = j; slPx[nSL] = g_low[j]; nSL++;
         }}
      }}
      if(pool_hi_live && !IsNan(pool_hi)) {{
         if(g_high[i] > pool_hi && g_close[i] < pool_hi) {{ sev[i] = true; ss[i] = g_high[i]; pool_hi_live = false; }}
         else if(g_close[i] > pool_hi) pool_hi_live = false;
      }}
      if(pool_lo_live && !IsNan(pool_lo)) {{
         if(g_low[i] < pool_lo && g_close[i] > pool_lo) {{ lev[i] = true; ls[i] = g_low[i]; pool_lo_live = false; }}
         else if(g_close[i] < pool_lo) pool_lo_live = false;
      }}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_ote_zone(P, fn):
    return f"""
int {fn}() {{
   int k = {P['k']};
   double ote_lo = {P['ote_lo']}, ote_hi = {P['ote_hi']};
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   double last_sh = NANV, last_sl = NANV;
   int sh_time = -1, sl_time = -1, leg_dir = 0;
   bool zone_used = true;
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      int j = i-k;
      if(j >= k) {{
         bool sh = true, sl = true;
         for(int q = j-k; q <= j+k; q++) {{
            if(g_high[q] > g_high[j]) sh = false;
            if(g_low[q]  < g_low[j])  sl = false;
         }}
         if(sh) {{ last_sh = g_high[j]; sh_time = j; if(sl_time >= 0) {{ leg_dir = 1; zone_used = false; }} }}
         if(sl) {{ last_sl = g_low[j];  sl_time = j; if(sh_time >= 0) {{ leg_dir = -1; zone_used = false; }} }}
      }}
      bool valid = !IsNan(last_sh) && !IsNan(last_sl) && last_sh > last_sl;
      if(leg_dir == 1 && valid && !zone_used) {{
         double rng = last_sh - last_sl;
         double retr = (last_sh - g_close[i]) / rng;
         if(g_close[i] < last_sl) zone_used = true;
         else if(retr >= ote_lo && retr <= ote_hi) {{ lev[i] = true; ls[i] = last_sl; zone_used = true; }}
      }}
      if(leg_dir == -1 && valid && !zone_used) {{
         double rng = last_sh - last_sl;
         double retr = (g_close[i] - last_sl) / rng;
         if(g_close[i] > last_sh) zone_used = true;
         else if(retr >= ote_lo && retr <= ote_hi) {{ sev[i] = true; ss[i] = last_sh; zone_used = true; }}
      }}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_breaker_block(P, fn):
    return f"""
int {fn}() {{
   double a[]; ATR_(14, a);
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   int bc = -1, sc = -1;
   double bconf = NANV, sconf = NANV, bhi = NANV, blo = NANV, shi = NANV, slo = NANV;
   bool bob_active = false, sob_active = false;
   double brk_bear_hi = NANV, brk_bear_lo = NANV, brk_bull_hi = NANV, brk_bull_lo = NANV;
   int brk_bear_born = -1, brk_bull_born = -1;
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      if(g_close[i] < g_open[i])      {{ bc = i; bconf = IsNan(a[i]) ? NANV : g_high[i] + {P['disp_mult']}*a[i]; }}
      else if(g_close[i] > g_open[i]) {{ sc = i; sconf = IsNan(a[i]) ? NANV : g_low[i]  - {P['disp_mult']}*a[i]; }}

      if(bc >= 0 && i-bc <= {P['disp_win']} && !IsNan(bconf) && g_close[i] > bconf) {{ bhi = g_high[bc]; blo = g_low[bc]; bob_active = true; bc = -1; }}
      else if(bc >= 0 && i-bc > {P['disp_win']}) bc = -1;
      if(sc >= 0 && i-sc <= {P['disp_win']} && !IsNan(sconf) && g_close[i] < sconf) {{ shi = g_high[sc]; slo = g_low[sc]; sob_active = true; sc = -1; }}
      else if(sc >= 0 && i-sc > {P['disp_win']}) sc = -1;

      if(bob_active && g_close[i] < blo) {{ brk_bear_hi = bhi; brk_bear_lo = blo; brk_bear_born = i; bob_active = false; }}
      if(sob_active && g_close[i] > shi) {{ brk_bull_hi = shi; brk_bull_lo = slo; brk_bull_born = i; sob_active = false; }}

      if(brk_bear_born >= 0) {{
         if(i-brk_bear_born > {P['max_age']}) brk_bear_born = -1;
         else if(i > brk_bear_born && g_high[i] >= brk_bear_lo && g_close[i] <= brk_bear_hi) {{ sev[i] = true; ss[i] = brk_bear_hi; brk_bear_born = -1; }}
         else if(i > brk_bear_born && g_close[i] > brk_bear_hi) brk_bear_born = -1;
      }}
      if(brk_bull_born >= 0) {{
         if(i-brk_bull_born > {P['max_age']}) brk_bull_born = -1;
         else if(i > brk_bull_born && g_low[i] <= brk_bull_hi && g_close[i] >= brk_bull_lo) {{ lev[i] = true; ls[i] = brk_bull_lo; brk_bull_born = -1; }}
         else if(i > brk_bull_born && g_close[i] < brk_bull_lo) brk_bull_born = -1;
      }}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_vol_climax(P, fn):
    return f"""
int {fn}() {{
   double vavg[], himax[], lomin[];
   RollMean(g_vol, {P['vol_n']}, vavg);
   RollMax(g_high, {P['ext_n']}, himax);
   RollMin(g_low, {P['ext_n']}, lomin);
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      double rel = (!IsNan(vavg[i]) && vavg[i] > 0) ? g_vol[i]/vavg[i] : NANV;
      bool spike = !IsNan(rel) && rel > {P['vol_mult']};
      bool new_low  = i > 0 && !IsNan(lomin[i-1]) && g_low[i]  <= lomin[i-1];
      bool new_high = i > 0 && !IsNan(himax[i-1]) && g_high[i] >= himax[i-1];
      double rng = g_high[i]-g_low[i];
      double cp = (rng != 0) ? (g_close[i]-g_low[i])/rng : 0.5;
      if(spike && new_low  && cp > 0.5) {{ lev[i] = true; ls[i] = g_low[i]; }}
      if(spike && new_high && cp < 0.5) {{ sev[i] = true; ss[i] = g_high[i]; }}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_vol_breakout(P, fn):
    return f"""
int {fn}() {{
   double up[], dn[], vavg[];
   RollMax(g_high, {P['entry_n']}, up);
   RollMin(g_low, {P['entry_n']}, dn);
   RollMean(g_vol, {P['vol_n']}, vavg);
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      bool hivol = !IsNan(vavg[i]) && g_vol[i] > {P['vol_mult']}*vavg[i];
      if(i > 0 && !IsNan(up[i-1]) && g_close[i] > up[i-1] && hivol) {{ lev[i] = true; ls[i] = dn[i-1]; }}
      if(i > 0 && !IsNan(dn[i-1]) && g_close[i] < dn[i-1] && hivol) {{ sev[i] = true; ss[i] = up[i-1]; }}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_effort_result(P, fn):
    return f"""
int {fn}() {{
   double rng[]; ArrayResize(rng, g_n);
   for(int i = 0; i < g_n; i++) rng[i] = g_high[i]-g_low[i];
   double vm[], vsd[], rm[], rsd[];
   RollMean(g_vol, {P['n']}, vm); RollStd(g_vol, {P['n']}, vsd);
   RollMean(rng, {P['n']}, rm);   RollStd(rng, {P['n']}, rsd);
   bool lev[], sev[]; double ls[], ss[];
   ArrayResize(lev, g_n); ArrayResize(sev, g_n); ArrayResize(ls, g_n); ArrayResize(ss, g_n);
   for(int i = 0; i < g_n; i++) {{
      lev[i] = false; sev[i] = false; ls[i] = NANV; ss[i] = NANV;
      double vz = (!IsNan(vm[i]) && !IsNan(vsd[i]) && vsd[i] != 0) ? (g_vol[i]-vm[i])/vsd[i] : NANV;
      double rz = (!IsNan(rm[i]) && !IsNan(rsd[i]) && rsd[i] != 0) ? (rng[i]-rm[i])/rsd[i] : NANV;
      bool absorb = !IsNan(vz) && !IsNan(rz) && vz > {P['vol_z']} && rz < {P['rng_z']};
      double cp = (rng[i] != 0) ? (g_close[i]-g_low[i])/rng[i] : 0.5;
      if(absorb && cp > 0.5) {{ lev[i] = true; ls[i] = g_low[i]; }}
      if(absorb && cp < 0.5) {{ sev[i] = true; ss[i] = g_high[i]; }}
   }}
   double pos[];
   EventPositions(lev, sev, ls, ss, {P['hold_n']}, pos);
   return (int)pos[g_n-1];
}}"""


def em_obv_trend(P, fn):
    # mode is categorical -> baked value; fast/slow are input NAMES, so the
    # min() must be computed in MQL5 (like em_ma_crossover), not in Python.
    msign = -1 if P['mode'] == 'reversion' else 1
    return f"""
int {fn}() {{
   double obv[]; ArrayResize(obv, g_n);
   double run = 0.0;
   for(int i = 0; i < g_n; i++) {{
      double dir = 0.0;
      if(i > 0) {{ double d = g_close[i]-g_close[i-1]; dir = (d > 0) ? 1.0 : (d < 0 ? -1.0 : 0.0); }}
      run += dir*g_vol[i];
      obv[i] = run;
   }}
   int fastn = MathMin({P['fast']}, {P['slow']}-1);
   double of[], os[];
   EmaSpan(obv, fastn, of); EmaSpan(obv, {P['slow']}, os);
   int i = g_n-1;
   int s = (!IsNan(of[i]) && !IsNan(os[i]) && of[i] > os[i]) ? 1 : -1;
   return {msign}*s;
}}"""


def em_forecast(P, fn):
    # mode categorical -> baked; lr_n/thresh_atr are input NAMES used in MQL5.
    # Daily forecast held through the day: at each new server-day, fit a linear
    # regression to the last n INTRADAY closes leading into the day.
    msign = -1 if P['mode'] == 'fade' else 1
    return f"""
int {fn}() {{
   int n = {P['lr_n']};
   double a[]; ATR_(14, a);
   double day_dir = 0.0;
   long cur = -1;
   for(int i = 0; i < g_n; i++) {{
      long d = DayId(g_time[i]);
      if(d != cur) {{
         cur = d;
         if(i >= n-1 && !IsNan(a[i])) {{
            double xm = (n-1)/2.0, num = 0.0, denom = 0.0;
            for(int k = 0; k < n; k++) {{ double w = k - xm; num += w*g_close[i-n+1+k]; denom += w*w; }}
            double slope = (denom != 0) ? num/denom : 0.0;
            day_dir = (MathAbs(slope) >= {P['thresh_atr']}*a[i]) ? (slope > 0 ? 1.0 : -1.0) : 0.0;
            day_dir *= {msign};
         }} else day_dir = 0.0;
      }}
   }}
   return (int)day_dir;
}}"""

EMITTERS.update({
    "bollinger_adaptive": em_bollinger_adaptive,
    "bos": em_bos,
    "choch": em_choch,
    "liq_pool_sweep": em_liq_pool_sweep,
    "ote_zone": em_ote_zone,
    "breaker_block": em_breaker_block,
    "vol_climax": em_vol_climax,
    "vol_breakout": em_vol_breakout,
    "effort_result": em_effort_result,
    "obv_trend": em_obv_trend,
    "forecast": em_forecast,
})
