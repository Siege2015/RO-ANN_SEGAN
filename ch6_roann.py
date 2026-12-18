"""
================================================================================
CHAPTER 6 — RO-ANN PREDICTIVE FREQUENCY CONTROL
Complete model + case-study figures
================================================================================

WHAT THIS IS
  One self-contained script that builds the microgrid model, runs the MPPT
  baseline and the RO-ANN supervisor at any horizon, and regenerates the three
  case-study figures.

ARCHITECTURE — supervisor over droop
  The droop is the plant and is never removed:
      BESS droop curve  +  RES over-frequency curtailment curve
      +  SG governor    +  load damping
  all respond to the SAME frequency and settle to ONE equilibrium per interval
  (found by bisection). This is the reactive layer of Chapters 4 and 5.

  Above it sits the SUPERVISOR (tertiary economic dispatch). Once per half hour
  it issues two binary permissions — may the battery discharge, may it charge —
  by selecting one of three actions:

      FREE            droop unconstrained            (~91% of intervals)
      BLOCK_DISCHARGE discharge clipped to zero      (~6%)  preserve charge
      BLOCK_CHARGE    charge clipped to zero         (~3%)  preserve headroom

  It NEVER sets a power level. The droop computes the magnitude from the settled
  frequency; the supervisor only decides the envelope it may act within.

  The action is chosen by dynamic programming over the horizon: whichever of the
  three yields the lowest predicted cost of balancing. There are no thresholds
  and no SOC setpoint. The reserve is an OUTPUT of the optimisation, not an input.

WHY IT WITHHOLDS
  The battery is the cheapest resource in every single interval (see the price
  panel of Figure B), so a myopic controller always uses it — and drains it.
  The supervisor departs from that only when the forecast shows the resource the
  battery would consume is scarce relative to what the horizon demands:
      deficit ahead  -> stored charge is scarce -> block discharge, SG covers
      surplus ahead  -> headroom is scarce      -> block charge, RES curtailed

  Evidence it is prediction and not a state threshold (the matched pair):
      SOC 4.5%, deficit now -72.1 kW, 1,719 kWh of deficit ahead -> BLOCKED
      SOC 3.8%, deficit now -71.6 kW,    63 kWh of deficit ahead -> ALLOWED

--------------------------------------------------------------------------------
KEY RESULTS (N = 48, one-day horizon, full year)

                              MPPT        RO-ANN (N=48)
  Total COB                   GBP 28.30k   GBP 28.57k   (+0.95%)
    SG fuel                       26.45        26.73     (+275)
    BESS                           1.84         1.53     (-309)
    curtailment                    0.00         0.30     (+303)
  f_max / f_min (Hz)          50.465/49.566  50.280/49.566
  SOC railed (% of year)          39            17
  Below 5% SOC (% of year)        29            23
  Supervisor FREE/blkD/blkC        —          91/6/3

  The RO-ANN is NOT cheaper. It pays ~1% more and, in exchange, less than halves
  the time the battery spends deeply discharged, with no loss of frequency
  quality. That trade is the contribution.

--------------------------------------------------------------------------------
IMPLEMENTATION NOTES (hard-won — do not undo)

  * BISECTION: raise lo when (dp - D*df) > 0, else lower hi.
        lo = where(go, m, lo)
        hi = where(go, hi, m)     <-- NOT where(go, m, hi); that collapses the
                                      interval and pins f = 50.000 everywhere.

  * CURTAILMENT ALLOCATION is MERIT ORDER: the cheaper source (rate =
    output/rated x CURT_RATE) is curtailed first, the other continues at MPPT.
    This reproduces the CH5 AFRC split exactly (solar 17.0 MWh, wind 3.4 MWh).
    A PROPORTIONAL split is WRONG — it curtails the dearer source and inflates
    curtailment cost (0.44k vs the correct 0.30k).

  * BESS PRICE is anchored on a single number, C_BESS_ref = 25 GBP/MWh (the
    curtailment ceiling — the battery's economic substitute). Everything else
    follows:
        C_min      = 0.2 * C_BESS_ref = 5     (availability floor)
        C_util_ref = C_BESS_ref - C_min = 20  (so the price tops out at 25)
    The imbalance ratio is bounded [0,1], so the decision price spans exactly
    GBP 5 -> GBP 25.  price = 5 + 20 * ratio.

  * COST EQUATION — the BESS is CONTRACTED for the year, so the availability
    payment is owed on every interval whether or not the battery cycles. It is
    charged on RATING x TIME; utilisation and wear are charged on energy moved:

        C_BESS(t) = C_min * P_rated * dt
                  + |P_BESS| * dt * [ lambda(t) + k_deg * w(SOC) ]

    With C_min = 0.2 * C_BESS_ref = 5 GBP/MWh and a 100 kW unit this is
    GBP 0.25 per half hour = GBP 4,380/yr for the contracted capacity.
    NB the availability term is NOT a per-MWh energy rate. Folding it into the
    energy price (i.e. charging it only when the battery moves) makes idling
    free, and the optimiser then blocks the battery on 94% of intervals — it
    moves 0.12 MWh instead of 19 MWh and the controller collapses.

  * WEAR uses SOC(t-1) — the previous interval's MEASURED state of charge — so
    the whole price is computable before the decision. There is no circularity.
    Applied on DISCHARGE ONLY (charging a depleted battery is the remedy, not
    the damage).

  * P_load_max is indexed by CALENDAR DAY, not by the forecast window, so the
    marginal cost of any interval is INVARIANT with respect to horizon length.
    All horizons therefore face an identical cost landscape and any difference
    across the horizon sweep is attributable solely to foresight.

  * The model is QUASI-STEADY-STATE: each half hour is represented by the
    SETTLED equilibrium of the droop layer, not by a time-domain transient.
    Primary response settles in seconds, far shorter than the 30-minute
    interval. RoCoF and the instantaneous nadir are outside scope.

DATA:  WIND_ANN.csv (skiprows=[1]), Solar_ANN.csv, Load_ANN.csv  — ANN forecasts
       17,520 half-hourly steps. NB wind capacity factor is 65% (median 90.7 kW
       on a 100 kW turbine) — a property of the supplied forecast data.

RUN:   python ch6_roann.py
================================================================================
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================================
# PARAMETERS  (locked — shared with Chapters 4 and 5)
# ============================================================================
SG_KW       = 75.0      # SG setpoint (kW) — fixed across all chapters
SG_COST     = 40.0      # GBP/MWh
BESS_POWER  = 100.0     # kW
BESS_CAP    = 300.0     # kWh
SOC_INIT    = 50.0      # %
DT          = 0.5       # h
PV_MAX      = 100.0     # kW
WIND_MAX    = 100.0     # kW
F_NOM       = 50.0      # Hz
P_BASE      = 100.0     # kW
R_GOV       = 1.0       # governor gain
D_DAMP      = 2.0       # load damping
CURT_RATE   = 25.0      # GBP/MWh at rated output

# --- BESS price: ONE anchor, everything else derives ---
C_BESS_REF  = 25.0                      # = curtailment ceiling (the economic substitute)
C_MIN       = 0.2 * C_BESS_REF          # = 5.0   availability floor
C_UTIL_REF  = C_BESS_REF - C_MIN        # = 20.0  so price tops out at 25
K_DEG       = 0.002                     # GBP/kWh base wear (= 2 GBP/MWh)
BETA        = 6.0                       # deep-discharge multiplier

NS = 81                                 # SOC grid points for the DP
FREE, BLOCK_DIS, BLOCK_CHG = 0, 1, 2


# ============================================================================
# DROOP CURVES  (the plant — never removed)
# ============================================================================
def bess_droop_pct(u):
    """BESS droop, % of rating. +ve = discharge, -ve = charge. Vectorised."""
    return np.clip(np.select(
        [u < 49.5, u < 49.8, u < 49.985, u <= 50.015, u <= 50.2, u <= 50.5],
        [100.0,
         -316.666666666667 * u + 15775.0,
         -27.027027027027 * u + 1350.945945945946,
         0.0,
         -27.027027027027 * u + 1351.756756756757,
         -316.666666666667 * u + 15891.6666666667],
        default=-100.0), -100, 100)


def curtail_pct(u):
    """RES over-frequency curtailment, % of available. Vectorised."""
    return np.clip(np.select(
        [u <= 50.015, u <= 50.2, u <= 50.5],
        [0.0,
         27.027 * (u - 50.015),
         316.667 * (u - 50.2) + 5.0],
        default=100.0), 0, 100)


def curt_split_merit(curt_kw, pv_now, wind_now):
    """MERIT ORDER: curtail the CHEAPER source first (rate = output/rated x 25);
    the other continues at MPPT. Reproduces the CH5 split exactly."""
    if curt_kw <= 0:
        return 0.0, 0.0
    rate_pv = pv_now / PV_MAX * CURT_RATE
    rate_wt = wind_now / WIND_MAX * CURT_RATE
    if rate_pv <= rate_wt:
        c_pv = min(curt_kw, pv_now)
        c_wt = min(curt_kw - c_pv, wind_now)
    else:
        c_wt = min(curt_kw, wind_now)
        c_pv = min(curt_kw - c_wt, pv_now)
    return max(c_pv, 0.0), max(c_wt, 0.0)


def bess_cost(pw, soc_pct, res, load, p_load_max):
    """C_BESS(t) = |P_BESS| * dt * [ C_min + lambda(t) + k_deg * w(SOC) ]   GBP

    Energy moved x unit price.  All three terms are rates in GBP/MWh:
        C_min   availability floor  = 0.2 * C_BESS_ref
        lambda  utilisation, driven by |RES - load| (direction-independent:
                a larger imbalance costs more to correct, whether the battery
                is charging or discharging)
        wear    k_deg * w(SOC), penalising DISCHARGE below 50% SOC.  Uses
                SOC(t-1), so the whole price is known before the decision.

    An idle battery is charged the availability floor C_MIN over the interval."""
    e = abs(pw) * DT / 1000.0                       # MWh moved
    if e < 1e-12:
        return C_MIN * DT / 1000 * BESS_POWER
    lam = abs(res - load) / p_load_max * C_UTIL_REF
    w = 1.0 + BETA * (2 * (0.5 - soc_pct / 100.0)) if (pw > 0 and soc_pct < 50) else 1.0
    return (C_MIN + lam) * e + K_DEG * abs(pw) * DT * w


# ============================================================================
# EQUILIBRIUM  — all four responders settle to ONE frequency
# ============================================================================
def settle(load_kw, res_kw, soc_pct, mode, action=FREE):
    """Bisect for the settled frequency.
    mode='mppt' : BESS droop only, RES at maximum power point (no curtailment)
    mode='sup'  : BESS droop (constrained by `action`) + RES curtailment curve
    Returns (f, p_bess, p_sg, curtail_kw)."""
    lo, hi = 48.0, 52.0
    for _ in range(55):
        m = (lo + hi) / 2
        df = m - F_NOM
        p_sg = SG_KW - R_GOV * df * P_BASE
        res_eff = res_kw if mode == 'mppt' else res_kw * (1 - float(curtail_pct(m)) / 100)
        pw = _bess_kw(m, soc_pct, None if mode == 'mppt' else action)
        dp = (p_sg + res_eff + pw - load_kw) / P_BASE
        go = (dp - D_DAMP * df) > 0
        # NB: hi takes m only when `go` is FALSE. Inverting this collapses the
        # interval and pins f = 50.000 for every step.
        lo, hi = (m, hi) if go else (lo, m)
    f = (lo + hi) / 2
    p_sg = SG_KW - R_GOV * (f - F_NOM) * P_BASE
    pw = _bess_kw(f, soc_pct, None if mode == 'mppt' else action)
    curt = 0.0 if mode == 'mppt' else res_kw * float(curtail_pct(f)) / 100
    return f, pw, p_sg, curt


def _bess_kw(f, soc_pct, action):
    """Droop response, SOC-gated, then clipped by the supervisory action."""
    p = float(np.clip(bess_droop_pct(f), -100, 100))
    if p > 0 and soc_pct <= 0:   p = 0.0     # cannot discharge an empty battery
    if p < 0 and soc_pct >= 100: p = 0.0     # cannot charge a full one
    pw = (p / 100) * BESS_POWER
    if action == BLOCK_DIS and pw > 0: pw = 0.0
    if action == BLOCK_CHG and pw < 0: pw = 0.0
    return pw


# ============================================================================
# BUILD THE COST TENSOR  cost[step, action, soc]
# ============================================================================
def build_tensors(pv, wind, load, p_load_max):
    """Precompute the settled outcome and cost of every (step, action, SOC)."""
    n = len(load)
    soc_grid = np.linspace(0, 100, NS)
    socM = np.tile(soc_grid, (3, 1))
    actM = np.arange(3)[:, None] * np.ones((1, NS))

    F    = np.zeros((n, 3, NS), np.float32)
    PB   = np.zeros((n, 3, NS), np.float32)
    COST = np.zeros((n, 3, NS), np.float32)
    CURT = np.zeros((n, 3, NS), np.float32)
    CPV  = np.zeros((n, 3, NS), np.float32)
    CWT  = np.zeros((n, 3, NS), np.float32)

    for i in range(n):
        ra, ld = pv[i] + wind[i], load[i]
        lo = np.full((3, NS), 48.0)
        hi = np.full((3, NS), 52.0)
        for _ in range(45):                       # vectorised bisection
            m = (lo + hi) / 2
            df = m - F_NOM
            psg = SG_KW - R_GOV * df * P_BASE
            reff = ra * (1 - curtail_pct(m) / 100)
            p = bess_droop_pct(m)
            p = np.where((p > 0) & (socM <= 0), 0.0, p)
            p = np.where((p < 0) & (socM >= 100), 0.0, p)
            pw = (p / 100) * BESS_POWER
            pw = np.where((actM == BLOCK_DIS) & (pw > 0), 0.0, pw)
            pw = np.where((actM == BLOCK_CHG) & (pw < 0), 0.0, pw)
            dp = (psg + reff + pw - ld) / P_BASE
            go = (dp - D_DAMP * df) > 0
            lo = np.where(go, m, lo)
            hi = np.where(go, hi, m)              # see note above

        f = (lo + hi) / 2
        psg = SG_KW - R_GOV * (f - F_NOM) * P_BASE
        p = bess_droop_pct(f)
        p = np.where((p > 0) & (socM <= 0), 0.0, p)
        p = np.where((p < 0) & (socM >= 100), 0.0, p)
        pw = (p / 100) * BESS_POWER
        pw = np.where((actM == BLOCK_DIS) & (pw > 0), 0.0, pw)
        pw = np.where((actM == BLOCK_CHG) & (pw < 0), 0.0, pw)
        curt = ra * curtail_pct(f) / 100

        # merit-order curtailment split
        r_pv = pv[i] / PV_MAX * CURT_RATE
        r_wt = wind[i] / WIND_MAX * CURT_RATE
        if r_pv <= r_wt:
            c_pv = np.minimum(curt, pv[i]); c_wt = np.minimum(curt - c_pv, wind[i])
        else:
            c_wt = np.minimum(curt, wind[i]); c_pv = np.minimum(curt - c_wt, pv[i])
        c_pv = np.maximum(c_pv, 0); c_wt = np.maximum(c_wt, 0)

        # costs
        c_sg = np.abs(psg) * DT / 1000 * SG_COST
        e = np.abs(pw) * DT / 1000
        lam = abs(ra - ld) / p_load_max[i] * C_UTIL_REF
        wmult = np.where((pw > 0) & (socM < 50.0),
                         1 + BETA * (2 * (0.5 - socM / 100.0)), 1.0)
        # energy x unit price.  An idle battery pays the C_MIN availability floor.
        c_b = np.where(e < 1e-12, C_MIN * DT / 1000 * BESS_POWER,
                       (C_MIN + lam) * e + K_DEG * np.abs(pw) * DT * wmult)
        c_c = c_pv * DT / 1000 * r_pv + c_wt * DT / 1000 * r_wt

        F[i], PB[i], CURT[i] = f, pw, curt
        COST[i] = c_sg + c_b + c_c
        CPV[i], CWT[i] = c_pv, c_wt

    return dict(F=F, PB=PB, COST=COST, CURT=CURT, CPV=CPV, CWT=CWT, soc_grid=soc_grid)


# ============================================================================
# THE SUPERVISOR — receding-horizon dynamic programming
# ============================================================================
def run_supervisor(T, H, T_plant=None):
    """Plan over H steps, commit the FIRST action only, roll forward.
    The action is whichever of the three minimises predicted COB over the
    horizon. No thresholds; the reserve is an output, not an input.

    T        tensors the supervisor PLANS on (actual series = perfect foresight,
             or a forecast: ANN / persistence).
    T_plant  tensors of the ACTUAL series that the plant settles on. Omit it for
             perfect foresight (plan and plant are then the same series)."""
    Tp = T if T_plant is None else T_plant
    PB_plan, COST = T['PB'], T['COST']
    F, PB = Tp['F'], Tp['PB']
    CURT, CPV, CWT, soc_grid = Tp['CURT'], Tp['CPV'], Tp['CWT'], T['soc_grid']
    COST_act = Tp['COST']
    n = COST.shape[0]

    soc_next = soc_grid[None, None, :] - PB_plan * DT / BESS_CAP * 100
    sidx = np.clip(np.round(soc_next / 100 * (NS - 1)).astype(np.int16), 0, NS - 1)
    feas = (soc_next >= -1e-6) & (soc_next <= 100 + 1e-6)
    BIG = np.float32(1e18)

    soc = SOC_INIT
    out = {k: np.zeros(n) for k in
           ['f', 'pb', 'soc', 'curt', 'cost', 'pb_free', 'c_pv', 'c_wt']}
    out['act'] = np.zeros(n, int)

    for i0 in range(n):
        end = min(i0 + H, n)
        V = np.zeros(NS, np.float32)
        A0 = None
        for t in range(end - i0 - 1, -1, -1):     # backward value recursion
            i = i0 + t
            cand = COST[i] + V[sidx[i]]
            cand = np.where(feas[i], cand, BIG)
            if t == 0:
                A0 = np.argmin(cand, axis=0)
            V = np.min(cand, axis=0)

        si = int(round(soc / 100 * (NS - 1)))
        a = int(A0[si])                            # commit the first action only

        out['f'][i0]       = F[i0, a, si]
        out['pb'][i0]      = PB[i0, a, si]
        out['soc'][i0]     = soc
        out['act'][i0]     = a
        out['curt'][i0]    = CURT[i0, a, si]
        out['cost'][i0]    = COST_act[i0, a, si]
        out['c_pv'][i0]    = CPV[i0, a, si]
        out['c_wt'][i0]    = CWT[i0, a, si]
        out['pb_free'][i0] = PB[i0, FREE, si]      # counterfactual: what the
                                                   # droop WOULD have done
        soc = float(np.clip(soc - PB[i0, a, si] * DT / BESS_CAP * 100, 0, 100))
    return out


def run_mppt(pv, wind, load, p_load_max):
    """MPPT baseline: BESS droop only, RES never curtailed, no supervisor."""
    n = len(load)
    o = {k: np.zeros(n) for k in ['f', 'pb', 'soc', 'cost']}
    soc = SOC_INIT
    for i in range(n):
        ra = pv[i] + wind[i]
        f, pw, psg, _ = settle(load[i], ra, soc, 'mppt')
        o['f'][i]    = f
        o['pb'][i]   = pw
        o['soc'][i]  = soc
        o['cost'][i] = (abs(psg) * DT / 1000 * SG_COST
                        + bess_cost(pw, soc, ra, load[i], p_load_max[i]))
        soc = float(np.clip(soc - pw * DT / BESS_CAP * 100, 0, 100))
    return o


# ============================================================================
# FIGURES
# ============================================================================
def fig_A(M, R, pv, wind, load, outdir, week_start=0):
    """FIGURE A — the battery is preserved.  7-day window.
    Both controllers start from the same SOC and face the same week."""
    lo, hi = week_start * 48, week_start * 48 + 48 * 7
    days = np.arange(48 * 7) / 48.0
    dp = (SG_KW + pv + wind - load)[lo:hi]
    SM, S4, A = M['soc'][lo:hi], R['soc'][lo:hi], R['act'][lo:hi]

    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                           gridspec_kw={'height_ratios': [1, 1.3]})
    a = ax[0]
    a.fill_between(days, 0, np.minimum(dp, 0), color='tab:red', alpha=0.28, label='Deficit')
    a.fill_between(days, 0, np.maximum(dp, 0), color='tab:green', alpha=0.28, label='Surplus')
    a.plot(days, dp, color='k', lw=1.0); a.axhline(0, color='k', lw=0.8)
    a.set_ylabel('Net power imbalance\n(kW)', fontsize=11)
    a.set_title('What the system faces', fontweight='bold', fontsize=12)
    a.legend(fontsize=9, ncol=2, loc='upper left'); a.grid(alpha=0.25)
    td = -dp[dp < 0].sum() * DT
    a.text(0.995, 0.06, f'{td:,.0f} kWh of deficit this week   —   the battery holds only 300 kWh',
           transform=a.transAxes, ha='right', fontsize=10,
           bbox=dict(boxstyle='round', fc='white', alpha=0.92))

    a = ax[1]
    a.plot(days, SM, color='tab:blue', lw=2.4, label='MPPT  (no supervisor)')
    a.plot(days, S4, color='tab:purple', lw=2.8, label='RO-ANN')
    a.fill_between(days, SM, S4, where=(S4 > SM), color='tab:purple', alpha=0.16,
                   label='charge preserved')
    for k in range(len(days)):
        if A[k] == BLOCK_DIS:
            a.axvspan(days[k] - 0.0104, days[k] + 0.0104, color='tab:red', alpha=0.08)
    a.plot([], [], color='tab:red', alpha=0.28, lw=10, label='discharge withheld')
    a.axhline(5, color='darkred', ls=':', lw=1.4)
    a.text(7.04, 5, '5%', fontsize=9, color='darkred', va='center', fontweight='bold')
    a.set_ylabel('State of charge (%)', fontsize=11); a.set_ylim(0, 72)
    a.set_title('From the same starting point, MPPT spends the battery to nothing.\n'
                'The RO-ANN withholds, and keeps a reserve.', fontweight='bold', fontsize=12)
    a.legend(fontsize=9, ncol=4, loc='upper right'); a.grid(alpha=0.25)
    a.set_xlim(0, 7); a.set_xticks(range(8))
    a.set_xticklabels([str(week_start + i + 1) for i in range(8)])
    a.set_xlabel('Day of year', fontsize=11)
    dM, d4 = 100 * (SM < 5).mean(), 100 * (S4 < 5).mean()
    a.text(0.995, 0.56, f'Time spent below 5% state of charge\n'
                        f'MPPT  {dM:.0f}% of the week        RO-ANN  {d4:.0f}%',
           transform=a.transAxes, ha='right', fontsize=11, fontweight='bold',
           bbox=dict(boxstyle='round', fc='#fffbe6', ec='#c9a227', lw=1.4, alpha=0.96))
    fig.suptitle('The battery is preserved', fontweight='bold', fontsize=15, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(os.path.join(outdir, 'fig_A_battery_preserved.png'), dpi=150)
    plt.close()
    return dM, d4


def fig_B(R, pv, wind, load, p_load_max, outdir, day):
    """FIGURE B — the legacy three-panel layout, 24 h.
    Frequency / resource prices / RES + BESS output."""
    lo, hi = day * 48, day * 48 + 48
    hrs = np.arange(48) * 0.5
    pvd, wdd, ldd = pv[lo:hi], wind[lo:hi], load[lo:hi]
    F, PB = R['f'][lo:hi], R['pb'][lo:hi]
    cpv, cwt = R['c_pv'][lo:hi], R['c_wt'][lo:hi]
    price = C_MIN + np.abs((pvd + wdd) - ldd) / p_load_max[lo:hi] * C_UTIL_REF

    fig, ax = plt.subplots(3, 1, figsize=(11, 10))
    a = ax[0]
    a.plot(hrs, F, color='tab:blue', lw=1.5, label='Frequency')
    a.axhline(50, color='r', ls='--', lw=1.1)
    a.text(24.3, 50, '50 Hz', color='r', fontsize=8, va='center')
    a.set_xlabel('Time (Hours)'); a.set_ylabel('Frequency (Hz)')
    a.set_title('Microgrid Frequency', fontweight='bold')
    a.set_xlim(0, 24); a.set_xticks(range(0, 25, 3)); a.set_ylim(49.6, 50.4)
    a.legend(fontsize=8); a.grid(alpha=0.3)

    a = ax[1]
    a.plot(hrs, wdd / WIND_MAX * CURT_RATE, color='tab:blue', lw=1.3, label='Wind Cost')
    a.plot(hrs, pvd / PV_MAX * CURT_RATE, color='tab:green', lw=1.3, label='Solar Cost')
    a.plot(hrs, price, color='magenta', lw=1.8, label='BESS Cost')
    a.set_xlabel('Time (Hours)'); a.set_ylabel('Cost (£/MWh)')
    a.set_title('RES Curtailment Cost + BESS Dispatch Costs', fontweight='bold')
    a.set_xlim(0, 24); a.set_xticks(range(0, 25, 3)); a.set_ylim(0, 30)
    a.legend(fontsize=8, ncol=3, loc='upper center'); a.grid(alpha=0.3)

    a = ax[2]
    a.plot(hrs, wdd, color='tab:blue', lw=1.3, label='Wind Original')
    a.plot(hrs, wdd - cwt, '--', color='tab:blue', lw=1.1, label='Wind Curtailed')
    a.fill_between(hrs, wdd - cwt, wdd, color='tab:blue', alpha=0.20)
    a.plot(hrs, pvd, color='tab:green', lw=1.3, label='Solar Original')
    a.plot(hrs, pvd - cpv, '--', color='tab:green', lw=1.1, label='Solar Curtailed')
    a.fill_between(hrs, pvd - cpv, pvd, color='tab:green', alpha=0.25)
    a.plot(hrs, -PB, color='magenta', lw=1.6, label='BESS')
    a.axhline(0, color='k', lw=0.6)
    a.set_xlabel('Time (Hours)'); a.set_ylabel('Power (kW)')
    a.set_title('Microgrid Wind, Solar & BESS Output', fontweight='bold')
    a.set_xlim(0, 24); a.set_xticks(range(0, 25, 3))
    a.legend(fontsize=7, ncol=3, loc='upper left'); a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'fig_B_at_what_cost.png'), dpi=150)
    plt.close()


def fig_C(M, R, pv, wind, outdir, day):
    """FIGURE C — the legacy 2x2 layout, 24 h.  MPPT vs RO-ANN.
    Frequency / RES power / BESS power / cumulative COB."""
    lo, hi = day * 48, day * 48 + 48
    hrs = np.arange(48) * 0.5
    ra = (pv + wind)[lo:hi]
    FM, F4 = M['f'][lo:hi], R['f'][lo:hi]
    PM, P4 = M['pb'][lo:hi], R['pb'][lo:hi]
    curt = R['curt'][lo:hi]
    cM, c4 = np.cumsum(M['cost'][lo:hi]), np.cumsum(R['cost'][lo:hi])

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    a = ax[0, 0]
    a.plot(hrs, FM, color='tab:blue', lw=1.5, label='MPPT')
    a.plot(hrs, F4, color='tab:orange', lw=1.5, label='RO-ANN')
    a.set_xlabel('Time (hours)'); a.set_ylabel('Frequency (Hz)')
    a.set_title('Grid Frequency', fontweight='bold')
    a.set_xlim(0, 24); a.set_xticks(range(0, 25, 6)); a.legend(fontsize=8); a.grid(alpha=0.3)

    a = ax[0, 1]
    a.plot(hrs, ra, color='tab:green', lw=1.5, label='Available')
    a.plot(hrs, ra - curt, '--', color='tab:green', lw=1.2, label='Delivered')
    a.fill_between(hrs, ra - curt, ra, color='tab:red', alpha=0.30, label='Curtailed')
    a.set_xlabel('Time (hours)'); a.set_ylabel('Power (kW)')
    a.set_title('Total RES Power', fontweight='bold')
    a.set_xlim(0, 24); a.set_xticks(range(0, 25, 6)); a.legend(fontsize=8); a.grid(alpha=0.3)

    a = ax[1, 0]
    a.plot(hrs, -PM, color='tab:blue', lw=1.5, label='MPPT')
    a.plot(hrs, -P4, color='tab:orange', lw=1.6, label='RO-ANN')
    a.axhline(0, color='k', ls='--', lw=0.7)
    a.set_xlabel('Time (hours)'); a.set_ylabel('Power (kW)')
    a.set_title('BESS Power', fontweight='bold')
    a.set_xlim(0, 24); a.set_xticks(range(0, 25, 6)); a.legend(fontsize=8); a.grid(alpha=0.3)

    a = ax[1, 1]
    a.plot(hrs, cM, color='tab:blue', lw=1.6, label=f'MPPT  £{cM[-1]:.0f}')
    a.plot(hrs, c4, color='tab:orange', lw=1.6, label=f'RO-ANN  £{c4[-1]:.0f}')
    a.set_xlabel('Time (hours)'); a.set_ylabel('£')
    a.set_title('Total Cost of Balancing (COB)', fontweight='bold')
    a.set_xlim(0, 24); a.set_xticks(range(0, 25, 6)); a.legend(fontsize=8); a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'fig_C_implementation.png'), dpi=150)
    plt.close()


# ============================================================================
# SUMMARY
# ============================================================================
def summarise(name, o, pv, wind, load, has_curt):
    f, pb, soc = o['f'], o['pb'], o['soc']
    psg = SG_KW - R_GOV * (f - F_NOM) * P_BASE
    e_pv = o['c_pv'].sum() * DT / 1000 if has_curt else 0.0
    e_wt = o['c_wt'].sum() * DT / 1000 if has_curt else 0.0
    c_pv = (o['c_pv'] * DT / 1000 * (pv / PV_MAX * CURT_RATE)).sum() if has_curt else 0.0
    c_wt = (o['c_wt'] * DT / 1000 * (wind / WIND_MAX * CURT_RATE)).sum() if has_curt else 0.0
    sgf = np.abs(psg).sum() * DT / 1000 * SG_COST
    cob = o['cost'].sum()
    return dict(
        name=name,
        dis=pb[pb > 0].sum() * DT / 1000, chg=-pb[pb < 0].sum() * DT / 1000,
        fmax=f.max(), fmin=f.min(), swing=f.max() - f.min(),
        e_pv=e_pv, e_wt=e_wt, ens=e_pv + e_wt,
        c_pv=c_pv / 1000, c_wt=c_wt / 1000, c_curt=(c_pv + c_wt) / 1000,
        sgfuel=sgf / 1000, bess=(cob - sgf - c_pv - c_wt) / 1000, cob=cob / 1000,
        sgout=np.abs(psg).sum() * DT / 1000,
        railed=100 * ((soc <= 1) | (soc >= 99)).mean(),
        deep=100 * (soc < 5).mean(), socmn=soc.mean(),
        free=100 * (o['act'] == FREE).mean() if 'act' in o else np.nan,
        blkd=100 * (o['act'] == BLOCK_DIS).mean() if 'act' in o else np.nan,
        blkc=100 * (o['act'] == BLOCK_CHG).mean() if 'act' in o else np.nan)


# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    HORIZON   = 48      # steps.  48 = one day.  144 = three days.  336 = one week.
    DAY_FIG   = 109     # representative day for Figures B and C
    WEEK_FIG  = 0       # week for Figure A (both controllers start at SOC_INIT)

    here = os.path.dirname(os.path.abspath(__file__))
    out = here

    print('=' * 74)
    print(f'CH6 — RO-ANN  (horizon N = {HORIZON} steps = {HORIZON * DT:.0f} h)')
    print('=' * 74)

    wind = pd.read_csv(os.path.join(here, 'WIND_ANN.csv'), skiprows=[1]).iloc[:, 1].astype(float).values
    pv   = pd.read_csv(os.path.join(here, 'Solar_ANN.csv')).iloc[:, 1].astype(float).values
    load = pd.read_csv(os.path.join(here, 'Load_ANN.csv')).iloc[:, 1].astype(float).values
    n = len(load)

    # day-ahead peak load — indexed by CALENDAR DAY so the cost of any interval
    # is invariant with respect to horizon length
    plm = np.zeros(n)
    for d in range(n // 48 + 1):
        s, e = d * 48, min((d + 1) * 48, n)
        if e > s:
            plm[s:e] = load[s:e].max()
    plm = np.where(plm > 0, plm, 210.0)

    print('\nBESS price:  C_BESS_ref = %.0f  ->  C_min = %.0f,  C_util_ref = %.0f'
          % (C_BESS_REF, C_MIN, C_UTIL_REF))
    print('             decision price spans exactly £%.0f  ->  £%.0f\n'
          % (C_MIN, C_MIN + C_UTIL_REF))

    print('Running MPPT baseline ...')
    M = run_mppt(pv, wind, load, plm)
    M['c_pv'] = np.zeros(n); M['c_wt'] = np.zeros(n)

    print('Building cost tensors ...')
    T = build_tensors(pv, wind, load, plm)

    print(f'Running RO-ANN supervisor (N = {HORIZON}) ...')
    R = run_supervisor(T, HORIZON)

    sM = summarise('MPPT', M, pv, wind, load, has_curt=False)
    sR = summarise(f'RO-ANN N={HORIZON}', R, pv, wind, load, has_curt=True)

    print('\n' + '=' * 74)
    print(f"{'Metric':<30}{'MPPT':>14}{'RO-ANN':>14}")
    print('-' * 74)
    rows = [('Discharge (MWh)', 'dis', '{:.1f}'), ('Charge (MWh)', 'chg', '{:.1f}'),
            ('f_max (Hz)', 'fmax', '{:.3f}'), ('f_min (Hz)', 'fmin', '{:.3f}'),
            ('Frequency swing (Hz)', 'swing', '{:.3f}'),
            ('Solar curtailed (MWh)', 'e_pv', '{:.1f}'),
            ('Wind curtailed (MWh)', 'e_wt', '{:.1f}'),
            ('Curtailment cost (k£)', 'c_curt', '{:.2f}'),
            ('SG fuel (k£)', 'sgfuel', '{:.2f}'),
            ('BESS cost (k£)', 'bess', '{:.2f}'),
            ('TOTAL COB (k£)', 'cob', '{:.2f}'),
            ('SG output (MWh)', 'sgout', '{:.1f}'),
            ('SOC railed (% of year)', 'railed', '{:.0f}'),
            ('Below 5% SOC (% of year)', 'deep', '{:.0f}')]
    for lbl, k, fm in rows:
        print(f'{lbl:<30}{fm.format(sM[k]):>14}{fm.format(sR[k]):>14}')
    print(f"{'vs MPPT':<30}{'—':>14}{(sR['cob'] - sM['cob']) / sM['cob'] * 100:>13.2f}%")
    print(f"{'Supervisor FREE/blkD/blkC':<30}{'—':>14}"
          f"{f'{sR[chr(102)+chr(114)+chr(101)+chr(101)]:.0f}/{sR[chr(98)+chr(108)+chr(107)+chr(100)]:.0f}/{sR[chr(98)+chr(108)+chr(107)+chr(99)]:.0f}':>14}")
    print('=' * 74)

    print('\nGenerating figures ...')
    dM, d4 = fig_A(M, R, pv, wind, load, out, week_start=WEEK_FIG)
    fig_B(R, pv, wind, load, plm, out, day=DAY_FIG)
    fig_C(M, R, pv, wind, out, day=DAY_FIG)
    print(f'  fig_A_battery_preserved.png   (7 days: below 5% SOC — MPPT {dM:.0f}%, RO-ANN {d4:.0f}%)')
    print(f'  fig_B_at_what_cost.png        (24 h, day {DAY_FIG})')
    print(f'  fig_C_implementation.png      (24 h, day {DAY_FIG})')
    print('\nDone.')
