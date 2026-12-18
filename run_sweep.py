#!/usr/bin/env python3
"""
run_sweep.py - reproduce the horizon-sweep tables (Table 15 technical, Table 16 economic)
and every Chapter 6 results figure in one run.

Builds the cost tensors once, runs the MPPT baseline and the RO-ANN at eight
prediction horizons, writes every metric to outputs/ch6_horizon_sweep_results.xlsx
(Technical and Economic tabs) and draws all the figures into outputs/.

    pip install numpy pandas openpyxl matplotlib
    python run_sweep.py                  # perfect foresight + ANN forecast (all horizons)
    python run_sweep.py --perfect-only   # perfect foresight only (about half the time)

Runtime: the tensor build is ~80 s; the long horizons (N=1008, 1344) are the
slow runs. Perfect foresight alone takes roughly 15-25 min; with the ANN
forecast runs the full job is about twice that.
"""
import time, sys
import numpy as np, pandas as pd
import os
import ch6_roann as M
import make_figures as FIG
import write_workbook as WB
OUT = 'outputs'

DEG_RATE = 50.0   # £/MWh, degradation charge on throughput below 10% SOC (ex-post)
HORIZONS = [1, 48, 144, 336, 504, 672, 1008, 1344]
VALIDATION_HORIZONS = HORIZONS   # forecast-validation table: every horizon
LABELS   = ['myopic', '1 day', '3 days', '1 week', '1.5 wks', '2 wks', '3 wks', '4 wks']

def load_inputs(path='V4_Data_SG75_BESS100.csv'):
    df = pd.read_csv(path)
    load = df['Load'].astype(float).values
    pv   = df['Solar'].astype(float).values
    wind = df['Wind'].astype(float).values
    n = len(load); plm = np.zeros(n)
    for d in range(n // 48 + 1):
        s, e = d * 48, min((d + 1) * 48, n)
        if e > s: plm[s:e] = load[s:e].max()
    return pv, wind, load, np.where(plm > 0, plm, 210.0)

def daily_max(x):
    """P_load,max(d): the calendar-day maximum of a load series, repeated over the day."""
    p = np.zeros(len(x))
    for d in range(len(x) // 48 + 1):
        s, e = d * 48, min((d + 1) * 48, len(x))
        if e > s: p[s:e] = x[s:e].max()
    return np.where(p > 0, p, 210.0)

def load_forecasts(kind, pv, wind, load, folder='forecasts'):
    """Series the supervisor PLANS on when it does not have perfect foresight:
    the trained ANN predictions (forecasts/*_ANN_Predicted.csv, second column).
    The day-ahead load maximum in the BESS price is taken from the forecast load."""
    if kind != 'ann':
        raise ValueError(kind)
    rd = lambda f: pd.read_csv(os.path.join(folder, f)).iloc[:, 1].astype(float).values
    l, s_, w = rd('Load_ANN_Predicted.csv'), rd('Solar_ANN_Predicted.csv'), rd('Wind_ANN_Predicted.csv')
    return s_, w, l, daily_max(l)

def metrics(r, pv, wind, supervised):
    soc, pb, f = r['soc'], r['pb'], r['f']
    DT = M.DT
    P_sg = M.SG_KW - M.R_GOV * (f - M.F_NOM) * M.P_BASE
    sg_out = P_sg.sum() * DT / 1000.0
    sg_fuel = (np.abs(P_sg) * DT / 1000.0 * M.SG_COST).sum() / 1000.0
    if supervised:
        ens_pv = r['c_pv'].sum() * DT / 1000.0
        ens_wt = r['c_wt'].sum() * DT / 1000.0
        cc_pv = (r['c_pv'] * DT / 1000.0 * (pv / M.PV_MAX * M.CURT_RATE)).sum() / 1000.0
        cc_wt = (r['c_wt'] * DT / 1000.0 * (wind / M.WIND_MAX * M.CURT_RATE)).sum() / 1000.0
        act = r['act']
        free = 100 * (act == 0).mean(); bdis = 100 * (act == 1).mean(); bchg = 100 * (act == 2).mean()
    else:
        ens_pv = ens_wt = cc_pv = cc_wt = 0.0
        free = bdis = bchg = np.nan
    cob = r['cost'].sum() / 1000.0
    bess_cost = cob - sg_fuel - (cc_pv + cc_wt)
    E10 = pb[(pb > 0) & (soc < 10)].sum() * DT / 1000.0
    deg = DEG_RATE * E10 / 1000.0
    return dict(
        dis=pb[pb > 0].sum() * DT / 1000.0, chg=-pb[pb < 0].sum() * DT / 1000.0,
        fmax=f.max(), fmin=f.min(), swing=f.max() - f.min(),
        ens_pv=ens_pv, ens_wt=ens_wt, ens_tot=ens_pv + ens_wt,
        cc_pv=cc_pv, cc_wt=cc_wt, cc_tot=cc_pv + cc_wt,
        sg_fuel=sg_fuel, bess=bess_cost, cob=cob,
        E10=E10, deg=deg, adj=cob + deg,
        sg_out=sg_out, meansoc=soc.mean(),
        railed=100 * ((soc <= 0.01) | (soc >= 99.99)).mean(),
        b5=100 * (soc < 5).mean(), b10=100 * (soc < 10).mean(),
        free=free, bdis=bdis, bchg=bchg)

if __name__ == '__main__':
    pv, wind, load, plm = load_inputs()
    t = time.time(); T = M.build_tensors(pv, wind, load, plm)
    print(f"tensors built [{time.time()-t:.0f}s]")
    os.makedirs(OUT, exist_ok=True)
    Mo = M.run_mppt(pv, wind, load, plm)
    cols = {'MPPT': metrics(Mo, pv, wind, False)}
    runs = {}
    for H in HORIZONS:
        t = time.time(); runs[H] = M.run_supervisor(T, H); cols[H] = metrics(runs[H], pv, wind, True)
        print(f"N={H:<5d} COB {cols[H]['cob']:.2f}k | below-10% {cols[H]['b10']:.1f}% [{time.time()-t:.0f}s]", flush=True)

    # ---- forecast validation: plan on the ANN forecast, settle on the HOMER Pro series
    fc = {}
    if '--perfect-only' not in sys.argv:
        for kind in ['ann']:
            t = time.time(); Tf = M.build_tensors(*load_forecasts(kind, pv, wind, load))
            print(f"{kind} forecast tensors built [{time.time()-t:.0f}s]")
            fc[kind] = {'MPPT': cols['MPPT']}
            for H in HORIZONS:
                t = time.time(); fc[kind][H] = metrics(M.run_supervisor(Tf, H, T_plant=T), pv, wind, True)
                print(f"{kind:<11s} N={H:<5d} COB {fc[kind][H]['cob']:.2f}k | below-10% {fc[kind][H]['b10']:.1f}% [{time.time()-t:.0f}s]", flush=True)

    # ---- results workbook, same layout as the Chapter 5 table (Technical / Economic tabs)
    WB.write_results(os.path.join(OUT, 'ch6_horizon_sweep_results.xlsx'), cols, HORIZONS, LABELS, fc, DEG_RATE)
    print('\nwrote outputs/ch6_horizon_sweep_results.xlsx (tabs: Technical, Economic' + (', Forecast validation, Forecast sweep)' if fc else ')'))
    # every Chapter 6 results figure, from this one run
    ann = fc.get('ann')                                   # dotted lines = supervisor planning on the ANN forecast
    FIG.horizon_technical(cols, HORIZONS, OUT)            # effect of horizon: technical metrics (3 x 2)
    FIG.horizon_economic(cols, HORIZONS, OUT)             # effect of horizon: economic metrics (3 x 2)
    if ann:                                               # sensitivity to forecast: same panels with the ANN forecast dotted
        FIG.horizon_technical(cols, HORIZONS, OUT, ann, 'Fig_forecast_sensitivity_technical.png')
        FIG.horizon_economic(cols, HORIZONS, OUT, ann, 'Fig_forecast_sensitivity_economic.png')
    FIG.frequency_duration_all(Mo, runs, OUT)             # §6.7 frequency duration curve, all horizons
    FIG.horizon_figure(cols, HORIZONS, OUT)               # COB / below-10% / mean SOC summary
    FIG.case_figures(pv, wind, load, plm, Mo, runs[504], OUT, 504)     # §6.6 case-study week, 1.5-week horizon
    print('wrote figures to outputs/:')
    for f in ['Fig_horizon_technical.png', 'Fig_horizon_economic.png'] + (['Fig_forecast_sensitivity_technical.png', 'Fig_forecast_sensitivity_economic.png'] if ann else []) + ['Fig_frequency_duration_all_horizons.png',
              'Fig_horizon_effect.png', 'Fig_case_week_imbalance_price_soc.png', 'Fig_case_week_dispatch.png',
              'Fig_case_week_withheld_freq_sg.png', 'Fig_frequency_duration_1.5_weeks.png']: print('   ', f)
    # console echo of the two headline rows
    order = ['MPPT'] + HORIZONS
    print('Total COB  :', ' '.join('{:.2f}'.format(cols[k]['cob']) for k in order))
    print('below-10%  :', ' '.join('{:.1f}'.format(cols[k]['b10']) for k in order))
