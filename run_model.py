#!/usr/bin/env python3
"""
run_model.py - quick check of the Chapter 6 RO-ANN model.
Runs the MPPT baseline plus one chosen horizon over the simulated year.

    pip install numpy pandas
    python run_model.py            # MPPT + N=504 (cost optimum)
    python run_model.py 1008       # MPPT + a chosen horizon N

Expected (verified, canonical Table 9 basis with the idle-availability fee):
    MPPT    COB 28.30k | below-10% 33.8% | f_min 49.566
    N=504   COB 28.35k | below-10%  3.7% | f_min 49.566
"""
import sys, time
import numpy as np, pandas as pd
import ch6_roann as M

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

def summarise(name, r):
    soc, pb = r['soc'], r['pb']
    print(f"  {name:<7s} COB {r['cost'].sum()/1000:7.2f}k | "
          f"below-10% {100*(soc<10).mean():5.1f}% | below-5% {100*(soc<5).mean():5.1f}% | "
          f"f_min {r['f'].min():.3f} | discharge {pb[pb>0].sum()*M.DT/1000:5.2f} MWh")

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 504
    pv, wind, load, plm = load_inputs()
    print(f"Constants: SG {M.SG_KW}kW setpoint | BESS {M.BESS_POWER}kW/{M.BESS_CAP}kWh | "
          f"C_min {M.C_MIN} C_util {M.C_UTIL_REF} k_deg {M.K_DEG} beta {M.BETA} | dt {M.DT}h")
    t = time.time(); T = M.build_tensors(pv, wind, load, plm)
    print(f"Cost tensors built [{time.time()-t:.0f}s]")
    print("Results:")
    Mo = M.run_mppt(pv, wind, load, plm); R = M.run_supervisor(T, N)
    summarise('MPPT',  Mo)
    summarise(f'N={N}', R)
    import os, make_figures as FIG
    os.makedirs('outputs', exist_ok=True)
    FIG.case_figures(pv, wind, load, plm, Mo, R, 'outputs', N)
    print(f'Case-study figures for N={N} written to outputs/')
