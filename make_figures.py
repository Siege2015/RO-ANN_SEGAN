"""
make_figures.py - Chapter 6 figures, called by run_sweep.py and run_model.py.
All figures 300 dpi with 10 pt text, drawn at page width (6.5 in); all at 6.5 in wide for a portrait page. Insert in Word at 100%.
"""
import os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import ch6_roann as M
LABELS = ['myopic', '1 day', '3 days', '1 week', '1.5 wks', '2 wks', '3 wks', '4 wks']
LABELS_AXIS = ['Myopic', '1\nday', '3\ndays', '1\nweek', '1.5\nwks', '2\nwks', '3\nwks', '4\nwks']   # horizon tick labels
DPI, FS = 300, 10
plt.rcParams.update({'axes.titlepad': 3, 'legend.borderpad': 0.3, 'legend.labelspacing': 0.25, 'legend.handlelength': 1.6, 'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS,
                     'ytick.labelsize': FS, 'legend.fontsize': FS, 'figure.titlesize': FS})
BLUE, PURP, GREY, PINK = '#1f77b4', '#9467bd', '#555555', 'magenta'


HORIZON_NAMES = {1: 'myopic', 48: 'one day', 144: 'three days', 336: 'one week', 504: '1.5 weeks', 672: 'two weeks',
                 1008: 'three weeks', 1344: 'four weeks'}

def horizon_name(N):
    """Horizon length in words for figure legends, e.g. 1344 half-hour intervals -> 'four weeks'."""
    if N in HORIZON_NAMES: return HORIZON_NAMES[N]
    d = N / 48
    return f'{d:g} days' if d >= 1 else f'{N / 2:g} hours'


# ------------------------------------------------------------------ figures
def letter_panels(ax):
    """Put (a), (b), (c) ... in front of each panel title, left to right then top to bottom."""
    for i, a in enumerate(np.ravel(ax)):
        if a.get_visible() and a.get_title():
            a.set_title(f'({chr(97 + i)}) {a.get_title()}', fontweight='bold', fontsize=a.title.get_fontsize())


def boxed(a, t, ec='k', loc=(0.99, 0.04)):
    a.text(*loc, t, transform=a.transAxes, ha='right', va='bottom', fontsize=FS - 2, fontweight='bold',
           bbox=dict(boxstyle='round', fc='white', ec=ec))

def day_axis(a):
    """Label the seven days of the case week 1 to 7 at mid-day, with light lines at the day boundaries."""
    a.set_xlim(1, 8); a.set_xticks(np.arange(1.5, 8, 1)); a.set_xticklabels([str(d) for d in range(1, 8)])
    for b in a.figure.axes:
        b.set_xticks(np.arange(1, 9), minor=True); b.tick_params(axis='x', which='minor', length=0)
        b.grid(axis='x', which='minor', color='0.85', lw=0.6); b.set_axisbelow(True)
    a.set_xlabel('Day')

def case_figures(pv, wind, load, plm, Mo, R, OUT, N_CASE=504):
    DT = M.DT; lo, hi = 0, 48 * 7; w = slice(lo, hi); days = 1 + np.arange(hi - lo) / 48
    res = pv + wind; lam = M.C_MIN + np.abs(res - load) / plm * M.C_UTIL_REF
    psg = lambda f: M.SG_KW - M.R_GOV * (f - M.F_NOM) * M.P_BASE
    lab = f'RO-ANN ({horizon_name(N_CASE)})'
    blk = R['act'][w] == M.BLOCK_DIS; pbf, pbr, pbm = R['pb_free'][w], R['pb'][w], Mo['pb'][w]
    withheld = np.sum(np.where(blk, np.maximum(pbf - pbr, 0), 0)) * DT
    curt_pv, curt_w = R['c_pv'][w].sum() * DT, R['c_wt'][w].sum() * DT
    def dispatch(a, col):
        a.fill_between(days, pbr, pbf, where=blk, color='tab:red', alpha=.3, label='withheld')
        a.plot(days, pbm, color=BLUE, lw=1.4, label='MPPT')
        a.plot(days, pbf, color=GREY, ls='--', lw=1.2, label='droop request (if free)')
        a.plot(days, pbr, color=col, lw=1.6, label=f'{lab}, delivered')
        a.axhline(0, color='k', lw=.6); a.set_ylabel('BESS power (kW)\n(+ discharge / − charge)')
        a.legend(loc='upper left', ncol=2, fontsize=FS - 2)
    # --- imbalance / price / state of charge figure
    dp = (M.SG_KW + res - load)[w]
    def shade(a):
        on = False
        for i, m in enumerate(blk):
            if m and not on: s0 = i; on = True
            if (not m or i == len(blk) - 1) and on: a.axvspan(days[s0], days[i], color='tab:red', alpha=.15, lw=0); on = False
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 6.0), sharex=True)
    a = ax[0]
    a.fill_between(days, 0, np.minimum(dp, 0), color='tab:red', alpha=.28, label='Deficit')
    a.fill_between(days, 0, np.maximum(dp, 0), color='tab:green', alpha=.28, label='Surplus')
    a.plot(days, dp, 'k', lw=.8); a.axhline(0, color='k', lw=.6); a.set_ylim(-145, 100)
    a.set_ylabel('Net power imbalance (kW)'); a.set_title('Net power imbalance', fontweight='bold'); a.legend(loc='upper left', ncol=2, fontsize=FS - 2)
    boxed(a, f'{np.sum(np.maximum(-dp, 0)) * DT:,.0f} kWh of deficit this week; the BESS holds {M.BESS_CAP:.0f} kWh', loc=(0.99, 0.80))
    a = ax[1]; shade(a)
    a.plot(days, lam[w], color=PINK, lw=1.4, label='BESS price'); a.plot([], [], color='tab:red', alpha=.2, lw=6, label='discharge withheld')
    a.set_ylim(0, 32); a.set_ylabel('BESS price (£/MWh)'); a.set_title('BESS price', fontweight='bold'); a.legend(loc='upper left', ncol=2, fontsize=FS - 2)
    if blk.any(): boxed(a, f'price while withheld: £{lam[w][blk].min():.1f}–£{lam[w][blk].max():.1f}/MWh (mean £{lam[w][blk].mean():.1f})')
    a = ax[2]; shade(a)
    a.fill_between(days, Mo['soc'][w], R['soc'][w], where=R['soc'][w] > Mo['soc'][w], color=PURP, alpha=.12, label='charge preserved')
    a.plot(days, Mo['soc'][w], color=BLUE, lw=1.4, label='MPPT'); a.plot(days, R['soc'][w], color=PURP, lw=1.4, label=lab)
    a.axhline(10, color='darkred', ls=':', lw=1); a.set_ylim(0, 100)
    a.set_ylabel('SoC (%)'); a.set_title('BESS SoC', fontweight='bold'); a.legend(loc='upper left', ncol=3, fontsize=FS - 2)
    boxed(a, f"Time below 10% SoC this week: MPPT {100*np.mean(Mo['soc'][w] < 10):.0f}%, RO-ANN {100*np.mean(R['soc'][w] < 10):.0f}%", ec='goldenrod', loc=(0.99, 0.30))
    day_axis(ax[-1]); plt.tight_layout(h_pad=0.4)
    letter_panels(ax); plt.savefig(os.path.join(OUT, 'Fig_case_week_imbalance_price_soc.png'), dpi=DPI); plt.close()
    # --- dispatch figure
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 6.0), sharex=True)
    a = ax[0]
    a.plot(days, wind[w] / M.WIND_MAX * M.CURT_RATE, color='tab:blue', lw=1.4, label='Wind curtailment')
    a.plot(days, pv[w] / M.PV_MAX * M.CURT_RATE, color='tab:green', lw=1.4, label='Solar curtailment')
    a.plot(days, lam[w], color=PINK, lw=1.6, label='BESS')
    a.axhline(M.SG_COST, color=GREY, lw=1.4, label=f'SG fuel £{M.SG_COST:.0f}')
    a.set_ylim(0, 64); a.set_ylabel('Marginal cost (£/MWh)'); a.set_title('Marginal cost of each resource', fontweight='bold')
    a.legend(loc='upper left', ncol=2, fontsize=FS - 2)
    a = ax[1]
    a.plot(days, wind[w], color='tab:blue', lw=1.4, label='Wind available'); a.plot(days, wind[w] - R['c_wt'][w], color='tab:blue', ls='--', lw=1.2, label='Wind delivered')
    a.plot(days, pv[w], color='tab:green', lw=1.4, label='Solar available'); a.plot(days, pv[w] - R['c_pv'][w], color='tab:green', ls='--', lw=1.2, label='Solar delivered')
    a.set_ylim(-5, 165); a.set_ylabel('RES power (kW)'); a.set_title(f'Renewable output and curtailment, {lab}', fontweight='bold')
    a.legend(loc='upper left', ncol=2, fontsize=FS - 2)
    boxed(a, f'{curt_pv + curt_w:.1f} kWh curtailed this week (solar {curt_pv:.1f}, wind {curt_w:.1f})')
    a = ax[2]; dispatch(a, PURP); a.set_ylim(-8, 52); a.set_title('BESS dispatch', fontweight='bold')
    boxed(a, f'{withheld:.0f} kWh withheld from the droop')
    day_axis(ax[-1]); plt.tight_layout(h_pad=0.4)
    letter_panels(ax); plt.savefig(os.path.join(OUT, 'Fig_case_week_dispatch.png'), dpi=DPI); plt.close()
    # --- withheld / frequency / SG figure
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 6.0), sharex=True)
    a = ax[0]; dispatch(a, PURP); a.set_ylim(-8, 52); a.set_title('BESS discharge withheld from the droop', fontweight='bold')
    boxed(a, f'{withheld:.0f} kWh withheld from the droop')
    a = ax[1]
    a.plot(days, Mo['f'][w], color=BLUE, lw=1.4, label='MPPT'); a.plot(days, R['f'][w], color=PURP, lw=1.4, label=lab)
    a.axhline(50, color=GREY, ls='--', lw=1); a.axhline(49.5, color='darkred', ls=':', lw=1.2)
    a.text(1.05, 49.51, 'Statutory limit', color='darkred', fontsize=FS - 2, va='bottom')
    a.set_ylim(49.45, 50.3); a.set_ylabel('Frequency (Hz)'); a.set_title('Grid frequency', fontweight='bold'); a.legend(loc='upper right', ncol=2, fontsize=FS - 2)
    boxed(a, f"Minimum frequency this week: MPPT {Mo['f'][w].min():.3f} Hz, RO-ANN {R['f'][w].min():.3f} Hz", ec='green')
    a = ax[2]; gM, gR = psg(Mo['f'][w]), psg(R['f'][w])
    a.fill_between(days, gM, gR, where=gR > gM, color='tab:red', alpha=.3, label='extra generation')
    a.plot(days, gM, color=BLUE, lw=1.4, label='MPPT'); a.plot(days, gR, color=PURP, lw=1.4, label=lab)
    a.set_ylim(55, 130); a.set_ylabel('SG output (kW)'); a.set_title('Synchronous generator output', fontweight='bold'); a.legend(loc='upper left', ncol=3, fontsize=FS - 2)
    boxed(a, f'{np.sum(gR - gM) * DT / 1000:+.2f} MWh extra generation over the week', ec='tab:red')
    day_axis(ax[-1]); plt.tight_layout(h_pad=0.4)
    letter_panels(ax); plt.savefig(os.path.join(OUT, 'Fig_case_week_withheld_freq_sg.png'), dpi=DPI); plt.close()
    # --- frequency duration curve
    fig, a = plt.subplots(figsize=(6.5, 3.0)); x = np.linspace(0, 100, len(Mo['f']))
    a.axhspan(49.8, 50.2, color='green', alpha=.06)
    a.plot(x, np.sort(Mo['f'])[::-1], color=BLUE, lw=1.6, label='MPPT')
    a.plot(x, np.sort(R['f'])[::-1], color=PURP, lw=1.6, label=lab)
    for yv, c, ls in [(50.2, 'green', '--'), (49.8, 'green', '--'), (50.5, 'red', ':'), (49.5, 'red', ':')]: a.axhline(yv, color=c, ls=ls, lw=1.2)
    a.axhline(50, color=GREY, lw=.6); a.set_xlim(0, 100)
    a.set_xlabel('Percentage of the year frequency is exceeded (%)'); a.set_ylabel('Microgrid frequency (Hz)')
    a.set_title('Frequency duration curve, frequency security over the year', fontweight='bold'); a.legend(loc='upper right')
    oM, oR = 100 * np.mean(np.abs(Mo['f'] - 50) > 0.2), 100 * np.mean(np.abs(R['f'] - 50) > 0.2)
    sM, sR = 100 * np.mean(Mo['soc'] < 5), 100 * np.mean(R['soc'] < 5)
    a.text(0.01, 0.04, f'Time outside operational band (49.8–50.2 Hz)\n  MPPT       {oM:.1f}%   (SoC < 5% for {sM:.0f}% of the year)\n  RO-ANN    {oR:.1f}%   (SoC < 5% for {sR:.0f}% of the year)',
           transform=a.transAxes, fontsize=FS - 2, va='bottom', bbox=dict(boxstyle='round', fc='#FFF8E1', ec='goldenrod'))
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f'Fig_frequency_duration_{horizon_name(N_CASE).replace(" ", "_")}.png'), dpi=DPI); plt.close()

def horizon_figure(cols, HORIZONS, OUT, name='Fig_horizon_effect.png'):
    """Cost of balancing (full width) above time below 10% SoC and mean SoC. 6.5 in wide for a portrait page."""
    Ns = list(HORIZONS); xs = np.arange(len(Ns))
    g = lambda key: [cols[h][key] for h in Ns]
    cob, adj = g('cob'), g('adj'); mo, ma = cols['MPPT']['cob'], cols['MPPT']['adj']
    b10, b10m = g('b10'), cols['MPPT']['b10']; ms, msm = g('meansoc'), cols['MPPT']['meansoc']
    k = int(np.argmin(adj)); dadj = 100 * (adj[k] - ma) / ma
    fig = plt.figure(figsize=(6.5, 6.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.62, wspace=0.32)
    a = fig.add_subplot(gs[0, :])
    a.fill_between(xs, cob, adj, color=PURP, alpha=.12)
    a.plot(xs, cob, '-o', color='tab:orange', lw=1.8, ms=5, label='Operating COB')
    a.plot(xs, adj, '-s', color=PURP, lw=1.8, ms=5, label='Degradation-adjusted COB')
    a.axhline(mo, color=BLUE, ls='--', lw=1.3, label=f'MPPT operating £{mo:.2f}k'); a.axhline(ma, color='teal', ls=':', lw=1.6, label=f'MPPT adjusted £{ma:.2f}k')
    a.plot(xs[k], adj[k], 'o', ms=13, mfc='none', mec='tab:red', mew=2)
    a.annotate(f'Adjusted minimum at {horizon_name(Ns[k])}\n{dadj:+.2f}% below MPPT'.replace('-', '\u2212'), (xs[k], adj[k]),
               xytext=(4.75, mo + 0.62 * (max(adj) - mo)), color='tab:red', fontweight='bold', fontsize=FS - 1,
               arrowprops=dict(arrowstyle='->', color='tab:red', lw=1.2))
    a.set_ylim(mo - 0.05, max(adj) + 0.06); a.set_ylabel('Total COB (k£)'); a.set_title('Cost of balancing', fontweight='bold')
    a.legend(loc='upper center', ncol=2, fontsize=FS - 1.5, frameon=True, framealpha=1, edgecolor='0.85')
    b = fig.add_subplot(gs[1, 0])
    b.plot(xs, b10, '-o', color=PURP, lw=1.8, ms=5, label='RO-ANN'); b.axhline(b10m, color=BLUE, ls='--', lw=1.3, label=f'MPPT {b10m:.1f}%')
    j = next(i for i, v in enumerate(b10) if v < 1)
    b.annotate(f'below 1% from\n{horizon_name(Ns[j])}', (xs[j], b10[j]), xytext=(xs[j] - 2.4, 20), fontsize=FS - 1, fontweight='bold', arrowprops=dict(arrowstyle='->', lw=1.1))
    b.set_ylim(-2, 45); b.set_ylabel('Time below 10% SoC\n(% of year)'); b.set_title('Time below 10% SoC', fontweight='bold'); b.legend(loc='upper right', fontsize=FS - 1.5)
    c = fig.add_subplot(gs[1, 1])
    c.plot(xs, ms, '-o', color='tab:green', lw=1.8, ms=5, label='RO-ANN'); c.axhline(msm, color='tab:green', ls='--', lw=1.3, label=f'MPPT {msm:.0f}%')
    c.axvline(k, color=GREY, ls=':', lw=1.4); c.text(k - 0.15, 95, f'cost optimum\n{horizon_name(Ns[k])}', ha='right', va='top', fontsize=FS - 1.5, fontweight='bold', color=GREY)
    c.set_ylim(0, 100); c.set_ylabel('Mean SoC (%)'); c.set_title('Mean SoC', fontweight='bold'); c.legend(loc='lower right', fontsize=FS - 1.5)
    for ax_, fs in ((a, FS - 1), (b, FS - 3), (c, FS - 3)):
        ax_.set_xticks(xs); ax_.set_xticklabels(LABELS_AXIS, fontsize=fs); ax_.grid(alpha=.3); ax_.set_xlabel('Prediction horizon')
    letter_panels(np.array([a, b, c]))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.95, bottom=0.1)
    plt.savefig(os.path.join(OUT, name), dpi=DPI); plt.close()


# ------------------------------------------------------------------ §6.7 summary figures (3 x 2 grids)
def _grid_panel(a, xs, v, mppt, title, yl, col, mk='o', vf=None):
    """Solid = perfect foresight; dotted with hollow markers = ANN forecast (if vf is given)."""
    a.plot(xs, v, '-' + mk, color=col, ms=4, lw=1.4, label='Perfect foresight' if vf is not None else 'RO-ANN')
    if vf is not None:
        a.plot(xs, vf, ':' + mk, color=col, ms=4, lw=1.6, mfc='white', label='ANN forecast')
    if mppt is not None: a.axhline(mppt, color='k', ls='--', lw=1, label='MPPT')
    a.set_title(title, fontweight='bold'); a.set_ylabel(yl); a.grid(alpha=.3)

def _grid_finish(ax, xs, Ns, path):
    for i, a in enumerate(ax.flat):
        a.set_xticks(xs); a.set_xticklabels(LABELS_AXIS if i >= len(ax.flat) - 2 else [], fontsize=FS - 2.5, va='top')
    for a in ax[-1]: a.set_xlabel('Prediction horizon')
    letter_panels(ax); plt.tight_layout(h_pad=0.6, w_pad=0.8); plt.savefig(path, dpi=DPI); plt.close()

def horizon_technical(cols, HORIZONS, OUT, cols_fc=None, name='Fig_horizon_technical.png'):
    """Technical metrics against the MPPT baseline. Without cols_fc: effect of horizon only (Fig_horizon_technical.png).
    cols_fc: the same metrics with the supervisor planning on the ANN forecast (drawn dotted)."""
    Ns = list(HORIZONS); xs = np.arange(len(Ns)); M0 = cols['MPPT']
    g = lambda k: [cols[h][k] for h in Ns]
    gf = (lambda k: [cols_fc[h][k] for h in Ns]) if cols_fc else (lambda k: None)
    thr = lambda c: c['dis'] + c['chg']
    fig, ax = plt.subplots(3, 2, figsize=(6.5, 6.4))
    a = ax[0, 0]
    a.plot(xs, g('fmax'), '-o', color='tab:blue', ms=4, lw=1.4, label='f_max')
    a.plot(xs, g('fmin'), '-s', color='tab:cyan', ms=4, lw=1.4, label='f_min')
    if cols_fc:
        a.plot(xs, gf('fmax'), ':o', color='tab:blue', ms=4, lw=1.6, mfc='white', label='f_max (ANN)')
        a.plot(xs, gf('fmin'), ':s', color='tab:cyan', ms=4, lw=1.6, mfc='white', label='f_min (ANN)')
    a.axhline(M0['fmax'], color='k', ls='--', lw=1, label='MPPT f_max')
    a.axhline(50.5, color='red', ls=':', lw=1, label='statutory'); a.axhline(49.5, color='red', ls=':', lw=1)
    a.set_ylim(49.4, 50.6); a.set_title('Frequency limits', fontweight='bold'); a.set_ylabel('Frequency (Hz)')
    a.grid(alpha=.3); a.legend(loc='center right', ncol=2, fontsize=FS - 2)
    _grid_panel(ax[0, 1], xs, [thr(cols[h]) for h in Ns], thr(M0), 'BESS throughput', 'Throughput (MWh)', 'tab:green',
                vf=[thr(cols_fc[h]) for h in Ns] if cols_fc else None)
    _grid_panel(ax[1, 0], xs, g('ens_tot'), M0['ens_tot'], 'Total curtailment', 'Curtailed (MWh)', 'tab:orange', vf=gf('ens_tot')); ax[1, 0].set_ylim(-2, 25)
    _grid_panel(ax[1, 1], xs, g('sg_out'), M0['sg_out'], 'Synchronous generation', 'SG output (MWh)', 'tab:brown', vf=gf('sg_out'))
    _grid_panel(ax[2, 0], xs, g('meansoc'), M0['meansoc'], 'Mean state of charge', 'Mean SoC (%)', 'tab:purple', vf=gf('meansoc'))
    _grid_panel(ax[2, 1], xs, g('b10'), M0['b10'], 'Time below 10% SoC', '% of year', 'tab:red', vf=gf('b10'))
    for a, loc in [(ax[0, 1], 'center right'), (ax[1, 0], 'center right'), (ax[1, 1], 'center right'),
                   (ax[2, 0], 'upper left'), (ax[2, 1], 'upper right')]: a.legend(loc=loc, fontsize=FS - 2)
    _grid_finish(ax, xs, Ns, os.path.join(OUT, name))

def horizon_economic(cols, HORIZONS, OUT, cols_fc=None, name='Fig_horizon_economic.png'):
    """Economic metrics against the MPPT baseline. cols_fc: the same metrics with the supervisor planning on the
    ANN forecast (drawn dotted). The adjusted COB is shown in Fig_horizon_effect.png only."""
    Ns = list(HORIZONS); xs = np.arange(len(Ns)); M0 = cols['MPPT']
    g = lambda k: [cols[h][k] for h in Ns]
    gf = (lambda k: [cols_fc[h][k] for h in Ns]) if cols_fc else (lambda k: None)
    pct = lambda vals: None if vals is None else [100 * (c - M0['cob']) / M0['cob'] for c in vals]
    fig, ax = plt.subplots(3, 2, figsize=(6.5, 6.4))
    _grid_panel(ax[0, 0], xs, g('cob'), M0['cob'], 'Cost of balancing', 'COB (k£)', 'tab:blue', vf=gf('cob'))
    _grid_panel(ax[0, 1], xs, pct(g('cob')), 0.0, 'COB increase against MPPT', 'ΔCOB (%)', 'tab:red', vf=pct(gf('cob')))
    _grid_panel(ax[1, 0], xs, g('sg_fuel'), M0['sg_fuel'], 'SG fuel cost', 'SG fuel (k£)', 'tab:orange', vf=gf('sg_fuel'))
    _grid_panel(ax[1, 1], xs, g('bess'), M0['bess'], 'BESS cost', 'BESS cost (k£)', 'tab:green', vf=gf('bess'))
    _grid_panel(ax[2, 0], xs, g('cc_tot'), M0['cc_tot'], 'Curtailment cost', 'Curtailment (k£)', 'tab:purple', vf=gf('cc_tot'))
    ax[2, 0].set_ylim(-0.03, max(0.36, 1.15 * max(g('cc_tot'))))
    _grid_panel(ax[2, 1], xs, g('E10'), M0['E10'], 'Discharge below 10% SoC', 'Discharge (MWh)', 'tab:pink', mk='s', vf=gf('E10'))
    for a, loc in [(ax[0, 0], 'upper right'), (ax[0, 1], 'upper right'), (ax[1, 0], 'center right'),
                   (ax[1, 1], 'center right'), (ax[2, 0], 'center right'), (ax[2, 1], 'center right')]: a.legend(loc=loc, fontsize=FS - 2)
    _grid_finish(ax, xs, Ns, os.path.join(OUT, name))

def frequency_duration_all(Mo, runs, OUT, Ns=None):
    """Fig_frequency_duration_all_horizons.png - yearly frequency duration curve, MPPT and every horizon from one day up."""
    Ns = Ns or [h for h in sorted(runs) if h >= 48]
    fig, a = plt.subplots(figsize=(6.5, 3.4)); xx = np.linspace(0, 100, len(Mo['f']))
    cm = plt.cm.viridis(np.linspace(0, .95, len(Ns)))
    a.axhspan(49.8, 50.2, color='green', alpha=.06)
    for c, h in zip(cm, Ns): a.plot(xx, np.sort(runs[h]['f'])[::-1], color=c, lw=1.1, label=horizon_name(h).capitalize())
    a.plot(xx, np.sort(Mo['f'])[::-1], 'k--', lw=1.6, label='MPPT')
    for yv, c, ls in [(50.2, 'green', '--'), (49.8, 'green', '--'), (50.5, 'red', ':'), (49.5, 'red', ':')]: a.axhline(yv, color=c, ls=ls, lw=1)
    a.set_xlim(0, 100); a.set_ylim(49.45, 50.55)
    a.set_xlabel('Percentage of the year frequency is exceeded (%)'); a.set_ylabel('Frequency (Hz)')
    a.set_title('Frequency duration curve across prediction horizons', fontweight='bold'); a.legend(loc='upper right', ncol=2, fontsize=FS - 3)
    ob = [100 * np.mean(np.abs(runs[h]['f'] - 50) > 0.2) for h in Ns]
    oM = 100 * np.mean(np.abs(Mo['f'] - 50) > 0.2)
    breach = (np.abs(Mo['f'] - 50) > 0.5).any() or any((np.abs(runs[h]['f'] - 50) > 0.5).any() for h in Ns)
    a.text(0.01, 0.04, f"Time outside 49.8–50.2 Hz: MPPT {oM:.1f}%, RO-ANN {min(ob):.1f}–{max(ob):.1f}%\n"
           + ('Statutory ±0.5 Hz breached' if breach else 'Statutory ±0.5 Hz never breached'),
           transform=a.transAxes, fontsize=FS - 2, va='bottom', bbox=dict(boxstyle='round', fc='#FFF8E1', ec='goldenrod'))
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'Fig_frequency_duration_all_horizons.png'), dpi=DPI); plt.close()
