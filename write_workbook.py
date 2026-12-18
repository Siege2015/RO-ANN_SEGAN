"""
write_workbook.py - writes outputs/ch6_horizon_sweep_results.xlsx in the same layout as the
Chapter 5 table (Table5_AFRC_vs_MPPT.xlsx): a Technical tab and an Economic tab, dark-blue
header, light-blue merged category cells, centred numbers, bold COB rows and a footnote.
Two further tabs hold the forecast validation (perfect foresight vs ANN forecast).
"""
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

HDR_FILL = PatternFill('solid', fgColor='1F4E79'); HDR_FONT = Font(bold=True, color='FFFFFF')
CAT_FILL = PatternFill('solid', fgColor='DCE6F1'); CAT_FONT = Font(bold=True)
BOLD = Font(bold=True); THIN = Side(style='thin', color='BFBFBF')
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
LEFT = Alignment(horizontal='left', vertical='center', wrap_text=True)
CENTRE = Alignment(horizontal='center', vertical='center')


def _sheet(wb, title, header_rows, groups, note, widths=(22, 32, 11)):
    """header_rows: list of header lists; groups: list of (category, [(metric, [values], fmt, bold), ...])"""
    ws = wb.create_sheet(title)
    ncol = len(header_rows[0])
    for r, hdr in enumerate(header_rows, start=1):
        for c, v in enumerate(hdr, start=1):
            cell = ws.cell(row=r, column=c, value=v)
            cell.fill, cell.font, cell.border = HDR_FILL, HDR_FONT, BORDER
            cell.alignment = LEFT if c <= 2 else CENTRE
    r = len(header_rows) + 1
    for cat, metrics in groups:
        r0 = r
        for metric, vals, fmt, bold in metrics:
            ws.cell(row=r, column=1, value=cat if r == r0 else None)
            m = ws.cell(row=r, column=2, value=metric); m.alignment, m.border = LEFT, BORDER
            if bold: m.font = BOLD
            for c, v in enumerate(vals, start=3):
                if isinstance(v, float): v = round(v, 3)          # stored to 3 dp, as in the Chapter 5 table
                cell = ws.cell(row=r, column=c, value=v)
                cell.alignment, cell.border = CENTRE, BORDER
                if isinstance(v, (int, float)) and fmt: cell.number_format = fmt
                if bold: cell.font = BOLD
            r += 1
        if r - 1 > r0: ws.merge_cells(start_row=r0, start_column=1, end_row=r - 1, end_column=1)
        a = ws.cell(row=r0, column=1); a.fill, a.font, a.alignment = CAT_FILL, CAT_FONT, LEFT
        for rr in range(r0, r): ws.cell(row=rr, column=1).border = BORDER
    if note:
        r += 1
        ws.cell(row=r, column=1, value=note).alignment = Alignment(wrap_text=True, vertical='top')
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncol)
        ws.row_dimensions[r].height = 15 * (1 + len(note) // 110)
    for c in range(1, ncol + 1):
        ws.column_dimensions[get_column_letter(c)].width = widths[min(c, 3) - 1]
    ws.freeze_panes = ws.cell(row=len(header_rows) + 1, column=3)
    return ws


def write_results(path, cols, HORIZONS, LABELS, fc=None, deg_rate=50.0):
    keys = ['MPPT'] + list(HORIZONS)
    M0 = cols['MPPT']
    row = lambda k: [cols[h][k] for h in keys]
    pct = lambda k, base: ['—'] + ['{:+.2f}%'.format(100 * (cols[h][k] - base) / base) for h in HORIZONS]
    hdr = [['Category', 'Metric', 'MPPT'] + [f'N={h}' for h in HORIZONS],
           ['', '', '—'] + list(LABELS)]
    F1, F2, F3, F0 = '0.0', '0.00', '0.000', '0'

    technical = [
        ('Energy Not Supplied',    [('Solar (MWh)', row('ens_pv'), F3, False), ('Wind (MWh)', row('ens_wt'), F3, False), ('Total (MWh)', row('ens_tot'), F3, False)]),
        ('Synchronous Generation', [('SG output (MWh)', row('sg_out'), F3, False)]),
        ('BESS Throughput',        [('Discharge (MWh)', row('dis'), F3, False), ('Charge (MWh)', row('chg'), F3, False),
                                    ('Throughput (MWh)', [cols[h]['dis'] + cols[h]['chg'] for h in keys], F3, False)]),
        ('Supervisor Action',      [('Free (% of intervals)', ['—'] + [cols[h]['free'] for h in HORIZONS], F1, False),
                                    ('Block discharge (% of intervals)', ['—'] + [cols[h]['bdis'] for h in HORIZONS], F1, False),
                                    ('Block charge (% of intervals)', ['—'] + [cols[h]['bchg'] for h in HORIZONS], F1, False)]),
        ('State of Charge',        [('Mean SoC (%)', row('meansoc'), F3, False), ('Time railed (% of year)', row('railed'), F3, False),
                                    ('Time below 5% SoC (% of year)', row('b5'), F3, False), ('Time below 10% SoC (% of year)', row('b10'), F3, False),
                                    ('Discharge below 10% SoC (MWh)', row('E10'), F3, False)]),
        ('Frequency Limits',       [('Maximum frequency, f_max (Hz)', row('fmax'), F3, False), ('Minimum frequency, f_min (Hz)', row('fmin'), F3, False),
                                    ('Frequency swing (Hz)', row('swing'), F3, False)]),
    ]
    economic = [
        ('Curtailment Cost',  [('Solar curtailment cost (£k)', row('cc_pv'), F3, False), ('Wind curtailment cost (£k)', row('cc_wt'), F3, False),
                               ('Total curtailment cost (£k)', row('cc_tot'), F3, False)]),
        ('Cost of Balancing', [('SG fuel cost (£k)', row('sg_fuel'), F3, False), ('BESS cost (£k)', row('bess'), F3, False),
                               ('Total COB (£k)', row('cob'), F3, True), ('vs MPPT', pct('cob', M0['cob']), None, False),
                               (f'Degradation cost @ £{deg_rate:.0f}/MWh (£k)', row('deg'), F3, False),
                               ('Adjusted COB (£k)', row('adj'), F3, True), ('vs MPPT (adjusted)', pct('adj', M0['adj']), None, False)]),
    ]
    tnote = ('MPPT = no supervisor (BESS droop always free); N = RO-ANN prediction horizon in half-hour steps, perfect foresight on the '
             'HOMER Pro profiles. f_min = 49.566 Hz in every case (curtailment acts on over-frequency only). SoC metrics use the SoC at '
             'the start of each half-hour; railed = SoC at 0% or 100%. Supervisor action = share of the year each action was committed.')
    enote = ('Cost rates: SG £40/MWh; BESS at its dynamic price (C_min + lambda, £5–25/MWh) plus the idle-availability fee; RES curtailment '
             'at its dynamic price (25 x capacity factor, £/MWh); delivered RES is free. Adjusted COB adds degradation (discharge below 10% SoC x '
             f'£{deg_rate:.0f}/MWh). MPPT here is costed on the same dynamic BESS price, hence £28.30k rather than the £26.99k static-price baseline of Chapters 4 and 5.')

    wb = openpyxl.Workbook(); wb.remove(wb.active)
    _sheet(wb, 'Technical', hdr, technical, tnote)
    _sheet(wb, 'Economic', hdr, economic, enote)

    if fc and 'ann' in fc:
        ann = fc['ann']
        vhdr = [['Case', 'Horizon', 'COB (£k)', 'Adjusted COB (£k)', 'Time below 10% SoC (%)', 'Discharge below 10% SoC (MWh)', 'Mean SoC (%)']]
        def vrow(name, h, c): return (name, [h, c['cob'], c['adj'], c['b10'], c['E10'], c['meansoc']], F3, False)
        vgroups = [('MPPT', [vrow('—', '—', M0)])]
        for H in HORIZONS:
            vgroups.append((f'N={H}', [vrow('Perfect foresight', 'Perfect', cols[H]), vrow('ANN forecast', 'ANN', ann[H])]))
        # reuse _sheet: column 1 = horizon group, column 2 = case
        ws = _sheet(wb, 'Forecast validation', [['Horizon', 'Case', 'COB (£k)', 'Adjusted COB (£k)', 'Time below 10% SoC (%)',
                                                 'Discharge below 10% SoC (MWh)', 'Mean SoC (%)']],
                    [(g, [(m[1][0] if m[0] == '—' else m[0], m[1][1:], m[2], m[3]) for m in ms]) for g, ms in vgroups],
                    'Perfect foresight: the supervisor plans on the HOMER Pro profiles themselves. ANN forecast: the supervisor plans on the '
                    'ANN-predicted solar, wind and load; the plant always settles on the HOMER Pro profiles. Same cost model as the Economic tab.',
                    widths=(14, 18, 14))
        fkeys = [('cob', 'COB (£k)'), ('adj', 'Adjusted COB (£k)'), ('b10', 'Time below 10% SoC (% of year)'),
                 ('E10', 'Discharge below 10% SoC (MWh)'), ('meansoc', 'Mean SoC (%)'), ('sg_out', 'SG output (MWh)'),
                 ('ens_tot', 'Energy not supplied (MWh)'), ('fmax', 'Maximum frequency, f_max (Hz)')]
        fgroups = [('Perfect foresight', [(lab, [M0[k]] + [cols[H][k] for H in HORIZONS], F3, False) for k, lab in fkeys]),
                   ('ANN forecast', [(lab, [M0[k]] + [ann[H][k] for H in HORIZONS], F3, False) for k, lab in fkeys])]
        _sheet(wb, 'Forecast sweep', hdr, fgroups, 'Every horizon, both supervisors; the dotted lines in Fig_horizon_technical / Fig_horizon_economic.')
    wb.save(path)
    return path
