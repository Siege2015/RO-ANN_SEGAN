# RO-ANN: Rolling-Horizon ANN Supervisory Control for Microgrid Frequency, Cost of Balancing and Battery Health

Code and inputs for the RO-ANN supervisory controller from the PhD thesis *Tertiary Frequency Control Accounting for Cost of Balancing and Battery Health in Renewable-Dominated Microgrids using Setpoint, Adaptive and Predictive Approaches* (L. O. Shobayo, University of Bradford).

The RO-ANN allows or blocks the charge and discharge of a battery energy storage system (BESS) every half-hour, using artificial neural network (ANN) forecasts of net power imbalance and dynamic cost models for the BESS and renewable curtailment. The model runs one year at half-hourly resolution and reports the settled frequency, the annual cost of balancing (COB) and BESS health metrics against a maximum power point tracking (MPPT) base case.

## Microgrid

- Synchronous generator (SG): 75 kW setpoint
- BESS: 100 kW / 300 kWh
- Wind turbine and PV: 100 kW each
- Half-hourly resolution over one year

## How to run

Python 3.10 or later.

```
pip install -r requirements.txt
python run_sweep.py            # all eight prediction horizons, perfect foresight and ANN forecast
python run_sweep.py --perfect-only   # about half the run time
python run_model.py 504        # MPPT and one horizon only (504 half-hours = 1.5 weeks)
```

On Windows, `RUN_ALL.bat` installs the requirements and runs the full sweep.

Results are written to `outputs/`: the workbook `ch6_horizon_sweep_results.xlsx` and the figures. No results are stored in the repository; they are produced by running the code.

## Expected headline results

| Case | Operating COB | Time below 10% SoC |
|---|---|---|
| MPPT base case | £28.30k | 33.8% |
| RO-ANN, 1.5-week horizon | £28.35k | 3.7% |

With BESS degradation below 10% SoC costed at £50/MWh, the adjusted COB is £28.41k for MPPT and £28.36k for the RO-ANN at 1.5 weeks (−0.17%).

## Files

| File | Purpose |
|---|---|
| `ch6_roann.py` | Microgrid model, cost models and RO-ANN supervisor |
| `run_model.py` | MPPT and one prediction horizon |
| `run_sweep.py` | All horizons, perfect foresight and ANN forecast |
| `make_figures.py` | Figures (300 dpi, 6.5 in wide) |
| `write_workbook.py` | Results workbook |
| `V4_Data_SG75_BESS100.csv` | One year of half-hourly load, wind and solar inputs |
| `forecasts/` | ANN forecasts of load, solar and wind |
| `PACKAGE_NOTES.txt` | Detailed package notes |

## Citation

If you use this code, please cite the thesis (see `CITATION.cff`) and:

L. O. Shobayo, C. D. Dao, R. Abd-Alhameed, S. A. Michael and N. D. Tuyen, "Adaptive Renewable Energy Curtailment for Low Inertia Microgrids," in *Proc. 2026 10th Int. Conf. Green Energy and Applications (ICGEA)*, 2026, pp. 209–214, doi: 10.1109/ICGEA69553.2026.11642908.

## Licence

MIT. See `LICENSE`.
