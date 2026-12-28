# Online lead-wise blending for photovoltaic power forecasting

Code of an article under review. The reference will be added here when it is
published.

The method (OLB, online lead-wise blend) combines two forecasts: LightGBM driven
by GFS weather forecasts and Chronos-2 used without training. Each lead time has
its own convex weights, and they are updated every day with the errors observed
in the last 60 days. The code covers the method, 18 individual forecasts to
compare with, prediction intervals, simulated outages of the weather forecast,
satellite inputs and transfer between plants.

## Install

Python 3.11. The versions in `requirements.txt` are the ones used in the article.

```
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest
```

The tests use synthetic plants and need no data. The sequence models need
PyTorch; a GPU is only needed for the tasks listed by `--gpu` below.

Data go to `$PVF_DATA` (default `~/pvf_data`) and results to `$PVF_RESULTS`
(default `~/pvf_results`).

## Data

Nothing is redistributed here. The three sources are downloaded with:

| Source | Command | Needs |
|---|---|---|
| PV production, six systems in Spain, 5 min ([PVOutput](https://pvoutput.org)) | `python -m pvf.data.pvoutput` | PVOutput account with donation mode, about 20 h |
| GFS 0.25° forecasts, NCAR archive [d084001](https://doi.org/10.5065/D65D8PWK) | `python -m pvf.data.ncar download` and again with `--store long` | about 13 h and 3.5 GB for the first part |
| CAMS satellite irradiance, 9x9 points per plant ([ADS](https://doi.org/10.24381/5cab0912)) | `python -m pvf.data.cams download` | ADS account and `~/.cdsapirc`; only for the satellite experiment |

All downloads can be stopped and resumed. Then build the inputs:

```
python -m pvf.data.targets          # quality control, clock corrections, normalized power
python -m pvf.data.gfs              # per-plant GFS features
python -m pvf.data.gfs --long       # longer leads, for the outage experiment
python -m pvf.data.cams features    # only for the satellite experiment
```

`configs/plants.json` gives the coordinates rounded to 0.01°, because these are
small private systems. The article used the exact ones, so solar angles and CAMS
points differ slightly. For LightGBM at P1 and 1 h, rounding moved the nRMSE of
the long block from 0.1813 to 0.1815 and left fold f4 at 0.1167.

## Forecasting tasks

| Name | Step | Issued | Horizon | GFS run |
|---|---|---|---|---|
| `id15` | 15 min | every hour | 15 min to 6 h | newest run available for every lead |
| `id1h` | 1 h | every hour | 1 to 6 h | same |
| `da` | 1 h | 10 UTC on day D | all of D+1 | 00Z of D |

A run counts as available 5 h after its nominal time. Evaluation uses six
expanding-window folds (`f0` to `f5`, November 2021 to April 2023) and a separate
block of five months without refitting (`long`). The 60 days before each block
are used for early stopping, calibration and the initial weights.

## Experiments

`configs/plan.yaml` lists every experiment. A task is one (experiment, task,
model); finished files are skipped, so any command can be repeated.

```
python -m pvf.run exp E1                      # one experiment
python -m pvf.run list E1 E5 --gpu            # its tasks, to send them to a queue
python -m pvf.run one E1 id1h lgbm            # a single task
python -m pvf.blend                           # combinations, after E1, E5, E6, E7 and E8
```

`bash scripts/run_all.sh` runs everything in order. In the article this took
several days on a cluster.

| Experiment | Question | In the article |
|---|---|---|
| E1, E4, E5 | individual forecasts: references, tabular, sequence and global models | Tables 3, 4, D.1 and E.1; Figs. 2 and D.1 |
| E9 | the proposed blend and other ways to combine | Tables 3 to 5; Figs. 3 and 4 |
| E7 | quantile forecasts and conformal intervals | Table 6; Fig. 5 |
| E2, E2o | filling gaps in the weather forecast, and simulated outages | Table B.2; Fig. 6 |
| E3 | feature selection | Table B.1 |
| E6 | satellite irradiance as an input | Table 7 |
| E8 | training on other plants | Table 7 |

## Tables and figures

```
for e in "E1 E4 E5 E9" E7 E6 E8 E3 E2 "E1 E2o"; do python -m pvf.report $e; done
python -m pvf.analysis
python -m pvf.tables        # LaTeX rows, in $PVF_RESULTS/report/article
python -m pvf.article       # figures, same folder
```

In the code the proposed method is called `blend_chronos_w60`, its quantile
version `blend_q_w60` and the version with fixed weights `blend_chronos`.

## Repeating the results

On a GPU, CNN-LSTM, NHITS and the satellite fusion models do not repeat exactly,
even with the same seed. In our reruns of one fold, their mean nRMSE differed by
up to 0.005. The other GPU models gave identical forecasts.

## License

GPL-3.0, see `LICENSE`. The data keep the terms of their providers: GFS and CAMS
are CC BY 4.0, and PVOutput records may not be redistributed.
