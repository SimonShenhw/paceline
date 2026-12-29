# paceline

Physics-informed Bayesian cycling-performance prediction with multi-rider rotation optimization.

End-to-end portfolio project. Three load-bearing pieces:

1. **Hierarchical Bayesian parameter estimation** (NumPyro / NUTS) — rolling resistance (Crr) and aerodynamic drag (CdA): a single-ride model with one Crr per road surface, and a multi-ride model that partially pools CdA across rides.
2. **Multi-agent convex paceline optimization** (CVXPY) — minimize the worst rider's average power relative to critical power, at a shared group speed, with Blocken-style drafting coefficients.
3. **Physics-grounded forward model** (Martin et al. 1998) with Open-Meteo wind projected onto each segment's direction.

## Status

All the phases below are done, and the model is calibrated on real rides:

- **Physics core + loaders** - Martin et al. (1998) forward model, FIT/GPX ingestion, segments of
  roughly equal length.
- **Hierarchical Bayesian estimation** (NumPyro / NUTS) - per-ride CdA with partial pooling and one
  shared Crr, **calibrated on 7 real logged rides** with wind-height scaling. The model can also fit
  one Crr per road surface, but that is only tested on synthetic rides.
  `scripts/calibrate_real_ride.py` saves trace and posterior plots for each ride in
  `data/processed/figures/` (not in this repo). With at least two qualifying rides, it adds
  a joint fit (with a posterior plot) and a hierarchical fit (samples only).
- **Wind integration** - Open-Meteo wind projected onto per-segment bearing.
- **Rotation optimization** (CVXPY) - an LP for N riders optimizes how each rider splits time
  among positions on each segment. It doesn't specify the order of rotations.
  The demo team is made up; it does not use the calibrated values yet.

About 2,800 lines of source and 94 test functions across 12 files. CI runs ruff, mypy and pytest
(tests on ubuntu/windows/macos x py3.12/3.13).

**Known gap:** no held-out predictive-accuracy number has been computed yet. The posteriors are
calibrated against real rides, but their out-of-sample prediction error is unquantified, so no
accuracy figure is claimed anywhere in this repo. Quantifying it is the next task.

## Quick start

```powershell
# 1) Use Python 3.12 or 3.13. 3.12 is the project default.
#    Conda path (recommended — matches the rest of your ML stack):
conda create -n paceline python=3.12 -y
conda activate paceline

#    Or with venv if you have a 3.12 binary on PATH:
#    Windows:       py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1
#    macOS / Linux: python3.12 -m venv .venv && source .venv/bin/activate

# 2) Install in editable mode with the dev, ml, geo and viz extras
pip install -U pip
pip install -e ".[dev,ml,geo,viz]"

# 3) Hooks (need Python 3.12; commit with this environment activated: the mypy hook uses it)
pre-commit install

# 4) Run tests
pytest -v
```

GPU JAX (CUDA 13, Linux or WSL2 only): install `jax[cuda13]` separately after the base install. Phase 0/1 don't need it.

## Layout

```
src/paceline/
  core/         physics + constants                    [Phase 0/1]
  data/         FIT / GPX loaders, segments            [Phase 0/1]
  calibration/  hierarchical Bayes (NumPyro)           [Phase 2]
  weather/      Open-Meteo client, wind projection     [Phase 5]
  optim/        paceline rotation (CVXPY)              [Phase 4/6]
  api/          empty, not built yet
tests/          pytest with synthetic fixtures
notebooks/      empty for now
scripts/        calibration, wind and rotation runs; FIT file inspection
data/           raw / processed (gitignored)
```

## Phases

| Phase | What was built |
|------:|:---------------|
| 0 | project setup, FIT / GPX loaders, first version of the physics model |
| 1 | physics in JAX (forward and inverse), trajectory simulator, segments |
| 2 | hierarchical Bayes Crr / CdA estimation |
| 3 | end-to-end pipeline: track → segments → posterior and plots |
| 4 | two-rider rotation as a CVXPY LP |
| 5 | Open-Meteo wind, projected onto segment bearing |
| 6 | N-rider rotation with drafting by position |

Not built yet: bulk download of public rides, road surfaces from OpenStreetMap, elevation from a DEM,
an API and a dashboard.

## Data sources

- **Open-Meteo** — historical + forecast weather, no API key. Calibration fetches the wind for each
  ride and skips the ride if that fails; `--no-wind` assumes calm conditions instead.
- **Your own rides** — FIT files with timestamps, speed, power, altitude and GPS coordinates, in `data/raw/`.
  A ride needs at least 20 segments (about 300 m each by default) that pass the quality checks.
  Calibrate one with `python scripts/calibrate_real_ride.py data/raw/morning_ride.fit --mass 96`,
  where `--mass` is rider, bike and gear in kg (default 96); add `--no-wind` when offline.
  GPX files load too, but the loader doesn't read speed, so they can't be calibrated yet.

Planned, not used yet: GoldenCheetah OpenData (`osf.io/6hfpz`), OpenStreetMap / Overpass (`surface=*` tags), Copernicus DEM 30 m, Strava API.

## Testing & quality gates

```powershell
ruff check . ; ruff format --check .
mypy
pytest --cov=paceline -m "not network and not gpu"
```

On every push and pull request to main, CI runs ruff and mypy on Linux, and pytest on Linux, Windows and macOS with Python 3.12 and 3.13. CI includes slow tests and skips network and GPU tests.

## Reference

Martin, J.C. et al. (1998). *Validation of a Mathematical Model for Road Cycling Power.* J. Appl. Biomech. 14(3):276-291.
Blocken, B. et al. (2013). *Aerodynamic drag in cycling pelotons: New insights by CFD simulation and wind tunnel testing.* J. Wind Eng. Ind. Aerodyn.
