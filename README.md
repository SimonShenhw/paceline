# paceline

Physics-informed Bayesian cycling-performance prediction with multi-rider rotation optimization.

End-to-end portfolio project. Three load-bearing pieces:

1. **Hierarchical Bayesian parameter estimation** (NumPyro / NUTS) — segment-level rolling resistance & aero drag with road-surface partial pooling.
2. **Multi-agent convex paceline optimization** (CVXPY) — minimize the worst rider's normalized power under a shared trajectory and pull-time constraint, with Blocken-style drafting coefficients.
3. **Physics-grounded forward model** (Martin et al. 1998) wired through Open-Meteo wind forecasts and OSM surface tags.

## Status

Phases 1-6 complete and calibrated on real data. Working end to end:

- **Physics core + loaders** - Martin et al. (1998) forward model, FIT/GPX ingestion, segment
  splitting on OSM surface tags.
- **Hierarchical Bayesian estimation** (NumPyro / NUTS) - per-ride CdA with partial pooling and
  surface-stratified Crr, **calibrated on 7 real logged rides** with wind-height scaling.
  Posterior and trace diagnostics for each ride are in `data/processed/figures/`.
- **Wind integration** - Open-Meteo forecasts projected onto per-segment bearing.
- **Rotation optimization** (CVXPY) - paceline rotation as an LP, extended to the N-rider
  position-share formulation that minimizes the worst-positioned rider's normalized power.

2,754 lines of source and 86 tests across 10 files; ruff + mypy + pytest configured in CI
(ubuntu/windows/macos x py3.11/3.12).

**Known gap:** no held-out predictive-accuracy number has been computed yet. The posteriors are
calibrated against real rides, but their out-of-sample prediction error is unquantified, so no
accuracy figure is claimed anywhere in this repo. Quantifying it is the next task.

## Quick start

```powershell
# 1) Get a Python that JAX/NumPyro support (3.11–3.13). 3.12 is the project default.
#    Conda path (recommended — matches the rest of your ML stack):
conda create -n paceline python=3.12 -y
conda activate paceline

#    Or with venv if you have a 3.12 binary on PATH:
#    Windows:       py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1
#    macOS / Linux: python3.12 -m venv .venv && source .venv/bin/activate

# 2) Install in editable mode with dev + ml extras
pip install -U pip
pip install -e ".[dev,ml,geo,viz]"

# 3) Hooks (commit with this environment activated: the mypy hook uses it)
pre-commit install

# 4) Run tests
pytest -v
```

GPU JAX (5090, CUDA 13): install `jax[cuda13_pip]` separately after the base install. Phase 0/1 don't need it.

## Layout

```
src/paceline/
  core/         physics + constants                    [Phase 0/1]
  data/         FIT / GPX / OSM / DEM loaders          [Phase 0]
  calibration/  hierarchical Bayes (NumPyro)           [Phase 2]
  weather/      Open-Meteo client, wind projection     [Phase 3]
  optim/        paceline rotation (CVXPY)              [Phase 4]
  api/          FastAPI + PostGIS                      [Phase 5]
tests/          pytest with synthetic fixtures
notebooks/      EDA / sanity-check notebooks
scripts/        bulk download + calibration drivers
data/           raw / processed (gitignored)
```

## Phase plan

| Phase | Weeks | Output | Resume value |
|------:|:-----:|:-------|:-------------|
| 0 | 1   | data pipeline, EDA on GoldenCheetah OpenData | infra |
| 1 | 2-3 | Martin 1998 forward/inverse model, JAX migration | infra |
| 2 | 3-4 | hierarchical Bayes Crr / CdA estimation | **gold** |
| 3 | 5   | Open-Meteo + segment-bearing wind projection | infra |
| 4 | 6   | multi-rider CVXPY rotation, drafting model | **gold** |
| 5 | 7   | FastAPI + PostGIS routes, calibration jobs | infra |
| 6 | 8-9 | Streamlit dashboard (then optional Taro mini-program) | demo |
| 7 | 10  | README, Medium write-up, live demo | distribution |

Tag each phase: `git tag v0.<n>.0`.

## Data sources (no purchase, no key required)

- **GoldenCheetah OpenData** — bulk anonymized FIT corpus on OSF (`osf.io/6hfpz`).
- **Open-Meteo** — historical + forecast weather, no API key.
- **OpenStreetMap / Overpass** — road geometry, `surface=*` tag for Crr stratification.
- **Copernicus DEM 30 m** — elevation raster (newer than SRTM).
- **Strava API** — personal token for live rides (rate-limited).

## Testing & quality gates

```powershell
ruff check . ; ruff format --check .
mypy
pytest --cov=paceline -m "not slow and not network"
```

CI runs the same matrix (Linux, Windows and macOS × Python 3.11/3.12) on every push.

## Reference

Martin, J.C. et al. (1998). *Validation of a Mathematical Model for Road Cycling Power.* J. Appl. Biomech. 14(3):276-291.
Blocken, B. et al. (2013). *Aerodynamic drag in cycling pelotons: New insights by CFD simulation and wind tunnel testing.* J. Wind Eng. Ind. Aerodyn.
