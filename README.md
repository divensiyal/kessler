# Kessler

**Collision prediction for everything in Earth orbit.** Every day, every tracked object is screened against every other one for the next 7 days. Each close approach gets a miss distance and a collision probability, using uncertainty learned from the objects' own TLE history and widened during forecast geomagnetic storms. An ML model corrects systematic SGP4 errors, manoeuvres are flagged within hours, risky encounters get the smallest avoidance burn, upcoming launch windows are screened, and results are checked against CelesTrak SOCRATES.

- **Live site:** https://divensiyal.github.io/kessler/
- **Full results (CSV, daily):** [latest-data release](https://github.com/divensiyal/kessler/releases/tag/latest-data)
- Project 3 of 3: [Overhead](https://github.com/divensiyal/overhead) (live satellite tracker) → [Solarstorm](https://github.com/divensiyal/solarstorm) (space-weather forecaster) → **Kessler**

| Feature | How |
|---|---|
| **All-vs-all screening, 7 days** | Vectorized SGP4 (`SatrecArray`) every 60 s, cubic Hermite interpolation to 10 s, a 3D spatial hash so pairs are only checked when they're neighbours, linear time-of-closest-approach test, Newton refinement. ~22,000 objects (CelesTrak) or the full ~30,000+ (Space-Track). |
| **Collision probability** | Foster 2D integral in the encounter plane (exact, Gauss–Legendre + erf), max-Pc (Alfano) for comparison with SOCRATES, Monte Carlo cross-check in tests. |
| **Uncertainty from TLE history** | Consecutive element sets of each object are differenced in radial / in-track / cross-track; σ(Δt)² = a² + (bΔt)² + (cΔt²)² is fitted per orbit class with NNLS, plus per-object scale factors (empirical Bayes). |
| **Storm widening** | Kp forecast from Solarstorm's site (NOAA SWPC fallback) → exospheric temperature → thermospheric density ratio → extra along-track drift from each object's own decay rate, added to the in-track σ. |
| **ML error correction** | Gradient-boosted trees learn SGP4's RTN error from (older TLE, propagation time, space weather); evaluated out-of-time on later observed positions; switched on only if it beats plain SGP4. |
| **Manoeuvre detection** | Every 2 h: each new TLE vs the previous TLE's prediction, normalised by the expected error (Mahalanobis), plus semi-major-axis/inclination jumps beyond drag, ranked with an Isolation Forest. |
| **Avoidance planning** | Numerical propagation (two-body + J2), finite-difference sensitivity of the TCA position to a burn, search for the smallest Δv with Pc ≤ 10⁻⁶, verified nonlinearly; before/after shown. |
| **Launch screening** | Launch Library 2 windows → estimated insertion orbit and azimuth → every minute of the window screened over the first orbit (200 km crewed / 25 km active / 5 km other). |
| **3D view** | CesiumJS globe (from Overhead) + a custom **GPU-instanced** primitive: one draw call, the vertex shader solves Kepler's equation for every object every frame. |
| **Validation** | Matched against SOCRATES by object pair and TCA; same-element-set events agree to fractions of a metre. |

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    CT[(CelesTrak<br/>GP + SATCAT + SOCRATES + Kp history)]
    ST[(Space-Track<br/>full catalog + TLE history<br/>optional)]
    SS[(Solarstorm site<br/>Kp forecast)]
    NOAA[(NOAA SWPC<br/>fallback)]
    LL2[(Launch Library 2)]
  end
  subgraph GHA[GitHub Actions - scheduled batch jobs]
    W[watch · every 2 h<br/>new TLEs → manoeuvres → globe elements]
    D[daily<br/>fetch → history → uncertainty fit → ML<br/>→ screening → Pc → avoidance → launches → SOCRATES]
    R[(Redis service<br/>job queue)]
    WK[4 screening workers]
    D -- 28 chunk jobs --> R --> WK -- results --> D
  end
  MODAL[Modal containers<br/>optional fan-out]
  REL[(GitHub Release<br/>pipeline state: TLE history, models, run log)]
  PAGES[GitHub Pages<br/>React + Cesium app + precomputed JSON/binary]
  CT & ST & SS & NOAA & LL2 --> D
  CT & ST --> W
  D -. MODAL_TOKEN set .-> MODAL
  D & W <--> REL
  D & W --> PAGES
  MON[monitor workflow<br/>staleness → GitHub issue] --> PAGES
```

Everything heavy happens in scheduled batch jobs; the site only serves precomputed files, so it is fast, always on and free.

## Repository

```
kessler/
  data/          catalog (Overhead's CelesTrak client + parsers), TLE history archive, Space-Track client
  screening/     ephemeris.py (vectorized SGP4), kernel.py (numba spatial hash + TCA refinement), engine.py (one chunk job)
  uncertainty/   residuals.py (TLE-vs-TLE errors in RTN), model.py (σ(Δt) fit), storm.py (density-ratio widening)
  probability/   pc.py (Foster, small-HBR, max-Pc, Monte Carlo)
  ml/            model.py (features, gradient boosting, out-of-time evaluation, corrector)
  maneuvers/     detect.py (Mahalanobis + element jumps + Isolation Forest)
  avoidance/     planner.py (J2 propagator, sensitivity matrix, min-Δv search, verification)
  launch/        screen.py (LL2 parsing, target orbit, azimuth, insertion, window sweep)
  validation/    socrates.py (matching, same-element-set comparison, replay)
  spaceweather.py  Solarstorm/NOAA forecast, observed Kp history
  assess.py      covariance at TCA → encounter plane → Pc, labels
  queue.py       reliable Redis queue (BLMOVE, heartbeats, retries, dead letters)
  executors.py   local / Redis workers / Modal
  modal_app.py   Modal function for fan-out
  pipeline/      run.py (daily + watch orchestration), export.py (static files for the site)
  log.py         JSON logs + per-stage metrics (status.json, runs.json)
frontend/        Vite + React + TypeScript; globe/ (Cesium viewer + InstancedObjects), panels/, components/charts
tests/           23 tests on real captured data (brute-force screening check, Pc closed forms, queue failure modes, ...)
scripts/         capture_samples.sh, state.sh (release-backed state), publish.sh (gh-pages)
.github/workflows/  pipeline (daily), watch (2-hourly), monitor, ci, capture-samples
```

## Run it locally

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q

# real data (needs internet access to CelesTrak, NOAA, Launch Library 2)
python -m kessler.pipeline.run daily --state state --out frontend/public/data --executor local --horizon-days 1
# or with Redis workers:  docker run -p 6379:6379 redis:7  and  --executor redis

cd frontend && npm install && npm run dev     # http://localhost:5173 reads public/data
```

## Deploy (all free tiers)

Already wired up: pushing to `main` (or the daily schedule) runs the pipeline in GitHub Actions and publishes to GitHub Pages. Optional secrets (Settings → Secrets and variables → Actions):

| Secret | Unlocks |
|---|---|
| `SPACETRACK_USER`, `SPACETRACK_PASSWORD` | Full public catalog (~30,000+ objects instead of ~22,000) and a 14-day TLE history seed, so uncertainty fits and the ML model start immediately. Free account at space-track.org. |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | Screening fans out to ~28 Modal containers instead of 4 local workers. |
| variable `SOLARSTORM_API_URL` | Override where the Kp forecast is read from (default: Solarstorm's GitHub Pages site). |

## Builds on

- **Overhead**: the `overhead` package is a pinned dependency. Its CelesTrak client (usage-policy compliant), GP/SATCAT parsers and enrichment, `to_satrec` + `SatrecArray` batch propagation, the Cesium globe setup, design tokens, Vite/Cesium build config and the scheduled-refresh + CI workflow patterns.
- **Solarstorm**: Kessler reads the storm (Kp) forecast it publishes; until that is live it reads the same NOAA SWPC products Solarstorm wraps. Its dataset and model pipeline layout (capture real samples first, publish artefacts from Actions) is reused here.

## Data and credits

Orbital data, SATCAT and SOCRATES: [CelesTrak](https://celestrak.org) (Dr. T.S. Kelso), from US Space Force tracking; requests follow CelesTrak's usage policy. Optional: [Space-Track.org](https://www.space-track.org). Space weather: NOAA SWPC. Launches: [Launch Library 2](https://thespacedevs.com/llapi) (The Space Devs). Globe imagery: Natural Earth II via CesiumJS.

Kessler is an educational project. Public TLEs are far less accurate than operator ephemerides and special-perturbations orbits; the probabilities here are estimates, not operational collision warnings.
