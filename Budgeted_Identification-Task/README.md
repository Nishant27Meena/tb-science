# Budgeted Identification of a Heterogeneous Diffusion Coefficient from Sparse Noisy Measurements

## Summary

This task asks an agent to recover an unknown heterogeneous diffusion coefficient `a(x,y)` in a steady 2D diffusion PDE from sparse noisy point observations of the state `u`. Two of the three measurement channels have unknown affine calibration, and the agent may spend a limited credit budget to query an instrument sidecar for additional noisy measurements.

## Domain

- Domain: Mathematical Sciences
- Field: Applied Mathematics
- Subfield: Numerical analysis of inverse problems

## What the agent must do

1. Read the problem specification, measurements, held-out station list, and forward-model reference.
2. Infer calibration for the two faulty channels.
3. Optionally query the budgeted instrument for extra measurements (total budget 24 credits).
4. Reconstruct the diffusion field on a 64x64 grid.
5. Predict `u` at 20 held-out stations.
6. Write the four required submission files.

## Submission contract

- `/app/submission/field.csv` — `i,j,a_hat` for all 4096 grid nodes.
- `/app/submission/calibration.json` — inferred `gain`/`offset` for `ch1` and `ch2`.
- `/app/submission/predictions.csv` — `station_id,u_pred` for the 20 held-out stations.
- `/app/submission/method.json` — `regularization`, `lambda`, `noise_sigma_estimate`.

## Evaluation

Binary (pass/fail). All checks must pass:
- schema/format
- budget <= 24 credits (from instrument log)
- field relative L2 error <= 0.20
- per-channel calibration: `|gain error| <= 0.015`, `|offset error| <= 0.010`, exact faulty-channel coverage
- held-out prediction RMSE/std <= 0.05
- noise sigma estimate in `[0.0025, 0.010]`

## Layout

- `Budgeted_Identification/` — the Harbor task root (`instruction.md`, `task.toml`, `docker-compose.yaml`).
  - `environment/` — agent-facing image/data/spec (only `data/` and `spec/` are copied into the agent image).
  - `solution/` — oracle solver (`solve.sh`, `solve.py`) — **not exposed to the agent runtime**.
  - `tests/` — offline verifier (`test.sh`, `test_outputs.py`) and hidden truth fixture — **not exposed to the agent runtime**.
- `instrument/` (repo root) — budgeted measurement sidecar holding hidden truth and logging queries to `/state/queries.jsonl`.
- `authoring/` (repo root) — deterministic generator/provenance/evidence — **not exposed to the agent runtime**.

Run the task from `Budgeted_Identification/` with `docker compose up`; the compose file references `../instrument` for the sidecar.

### Keeping the solution hidden

The agent image copies only `Budgeted_Identification/environment/data/` and `environment/spec/`. Do **not** mount the repo root, `solution/`, `tests/`, `instrument/`, or `authoring/` into the agent container. The following files contain hidden truth/generator details and must remain outside agent reach:

- `instrument/hidden_truth.json`
- `Budgeted_Identification/tests/fixtures/hidden_truth.json`
- `authoring/evidence/generate_instance.py`

## Runtime

- CPU-only, 4 CPUs / 8 GB RAM / 2 GB storage
- No GPU, no proprietary software
- Verifier is offline and network-isolated from the agent run

## Author

Nishant Meena (nishantmeenagodan@gmail.com)
