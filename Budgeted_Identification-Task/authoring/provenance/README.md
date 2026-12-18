# Provenance

- Task concept/proposal: accepted proposal #1407 “Budgeted Identification of a Heterogeneous Diffusion Coefficient from Sparse Noisy Measurements”.
- Author: Nishant Meena (nishantmeenagodan@gmail.com, GitHub Nishant27Meena, ORCID 0009-0001-5761-9774).
- No fabricated reviewer names, affiliations, or credentials.
- Instance data is synthetically generated and fully reproducible from `authoring/evidence/generate_instance.py` (seed recorded in `generation_manifest.json`).
- Hidden truth (`a_true`, `u_true`, calibrations) is baked only into `instrument/hidden_truth.json` and `tests/fixtures/hidden_truth.json`; it is not copied into the agent-facing `environment/`.
- The forward solver in `environment/spec/forward.py` is the reference discretization used by generation, instrument, oracle, and verifier-consistent evaluation.
