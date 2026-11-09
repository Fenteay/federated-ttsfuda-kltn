---
name: kltn-workflow
description: Workflow for the master's thesis "Federated adaptation of chest X-ray segmentation without source data" (Fed-TTSFUDA-Drift-Aware). Use when checking progress against the proposal, planning/running experiments E0-E7, implementing the label-free guard (top2) or adaptive weighting, analysing H1-H3, or preparing the thesis/progress report.
---

# KLTN workflow (Huỳnh Phi Long, UIT, 01/10/2026 – 01/06/2027)

Project root: `E:\Python\.Master\federated_lung_ttsfuda` (git repo; data, runtime, checkpoints, reports are git-ignored).
Always read `docs/progress_vs_proposal.md` first and update it after any milestone.

## Fixed facts from the proposal (do not drift)
- Domains: Shenzhen (source only, E0, then withdrawn), JSRT + Montgomery (2 FL clients). Test sets 50/28 images → CIs are wide.
- Target numbers: E0 = 0.925/0.843/0.621 (Shenzhen/JSRT/Montgomery); E6 = 0.927/0.958/0.932.
- Configs: E0 source, E1 local TT-SFUDA, E2 FedAvg, E3 FedProx (sweep mu), E4 guard + hard reject, E5 guard + soft weights (proposed), E6 oracle, E7 optional (FedOpt, enc/dec split). SCAFFOLD/FedBN = future work.
- Formulas: rho_k = top2(θ_k)/top2(θ_t); w_k = n_k g(rho_k) / Σ n_j g(rho_j); g_hard = 1[rho>=rho0]; g_soft = clip((rho-rho_min)/(rho0-rho_min),0,1); I_k = Dice(θ^(-k)) − Dice(θ) (uses test labels, analysis only); G = (E5−E0)/(E6−E0).
- Hypotheses: H1 E2 drops >=2 pts, CI95 excludes 0; H2 Spearman(p_k, I_k)>=0.5 and decision accuracy>=0.8; H3 E5 beats E2 and E4 by >=2 pts, G>=0.7. Report negative results honestly.
- Report per-domain Dice, worst-domain Dice, max−min gap, mean±std over 3 seeds, 95% CI; comm bytes, GPU hours, peak VRAM descriptively.

## Hard rules
1. Test labels never enter training or the guard; train masks only in E6.
2. Fix seeds (python/numpy/torch) for every run; >=3 seeds per config; never conclude from one run.
3. Never run TT-SFUDA on the Shenzhen client (it is the labelled source and collapses).
4. Before trusting a round check `num_clients` and that every client wrote `adaptation_metrics.json` (Docker containers have died from OOM; YAML floats like 2e-05 once crashed a client).
5. Host logs are local time, Docker logs UTC.
6. Flower server state is in memory: resume from a client's `round_N+1/incoming_global_full.pth`.
7. One GPU (RTX 3050 Ti 4 GB): clients run serially through FileLock; `num_workers=0` on Windows.
8. Client code is baked into the Docker image: `docker compose build` after editing `fedttsfuda/`; YAML is mounted.

## Typical tasks
- **Progress check**: compare repo against the table in `docs/progress_vs_proposal.md` and the 6-phase timeline (P1 wk1-4, P2 wk5-8, P3 wk9-16 to 20/01/2027, P4 wk17-26 to 31/03, P5 wk27-31 to 05/05, P6 wk32-35 to 01/06). State what is done, missing, and drifted; no flattering.
- **Implement E4/E5**: server-side weighting in a custom Flower strategy; unit-test `top2`, `rho`, `g_hard`, `g_soft`, weight normalisation (kappa<1 for E4 without renormalisation) in `tests/`.
- **Run experiments**: `fl_evaluation.py report` / `cross-eval`, `proxy_analysis.py`; outputs in `runtime/fl_evaluation/`.
- **Stats**: bootstrap/t CI over seeds, Spearman for H2; small n → say so.
- **Reports**: write into `outputs/` (git-ignored); keep committed notes in `docs/`.
- **Saving work**: commit code/configs/docs only; check `git status` for stray data/checkpoints/docx before pushing.
