# F-CUDA_corr — `fcorr`, a Fortran / CUDA Fortran equivalent of TreeCorr 5.1.4

Status: **planning complete, implementation not started** (2026-11-29).

| Path | What |
|---|---|
| `MASTER_PLAN_PROMPT.md` | Paste-ready master prompt for the agent sessions that build fcorr (phases P0-P10, gates, tolerances) |
| `docs/treecorr_spec/` | Reimplementation spec of TreeCorr 5.1.4: 2-pt core (01), Python layer (02), 3-pt (03) |
| `reference/TreeCorr-5.1.4/` | Read-only clone of TreeCorr at tag v5.1.4 (commit bc49781e), the source of truth |

User decisions (2026-11-29): Fortran + CUDA Fortran core with a C ABI, a drop-in `_treecorr`
backend for TreeCorr's Python layer, and a `corr2`-style executable; all 2-pt first, then 3-pt;
NVIDIA HPC SDK (nvfortran) toolchain, with gfortran for the CPU reference build.

TreeCorr is © Mike Jarvis and contributors, under the licence in
`reference/TreeCorr-5.1.4/TreeCorr_LICENSE`.
