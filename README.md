# TROPIC: Trust Regions for On-Policy Self-Distillation from Privileged Context

Official (research-prototype) implementation of **TROPIC**, which replaces the PPO-style
ratio clipping used in on-policy self-distillation with a closed-form projection of the
(debiased) privileged teacher onto a KL ball around the roll-out checkpoint.

TROPIC is a drop-in replacement for the objective used by **OPSD**
([*Self-Distilled Reasoner*](https://arxiv.org/abs/2601.18734), Zhao et al. 2026 —
[github.com/siyan-zhao/OPSD](https://github.com/siyan-zhao/OPSD)): both train a single
model to imitate a privileged version of itself (one that additionally sees the reference
solution) on its own roll-outs. OPSD controls the update with per-token JSD clipping
(`jsd_token_clip`); TROPIC controls the *target* instead, via a projection with a closed-form
geometric path and provable feasibility (see `TROPIC_Version_Control.pdf` for the full
derivation and proofs).

## Repository layout

```
tropic/
  primitives.py   # core math: KL-ball projection (bisection), skewed reverse-KL, sparsification
  data.py         # dual-context (student/teacher) prompt construction
                  #   - GSM8K: cheap CPU smoke test (Qwen2.5-0.5B-Instruct)
                  #   - siyanzhao/Openthoughts_math_30k_opsd: OPSD's real training set (Qwen3)
  model.py        # ContextualPolicy: one model, three forward passes (student/teacher/checkpoint)
  rollout.py      # on-policy generation
  loss.py         # TROPIC-P objective (Eq. 18, alpha=0, mu=0)
  baselines.py    # OPSD's objective (Generalized JSD + jsd_token_clip), same data/model/rollout
  eval.py         # AIME24 / AIME25 / HMMT25 loaders + \boxed{} grading + avg@k scoring
  train.py        # CLI training entry point (Algorithm 1, TROPIC-P)
tests/            # unit tests for every checkable property in Section 9 of the paper,
                  # plus grading/baseline-loss property tests
scripts/
  smoke_run.ps1           # CPU smoke test, Qwen2.5-0.5B-Instruct + GSM8K
  check_trust_region.py   # verifies the trust region actually bounds drift (Proposition 5)
  debug_dry_run.py        # local CPU run of the full train+eval loop (LoRA + gradient
                          # accumulation), mirroring the notebook's DRY_RUN=True path
notebooks/
  TROPIC_vs_OPSD.ipynb    # single self-contained notebook: train + eval TROPIC-P and the
                          # OPSD baseline under identical conditions on Qwen3-1.7B, and print
                          # a comparison table on AIME24/AIME25/HMMT25
configs/          # YAML configs for the CPU smoke test and the full GPU run
```

## What is verified vs. what is not

- **Math primitives** (`tests/test_primitives.py`, `tests/test_baselines.py`,
  `tests/test_eval.py`): every checkable property from the paper (step-size idle/active
  behaviour, monotonic `phi(s)`, the Eq. 16 log-linear composition, the `D^(beta)` uniform
  bound, the Proposition 5 drift bound, Remark 4 sparsification error, gradient isolation)
  is unit-tested on synthetic distributions with fixed seeds. All pass.
- **End-to-end pipeline correctness**: verified on CPU with Qwen2.5-0.5B-Instruct on GSM8K
  (`scripts/smoke_run.ps1`) - no NaN/Inf, trust-region projection engages/disengages exactly
  as Proposition 2 predicts on *real model logits*, not just synthetic ones
  (`scripts/check_trust_region.py`).
- **GPU run**: exercised live on a real 24GB GPU via `notebooks/TROPIC_vs_OPSD.ipynb`. This
  surfaced several real bugs invisible on CPU - a device-mismatch crash (data tensors built on
  CPU never moved to `model.device`), a CUDA OOM (a persistent second full model for `pi^old`,
  plus full-sequence logits materialized over OPSD's often thousands-of-tokens reference
  solutions), and a second OOM from a `free_model(model)` helper whose `del model` only ever
  deleted its own local binding, never the caller's variable - all fixed (see
  `tropic/model.py`/`tropic/rollout.py` docstrings, and the notebook's Section 4/8/9 notes).
- **Training recipe and eval protocol both now match OPSD's own published Table 6/7/8 exactly**
  (LoRA r=64/alpha=128, lr=5e-6, effective_batch_size=32, max_completion_length=1024,
  training_steps=100; eval avg@12, full 30-problem benchmark sets, up to 38912 generated
  tokens) - no reductions for time. This is a genuinely long run; see the notebook's intro
  cell and config-cell comments for what drives the cost.
- **Not yet verified**: actual task-level accuracy numbers from a completed full run (the
  scale above is large enough that, as of this writing, no run has finished end to end).

## Quickstart (CPU smoke test)

```powershell
pip install -r requirements.txt
pytest tests/ -q
powershell -File scripts/smoke_run.ps1
```

## GPU run (Qwen3-1.7B, OPSD's real data/benchmarks)

Open `notebooks/TROPIC_vs_OPSD.ipynb` on a CUDA-capable Jupyter server (verified on a single
24GB GPU) and run all cells top to bottom. It installs its own dependencies, trains TROPIC-P
and the OPSD baseline (LoRA, matching OPSD's real training recipe) on
`siyanzhao/Openthoughts_math_30k_opsd`, evaluates both on the full AIME24/AIME25/HMMT25 sets
at OPSD's own avg@12 protocol, and prints a comparison table at the end. Set `DRY_RUN = True`
first (the default) for a fast correctness check before committing to the full run.

## Honesty notes

- OPSD's own trainer code (`opsd_trainer.py`) could not be read verbatim (only partial
  summaries were retrievable); `tropic/baselines.py` reconstructs the well-documented
  *Generalized JSD* objective (Agarwal et al. 2024) that OPSD's README and training script
  are built on (trl's experimental GOLD trainer, a descendant of `trl.GKDTrainer`), not a
  line-for-line port. Treat the OPSD numbers in the comparison table as a faithful
  reimplementation baseline, not OPSD's official released numbers.
- TROLL's projection code (`discrete_trpl`) could not be fetched either; TROPIC's
  projection (`tropic/primitives.py`) is implemented directly from Proposition 2's closed
  form in `TROPIC_Version_Control.pdf`, not ported from TROLL.

## Citation

```bibtex
@inproceedings{tropic2026,
  title     = {Trust Regions for On-Policy Self-Distillation from Privileged Context},
  author    = {Anonymous Submission},
  year      = {2026}
}
```
