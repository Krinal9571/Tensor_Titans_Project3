# Does Grokfast's Speedup Survive Fair Tuning?

**Team Tensor Titans** · Deep Learning, Fall 2026 · Project 3

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krinal9571/Tensor_Titans_Project3/blob/main/notebooks/grokfast_main.ipynb)

A controlled study of **grokking** on modular arithmetic (mod 97) with a small transformer, and of **Grokfast** (Lee et al., 2024), a method that speeds up grokking by amplifying the slow-moving part of the gradient.

**Research question.** Does Grokfast's speedup hold across training-data fractions, weight-decay settings and arithmetic operations, or only in the setting reported in the paper? And how much of it survives when the baseline optimizer is tuned as carefully as the proposed method?

## Key findings

1. **Default hyperparameters** (lr 1e-3, Grokfast alpha 0.98, lambda 2): Grokfast helps only when the baseline is already slow (20% data and, less reliably, low weight decay) and is slower in the fast regimes (e.g. weight decay 1.0).
2. **Tuned hyperparameters** (each method tuned separately; best lr is 1e-2 for both): the baseline becomes roughly 5-10x faster than with the default learning rate, and Grokfast is slower than the tuned baseline in almost every setting. In our main runs the one exception was **zero weight decay** (Grokfast grokked in 3 of 3 seeds, the baseline in 1 of 3), but the independent replication reversed this, so it is not established.
3. Grokfast adds per-step overhead (about 10%), so its wall-clock speedups are lower than its step speedups.
4. Two additional implementations (259 and 54 runs, see below) agree that Grokfast's speedup is setting-dependent. The 259-run replication also confirms that tuning the baseline matters more than Grokfast, but several smaller effects differ between implementations.
5. On the symmetric task a^2 + ab + b^2, neither method reaches the grokking threshold at 40% training data. At default settings the early mirror probe shows that validation accuracy comes largely from pairs whose mirror (b, a) is in the training set; tuned runs generalize further beyond the mirror pairs.

Median steps to reach 95% validation accuracy (3 seeds per setting, 5 for the 20%-data, base-setting and weight-decay-0.1 rows; `inf` = not within the step limit):

| Setting (op, train fraction, weight decay) | Default: baseline | Default: Grokfast | Tuned: baseline | Tuned: Grokfast |
|---|---|---|---|---|
| add, 0.2, 1.0 | 27,000 | 21,800 | 2,900 | 2,700 |
| add, 0.4, 1.0 (base setting) | 2,000 | 2,800 | 400 | 1,200 |
| add, 0.5, 1.0 | 1,300 | 2,200 | 300 | 2,500 |
| add, 0.4, 0.3 | 8,100 | 9,600 | 1,000 | 1,900 |
| add, 0.4, 0.1 | 23,500 | 17,600 | 2,400 | 3,500 |
| add, 0.4, 0.0 | inf | inf | inf (1/3 grok) | 10,900 (3/3 grok) |
| div, 0.4, 1.0 | 3,600 | 4,200 | 500 | 1,100 |
| quad, 0.4, 1.0 | inf | inf | inf | inf |

All tables are in [`results/tables/`](results/tables) and all plots in [`results/figures/`](results/figures).

![Default hyperparameters](results/figures/sweeps_default.png)
![Tuned hyperparameters](results/figures/sweeps_tuned.png)

## Repository structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── grokfast_main.ipynb        # full pipeline, executed, with all outputs
├── results/
│   ├── figures/                   # plots produced by the notebook
│   └── tables/                    # summary tables (CSV) and tuning tables (TXT)
├── replication/                   # second implementation (Gurjeet Kaur, Kaggle T4)
│   ├── grokfast_replication.ipynb    # executed notebook, all 259 runs
│   └── grokfast_research.zip      # per-run JSON, CSV tables, plots, manifests, environment metadata
└── replication2/                  # third implementation (Saakshi Narayan, Colab T4)
    ├── grokking_project_v2.ipynb  # executed batched notebook, 54 runs
    ├── README.md                  # setup and how to run
    └── E6_weight_norm.png         # weight-norm figure (report Appendix A)
```

**Independent implementations.** `replication/` is a separate re-implementation of the same pipeline (same model and 95% criterion, tuned independently; 259 runs), used as a check against bugs and implementation details. `replication2/` is a third implementation with a different setup (1-layer transformer without LayerNorm, all runs of an experiment trained as one batched model, default hyperparameters, 99% criterion; 54 runs) that adds weight-norm measurements and an asymmetric-task check. See Section 4.6 of the report for how the three compare.

`notebooks/grokfast_main.ipynb` contains everything: data generation, model, training loop, Grokfast, tuning, all sweeps, analysis and plots. The notebook is executed, so every result can be inspected without rerunning it.

| Notebook section | What it does |
|---|---|
| 1-4 | Setup, data, model, Grokfast-EMA and the training loop |
| 5 | Smoke test: baseline vs Grokfast on the base setting |
| 6, 6b, 6c | Hyperparameter tuning on separate seeds (100-102), learning-rate bracketing, transfer check at weight decay 0.1 |
| 7, 7b | Main one-factor sweeps with default hyperparameters (+ extra seeds for three key settings) |
| 8-10c | Summary tables, sweep plots, step vs wall-clock speedup, paired per-seed ratios |
| 10d | Slower baselines (weight decay 0, 0.01, 0.03; 100k steps) |
| 11-13 | Failure cases, mirror analysis for the quadratic task, quadratic task with more data |
| 13b | Full sweep repeated with tuned hyperparameters, and the default-vs-tuned table |
| 14 | Exports summary tables, `environment.json` and a zip of all results |

## Setup and usage

**Google Colab (recommended).** Click the badge above, choose *Runtime → Change runtime type → GPU*, and run all cells. The notebook mounts Google Drive and stores every run as a JSON file in `MyDrive/grokfast_project/results`. If the runtime disconnects, reconnect and run all cells again: finished runs are skipped. (Do not run any `pip install` cell; Colab already provides a working PyTorch.)

**Kaggle.** Upload the notebook, enable a GPU accelerator and run it. Results are written to `/kaggle/working/results`. Earlier result files can be added as a Kaggle dataset and are imported automatically.

**Local machine.**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/grokfast_main.ipynb
```
Results are written to `./results` next to where the notebook is run. A CUDA GPU is strongly recommended.

Two switches in the setup cell, `RUN_SLOW` and `RUN_QUAD_MORE`, turn the two longest optional sections (10d and 13) on or off.

## Experimental setup

- **Data.** Synthetic, no download needed. Inputs are `[a, b, =]` with a, b in {0..96}; label = result mod 97. Operations: addition (a+b), division (a * b^-1, b != 0) and a quadratic form (a^2+ab+b^2). For each seed, all pairs are split at random into train (the training fraction), validation (10%) and test (the remainder; 50% at the base setting). Validation accuracy defines grokking and drives tuning; test accuracy is only reported.
- **Model.** Pre-LayerNorm decoder-only transformer: 2 layers, width 128, 4 heads, GELU MLP with hidden size 512, learned token and position embeddings, causal attention, prediction from the "=" position (about 0.42M parameters).
- **Training.** AdamW (betas 0.9 and 0.98), 10-step linear warmup, batch size 512, up to 50,000 steps (100,000 for the slow-baseline section), evaluation every 100 steps.
- **Grokfast-EMA.** After each backward pass, `ema = alpha * ema + (1 - alpha) * grad`, then `grad = grad + lambda * ema`.
- **Grokking time.** First evaluation step with validation accuracy of at least 95%. Runs that never reach it are recorded as "not within the limit" and are never dropped.
- **Seeds.** Sweeps use seeds 0-2 (plus 3-4 for the base setting, 20% data and weight decay 0.1). Tuning uses separate seeds 100-102.
- **Protocols.** *Default*: lr 1e-3 for both methods and Grokfast alpha 0.98, lambda 2. *Tuned*: lr 1e-2 for both, Grokfast alpha 0.98, lambda 2, chosen on validation grokking time at the base setting (baseline: lr in {1e-3, 3e-3, 1e-2, 3e-2, 1e-1}; Grokfast: lr, alpha in {0.9, 0.98}, lambda in {1, 2, 5}).
- **Fairness.** Both methods share the model, data split, initialization seed, optimizer and step limit, so every seed gives a paired comparison. Both step counts and training wall-clock time are reported.

## Saved results

- `results/figures/`: learning curves, sweep plots for both protocols, speedup-vs-difficulty plots, failure-case curves.
- `results/tables/`: median grokking steps and speedups per setting for both protocols, per-seed paired ratios, slow-baseline runs, the quadratic-task runs with more data, the mirror analysis, the default-vs-tuned comparison, and the tuning tables.

## Compute

Google Colab, one NVIDIA Tesla T4. Individual runs take seconds to a few minutes; the whole study is roughly 300 training runs and several GPU-hours, dominated by the zero-weight-decay and slow-baseline runs. Every run is cached, so the notebook can be resumed at any time.

## Limitations

- 3 seeds per setting (5 for three key settings) and no confidence intervals; grokking time has a resolution of 100 steps, which matters for the fastest runs (300-500 steps).
- Hyperparameters were tuned at one setting (the base setting); the tuned sweep reuses one Grokfast configuration everywhere, although the best alpha and lambda depend on the setting (at weight decay 0.1 the best is alpha 0.9, lambda 1).
- One model size, one modulus, and only the EMA variant of Grokfast.

## Acknowledgments

An AI coding assistant (Claude, Anthropic) was used to help write parts of the notebook code and the report draft, and ChatGPT assisted with reconstruction of the second implementation and report editing, as allowed by the course policy. The team reviewed the code and verified the results.

## References

- Power et al. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177.
- Lee et al. (2024). *Grokfast: Accelerated Grokking by Amplifying Slow Gradients.* arXiv:2405.20233.
- Nanda et al. (2023). *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR 2023.
- Loshchilov and Hutter (2019). *Decoupled Weight Decay Regularization.* ICLR 2019.
