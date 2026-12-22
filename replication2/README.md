# Third implementation (Saakshi Narayan)

An independent re-implementation of the grokking / Grokfast experiments, with a different setup from the main pipeline:

- 1-layer transformer without LayerNorm (following Nanda et al., 2023), inputs `[a, op, b, =]`, modulus 97
- All runs of an experiment are trained **at once as one batched model** (a leading "model" dimension on every weight), with a hand-written AdamW (checked against `torch.optim.AdamW`) and Grokfast-EMA (α = 0.98, λ = 2; baseline = λ 0)
- Default hyperparameters (lr 1e-3, weight decay 1.0 unless swept), 3 seeds, 20,000-step limit, grokking = validation accuracy ≥ 99% held for 10 evaluations
- 54 runs in total on one Colab T4 session

## Experiments

| Exp | What |
|---|---|
| E1 + E2 | Grokking curves; baseline vs Grokfast (addition, 50% data) |
| E3 | Training-data fraction sweep (30, 40, 50, 70%) |
| E4 | Weight-decay sweep (0, 0.1, 1.0) |
| E5 | Operations: add, sub, div, x²+xy |
| E6 | Total weight L2 norm over training |

## How to run

Open `grokking_project_v2.ipynb` in Google Colab, choose a T4 GPU runtime, and use **Runtime → Run all**. Results are saved per run (JSON) to Google Drive under `grokking_project/results_v2/`; finished runs are skipped on re-run. The notebook in this folder is saved with its outputs.
