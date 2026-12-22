cat > replication/README.md <<'EOF'
# Second Implementation (Gurjeet Kaur)

A separate implementation of the grokking and Grokfast
experiments, focusing on hyperparameter tuning, fair
baseline comparisons, and validation of the main findings.

## Experimental Setup

- 2-layer decoder-only transformer with Pre-LayerNorm
- Model width: 128, attention heads: 4, FFN width: 512
- Total model parameters: 422,241
- Modular arithmetic with modulus 97
- AdamW optimizer and Grokfast-EMA
- Default learning rate: 1e-3
- Default Grokfast parameters: alpha = 0.98, lambda = 2
- Batch size: 512
- Grokking criterion: validation accuracy >= 95%
- Separate training, validation and test sets
- Separate tuning seeds (100-102) and evaluation seeds (0-4)
- 259 research runs on Kaggle using an NVIDIA Tesla T4 GPU

## Experiments

| Experiment | Runs | Description |
|---|---:|---|
| Hyperparameter tuning | 75 | Learning rate and Grokfast parameter selection |
| Default sweep | 66 | Training fractions, weight decay and operations |
| Tuned sweep | 66 | Comparison using separately tuned settings |
| Transfer | 18 | Hyperparameter selection at weight decay 0.1 |
| Slow baseline | 18 | Extended training up to 100,000 steps |
| Quadratic tasks | 12 | Experiments with 60% and 80% training data |
| Mirror analysis | 4 | Memorization and symmetry in quadratic tasks |
| **Total** | **259** | |

## Key Findings

- Grokfast achieves a 1.28x speedup at 20% training data under default settings.
- Hyperparameter tuning substantially improves baseline performance.
- Grokfast is slower than the baseline in most tuned settings.
- Grokfast achieves a 2.25x speedup on the quadratic task with 80% training data under default settings.
- Mirror-pair analysis provides evidence of memorization in quadratic tasks.
- 211 of 259 runs reached the grokking criterion, while 48 did not reach it within their specified training limits.

## Files

- `notebook377fe87737 (2).ipynb`: Complete implementation with executed outputs.
- `grokfast_research.zip`: Experimental results containing 259 individual run records, 23 CSV tables, 18 figures, configuration manifests, and environment metadata.

## How to Run

1. Open the notebook in Kaggle.
2. Enable the NVIDIA Tesla T4 GPU accelerator.
3. Ensure `RUN_RESEARCH = True`.
4. Run all cells sequentially.

Completed configurations are cached and skipped when
rerunning with existing results. The final cell exports
all experimental results as `grokfast_research.zip`.

## Computational Resources

- Platform: Kaggle
- GPU: NVIDIA Tesla T4
- Framework: PyTorch 2.11.0
- Precision: FP32

## Author

Gurjeet Kaur (gk2845)  
New York University
EOF
