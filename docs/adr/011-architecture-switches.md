# ADR-011: switches for the architecture (RoPE, RMSNorm, SwiGLU)

- **Status:** accepted; roadmap item 2.4, 18 December 2026. The switches are off unless a run turns them on. Which of
  them become the default is decided by the rule of item 2.4.
- **Roadmap item:** 2.4

## Context

Item 2.4 tests three changes to the transformer against the baseline of item 2.3 (4,000 steps), 10 seeds each,
compared seed by seed. A run is measured with evaluate.py, which answers through the engine, and the engine runs
`model.py` in pure Python. So a variant has to run in `model.py` before it can be measured, not only once it is
accepted. `train.py` has a backward pass written by hand; ADR-010 says that new components are trained with the
PyTorch backend only.

## Decision

1. **Three switches in the model's configuration, each 0 or 1.** A missing switch is 0, so every model trained before
   loads as it was.
   - `rope`: rotary position embeddings. The pairs of numbers (2i, 2i+1) of each head's query and key are turned by
     the angle position × 10000^(−2i/dh). There is no position embedding matrix (`wpe`).
   - `rms`: RMSNorm instead of layer norm, with the same epsilon (1e-5). Every norm keeps only its gain.
   - `swiglu`: the feed-forward block computes silu(w1 a) × (w3 a) instead of gelu(w1 a). The third matrix `w3` starts
     like `w1` and has the same weight decay.
2. **`model.py` runs all three, `train_torch.py` trains them** (`--rope`, `--rms`, `--swiglu`), and `train.py` does not.
   The keys are stored already turned, so the key and value cache of `model.py` works as before.
3. **The same size for every variant.** The feed-forward width F stays at 2D unless a switch moves the parameter count
   more than 0.5 % away from that of the base architecture. Then F is the width that comes closest (`ffn_width`).

   | switches | F | parameters |
   |---|---|---|
   | none (base) | 128 | 225,216 |
   | RoPE | 149 | 225,088 |
   | RMSNorm | 128 | 224,768 |
   | SwiGLU | 85 | 225,024 |
   | all three | 100 | 225,024 |

4. **The base architecture is untouched.** Its starting weights are drawn in the same order as before, so its runs
   repeat exactly: the tests still compare the first 100 steps with what `train.py` printed.

## Checked by

- `tests/test_train_torch.py`: for the base and for every variant, the batched pass of PyTorch and the token-by-token
  pass of `model.py` give the same loss to rounding (relative 1e-10). The weights are random and larger than at the
  start, so that every part counts. A deliberate error moves that loss by 0.6 to 5 %: no rotation, a rotation one
  position off, layer norm instead of RMSNorm, or `w1` and `w3` swapped. A variant with all three switches trains and
  saves its switches.
- `tests/test_model.py`: the parameter counts of the table, and RoPE: a query and a key meet with the same score
  wherever they stand, as long as their distance stays the same.

## Consequences

- **A model file says its architecture** in its configuration, and the app shows it with the other settings.
- **A rejected switch stays in the code**, off. Later experiments can use it, and its runs can be measured again.
- **Two forward passes must stay in step.** The test of the two passes shows when they part.
