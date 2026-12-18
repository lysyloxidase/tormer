# ADR-010: a second training backend in PyTorch

- **Status:** accepted; roadmap item 2.1, 17 and 18 December 2026. Both validations passed.
- **Roadmap item:** 2.1

## Context

A training run in pure Python takes about 90 minutes on a 6-core processor. Rule 4 of the roadmap asks for at least 5
seeds for every change to the model or the data, item 2.2 for 10 seeds of the current recipe, and item 2.4 for 10 seeds
of every architecture variant. That is days of training. ADR-001 allows outside code for one purpose among four: a
second training backend.

## Decision

1. **`training/train_torch.py` repeats `train.py`; only the arithmetic differs.** The starting weights come from
   `init_params` (pure Python, then copied into tensors). The batches come from `train.next_batch`, now shared by both
   backends. The loss covers the answer part only. The gradient is clipped at norm 1. AdamW is written out in the order
   of `train.adamw`, not taken from `torch.optim`, whose formula differs slightly. The learning rate comes from
   `train.learning_rate`.
2. **The result is `out/<name>.json` in the format of `train.py`**, with four more fields: backend, device, dtype and
   seed. The engine reads it as before and stays pure Python.
3. **float32 on the graphics card, float64 on the processor for the check.** There is no TF32, and PyTorch uses
   deterministic kernels where it has them (it warns where it has none). There is no mixed precision: at 225 thousand
   parameters there is nothing to gain. There is no `--resume`, because a run takes minutes.
4. **PyTorch is not a dependency of the package.** It is installed by hand: the build for the graphics card comes from
   PyTorch's own index. mypy ignores its absence, the tests of the backend skip without it, and a CI job installs the
   build for the processor and runs them.
5. **The check compares with what `train.py` printed.** `tests/data/train_reference.json` holds the lines of the
   pure-Python runs of seeds 2 and 3, without the speed. `train_torch --check` and the tests compare their float64 run
   with seed 2.

## Measured

- **One step, float64 on the processor:** the loss is the same, and the gradients (8e-16) and the weights after AdamW
  (4e-15) differ only by rounding (largest difference relative to the largest value of each matrix).
- **A whole run of seed 2, float64:** the printed lines are those of `train.py` up to step 1,180 of 2,000. Then the
  fourth decimal starts to drift, and the run ends at a validation loss of 0.1985 against 0.1986, with an accuracy of
  0.937 in both.
- **Speed:** a run of 2,000 steps takes 0.9 minutes in float32 on the RTX 3060, 5.7 minutes in float64 on six
  processor threads, and 87 minutes with `train.py` and 12 processes.
- **float32 on the graphics card against float64 on the processor, 10 seeds paired:** no number of evaluate.py differs
  in one direction more often than chance allows (sign tests, p of 0.29 or more); the validation loss is higher in 7
  pairs of 10 (median difference +0.004, p = 0.34). The seed decides far more than the precision: plans with altered
  facts that pass the check range from 114 to 343 over the seeds, and differ by 19 at most between the two
  precisions of one seed.

## Consequences

- **Two trainers must stay in step.** A change to the training is made in both. The check and the tests show when they
  part.
- **From item 2.4 on, new components are trained with this backend only.** `train.py` stays the reference for the
  current recipe, and an accepted component still goes into `model.py`, so that the engine can use it.
