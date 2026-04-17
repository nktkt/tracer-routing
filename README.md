# TRACER

Mathematically faithful PyTorch reference implementation of
**["TRACER: Trace-Based Adaptive Cost-Efficient Routing for LLM Classification"](https://arxiv.org/abs/2604.14531)**.

TRACER trains a lightweight ML surrogate on the **traces** produced by an
LLM classifier in production (every call is an `(x, T(x))` pair), then
deploys it behind a **parity gate** that routes each new input to the
surrogate only when an acceptor's agreement score exceeds a calibrated
threshold. The LLM handles the rest.

## Paper -> code mapping

| Paper element | Location in code |
|---|---|
| Eq. 1 routing gate `h(x) = f(x) if a(x) >= tau else T(x)` | `tracer.py::route`, `TracerPipeline.predict` |
| Coverage `Cov = Pr[a(x) >= tau]` | `tracer.py::calibrate_threshold`, `parity_gate` |
| Teacher Agreement `TA = Pr[f(x)=T(x) \| a(x)>=tau] >= alpha` | `tracer.py::calibrate_threshold`, `parity_gate` |
| 4 confidence features (top-1, top-2, margin, norm-entropy) | `tracer.py::acceptor_features` |
| Acceptor `a(x) = sigmoid(w.phi(x) + b)` logistic regression | `tracer.py::Acceptor`, `fit_acceptor` |
| Threshold calibration: argmax Cov s.t. TA >= alpha | `tracer.py::calibrate_threshold` |
| Parity gate on shadow split (TA >= alpha AND Cov >= 5%) | `tracer.py::parity_gate` |
| Flywheel / continual refits (§3.4) | `train_tracer.py::main` (5-day loop) |

Eq. 1 verbatim:

```
h(x) = f(x)       if  a(x) >= tau
h(x) = T(x)       otherwise
```

with `tau = argmax_tau Cov(tau)  s.t.  TA(tau) >= alpha` swept over unique
acceptor scores on the calibration split.

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch
./.venv/bin/python train_tracer.py
```

Runs on CPU in under a minute.

## Verified result

Synthetic 30-class intent task. A tiny MLP oracle plays the teacher LLM.
5 days of production traces (250/day) arrive; TRACER refits from scratch
on every day's accumulated buffer at `alpha = 0.95`.

| Day | Traces | cal Cov | cal TA | deferral rate (test) |
|---:|---:|---:|---:|---:|
| 1 |  250 | 0.420 | 0.952 | 0.658 |
| 2 |  500 | 0.520 | 0.962 | 0.376 |
| 3 |  750 | 0.680 | 0.951 | 0.308 |
| 4 | 1000 | 0.835 | 0.952 | 0.151 |
| 5 | 1250 | 0.680 | 0.953 | 0.290 |

Final test set (2,000 examples): coverage 0.71, TA 0.94, end-to-end
accuracy 0.905 vs. teacher GT accuracy 0.919 — TRACER matches the teacher
within 1.4 pp while handling 71% of traffic itself.

The demo asserts: (A) surrogate training loss decreases, (B) deferral
rate decreases across the flywheel, (C) end-to-end accuracy stays within
3% of teacher (matching the calibration-test gap described in §5).

## Public API

```python
from tracer import (
    # Eq. 1 routing gate
    route,
    TracerPipeline,

    # Acceptor a(x) = sigmoid(w.phi(x) + b)
    Acceptor,
    acceptor_features,
    fit_acceptor,

    # Threshold calibration + parity gate
    calibrate_threshold,
    Calibration,
    parity_gate,
)
```

A fitted pipeline has the shape

```python
pipeline = TracerPipeline(acceptor=..., tau=..., alpha=0.95, calibration=...)
h, handled_mask, scores = pipeline.predict(surrogate_probs, teacher_preds)
```

## Plugging in real LLMs / surrogates

- **Teacher `T`**: any LLM classification endpoint. Its output label is
  both the label and the supervision signal for the surrogate.
- **Surrogate `f`**: any classifier returning a softmax vector over the
  teacher's label space — logistic regression, an MLP, a random forest
  (sklearn works: just pass `predict_proba` output as a torch tensor).
  The paper uses LR / SGD / MLP / RF / extra-trees and selects by
  held-out macro-F1.
- **Embeddings**: the paper uses BGE-large-en-v1.5 (1024-dim). The demo
  uses synthetic 32-dim vectors; swap in any embedder.
- **Acceptor**: unchanged — it consumes only the surrogate's probability
  vector, so it is fully tokenizer / encoder agnostic.

## Citation

```
@article{rida2026tracer,
  title   = {TRACER: Trace-Based Adaptive Cost-Efficient Routing for LLM Classification},
  author  = {Rida, Adam},
  journal = {arXiv preprint arXiv:2604.14531},
  year    = {2026}
}
```

## License

MIT.
