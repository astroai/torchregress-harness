"""Scale probe: JointRegressor() on the synthetic multi-target design at 10^6 / 10^7 rows.

    pixi run -e gpu python tools/fit_big.py 1e7 3 fit_10m.json   # rows, copies, output

Prints and writes the fit and predict times, peak GPU memory, the test NLL and the
fitted stack. Needs a CUDA device.
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import torch
from harness.datasets import _load_synthetic_multitarget_big as load

from torchregress.joint import JointRegressor

N_TEST = 100_000
PREDICT_CHUNK = 20_000


def main(argv: list[str]) -> dict:
    n_train = int(float(argv[0]))
    n_members = int(argv[1]) if len(argv) > 1 else 3
    out_path = argv[2] if len(argv) > 2 else "fit_big.json"
    t0 = time.perf_counter()
    d = load(n_samples=n_train + N_TEST, n_test=N_TEST, seed=42)
    x, y, xt, yt = (
        np.asarray(d[k], dtype=np.float32) for k in ("X_train", "y_train", "X_test", "y_test")
    )
    print(f"data {x.shape} {y.shape} test {xt.shape} in {time.perf_counter() - t0:.0f}s")
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = JointRegressor(n_members=n_members, seed=0, device="cuda").fit(x, y)
    torch.cuda.synchronize()
    fit_s = time.perf_counter() - t1
    peak_fit = torch.cuda.max_memory_allocated() / 2**20
    t2 = time.perf_counter()
    with torch.no_grad():
        lp = torch.cat(
            [
                model.predict(xt[i : i + PREDICT_CHUNK])
                .log_prob(torch.as_tensor(yt[i : i + PREDICT_CHUNK]).cuda())
                .cpu()
                for i in range(0, len(xt), PREDICT_CHUNK)
            ]
        )
    res = {
        "n_train": n_train,
        "n_members": n_members,
        "fit_s": fit_s,
        "predict_logprob_s": time.perf_counter() - t2,
        "peak_gpu_mb_fit": peak_fit,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20,
        "test_nll_raw": float(-lp.mean()),
        "test_nll_se": float(lp.std() / len(lp) ** 0.5),
        "test_nll_first2000": float(-lp[:2000].mean()),
        "members": model.members_,
        "weights": [float(v) for v in model.weights_],
        "batch_size": model.batch_size_,
        "validation_log_score": model.validation_log_score_,
        "marginal_engine": model.marginal_engine_,
        "dependence": model.dependence_,
        "warnings": sorted({str(m.message)[:120] for m in caught}),
        "gpu": torch.cuda.get_device_name(),
    }
    print(json.dumps(res, indent=1), flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
