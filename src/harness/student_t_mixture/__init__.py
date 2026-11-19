"""Battle-testing benchmark for torchregress's ``StudentTMixture`` / Student-t MDN heads.

* :mod:`.parity` — exact parity against scipy and ``torch.distributions``;
* :mod:`.perf` — timing grid against naive per-component loops and ``torch.distributions``;
* :mod:`.stats` — statistical comparison of density heads on synthetic and real tasks;
* :mod:`.report` — Markdown rendering of the JSON artifacts.

Driven by ``tools/student_t_mixture_bench.py``.
"""
