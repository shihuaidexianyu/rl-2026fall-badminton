"""Stage 2 receive curriculum gate (TODO Stage 2 Step 2: 2a -> 2b -> 2c).

Promotion is decided from acceptance results, never from training logs:

* fixed S1b must PASS (``eval_s1b.py``, every criterion);
* fixed official serve: legal contact rate drop <= 5 percentage points from the ``M_serve_pass``
  baseline (``eval_serve.py --phase 2``);
* receive at the current level: full-sample legal return rate (misses stay in the denominator,
  ``eval_receive.py``) at or above ``min_return_rate``.

TODO gives no number for the last item; ``DEFAULT_MIN_RETURN_RATE`` is this project's choice and
is recorded as a deviation in ``doc/skill_pipeline.md``.  Pure python, no Isaac Sim dependency.
"""

from __future__ import annotations

LEVELS = ("2a", "2b", "2c")
MAX_SERVE_LEGAL_DROP = 0.05
"""TODO: serve legal-rate regression allowed at each promotion (absolute)."""
DEFAULT_MIN_RETURN_RATE = 0.60
"""Project choice (TODO is silent): same bar as the S1b arrival / stability rates."""


def next_level(level: str) -> str | None:
    """Level after ``level``, or ``None`` after 2c."""
    if level not in LEVELS:
        raise ValueError(f"unknown receive level {level!r}; expected one of {LEVELS}")
    index = LEVELS.index(level)
    return LEVELS[index + 1] if index + 1 < len(LEVELS) else None


def promotion_decision(
    level: str,
    s1b_report: dict,
    serve_report: dict,
    serve_baseline_legal: float,
    receive_report: dict,
    min_return_rate: float = DEFAULT_MIN_RETURN_RATE,
) -> dict:
    """Whether a checkpoint trained at receive ``level`` may move on.

    ``s1b_report`` / ``serve_report`` / ``receive_report`` are the JSON reports of ``eval_s1b.py``,
    ``eval_serve.py --phase 2`` and ``eval_receive.py --level <level>``.  The receive report must be
    for ``level`` and count every fed ball.
    """
    if receive_report.get("level") != level:
        raise ValueError(f"receive report is for level {receive_report.get('level')!r}, not {level!r}")
    if not receive_report.get("full_sample", False):
        raise ValueError("receive report must count every fed ball (full_sample=True)")
    serve_legal = float(serve_report["legal_contact_rate"])
    drop = float(serve_baseline_legal) - serve_legal
    checks = {
        "s1b_pass": bool(s1b_report["acceptance"]["passed"]),
        "serve_legal_drop_ok": drop <= MAX_SERVE_LEGAL_DROP + 1e-9,
        "receive_return_ok": float(receive_report["legal_return_rate"]) >= min_return_rate,
    }
    promote = all(checks.values())
    return {
        "level": level,
        "checks": checks,
        "serve_legal": serve_legal,
        "serve_baseline_legal": float(serve_baseline_legal),
        "serve_legal_drop": drop,
        "receive_legal_return_rate": float(receive_report["legal_return_rate"]),
        "min_return_rate": float(min_return_rate),
        "promote": promote,
        "next_level": next_level(level) if promote else level,
        "curriculum_done": promote and next_level(level) is None,
    }
