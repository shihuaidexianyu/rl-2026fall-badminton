"""Unit tests for the lightweight console-log training curve viewer (scripts/be2e/plot_curve.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "be2e" / "plot_curve.py"
_SPEC = importlib.util.spec_from_file_location("plot_curve", _SCRIPT)
assert _SPEC and _SPEC.loader
plot_curve = importlib.util.module_from_spec(_SPEC)
sys.modules["plot_curve"] = plot_curve
_SPEC.loader.exec_module(plot_curve)

_SAMPLE_LOG = """
################################################################################
                      Learning iteration 0/4000

                       Computation: 40100 steps/s (collection: 9.4s, learning 0.4s)
             Mean action noise std: 0.26
                 Mean mean_kl loss: 0.0090
               Mean critic_ev loss: 0.9000
           Mean kl_early_stop loss: 0.0000
                       Mean reward: -4.20
               Mean episode length: 78.00
      Episode_Reward/progress_best: 0.0120
      Episode_Reward/feet_air_time: 0.0005
          Episode_Termination/fall: 1.0000
                 Loco/track_kernel: 0.0100
                  Curriculum/level: 0.0000
                    Iteration time: 9.80s
                      Time elapsed: 00:00:10
                               ETA: 10:50:00
################################################################################
                      Learning iteration 50/4000

                       Computation: 41200 steps/s (collection: 9.1s, learning 0.4s)
             Mean action noise std: 0.25
                 Mean mean_kl loss: 0.0085
               Mean critic_ev loss: 0.9800
           Mean kl_early_stop loss: 0.0000
                       Mean reward: 5.40
               Mean episode length: 240.00
      Episode_Reward/progress_best: 0.3500
      Episode_Reward/feet_air_time: 0.0250
          Episode_Termination/fall: 0.3500
                 Loco/track_kernel: 0.2800
                  Curriculum/level: 0.0000
                    Iteration time: 9.50s
                      Time elapsed: 00:08:20
                               ETA: 10:25:00
"""


def test_parse_braille_html_and_png(tmp_path: Path):
    log_file = tmp_path / "be2e_s1_test.log"
    log_file.write_text(_SAMPLE_LOG, encoding="utf-8")

    parsed = plot_curve.parse_console_log(str(log_file))
    assert parsed.iters == [0, 50]
    assert parsed.max_iters == 4000
    assert parsed.latest("Mean reward") == 5.40
    assert parsed.latest("Episode_Reward/progress_best") == 0.35

    panels = plot_curve.default_panels(parsed)
    assert len(panels) == 6
    assert panels[0][0] == "Loco/track_kernel"
    thr = plot_curve.panel_threshold(parsed, "Loco/track_kernel")
    assert thr is not None and thr[0] == 0.50
    lines_col = plot_curve.render_braille_box(
        parsed.series["Loco/track_kernel"], "速度跟踪精度", color=True, threshold=thr
    )
    assert len(lines_col) >= 8 and "\033[" in lines_col[1] and "L0→L1≥0.50" in lines_col[0]
    lines_plain = plot_curve.render_braille_box(
        parsed.series["Loco/track_kernel"], "速度跟踪精度", color=False, threshold=thr
    )
    assert "\033[" not in "".join(lines_plain) and "▸" in "".join(lines_plain)

    html_out = tmp_path / "curve.html"
    plot_curve.save_html(parsed, panels, str(html_out))
    assert "<svg" in html_out.read_text(encoding="utf-8")

    png_out = tmp_path / "curve.png"
    plot_curve.save_png(parsed, panels, str(png_out))
    assert png_out.exists() and png_out.stat().st_size > 5000
