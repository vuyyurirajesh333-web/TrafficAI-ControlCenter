"""Video length fix: max_frames<=0 means process full clip."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perception import _frame_limit_reached


def test_zero_means_unlimited():
    assert _frame_limit_reached(0, 0) is False
    assert _frame_limit_reached(10_000, 0) is False
    assert _frame_limit_reached(10_000, None) is False


def test_positive_limit_stops():
    assert _frame_limit_reached(399, 400) is False
    assert _frame_limit_reached(400, 400) is True
    assert _frame_limit_reached(401, 400) is True


def test_old_default_would_truncate_60fps_30s():
    """Regression note: 400 frames at 60fps ≈ 6.7s, not a full 30s clip."""
    fps = 60.0
    old_default = 400
    truncated_sec = old_default / fps
    assert truncated_sec < 7.0
    # New default (0) must not stop early
    assert _frame_limit_reached(int(30 * fps), 0) is False
