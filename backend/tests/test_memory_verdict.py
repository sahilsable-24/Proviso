import pytest

from evaluation.memory_test import RENDER_LIMIT_MB, verdict


@pytest.mark.parametrize(
    ("share", "expected"),
    [(0.3, "fits"), (0.5, "fits"), (0.51, "risky"), (0.8, "risky"), (0.81, "too big"), (1.2, "too big")],
)
def test_verdict_by_share_of_limit(share, expected):
    assert verdict(RENDER_LIMIT_MB * share) == expected
