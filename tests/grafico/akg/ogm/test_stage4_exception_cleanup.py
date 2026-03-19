from __future__ import annotations

from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[4]
_TARGET_FILES = (
    _REPO_ROOT / "grafico/akg/ogm/core.py",
    _REPO_ROOT / "grafico/akg/ogm/utils.py",
    _REPO_ROOT / "grafico/akg/ogm/codecs.py",
)


def _count_broad_exception_handlers(path: Path) -> int:
    count = 0
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped == "except:" or stripped.startswith("except Exception"):
            count += 1
    return count


def test_stage43b2_broad_exception_budget_is_bounded():
    counts = {
        path.relative_to(_REPO_ROOT).as_posix(): _count_broad_exception_handlers(path)
        for path in _TARGET_FILES
    }

    assert counts["grafico/akg/ogm/utils.py"] == 0, counts
    assert counts["grafico/akg/ogm/codecs.py"] == 0, counts
    assert sum(counts.values()) <= 1, counts
