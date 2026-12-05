"""Regra do trabalho: nenhuma função de alto nível proibida dentro de src/."""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
FORBIDDEN = re.compile(
    r"warpPerspective|warpAffine|\bremap\b|findHomography|Stitcher|cv2\.detail|pyrDown|pyrUp")


def test_no_forbidden_opencv_in_src():
    hits = []
    for path in SRC.rglob("*.py"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if FORBIDDEN.search(line):
                hits.append(f"{path.relative_to(SRC.parent)}:{n}: {line.strip()}")
    assert not hits, "uso proibido em src/:\n" + "\n".join(hits)
