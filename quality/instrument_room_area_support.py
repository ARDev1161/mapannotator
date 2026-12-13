"""Create an opt-in room-only observer in a disposable checkout."""
import argparse
import hashlib
from pathlib import Path

BASE = "b35dd1e6ff9b2ae96cc95fa5171c7da21205d101c4f120fd66b250a5592dee70"
BEGIN = "// Реализация генерации денойзенной карты."
FILTER = '    rank = Segmentation::removeSmallConnectedComponents(rank, "fixed", compOutMinSizePx, 4, false);'


def instrument(source):
    if hashlib.sha256(source).hexdigest() != BASE:
        raise ValueError("use the verified bcb4715 area-first source, not another revision")
    code = source.decode("utf-8")
    assert code.count(BEGIN) == code.count(FILTER) == 1
    probe = Path(__file__).with_name("room_area_support_probe.inc").read_text()
    code = code.replace(BEGIN, probe + "\n" + BEGIN)
    code = code.replace(FILTER,
        "    const cv::Mat occupied = rank;\n" + FILTER +
        '\n    if (std::getenv("MAP_AREA_GEOMETRY_R0"))\n'
        "        rank = retainThinLineComponents(occupied, rank, compOutMinSizePx, mapResolution);")
    return "#include <cstdlib>\n#include <iostream>\n" + code


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.source.resolve() == a.output.resolve():
        p.error("output must be a different file in a disposable checkout")
    a.output.write_text(instrument(a.source.read_bytes()))
