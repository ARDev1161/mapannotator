"""Generate a diagnostic-only copy for the Harris seed-preprocessing A/B."""
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.read_text(encoding="utf-8-sig")
    anchor = "    addCornerCirclesHarris(backgroundMask, 4);"
    if source.count(anchor) != 1:
        raise ValueError("expected one Harris call in seed preprocessing")
    guarded = '    if (!std::getenv("MAPANNOTATOR_DISABLE_CORNER_PROBE"))\n' + anchor
    args.output.write_text("#include <cstdlib>\n" + source.replace(anchor, guarded))


if __name__ == "__main__":
    main()
