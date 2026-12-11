"""Check known zone counts against the instrumented production CLI."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import synthetic
from evaluate import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        synthetic(root / "dataset")
        failures = []
        for name, zones, passages in [
            ("two_rooms", 2, 1),
            ("wide_door", 2, 1),
            ("warehouse_columns", 1, 0),
            ("l_shaped_room", 1, 0),
            ("disconnected", 2, 0),
        ]:
            result = run(args.binary.resolve(), root / "dataset/synthetic" / name,
                         root / "results" / name, timeout=20, repeat=2)
            graph = root / "results" / name / "run1/quality_graph.tsv"
            reported_passages = sum(line.startswith("edge\t") for line in
                                 graph.read_text().splitlines()) if graph.exists() else None
            actual = tuple(result.get(key) for key in ("pred_zones", "graph_nodes",
                                                        "overlap_pixels", "coverage",
                                                        "exact_label_determinism"))
            expected = (zones, zones, 0, 1.0, True)
            print(f"{name}: {actual}, reported passages={reported_passages}")
            if actual != expected or reported_passages != passages:
                failures.append(name)
        if failures:
            raise SystemExit("Incorrect zone topology: " + ", ".join(failures))


if __name__ == "__main__":
    main()
