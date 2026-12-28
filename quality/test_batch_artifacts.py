import importlib.util
from pathlib import Path
import subprocess

_spec = importlib.util.spec_from_file_location("batch_segment", Path(__file__).resolve().parents[1] / "scripts" / "batch_segment.py")
batch_segment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(batch_segment)

def test_do_not_copy_stale_diagnostic_files(tmp_path, monkeypatch):
    maps = tmp_path / "maps"; maps.mkdir()
    p = maps / "input.pgm"; p.write_bytes(b"P5\n1 1\n255\n\0")
    work = tmp_path / "work"; work.mkdir()
    (work / "graph.dot").write_text("old graph")
    (work / "graph_preview.png").write_bytes(b"old preview")
    def run(*args, **kwargs):
        (work / "segmentation_overlay.png").write_bytes(b"fresh overlay")
        return subprocess.CompletedProcess([], 0, "", "")
    monkeypatch.setattr(batch_segment, "run_cli", run)
    result = batch_segment.process_map(Path("/unused"), p, maps, None,
        tmp_path / "output", work, False, False)
    assert result["artifacts"]["graph.dot"] is None
    assert result["artifacts"]["graph_preview.png"] is None
    assert Path(result["artifacts"]["segmentation_overlay.png"]).read_bytes() == b"fresh overlay"
    assert (work / "graph.dot").read_text() == "old graph"
