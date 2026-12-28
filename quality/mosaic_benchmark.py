"""Reproduce the connected Office G 10x10 memory-stress fixture and benchmark.

Generate from the pinned IPA Office G source or quality/datasets.py's input.pgm.
The tiled occupancy grid is streamed to disk, not assembled in RAM.
Benchmark uses Linux wait4 for per-process CPU and peak resident memory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import time

import cv2
import numpy as np


def generate(source: Path, output: Path, repeats: int):
    raw = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Cannot read {source}")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (raw >= 230).astype(np.uint8), connectivity=8)
    if len(stats) < 2:
        raise ValueError("No free component")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.where(labels == largest)
    left = int(xs.min())
    y = int(np.median(ys[xs == left]))
    y = int(ys[np.argmin(np.abs(ys-y) + 1000*(xs != left))])
    assert labels[y, left] == largest
    margin = 32
    tile = np.pad(raw, margin, constant_values=0)
    h, w = tile.shape
    # 1 m corridors at 0.05 m/pixel, connecting each building via one
    # opening at the largest free component's left edge.
    tile[margin//2-10:margin//2+10, :] = 255
    tile[:, margin//2-10:margin//2+10] = 255
    tile[y+margin-10:y+margin+11, margin//2:left+margin+11] = 255
    check = np.tile(tile, (2,2))
    _, connected = cv2.connectedComponents((check >= 230).astype(np.uint8), connectivity=8)
    ids = {connected[dy*h+y+margin, dx*w+left+margin] for dy in range(2) for dx in range(2)}
    assert len(ids)==1 and 0 not in ids, "The tile entrances must share a connected component"
    del check, connected, labels, ys, xs
    output.mkdir(parents=True, exist_ok=True)
    path = output/"map.pgm"
    with path.open("wb") as stream:
        stream.write(f"P5\n{repeats*w} {repeats*h}\n255\n".encode())
        for _ in range(repeats):
            for row in tile:
                stream.write(row.tobytes()*repeats)
    (output/"map.yaml").write_text("resolution: 0.05\norigin: [0, 0, 0]\n")
    cv2.imwrite(str(output/"tile.pgm"),tile)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    result = dict(width_px=repeats*w,height_px=repeats*h,resolution_m=.05,
                  bytes=path.stat().st_size,sha256=digest.hexdigest())
    (output/"fixture.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def benchmark(binary: Path, fixture: Path, output: Path,
              cpu: int, limit_mib: int, timeout_s: int, alignment: bool):
    if cpu not in os.sched_getaffinity(0):
        raise ValueError(f"CPU {cpu} is not available")
    os.sched_setaffinity(0,{cpu})
    output.mkdir(parents=True,exist_ok=True)
    config=output/"diagnostics-off.yml"
    config.write_text("diagnostics:\n  overlay: false\n  graph_files: false\n")
    env = dict(os.environ, MAPANNOTATOR_HEADLESS="1", OPENCV_FOR_THREADS_NUM="1",
               MAPANNOTATOR_RULES_PATH=str(Path(__file__).resolve().parent.parent/"config/rules.yaml"))
    env.pop("MAPANNOTATOR_NO_ALIGN",None)
    if not alignment:
        env["MAPANNOTATOR_NO_ALIGN"]="1"
    def cap():
        resource.setrlimit(resource.RLIMIT_AS,(limit_mib*1024**2,)*2)
        resource.setrlimit(resource.RLIMIT_CPU,(timeout_s,timeout_s+5))
    with (output/"run.log").open("wb") as stream:
        start=time.monotonic()
        proc=subprocess.Popen([str(binary),str(fixture/"map.pgm"),str(config)],
                              cwd=output,stdout=stream,stderr=stream,env=env,preexec_fn=cap)
        def alarm(signum, frame):
            proc.kill()
        prior=signal.signal(signal.SIGALRM,alarm)
        signal.alarm(timeout_s+30)
        try:
            _,status,usage=os.wait4(proc.pid,0)
            proc.returncode=os.waitstatus_to_exitcode(status)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM,prior)
        wall=time.monotonic()-start
    log=(output/"run.log").read_text(errors="replace")
    pddl=re.search(r"\(define \(problem PROBLEM_NAME\).*?^\)$",log,re.M|re.S)
    result=dict(binary=str(binary),alignment=alignment,exit=proc.returncode,
                rss_mib=usage.ru_maxrss/1024,
                cpu_ms=(usage.ru_utime+usage.ru_stime)*1000,wall_s=wall,
                pddl_sha256=hashlib.sha256(pddl.group(0).encode()).hexdigest() if pddl else None)
    (output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    return proc.returncode or (0 if pddl else 1)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    gen=sub.add_parser("generate")
    gen.add_argument("source",type=Path)
    gen.add_argument("output",type=Path)
    gen.add_argument("--repeats",type=int,default=10)
    run=sub.add_parser("run")
    run.add_argument("binary",type=Path)
    run.add_argument("fixture",type=Path)
    run.add_argument("output",type=Path)
    run.add_argument("--cpu",type=int,default=min(os.sched_getaffinity(0)))
    run.add_argument("--limit-mib",type=int,default=5120)
    run.add_argument("--timeout",type=int,default=240)
    run.add_argument("--alignment",action="store_true")
    args=parser.parse_args()
    if args.command=="generate":
        if args.repeats<1:
            parser.error("--repeats must be positive")
        generate(args.source.resolve(),args.output.resolve(),args.repeats)
    else:
        raise SystemExit(benchmark(args.binary.resolve(),args.fixture.resolve(),
                                   args.output.resolve(),args.cpu,args.limit_mib,
                                   args.timeout,args.alignment))
