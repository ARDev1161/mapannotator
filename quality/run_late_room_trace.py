"""Run the diagnostic CLI over the two extracted, pinned corpus archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path)
    p.add_argument("archives",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    binary,archives,out=(v.resolve() for v in (a.binary,a.archives,a.out))
    cases=sorted(archives.glob("*/dataset/*/*/truth.png"))
    if len(cases)!=110 or a.workers<1:
        p.error("need the 32 synthetic and 78 IPA cases and a positive worker count")
    rules=Path(__file__).resolve().parents[1]/"config/rules.yaml"
    env={**os.environ,"MAPANNOTATOR_HEADLESS":"1","OPENCV_FOR_THREADS_NUM":"1",
         "OMP_NUM_THREADS":"1","MAPANNOTATOR_RULES_PATH":str(rules)}
    env.pop("MAPANNOTATOR_PROBE_WITHHOLD_LABEL",None)

    def run(truth):
        case=truth.parent
        d=out/case.parent.name/case.name
        d.mkdir(parents=True,exist_ok=True)
        with (d/"geomlog").open("w") as log:
            subprocess.run([binary,case/"input.pgm",case/"input.yaml"],cwd=d,
                           env=env,stdout=log,stderr=subprocess.STDOUT,
                           timeout=240,check=True)
    with ThreadPoolExecutor(a.workers) as pool:
        for _ in pool.map(run,cases):
            pass


if __name__=="__main__":
    main()
