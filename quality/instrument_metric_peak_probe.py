"""Build a diagnostic copy with a metric-radius peak clustering switch."""
import argparse
from pathlib import Path

def change(p, out, needle, replacement):
    s=p.read_text()
    if s.count(needle)!=1:
        raise ValueError(f"expected one source anchor: {needle!r}")
    out.write_text("#include <cstdlib>\n#include <cmath>\n"+s.replace(needle,replacement))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("cli","markers","cli_out","markers_out"):
        p.add_argument(a,type=Path)
    a=p.parse_args()
    start="    LabelsInfo labels = computePipelineSeeds(rank, segmenterConfig.dilateConfig, segParams);"
    change(a.cli,a.cli_out,start,r'''    if (std::getenv("MAPANNOTATOR_METRIC_PEAK_PROBE") && mapInfo.resolution>0) {
      // Original nine-pixel kernel at 0.05 m/px is radius 0.20 m per pass.
      int radius=std::max(1,int(std::lround(0.20/mapInfo.resolution)));
      ::setenv("MAPANNOTATOR_PROBE_PEAK_KERNEL",std::to_string(2*radius+1).c_str(),1);
    }
'''+start)
    call="    LabelsInfo labels = getSeeds(dist, 2, 9);"
    change(a.markers,a.markers_out,call,r'''    const char *kernel=std::getenv("MAPANNOTATOR_PROBE_PEAK_KERNEL");
    LabelsInfo labels = getSeeds(dist, 2, kernel ? std::atoi(kernel) : 9);''')

if __name__=="__main__": main()
