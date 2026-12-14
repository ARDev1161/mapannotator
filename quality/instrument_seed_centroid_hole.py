from pathlib import Path
import sys
source,target=map(Path,sys.argv[1:])
s=source.read_text(encoding='utf-8-sig')
a='    return labelInfo;'
assert s.count(a)==1
s=s.replace(a,'''    if (const char *mode = std::getenv("MAP_SEED_REPAIR")) {
        const auto repaired=repairBlockedPeakCentroids(labels,dilated,dist,labelInfo.centroids,
                                                       std::string(mode)=="hole");
        for (const auto &[id,q]:repaired) {
            const auto old=labelInfo.centroids.at(id);
            std::cerr << "SEED_REPAIR " << id << ' ' << old.x << ' ' << old.y << ' '
                      << q.x << ' ' << q.y << '\\n';
            if (labelInfo.centroidLabels(old)==id) labelInfo.centroidLabels(old)=0;
            labelInfo.centroidLabels(q)=id;
            labelInfo.centroids[id]=q;
        }
    }
'''+a)
target.write_text('#include "seed_centroid_hole_probe.hpp"\n#include <cstdlib>\n'+s)
