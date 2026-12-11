"""Record one spatial witness per successful graph edge in a temporary build."""
import argparse
from pathlib import Path

START = "  using Pair=std::pair<int,int>;"
CONNECT = "      graphOut.connectZones(pair.first,pair.second,width);"
TRACE = r'''      if (graphOut.connectZones(pair.first,pair.second,width)) {
        // Choose a real shared face midpoint closest to the bounds' centre.
        const cv::Point2d centre(0.5*(minX+maxX),0.5*(minY+maxY));
        double best=std::numeric_limits<double>::infinity();
        cv::Point2d witness;
        std::set<int64_t> componentVertices;
        std::deque<int64_t> pending{start};
        componentVertices.insert(start);
        while (!pending.empty()) {
          const auto v=pending.front();
          pending.pop_front();
          for (auto nb : links.at(v)) {
            if (componentVertices.insert(nb).second) pending.push_back(nb);
            if (v >= nb) continue;
            const cv::Point2d midpoint(0.5*(v%stride+nb%stride),0.5*(v/stride+nb/stride));
            if (clearance && !clearance->permitsFace(midpointWorld(v,nb))) continue;
            const auto delta=midpoint-centre;
            const auto dist=delta.dot(delta);
            if (dist < best) { best=dist; witness=midpoint; }
          }
        }
        const auto world=pixelToWorld(witness-cv::Point2d(.5,.5),mapParams);
        qualityPortalWitness.precision(17);
        qualityPortalWitness << pair.first << '\t' << pair.second << '\t' << width
                             << '\t' << world.x << '\t' << world.y << '\n';
      }'''

def instrument(source):
    if source.count(START) != 1 or source.count(CONNECT) != 1:
        raise ValueError("Graph builder changed: review portal witness anchors")
    return source.replace(START, '  std::ofstream qualityPortalWitness("quality_portal_witness.tsv");\n'
                                '  CV_Assert(qualityPortalWitness.good());\n'+START).replace(CONNECT,TRACE)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    if a.source.resolve()==a.output.resolve():
        p.error("Use a temporary source copy")
    a.output.write_text(instrument(a.source.read_text()))
