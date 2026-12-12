"""Instrument temporary copies for Office G fallback ownership; not product code."""
import argparse
from pathlib import Path
from instrument_late_room import generate
from instrument_room_wall_cap import replace_once as r

def instrument(cli_in, core_in):
    cli,core=generate(cli_in,core_in)
    cli=r(cli,'    auto zones = segmentByGaussianThreshold(rank, labels, segParams);',r'''
    std::cerr << "OFF crop " << raw.cols << " " << raw.rows << " " << aligned.cols << " "
      << aligned.rows << " " << cropInfo.left << " " << cropInfo.top << " "
      << std::setprecision(17) << alignmentAngle << '\n';
    auto zones = segmentByGaussianThreshold(rank, labels, segParams);''')
    core=r(core,'// A seed restored after failed isolation',r'''
static void snapshot(const char *stage, const cv::Size &size,
                     const std::vector<ZoneMask> &zones) {
  cv::Mat1w owners(size, ushort(0));
  for (const auto &z : zones) {
    CV_Assert(z.label > 0 && z.label < 65535);
    owners.setTo(z.label,z.mask);
    std::cerr << "OFF area " << stage << " " << z.label << " "
      << cv::countNonZero(z.mask) << '\n';
  }
  CV_Assert(cv::imwrite(std::string("owners-")+stage+".png",owners));
}
// A seed restored after failed isolation''')
    core=r(core,'      std::map<int,cv::Point> orderedTodo(todo.begin(),todo.end());',
    r'''
      CV_Assert(cv::imwrite("fallback-occupied.png",occ));
      snapshot("before-fallback",src255.size(),allZones);
      std::map<int,cv::Point> todoById(todo.begin(),todo.end());
      std::vector<std::pair<int,cv::Point>> orderedTodo(todoById.begin(),todoById.end());
      const char *first=std::getenv("MAPANNOTATOR_PROBE_FIRST_FALLBACK");
      if (first) {
        const int selected=std::atoi(first);
        const auto found=std::find_if(orderedTodo.begin(),orderedTodo.end(),
                                      [=](const auto &pair){return pair.first==selected;});
        if (found==orderedTodo.end()) CV_Error(cv::Error::StsBadArg,"oracle id not pending");
        std::rotate(orderedTodo.begin(),found,found+1);
      }
''')
    core=r(core,'          if (occ(point) == 0) {',r'''
          std::cerr << "OFF attempt " << id << " " << point.x << " " << point.y << " "
            << int(occ(point)) << '\n';
          if (occ(point) == 0) {''')
    core=r(core,'  finalizeZones(src255,labels,allZones,params.seedClearancePx);',r'''
  snapshot("after-fallback",src255.size(),allZones);
  finalizeZones(src255,labels,allZones,params.seedClearancePx);
  snapshot("after-finalize",src255.size(),allZones);''')
    core=r(core,'  reassignSingletonFragments(src255, allZones);',r'''
  reassignSingletonFragments(src255, allZones);
  snapshot("after-singletons",src255.size(),allZones);''')
    return "#include <iomanip>\n"+cli, core


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cli","core","cli_out","core_out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    if len({p.resolve() for p in vars(a).values()})!=4:
        p.error("use distinct temporary sources and outputs")
    cli,core=instrument(a.cli.read_text(),a.core.read_text())
    a.cli_out.write_text(cli)
    a.core_out.write_text(core)
