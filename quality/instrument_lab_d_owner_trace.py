"""Observe owner transitions without modifying estimator inputs or order."""
from pathlib import Path
import sys

source, output = map(Path,sys.argv[1:])
text=source.read_text()
def before(anchor, fragment):
    global text
    assert text.count(anchor)==1, anchor
    text=text.replace(anchor,fragment+'\n'+anchor)
before("  // line_id -> endpoints",r'''
  const cv::Point target(397,381);
  std::cerr << "TRACE target endpoint "
            << (std::find(endpoints.begin(),endpoints.end(),target)!=endpoints.end()) << '\n';
  for (size_t i=0; i<lines.size(); ++i) {
    const auto &l = lines[i];
    if (pointToSegmentDist(target,cv::Point(l[0],l[1]),cv::Point(l[2],l[3]))<8.)
      std::cerr << "TRACE localhough " << i << " " << l << '\n';
  }
''')
before("  const int maxSteps = result.rows + result.cols;",r'''
  for (const auto &e : active) {
    if (std::abs(e.start.x-397.f)<=3.f && e.start.y>=363.f && e.start.y<=420.f)
      std::cerr << "TRACE raystart " << e.lineIdx << " " << e.start << " "
                << e.dir << " " << e.maxDistance << " " << lines[e.lineIdx] << '\n';
  }
  CV_Assert(cv::imwrite("trace-skeleton.png",skeleton));
''')
before("        result(y, x) = 255; // рисуем 1 пиксель за итерацию",r'''
        if (x==397 && y>=378 && y<=403)
          std::cerr << "TRACE raypixel " << x << " " << y << " " << ae.start
                    << " " << ae.dir << " " << ae.maxDistance << " " << lines[ae.lineIdx] << '\n';
''')
before("// Always enforce non-overlap",r'''
static void labStage(const char *stage, const cv::Size &size, const std::vector<ZoneMask> &zones) {
  cv::Mat1w owners(size, ushort(0));
  cv::Mat1w counts(size, ushort(0));
  for (const auto &zone : zones) {
    CV_Assert(zone.label>0 && zone.label<65535);
    cv::add(counts,cv::Scalar(1),counts,zone.mask);
    owners.setTo(zone.label,zone.mask);
    std::cerr << "TRACE zone " << stage << " " << zone.label << " "
              << cv::countNonZero(zone.mask) << '\n';
  }
  std::cerr << "TRACE overlaps " << stage << " " << cv::countNonZero(counts>1) << '\n';
  CV_Assert(cv::imwrite(std::string("owners-")+stage+".png",owners));
}
''')
before("  // todo holds centroids",r'''
  for (const auto &[id,p] : std::map<int,cv::Point>(labels.centroids.begin(),labels.centroids.end()))
    std::cerr << "TRACE seed " << id << " " << p.x << " " << p.y << '\n';
''')
before("    for (auto &z : zones) {\n      cv::dilate",r'''
    for (const auto &z : zones)
      std::cerr << "TRACE extract " << z.label << " " << iter + 1 << " " << cv::countNonZero(z.mask) << '\n';
''')
before("  // If some centroids never", '  labStage("gaussian",src255.size(),allZones);')
before("      cv::Mat1b extended = extendWallsUntilHit",r'''
      CV_Assert(cv::imwrite("fallback-before-rays.png",occ));
''')
before("      cv::bitwise_or(occ, extended, occ);",r'''
      CV_Assert(cv::imwrite("fallback-rays.png",extended));
''')
before("          if (occ(point) == 0)",r'''
          if (point == cv::Point(476,158)) {
              CV_Assert(cv::imwrite("fallback-before-common-seed.png",occ));
          }
''' )
before("          if (occ(point) == 0)",r'''
          std::cerr << "TRACE fallback " << id << " " << point.x << " " << point.y
                    << " " << int(occ(point)) << '\n';
''')
before("              checkMatCompatibility(occ, z.mask);",r'''
              if (point == cv::Point(476,158)) {
                  CV_Assert(cv::imwrite("fallback-common-actual.png",z.mask));
              }
''')
before("  finalizeZones(src255,labels,allZones,params.seedClearancePx);",'  labStage("fallback",src255.size(),allZones);')
before("  // Restore unrepresented valid seeds", '  labStage("clipped",free255.size(),zones);')
before("  attachPixelsToNearestZone(occ,zones);", '  labStage("restored",free255.size(),zones);')
before("    ZoneMask z; z.label=id; z.mask=cv::Mat1b::zeros(occ.size()); z.mask(c)=255;",r'''
    std::cerr << "TRACE restore " << id << " " << c.x << " " << c.y << '\n';
''')
before("  reassignSingletonFragments(src255, allZones);",'  labStage("growth",src255.size(),allZones);')
before("  labels = buildLabelsFromZones(allZones);",'  labStage("singletons",src255.size(),allZones);')
before("      // Добавляем продлённые стены в маску занятых",r'''
      if (std::getenv("MAP_ROOM_DIAGNOSTIC_REPLAY_CUT")) {
        CV_Assert(src255.cols==802 && src255.rows==581 &&
                  todo.count(11) && todo.at(11)==cv::Point(476,158));
        for (int y=382;y<=400;++y) {
          CV_Assert(extended(y,397)==0 && occ(y,397)==0);
          extended(y,397)=255;
        }
      }
''')
output.write_text("#include <cstdlib>\n#include <opencv2/imgcodecs.hpp>\n"+text)
