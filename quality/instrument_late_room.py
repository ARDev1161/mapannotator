"""Prepare temporary OpenCV CLI copies; no runtime option is added to the product."""
import argparse
from pathlib import Path

from instrument_room_wall_cap import replace_once


def generate(cli, core):
    cli_anchor = "    auto zones = segmentByGaussianThreshold(rank, labels, segParams);"
    cli = replace_once(cli, cli_anchor, r'''
    CV_Assert(cv::imwrite("rank.png", rank));
    const auto rawToAligned = cv::getRotationMatrix2D(
        cv::Point2f(raw.cols / 2.0F, raw.rows / 2.0F), alignmentAngle, 1.0);
    cv::Mat alignedToRaw;
    cv::invertAffineTransform(rawToAligned, alignedToRaw);
    for (const auto &[id,p] : labels.centroids) {
      const double x=p.x+cropInfo.left, y=p.y+cropInfo.top;
      const int u=cvRound(alignedToRaw.at<double>(0,0)*x+alignedToRaw.at<double>(0,1)*y+alignedToRaw.at<double>(0,2));
      const int v=cvRound(alignedToRaw.at<double>(1,0)*x+alignedToRaw.at<double>(1,1)*y+alignedToRaw.at<double>(1,2));
      std::cerr << "LATE start " << id << " " << p.x << " " << p.y << '\n';
      std::cerr << "LATE raw " << id << " " << u << " " << v << '\n';
    }
''' + cli_anchor)

    def insert(anchor, code):
        nonlocal core
        core = replace_once(core, anchor, code + anchor)

    insert("  // Restore unrepresented valid seeds before geodesic growth.", r'''
  for (const auto &z : zones)
    std::cerr << "LATE pre_restore " << z.label << " " << cv::countNonZero(z.mask) << '\n';
''')
    insert("    ZoneMask z; z.label=id; z.mask=cv::Mat1b::zeros(occ.size()); z.mask(c)=255;", r'''
    std::cerr << "LATE restore " << id << " " << c.x << " " << c.y << '\n';
''')
    insert("    for (auto &z : zones) {\n      cv::dilate", r'''
    for (const auto &z : zones)
      std::cerr << "LATE extract " << z.label << " " << (iter+1) << " " << cv::countNonZero(z.mask) << '\n';
''')
    insert("      cv::dilate(z.mask, z.mask, kernel, cv::Point(-1, -1), iter + 1);", r'''
      const char *withhold=std::getenv("MAPANNOTATOR_PROBE_WITHHOLD_LABEL");
      if (withhold && z.label==std::atoi(withhold)) {
        std::cerr << "LATE withheld " << z.label << " " << (iter+1) << '\n';
        continue;
      }
''')
    insert("              checkMatCompatibility(occ, z.mask);", r'''
              std::cerr << "LATE fallback " << id << " " << cv::countNonZero(z.mask) << '\n';
''')
    insert("  labels = buildLabelsFromZones(allZones);", r'''
  for (const auto &z : allZones)
    std::cerr << "LATE final " << z.label << " " << cv::countNonZero(z.mask) << '\n';
''')
    return cli, "#include <cstdlib>\n" + core


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "core", "cli_out", "core_out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if len({getattr(a, k).resolve() for k in vars(a)}) != 4:
        p.error("use distinct temporary outputs")
    cli, core = generate(a.cli.read_text(), a.core.read_text())
    a.cli_out.write_text(cli)
    a.core_out.write_text(core)
