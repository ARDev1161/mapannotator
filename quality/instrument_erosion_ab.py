"""Generate a diagnostic-only map_processing.cpp with selectable erosion metric."""
import argparse
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected exactly one source anchor: {old!r}")
    return source.replace(old, new)


def instrument(source):
    source = "#include <cstdlib>\n#include <string>\n" + source
    source = replace_once(source, "  cv::Mat1b eroded = srcBinary.clone();",
        """  cv::Mat1b eroded = srcBinary.clone();
  const char *option = std::getenv("MAPANNOTATOR_EROSION_PROBE");
  const std::string mode = option ? option : "stock";
  CV_Assert(mode == "stock" || mode == "l2-cut" || mode == "l2-both");
  cv::Mat clearance;
  if (mode != "stock")
    cv::distanceTransform(src255, clearance, cv::DIST_L2, cv::DIST_MASK_PRECISE);""")
    source = replace_once(source,
        "    cv::erode(eroded, eroded, kernel, cv::Point(-1, -1), 1);",
        """    if (mode == "stock") {
      cv::erode(eroded, eroded, kernel, cv::Point(-1, -1), 1);
    } else {
      cv::compare(clearance, static_cast<double>(iter + 1), eroded, cv::CMP_GT);
      eroded /= 255;
    }""")
    source = replace_once(source,
        "      cv::dilate(z.mask, z.mask, kernel, cv::Point(-1, -1), iter + 1);",
        """      if (mode == "l2-both") {
        cv::Mat range;
        cv::distanceTransform(~z.mask, range, cv::DIST_L2, cv::DIST_MASK_PRECISE);
        cv::compare(range, static_cast<double>(iter + 1), z.mask, cv::CMP_LE);
      } else {
        cv::dilate(z.mask, z.mask, kernel, cv::Point(-1, -1), iter + 1);
      }""")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(instrument(args.source.read_text()))
