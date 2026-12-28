"""Instrument a temporary copy of the CLI; never modify the checked-in product."""
import argparse
import re
from pathlib import Path

# The CLI's buildGraph call; later arguments (e.g. the zone tracker) may vary.
MARK = re.compile(r"^    buildGraph\(graph, zones, mapInfo, labels\.centroids[^;]*\);\n",
                  re.M)
DUMP = r'''
    // Quality-only observation: the same labels used by the real CLI.
    cv::Mat1i segmentation(rank.size(), 0);
    for (const auto &z : zones) z.paint(segmentation, z.label);
    cv::Mat1i overlap(segmentation.size(), 0);
    for (const auto &z : zones) {
        CV_Assert(z.size() == segmentation.size());
        for (const auto &run : z.runs())
            for (int x = run.x0; x < run.x1; ++x) ++overlap(run.y, x);
    }
    double maxLabel;
    cv::minMaxLoc(segmentation, nullptr, &maxLabel);
    CV_Assert(maxLabel < 65535);
    cv::Mat1w label16;
    segmentation.convertTo(label16, CV_16U);
    cv::Mat alignedLabels = cv::Mat::zeros(aligned.size(), CV_16U);
    label16.copyTo(alignedLabels(cv::Rect(cropInfo.left, cropInfo.top,
                                         label16.cols, label16.rows)));
    cv::Mat originalLabels;
    auto affine = cv::getRotationMatrix2D(
        cv::Point2f(raw.cols / 2.0F, raw.rows / 2.0F), alignmentAngle, 1.0);
    cv::warpAffine(alignedLabels, originalLabels, affine, raw.size(),
                   cv::INTER_NEAREST | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT, 0);
    CV_Assert(cv::imwrite("prediction.png", originalLabels));
    CV_Assert(cv::imwrite("prediction_aligned.png", label16));
    CV_Assert(cv::imwrite("preprocessed.png", out));
    std::ofstream qualityGraph("quality_graph.tsv");
    CV_Assert(qualityGraph.good());
    qualityGraph << "overlap\t" << cv::countNonZero(overlap > 1) << '\n';
    for (const auto &n : graph.allNodes()) {
        qualityGraph << "node\t" << n->id() << '\t' << n->centroid().x
            << '\t' << n->centroid().y << '\t' << n->area()
            << '\t' << n->type().info->path << '\n';
        for (const auto &e : n->neighbours()) {
            if (auto nb = e.neighbour.lock(); nb && n->id() < nb->id()) {
                for (double w : e.widths_m)
                    qualityGraph << "edge\t" << n->id() << '\t' << nb->id()
                                 << '\t' << w << '\n';
            }
        }
    }
    qualityGraph.flush();
    CV_Assert(qualityGraph.good());
'''
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assert a.source.resolve() != a.output.resolve(), "Use a temporary source copy"
    source = a.source.read_text()
    calls = MARK.findall(source)
    if len(calls) != 1:
        raise SystemExit("CLI changed: review quality instrumentation anchor")
    a.output.write_text("#define MAPANNOTATOR_QUALITY_TRACE 1\n" + source.replace(calls[0], calls[0] + DUMP))
