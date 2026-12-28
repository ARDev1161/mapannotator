#include "mappreprocessing.hpp"
#include "tiled_unknown.hpp"
#include "tiled_canny.hpp"
#include "crop_components.hpp"
#include "../segmentation/run_components.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <queue>

// Функция находит корректировку ориентации карты по контурам.
// Если изображение имеет тип CV_32F (значения [0,1]), оно преобразуется в CV_8U.
cv::RotatedRect MapPreprocessing::findMapOrientationAdjustment(const cv::Mat& im, double& angle) {
    cv::Mat im8;
    if (im.type() == CV_32F) {
        im.convertTo(im8, CV_8U, 255.0);
    } else {
        im8 = im;
    }
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(im8, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    // Если контуров меньше двух, возвращаем пустой прямоугольник и угол 0.
    if (contours.size() < 2) {
        angle = 0.0;
        return cv::RotatedRect();
    }
    // Сортируем контуры по площади.
    std::sort(contours.begin(), contours.end(),
              [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
                  return cv::contourArea(a) < cv::contourArea(b);
              });
    // Выбираем предпоследний контур (второй по величине).
    cv::RotatedRect rect = cv::minAreaRect(contours[contours.size() - 2]);
    angle = rect.angle;
    return rect;
}

// Поворачивает изображение на заданный угол.
// Фоновое значение берётся из первого пикселя исходного изображения.
cv::Mat MapPreprocessing::rotateImage(const cv::Mat& image, double angle) {
    cv::Point2f center(image.cols / 2.0F, image.rows / 2.0F);
    cv::Mat rot_mat = cv::getRotationMatrix2D(center, angle, 1.0);
    cv::Mat result;

    // Определяем значение фона на основе первого пикселя.
    cv::Scalar borderValue;
    if (image.channels() == 1) {
        if (image.type() == CV_8U)
            borderValue = cv::Scalar(image.at<uchar>(0, 0));
        else if (image.type() == CV_32F)
            borderValue = cv::Scalar(image.at<float>(0, 0));
    } else {
        if (image.type() == CV_8UC3)
            borderValue = cv::Scalar(image.at<cv::Vec3b>(0, 0));
        else if (image.type() == CV_32FC3)
            borderValue = cv::Scalar(image.at<cv::Vec3f>(0, 0));
    }
    cv::warpAffine(image, result, rot_mat, image.size(), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, borderValue);

    // Если входное изображение было CV_32F, возвращаем результат в том же формате.
    if (image.type() == CV_32F) {
        cv::Mat resultFloat;
        result.convertTo(resultFloat, CV_32F, 1.0 / 255.0);
        return resultFloat;
    }
    return result;
}

// Отрисовывает ограничивающий прямоугольник (bounding box) на изображении.
cv::Mat MapPreprocessing::drawBB(const cv::Mat& im, const cv::RotatedRect& rect, const cv::Scalar& color) {
    cv::Mat output;
    if (im.channels() == 1)
        cv::cvtColor(im, output, cv::COLOR_GRAY2BGR);
    else
        output = im.clone();

    cv::Point2f vertices[4];
    rect.points(vertices);
    std::vector<cv::Point> pts;
    for (int i = 0; i < 4; ++i)
        pts.push_back(vertices[i]);

    const cv::Point* pts_array = pts.data();
    int npts = 4;
    cv::polylines(output, &pts_array, &npts, 1, true, color, 2);
    return output;
}

// Рисует линию на изображении.
void MapPreprocessing::drawLine(cv::Mat& im, int x0, int y0, int x1, int y1,
                            const cv::Scalar& color, int lineThickness) {
    cv::line(im, cv::Point(x0, y0), cv::Point(x1, y1), color, lineThickness);
}

// Вычисляет взвешенную гистограмму углов по изображению rank.
// Используются cv::Canny и cv::HoughLinesP (вероятностное преобразование Хафа).
static std::vector<double> weightedAngleHistogramFromEdges(const cv::Mat& edges,
                                                           const AlignmentConfig& alignmentConfig,
                                                           bool debug) {
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(edges, lines,
                    alignmentConfig.houghConfig.rho,
                    alignmentConfig.houghConfig.theta,
                    alignmentConfig.houghConfig.threshold,
                    alignmentConfig.houghConfig.minLineLength,
                    alignmentConfig.houghConfig.maxLineGap);

    cv::Mat linesImg;
    if (debug)
        linesImg = cv::Mat::zeros(edges.size(), CV_8UC3);
    auto res = alignmentConfig.histogramConfig.resolution;
    std::vector<double> hist(res, 0.0);
    for (const auto& line : lines) {
        int x0 = line[0], y0 = line[1], x1 = line[2], y1 = line[3];
        double angle = std::atan2(static_cast<double>(y1 - y0),
                                  static_cast<double>(x1 - x0)) * 180.0 / CV_PI;
        double angle_90 = std::fmod(angle, 90.0);
        if (angle_90 < 0) angle_90 += 90.0;
        if (debug) {
            cv::Scalar lineColor(255 * angle_90 / 90.0, 0, 0);
            MapPreprocessing::drawLine(linesImg, x0, y0, x1, y1, lineColor, 1);
        }
        int angle_bin = static_cast<int>(std::floor(angle_90 / 90.0 * res));
        if (angle_bin < 0)
            angle_bin = 0;
        if (angle_bin >= res)
            angle_bin = res - 1;
        double length = std::sqrt(std::pow(x1 - x0, 2) + std::pow(y1 - y0, 2));
        hist[angle_bin] += length;
    }
    return hist;
}

std::vector<double> MapPreprocessing::computeWeightedAngleHistogram(const cv::Mat& rank,
                                                                const AlignmentConfig& alignmentConfig,
                                                                bool debug) {
    cv::Mat edges;
    cv::Mat rank8;
    if (rank.type() == CV_32F)
        rank.convertTo(rank8, CV_8U, 255.0);
    else
        rank8 = rank;

    cv::Canny(rank8, edges,
              alignmentConfig.cannyConfig.lowThreshold,
              alignmentConfig.cannyConfig.highThreshold,
              alignmentConfig.cannyConfig.apertureSize,
              alignmentConfig.cannyConfig.L2gradient);

    return weightedAngleHistogramFromEdges(edges, alignmentConfig, debug);
}

// По гистограмме находит лучший угол выравнивания с использованием скользящего среднего.
double MapPreprocessing::findBestAlignmentAngleFromHistogram(const std::vector<double>& hist,
                                                         const HistogramConfig& histConfig) {
    int k = histConfig.windowHalfSize;
    int N = 2 * k + 1;
    int size = static_cast<int>(hist.size());

    // Формируем расширенную гистограмму: последние k элементов, затем исходная гистограмма, затем первые k.
    std::vector<double> augmented;
    augmented.insert(augmented.end(), hist.end() - k, hist.end());
    augmented.insert(augmented.end(), hist.begin(), hist.end());
    augmented.insert(augmented.end(), hist.begin(), hist.begin() + k);

    // Вычисляем скользящее среднее.
    std::vector<double> slidingAverage;
    for (size_t i = 0; i <= augmented.size() - N; i++) {
        double sum = 0.0;
        for (size_t j = 0; j < static_cast<size_t>(N); j++) {
            sum += augmented[i + j];
        }
        slidingAverage.push_back(sum / N);
    }

    // Находим индекс максимального среднего.
    int maxIndex = 0;
    double maxVal = slidingAverage[0];
    for (size_t i = 1; i < slidingAverage.size(); i++) {
        if (slidingAverage[i] > maxVal) {
            maxVal = slidingAverage[i];
            maxIndex = static_cast<int>(i);
        }
    }

    // Вычисляем угол: индекс делим на разрешение и умножаем на 90.
    double theta_deg = (static_cast<double>(maxIndex) / histConfig.resolution) * 90.0;
    if (theta_deg > 45.0)
        theta_deg -= 90.0;
    return theta_deg;
}

// Полный пайплайн выравнивания.
// В данном примере предварительная обработка реализована простым пороговым преобразованием.
double MapPreprocessing::findAlignmentAngle(const cv::Mat& grayscale, const AlignmentConfig& config) {
    const auto& c = config.cannyConfig;
    // The standard implementation allocates full-image x/y gradients.
    // Keep the exact Canny result with bounded tile scratch on larger maps.
    if (grayscale.total() > 4U * 1024U * 1024U &&
        (c.apertureSize==3 || c.apertureSize==5 || c.apertureSize==7)) {
        const auto edges = tiled_canny::edges(grayscale,c.lowThreshold,c.highThreshold,
                                               c.apertureSize,c.L2gradient);
        return findBestAlignmentAngleFromHistogram(
            weightedAngleHistogramFromEdges(edges,config,false),config.histogramConfig);
    }
    cv::Mat binary;
    if (grayscale.type() != CV_8U)
        grayscale.convertTo(binary, CV_8U, 255.0);
    else
        binary = grayscale.clone();
    cv::threshold(binary, binary, 128, 255, cv::THRESH_BINARY);

    std::vector<double> hist = computeWeightedAngleHistogram(binary, config, false);
    double angle_deg = findBestAlignmentAngleFromHistogram(hist, config.histogramConfig);
    return angle_deg;
}

static cv::Mat unknownRegionsDissolutionImpl(const cv::Mat& src, bool copyUnchanged)
{
    showMatDebug("raw src", src);

    CV_Assert(src.type() == CV_8UC1);
    const uchar GRAY = 205; // 205 default for ROS2 maps
    const uchar BLACK = 190, WHITE = 230; // Black max & white min thresholds

    // Only unknown cells need both distances. Count them without generating
    // three full-size masks, then reuse one OpenCV distance buffer for both
    // passes. The first distance is retained only for unknown pixels.
    size_t grayCount = 0;
    bool hasBlack = false, hasWhite = false;
    for (int y = 0; y < src.rows; ++y) {
        const auto *row = src.ptr<uchar>(y);
        for (int x = 0; x < src.cols; ++x) {
            const uchar v = row[x];
            if (v <= BLACK) hasBlack = true;
            else if (v >= WHITE) hasWhite = true;
            else ++grayCount;
        }
    }
#ifdef SHOW_DEBUG_IMAGES
    if (!isHeadlessMode()) {
        showMatDebug("BLACK", src <= BLACK);
        showMatDebug("WHITE", src >= WHITE);
        showMatDebug("Gray", (src > BLACK) & (src < WHITE));
    }
#endif
    if (grayCount == 0) return copyUnchanged ? src.clone() : src;
    if (!hasBlack || !hasWhite) {
        const uchar value = hasBlack ? 0 : hasWhite ? 254 : GRAY;
        cv::Mat dst(src.size(), CV_8UC1, cv::Scalar(value));
        showMatDebug("dst", dst);
        return dst;
    }

    // The full-image path has a mask, a float distance raster, an
    // internal OpenCV distance scratch raster, and the gray-only values.
    // Bound the ordinary working set before selecting the equivalent
    // adaptive-halo algorithm for larger inputs.
    constexpr size_t scratchBudget = 32 * 1024 * 1024;
    if (9ULL * src.total() + 4ULL * grayCount > scratchBudget) {
        cv::Mat1b dst = tiled_unknown::dissolveMixed(cv::Mat1b(src));
        showMatDebug("dst", dst);
        return dst;
    }
    cv::Mat1b scratch;
    cv::Mat1f distance;
    cv::compare(src, BLACK, scratch, cv::CMP_GT);
    cv::distanceTransform(scratch, distance, cv::DIST_L2, 3);
    std::vector<float> blackAtGray;
    blackAtGray.reserve(grayCount);
    for (int y = 0; y < src.rows; ++y) {
        const auto *row = src.ptr<uchar>(y);
        const auto *d = distance.ptr<float>(y);
        for (int x = 0; x < src.cols; ++x)
            if (row[x] > BLACK && row[x] < WHITE) blackAtGray.push_back(d[x]);
    }

    // OpenCV writes into the same allocated buffers. Once the second
    // transform has finished, its input mask becomes the final output.
    cv::compare(src, WHITE, scratch, cv::CMP_LT);
    cv::distanceTransform(scratch, distance, cv::DIST_L2, 3);
    size_t i = 0;
    for (int y = 0; y < src.rows; ++y) {
        const auto *row = src.ptr<uchar>(y);
        const auto *d = distance.ptr<float>(y);
        auto *out = scratch.ptr<uchar>(y);
        for (int x = 0; x < src.cols; ++x) {
            const uchar v = row[x];
            out[x] = v <= BLACK ? 0 : v >= WHITE ? 254 :
                (blackAtGray[i++] <= d[x] ? 0 : 254);
        }
    }
    showMatDebug("dst", scratch);
    return scratch;
}

cv::Mat MapPreprocessing::unknownRegionsDissolution(const cv::Mat& src, int kernelSize, int maxIter)
{
    CV_UNUSED(kernelSize);
    CV_UNUSED(maxIter);
    return unknownRegionsDissolutionImpl(src, true);
}

// Удаляет "серые островки" – области неизвестных пикселей,
// которые не имеют связи с чёрными клетками карты.
// Чёрным считаются значения 0, белым – 255, все остальные оттенки – серые.
cv::Mat MapPreprocessing::removeGrayIslands(const cv::Mat& src, int connectivity)
{
    CV_Assert(!src.empty());
    CV_Assert(connectivity == 4 || connectivity == 8);

    const int type = src.type();
    cv::Mat1b work;
    if (type != CV_8U)
        src.convertTo(work, CV_8U, 255.0);
    else
        work = src; // read only; reuse the visited raster for the output

    cv::Mat1b visited(work.size(), uchar(0));
    struct Run { int y, x0, x1; };
    std::queue<Run> active;
    auto isGray = [](uchar value) { return value != 0 && value != 255; };
    // Expand a whole unvisited horizontal run, not one queue entry per cell.
    auto seed = [&](int y, int x) -> int {
        auto *seen = visited.ptr<uchar>(y);
        const auto *row = work.ptr<uchar>(y);
        if (seen[x] || !isGray(row[x])) return x + 1;
        int left = x, right = x + 1;
        while (left > 0 && !seen[left - 1] && isGray(row[left - 1])) --left;
        while (right < work.cols && !seen[right] && isGray(row[right])) ++right;
        std::fill(seen + left, seen + right, uchar(1));
        active.push({y, left, right});
        return right;
    };
    const int delta = connectivity == 8 ? 1 : 0;
    auto seedRange = [&](int y, int left, int right) {
        if (y < 0 || y >= work.rows) return;
        int x = std::max(0, left);
        right = std::min(right, work.cols);
        while (x < right) x = seed(y, x);
    };
    // All black pixels are sources. Only their gray neighbors need to enter
    // the queue. Traverse black runs sequentially and inspect their perimeter.
    for (int y = 0; y < work.rows; ++y) {
        const auto *row = work.ptr<uchar>(y);
        for (int x = 0; x < work.cols;) {
            if (row[x] != 0) { ++x; continue; }
            const int left = x++;
            while (x < work.cols && row[x] == 0) ++x;
            if (left > 0) seed(y, left - 1);
            if (x < work.cols) seed(y, x);
            seedRange(y - 1, left - delta, x + delta);
            seedRange(y + 1, left - delta, x + delta);
        }
    }
    while (!active.empty()) {
        const auto r = active.front(); active.pop();
        seedRange(r.y - 1, r.x0 - delta, r.x1 + delta);
        seedRange(r.y + 1, r.x0 - delta, r.x1 + delta);
    }

    // The traversal is complete: overwrite visitation flags with the output
    // pixels in one sequential pass, instead of allocating another image.
    for (int y = 0; y < work.rows; ++y) {
        const auto *row = work.ptr<uchar>(y);
        auto *seen = visited.ptr<uchar>(y);
        for (int x = 0; x < work.cols; ++x)
            seen[x] = (isGray(row[x]) && !seen[x]) ? 255 : row[x];
    }
    const cv::Mat result = visited;

    if (type != CV_8U)
    {
        cv::Mat res;
        result.convertTo(res, type, 1.0 / 255.0);
        return res;
    }

    return result;
}

// Реализация генерации денойзенной карты.
// Здесь вызываются функции из Segmentation для бинаризации, кадрирования, инверсии и удаления шумовых компонентов.
template<class Source>
static std::pair<cv::Mat, Segmentation::CropInfo> denoiseFromDissolved(
    const Source& raw, cv::Mat preprocessed, bool ownsPreprocessed,
    const DenoiseConfig& config,double mapResolution) {
#ifdef SHOW_DEBUG_IMAGES
    if (!isHeadlessMode()) {
        cv::Mat out;
        preprocessed.convertTo(out, CV_8U, 255);
        showMatDebug("unknownRegionsDissolution", out);
    }
#endif

    // For a provably dominant connected component, its bounding box is
    // exactly the crop selected by the original largest exterior contour,
    // with neither a full threshold mask nor OpenCV's padded contour copy.
    const double cropThreshold=config.binaryForCropThreshold*255;
    std::optional<cv::Rect> provenCrop;
    if(preprocessed.total()>4U*1024U*1024U)
        provenCrop=crop_components::dominantCrop(cv::Mat1b(preprocessed),cropThreshold);

    // Keep the original contour selection for ambiguous cases.
    auto cropByLargestContour = [](const cv::Mat &binary) -> Segmentation::CropInfo
    {
        CV_Assert(binary.type() == CV_8UC1);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        double bestArea = 0.0;
        cv::Rect best;
        for (const auto &c : contours)
        {
            double area = cv::contourArea(c);
            if (area > bestArea)
            {
                bestArea = area;
                best = cv::boundingRect(c);
            }
        }
        if (bestArea <= 0.0)
            return {};

        Segmentation::CropInfo info;
        info.left   = best.x;
        info.top    = best.y;
        info.right  = binary.cols - (best.x + best.width);
        info.bottom = binary.rows - (best.y + best.height);
        return info;
    };
    Segmentation::CropInfo cropInfo;
    if(provenCrop){
        if(!provenCrop->empty()){
            cropInfo.left=provenCrop->x;
            cropInfo.top=provenCrop->y;
            cropInfo.right=preprocessed.cols-provenCrop->br().x;
            cropInfo.bottom=preprocessed.rows-provenCrop->br().y;
        }
    }else{
        cv::Mat1b binaryForCrop;
        bool nonzeroEquivalent=preprocessed.total()>4U*1024U*1024U&&std::isfinite(cropThreshold);
        if(nonzeroEquivalent){
            for(int y=0;y<preprocessed.rows&&nonzeroEquivalent;++y){
                const auto*p=preprocessed.ptr<uchar>(y);
                for(int x=0;x<preprocessed.cols;++x)
                    if((p[x]!=0)!=(p[x]>cropThreshold)){nonzeroEquivalent=false;break;}
            }
        }
        if(nonzeroEquivalent)binaryForCrop=preprocessed;
        else binaryForCrop=makeBinary(preprocessed,cropThreshold,255);
        cropInfo=cropByLargestContour(binaryForCrop);
    }

    // Освобождаем память, если необходимо.
    // Обрезаем исходное изображение до ROI.
    // removeGrayIslands reads its input and produces an independent output.
    // Crop by view, rather than cloning an entire intermediate image.
    const cv::Rect crop(cropInfo.left, cropInfo.top,
                         preprocessed.cols-cropInfo.left-cropInfo.right,
                         preprocessed.rows-cropInfo.top-cropInfo.bottom);
    cv::Mat rank;
    const double rankThreshold=config.binaryThreshold*255;
    cv::Mat1b view=preprocessed(crop);
    // Use the exact same threshold result without traversing irrelevant
    // gray islands. Reuse uniquely produced storage only when the crop
    // retains most of it; never modify the caller's raw/aligned raster.
    if(view.total()>1024U*1024U&&crop_components::grayThresholdEquivalent(view,rankThreshold)){
        const bool owned=ownsPreprocessed;
        if(owned && view.total()>=preprocessed.total()/2){
            rank=view;
            cv::threshold(rank,rank,rankThreshold,255,cv::THRESH_BINARY);
        }else cv::threshold(view,rank,rankThreshold,255,cv::THRESH_BINARY);
    }else{
        rank=MapPreprocessing::removeGrayIslands(view);
        cv::threshold(rank,rank,rankThreshold,255,cv::THRESH_BINARY);
    }
    view.release();
    preprocessed.release();

    // The gray-island output is owned by rank; threshold and inversion can
    // overwrite that 8-bit buffer directly.
    cv::bitwise_not(rank, rank);
    auto toPixels = [mapResolution](double areaM2) {
        if (areaM2 <= 0.0 || mapResolution <= 0.0)
            return 0;
        double pixelArea = mapResolution * mapResolution;
        int px = static_cast<int>(std::ceil(areaM2 / pixelArea));
        return std::max(px, 1);
    };
    int compOutMinSizePx = toPixels(config.compOutMinAreaM2);
    int compInMinSizePx = toPixels(config.compInMinAreaM2);

    // Area filtering acts on a segmentation-only mask. Cropping can sever
    // small fragments from a large observed wall, so retain their provenance.
    cv::Mat originalCropObstacles = compOutMinSizePx > 0 ? rank : cv::Mat();
    // Keep one compact component index for both the initial area filter
    // and the later shape/provenance check instead of relabeling the raster.
    std::optional<run_components::Components> cropComponents;
    if (compOutMinSizePx > 0)
        cropComponents = run_components::Components::build(cv::Mat1b(originalCropObstacles), 4);
    if(cropComponents){
        // The index preserves original component membership. Delete small
        // components in the owned rank rather than allocating another copy.
        cv::Mat1b rank8(rank);
        for(int c=0;c<int(cropComponents->components().size());++c)
            if(cropComponents->components()[c].area<compOutMinSizePx)
                cropComponents->paint(rank8,c,uchar(0));
        originalCropObstacles.release();
    }else if(compOutMinSizePx>1)
        rank=Segmentation::removeSmallConnectedComponents(rank,"fixed",compOutMinSizePx,4,false);
    if (compOutMinSizePx > 0 && (cropInfo.left || cropInfo.right || cropInfo.top || cropInfo.bottom)) {
        cv::Mat observedOccupied;
        if constexpr(std::is_same_v<Source,CompressedGray>) observedOccupied=raw.observedOccupied();
        else cv::compare(raw, 190, observedOccupied, cv::CMP_LE);
        const cv::Mat fullLarge = Segmentation::removeSmallConnectedComponents(
            observedOccupied, "fixed", compOutMinSizePx, 4, false);
        const cv::Rect roi(cropInfo.left, cropInfo.top, rank.cols, rank.rows);
        if(cropComponents){
            // Restore the same intersection of original obstacle pixels
            // and observed large walls, just from rejected component runs.
            const cv::Mat supported=fullLarge(roi);
            for(int c=0;c<int(cropComponents->components().size());++c)
                if(cropComponents->components()[c].area<compOutMinSizePx)
                    cropComponents->forRuns(c,[&](const auto&r){
                        const auto* src=supported.ptr<uchar>(r.y);
                        auto* dst=rank.ptr<uchar>(r.y);
                        for(int x=r.begin;x<r.end;++x)if(src[x])dst[x]=255;
                    });
        }else{
            cv::Mat supported;
            cv::bitwise_and(fullLarge(roi), originalCropObstacles, supported);
            cv::bitwise_or(rank, supported, rank);
        }
    }

    // Retain long, thin observed partitions even if their area is below the
    // furniture threshold. Use local thickness rather than bounding-box
    // aspect ratio so bent partitions can also survive. Identically shaped
    // furniture is ambiguous; this is a structural geometry heuristic.
    if (compOutMinSizePx > 0) {
        cv::Mat labels, stats, centroids;
        const int n = cropComponents
            ? int(cropComponents->components().size()) + 1
            : cv::connectedComponentsWithStats(originalCropObstacles, labels, stats, centroids, 4, CV_32S);
        const double minSpanPx = std::sqrt(config.compOutMinAreaM2) / mapResolution;
        const cv::Rect crop(cropInfo.left, cropInfo.top, rank.cols, rank.rows);
        for (int i = 1; i < n; ++i) {
            const int a = cropComponents ? cropComponents->components()[i-1].area
                                         : stats.at<int>(i, cv::CC_STAT_AREA);
            if (a >= compOutMinSizePx) continue;
            const cv::Rect box = cropComponents ? cropComponents->components()[i-1].bounds
                : cv::Rect(stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                           stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT));
            if (std::hypot(box.width, box.height) < minSpanPx) continue;
            cv::Mat1b component;
            if (cropComponents) {
                component = cv::Mat1b(box.size(), uchar(0));
                cropComponents->paint(component, i-1, uchar(255), box.tl());
            } else component = labels(box) == i;
            if (cv::countNonZero(component & rank(box)) != 0) continue;
            if (cv::countNonZero(component & (raw(box+crop.tl()) <= 190)) != a) continue;
            std::vector<cv::Point> points;
            cv::findNonZero(component, points);
            const auto size = cv::minAreaRect(points).size;
            const double span = std::max(size.width, size.height) + 1.0;
            if (span < minSpanPx) continue;
            cv::Mat padded;
            cv::copyMakeBorder(component, padded, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);
            cv::Mat distance;
            cv::distanceTransform(padded, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
            double maxD;
            cv::minMaxLoc(distance, nullptr, &maxD);
            // Four times local thickness (twice the interior EDT radius).
            if (span >= 8.0 * maxD) rank(box).setTo(255, component);
        }
    }
    cropComponents.reset();
    originalCropObstacles.release();
    // Инвертируем снова.
    cv::bitwise_not(rank, rank);
    // Удаляем маленькие компоненты (внутри).
    if(compInMinSizePx>1){
        if(auto components=run_components::Components::build(cv::Mat1b(rank),4)){
            cv::Mat1b rank8(rank);
            for(int c=0;c<int(components->components().size());++c)
                if(components->components()[c].area<compInMinSizePx)components->paint(rank8,c,uchar(0));
        }else rank=Segmentation::removeSmallConnectedComponents(rank,"fixed",compInMinSizePx,4,false);
    }

    // Финальная бинаризация.
    cv::threshold(rank, rank, config.rankBinaryThreshold, 1, cv::THRESH_BINARY);
    return { rank, cropInfo };
}

std::pair<cv::Mat, Segmentation::CropInfo> MapPreprocessing::generateDenoisedAlone(
    const cv::Mat& raw,const DenoiseConfig& config,double mapResolution) {
    cv::Mat preprocessed=unknownRegionsDissolutionImpl(raw,false);
    const bool owned=preprocessed.datastart!=raw.datastart;
    return denoiseFromDissolved(raw,std::move(preprocessed),owned,config,mapResolution);
}

std::pair<cv::Mat, Segmentation::CropInfo> MapPreprocessing::generateDenoisedOwned(
    cv::Mat1b owned,const CompressedGray& original,const DenoiseConfig& config,double mapResolution) {
    CV_Assert(original.mixed() && owned.size()==original.size());
    // CompressedGray retains the exact source samples while this buffer is
    // overwritten, including when component dissolution falls back to tiles.
    cv::Mat preprocessed=tiled_unknown::dissolveMixed(original,1024,std::move(owned));
    return denoiseFromDissolved(original,std::move(preprocessed),true,config,mapResolution);
}

double MapPreprocessing::mapAlign(const cv::Mat &raw, cv::Mat &out, const AlignmentConfig &config)
{
    double alignmentAngle = 0.0;
    if (config.enable) {
        // Находим угол выравнивания с помощью MapAlignment.
        alignmentAngle = MapPreprocessing::findAlignmentAngle(raw, config);
        if (alignmentAngle == 0.0)
            out = raw; // exactly the identity transform; consumers are read-only
        else
            out = MapPreprocessing::rotateImage(raw, alignmentAngle);
    }

    return alignmentAngle;
}
