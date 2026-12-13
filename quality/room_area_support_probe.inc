namespace {
struct EndSupport { cv::Point end, dir; };

int continuation(const cv::Mat& labels, const cv::Mat& stats, const cv::Rect& bounds,
                  cv::Point end, cv::Point d, int threshold, double res) {
    const double ds = std::hypot(d.x,d.y)*res;
    const int across = static_cast<int>(std::floor(.100001/ds));
    const int gap = static_cast<int>(std::floor(1.500001/ds));
    const int samples = static_cast<int>(std::ceil(.399999/ds)) + 1;
    const cv::Point normal(-d.y,d.x);
    const int mine=labels.at<int>(end);
    for (int k=-across; k<=across; ++k) {
        int run=0, previous=0;
        for (int i=1; i<=gap+samples-1; ++i) {
            const cv::Point p=end+d*i+normal*k;
            if (!bounds.contains(p)) break;
            const int id=labels.at<int>(p);
            if (id && id!=mine && stats.at<int>(id,cv::CC_STAT_AREA)<threshold) break;
            if (!id || id==mine) {
                run=0; previous=0;
            } else if (id!=previous) {
                previous=id; run=1;
            } else {
                ++run;
            }
            if (run>=samples && i-run+1<=gap) return id;
        }
    }
    return 0;
}

// A nearby actual strip, not mere connectivity of remote end witnesses.
bool parallelSeparatedTrack(const cv::Mat& labels, const cv::Rect& bounds,
                            cv::Point start, cv::Point dir, int count,
                            int candidate, int support, double spacing)
{
    const cv::Point normal(-dir.y, dir.x);
    const int radius = static_cast<int>(std::floor(.250001 / spacing));
    for (int side : {-1, 1}) {
        int previous = 0;
        bool complete = true;
        for (int i=0; i<count && complete; ++i) {
            const cv::Point p = start+dir*i;
            bool hasFree = false;
            int hit = 0;
            for (int offset=1; offset<=radius; ++offset) {
                const cv::Point q = p+normal*(side*offset);
                if (!bounds.contains(q)) break;
                const int v = labels.at<int>(q);
                if (v==0) {
                    hasFree = true;
                    continue;
                }
                if (v==candidate && !hasFree) continue;
                if (v==support && hasFree) hit=offset;
                break; // Never look through any other occupied pixel.
            }
            complete = hit>0 && (!previous || std::abs(hit-previous)<=1);
            previous = hit;
        }
        if (complete) return true;
    }
    return false;
}

bool structure(const cv::Mat& labels, const cv::Mat& stats, const cv::Rect& bounds,
               int id, int threshold, double resolution) {
    const cv::Rect box(stats.at<int>(id,cv::CC_STAT_LEFT),stats.at<int>(id,cv::CC_STAT_TOP),
                       stats.at<int>(id,cv::CC_STAT_WIDTH),stats.at<int>(id,cv::CC_STAT_HEIGHT));
    std::vector<EndSupport> ends;
    for (cv::Point dir : {cv::Point(1,0),cv::Point(0,1),cv::Point(1,1),cv::Point(-1,1)}) {
        const double step=std::hypot(dir.x,dir.y)*resolution;
        for (int y=box.y;y<box.br().y;++y) for (int x=box.x;x<box.br().x;++x) {
            const cv::Point start(x,y);
            if (labels.at<int>(start)!=id) continue;
            const cv::Point prev=start-dir;
            if (box.contains(prev) && labels.at<int>(prev)==id) continue;
            int n=1;
            for (;box.contains(start+n*dir) && labels.at<int>(start+n*dir)==id;++n) {}
            if ((n-1)*step < .599999) continue;
            const cv::Point end=start+(n-1)*dir;
            const int left=continuation(labels,stats,bounds,start,-dir,threshold,resolution);
            const int right=continuation(labels,stats,bounds,end,dir,threshold,resolution);
            if (left && right) {
                if (left==right && parallelSeparatedTrack(labels,bounds,start,dir,n,id,left,step))
                    continue;
                return true;
            }
            if (left) ends.push_back({start,-dir});
            if (right) ends.push_back({end,dir});
        }
    }
    for (size_t i=0;i<ends.size();++i) for (size_t j=i+1;j<ends.size();++j) {
        if (ends[i].dir==ends[j].dir || cv::norm(ends[i].end-ends[j].end)*resolution<.449999) continue;
        for (size_t k=j+1;k<ends.size();++k)
            if (ends[k].dir!=ends[i].dir && ends[k].dir!=ends[j].dir &&
                cv::norm(ends[k].end-ends[i].end)*resolution>=.449999 &&
                cv::norm(ends[k].end-ends[j].end)*resolution>=.449999)
                return true;
    }
    return false;
}
}
namespace {
cv::Mat retainThinLineComponents(const cv::Mat& occupied, const cv::Mat& filtered,
                                const int threshold, const double resolution) {
    if (threshold <= 1 || !std::isfinite(resolution) || resolution <= 0.0)
        return filtered;
    cv::Mat mask;
    occupied.convertTo(mask, CV_8U, occupied.type() == CV_8U ? 1.0 : 255.0);
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 4, CV_32S);
    std::vector<bool> kept(count, false);
    const cv::Rect bounds(0, 0, mask.cols, mask.rows);
    if (std::hypot(mask.cols, mask.rows) * resolution < 1.0) return filtered;
    for (const cv::Point d : {cv::Point(1, 0), cv::Point(0, 1), cv::Point(1, 1), cv::Point(-1, 1)}) {
        const double spacing = std::hypot(d.x, d.y) * resolution;
        const int flank = static_cast<int>(std::ceil(0.20 / spacing));
        const cv::Point side(-d.y * flank, d.x * flank);
        cv::Mat1i consecutive = cv::Mat1i::zeros(mask.size());
        for (int y = 0; y < mask.rows; ++y) {
            for (int x = 0; x < mask.cols; ++x) {
                const cv::Point p(x, y);
                const int id = labels.at<int>(p);
                if (!id || kept[id] || stats.at<int>(id, cv::CC_STAT_AREA) >= threshold)
                    continue;
                if (!bounds.contains(p + side) || !bounds.contains(p - side) ||
                    mask.at<uchar>(p + side) || mask.at<uchar>(p - side))
                    continue;
                const cv::Point prev = p - d;
                int run = 1;
                if (bounds.contains(prev) && labels.at<int>(prev) == id)
                    run += consecutive(prev);
                consecutive(p) = run;
                if ((run - 1) * spacing >= 1.0) kept[id] = true;
            }
        }
    }
    for (int id=1;id<count;++id)
        if (kept[id] && !structure(labels,stats,bounds,id,threshold,resolution))
            kept[id]=false;
    cv::Mat retain = cv::Mat::zeros(mask.size(), CV_8U);
    int pixels = 0;
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x)
            if (kept[labels.at<int>(y, x)]) {
                retain.at<uchar>(y, x) = 255;
                ++pixels;
            }
    std::clog << "MAP_AREA_R0 " << std::count(kept.begin(), kept.end(), true) << " " << pixels << '\n';
    cv::Mat result = filtered.clone();
    occupied.copyTo(result, retain);
    return result;
}
}
