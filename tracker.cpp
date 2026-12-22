#include "tracker.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/features.hpp>
#endif

namespace keyframe {
namespace {
constexpr int kMaxCorners = 24;
constexpr int kMinSurvivors = 4;
constexpr float kMaxError = 20.0f;
constexpr float kMinRatio = 0.50f;
constexpr float kDecay = 0.98f;
constexpr float kCutThreshold = 0.14f;

float median(std::vector<float>& data) {
    auto mid = data.begin() + data.size() / 2;
    std::nth_element(data.begin(), mid, data.end());
    if (data.size() % 2) return *mid;
    return (*std::max_element(data.begin(), mid) + *mid) * 0.5f;
}

// Preserve the original pixel-centre bounds (last pixel = width - 1).
cv::Rect2f clip(cv::Rect2f r, cv::Size size) {
    const float xmax = static_cast<float>(size.width - 1);
    const float ymax = static_cast<float>(size.height - 1);
    const float x = std::clamp(r.x, 0.f, xmax);
    const float y = std::clamp(r.y, 0.f, ymax);
    return {x, y, std::clamp(r.x + r.width, x, xmax) - x,
                  std::clamp(r.y + r.height, y, ymax) - y};
}
}  // namespace

Tracker::Tracker(Config config) : config_(config) {
    if (config.interval < 1 || config.tracking_width < 1)
        throw std::invalid_argument("interval and tracking_width must be positive");
}

void Tracker::reset() {
    tracks_.clear();
    previous_.release();
    signature_.release();
    source_size_ = {};
    since_detection_ = 0;
}

std::vector<Tracker::Track> Tracker::seed(const cv::Mat& gray, float scale,
                                         const std::vector<Box>& boxes) const {
    std::vector<Track> seeded;
    seeded.reserve(boxes.size());
    for (const auto& box : boxes) {
        auto& track = seeded.emplace_back(Track{box, {}});
        const auto& b = box.bounds;
        cv::Rect roi(cvFloor(b.x * scale), cvFloor(b.y * scale),
                     cvCeil(b.width * scale), cvCeil(b.height * scale));
        roi &= cv::Rect({}, gray.size());
        if (roi.width < 4 || roi.height < 4) continue;
        cv::goodFeaturesToTrack(gray(roi), track.points, kMaxCorners, 0.01, 3.0);
        for (auto& p : track.points) p += cv::Point2f(roi.tl());
    }
    return seeded;
}

bool Tracker::advance(const cv::Mat& gray, float scale, std::vector<Track>& next) const {
    if (tracks_.empty()) return true;
    // One pyramidal LK call for all boxes. Each track owns a contiguous slice.
    std::vector<cv::Point2f> from, to;
    for (const auto& t : tracks_) from.insert(from.end(), t.points.begin(), t.points.end());
    if (from.empty()) return false;
    std::vector<unsigned char> valid;
    std::vector<float> errors;
    cv::calcOpticalFlowPyrLK(previous_, gray, from, to, valid, errors, {15, 15}, 2,
        {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 12, 0.03});

    next.reserve(tracks_.size());
    std::size_t offset = 0;
    for (const auto& t : tracks_) {
        Track moved{t.box, {}};
        std::vector<float> dx, dy;
        const auto end = offset + t.points.size();
        for (; offset < end; ++offset) {
            const auto& p = to[offset];
            if (!valid[offset] || errors[offset] > kMaxError ||
                p.x < 0 || p.x >= gray.cols || p.y < 0 || p.y >= gray.rows) continue;
            moved.points.push_back(p);
            dx.push_back(p.x - from[offset].x);
            dy.push_back(p.y - from[offset].y);
        }
        if (dx.size() < kMinSurvivors || dx.size() < kMinRatio * t.points.size()) continue;
        auto& r = moved.box.bounds;
        r.x += median(dx) / scale;
        r.y += median(dy) / scale;
        r = clip(r, source_size_);
        if (r.width < 2 || r.height < 2) continue;
        moved.box.score *= kDecay;
        next.push_back(std::move(moved));
    }
    return next.size() == tracks_.size();
}

Frame Tracker::step(const cv::Mat& bgr, const Detector& detect) {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::invalid_argument("expected a nonempty 8-bit BGR frame");
    if (!previous_.empty() && bgr.size() != source_size_)
        throw std::invalid_argument("call reset() before changing frame size");

    cv::Mat gray, signature;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    const float scale = std::min(1.f, static_cast<float>(config_.tracking_width) / bgr.cols);
    if (scale < 1.f) {
        const int height = std::max(1, static_cast<int>(std::lround(bgr.rows * scale)));
        cv::resize(gray, gray, {config_.tracking_width, height}, 0, 0, cv::INTER_AREA);
    }
    if (config_.adaptive) cv::resize(gray, signature, {64, 36}, 0, 0, cv::INTER_AREA);

    Mode mode = Mode::detect;
    std::vector<Track> next;
    if (!previous_.empty() && since_detection_ < config_.interval - 1) {
        if (config_.adaptive && cv::mean(cv::abs(signature - signature_))[0] / 255.0 > kCutThreshold) {
            mode = Mode::scene_change;
        } else {
            const bool ok = advance(gray, scale, next);
            mode = config_.adaptive && !ok ? Mode::weak_flow : Mode::track;
        }
    }
    if (mode == Mode::track) {
        ++since_detection_;
    } else {
        next = seed(gray, scale, detect(bgr));
        since_detection_ = 0;
    }
    previous_ = std::move(gray);
    signature_ = std::move(signature);
    source_size_ = bgr.size();
    tracks_ = std::move(next);

    Frame out{mode, {}};
    out.boxes.reserve(tracks_.size());
    for (const auto& track : tracks_) out.boxes.push_back(track.box);
    return out;
}
}  // namespace keyframe
