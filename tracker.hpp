#pragma once

#include <functional>
#include <vector>

#include <opencv2/core.hpp>

namespace keyframe {

struct Box {
    cv::Rect2f bounds;  // Pixel coordinates in the original frame.
    int label;
    float score;
};

enum class Mode { detect, track, scene_change, weak_flow };

struct Frame {
    Mode mode;
    std::vector<Box> boxes;
};

struct Config {
    int interval = 12;
    bool adaptive = false;
    int tracking_width = 640;
};

// A detector can be a DPU, recorded detections or a synthetic fixture.
// The callback is only invoked when this frame needs a fresh detection.
using Detector = std::function<std::vector<Box>(const cv::Mat&)>;

class Tracker {
public:
    explicit Tracker(Config config = {});
    Frame step(const cv::Mat& bgr, const Detector& detect);
    void reset();

private:
    struct Track {
        Box box;
        std::vector<cv::Point2f> points;
    };

    std::vector<Track> seed(const cv::Mat& gray, float scale,
                            const std::vector<Box>& boxes) const;
    bool advance(const cv::Mat& gray, float scale, std::vector<Track>& next) const;

    Config config_;
    int since_detection_ = 0;
    cv::Size source_size_;
    cv::Mat previous_, signature_;
    std::vector<Track> tracks_;
};

}  // namespace keyframe
