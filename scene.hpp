#pragma once
#include "tracker.hpp"
#include <opencv2/imgproc.hpp>

namespace scene {
// Ground truth drives the synthetic scene, not the flow estimate.
inline keyframe::Box target(int frame) {
    return {{46.f + 8 * frame, 77.f + 2 * frame, 100, 64}, 7, 1.f};
}

inline cv::Mat render(int frame) {
    cv::Mat image(220, 320, CV_8UC3, cv::Scalar(39, 29, 20));
    const auto xy = cv::Point(target(frame).bounds.tl());
    auto tile = image(cv::Rect(xy, cv::Size(100, 64)));
    cv::rectangle(tile, {1, 1, 98, 62}, {105, 83, 57}, cv::FILLED);
    cv::rectangle(tile, {6, 6, 88, 52}, {59, 44, 32}, cv::FILLED);
    cv::RNG rng(247);
    for (int y = 10; y <= 48; y += 12) {
        for (int x = 10; x <= 84; x += 12) {
            if (rng.uniform(0, 3)) {
                cv::rectangle(tile, {x, y, 8, 8}, {182, 215, 222}, cv::FILLED);
            }
        }
    }
    return image;
}
}  // namespace scene
