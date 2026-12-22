#include "scene.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace keyframe;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void motion(int interval, int width) {
    Tracker tracker({interval, false, width});
    for (int i = 0; i <= 12; ++i) {
        bool called = false;
        const Frame r = tracker.step(scene::render(i), [&](const cv::Mat&) {
            called = true;
            return std::vector<Box>{scene::target(i)};
        });
        check(called == (i % interval == 0), "wrong detector cadence");
        check(r.boxes.size() == 1 && r.boxes[0].label == 7, "lost target");
        check(cv::norm(r.boxes[0].bounds.tl() - scene::target(i).bounds.tl()) < 1.0,
              "translation exceeded one pixel of drift");
        check(std::abs(r.boxes[0].score - std::pow(0.98, i % interval)) < 1e-5,
              "score decay or refresh");
    }
}

int main() {
    motion(1, 640);
    motion(12, 640);
    motion(12, 160);
    Tracker multiple;
    multiple.step(scene::render(0), [](const cv::Mat&) {
        return std::vector<Box>{{{0, 0, 8, 8}, 0, 1.f}, scene::target(0)};
    });
    const Detector unexpected = [](const cv::Mat&) -> std::vector<Box> {
        throw std::runtime_error("unnecessary detector call");
    };
    const Frame one = multiple.step(scene::render(1), unexpected);
    check(one.boxes.size() == 1 && one.boxes.front().label == 7,
          "a weak track should not invalidate the other box");
    Tracker empty({12, true});
    empty.step(scene::render(0), [](const cv::Mat&) { return std::vector<Box>{}; });
    check(empty.step(scene::render(0), unexpected).boxes.empty(), "empty detections");
    cv::Mat dark = cv::Mat::zeros(90, 120, CV_8UC3);
    cv::Mat light(90, 120, CV_8UC3, cv::Scalar::all(255));
    int calls = 0;
    const auto blank = [&](const cv::Mat&) {
        ++calls;
        return std::vector<Box>{{{10, 10, 26, 28}, 1, 1.f}};
    };
    Tracker adaptive({12, true});
    check(adaptive.step(dark, blank).mode == Mode::detect, "first frame");
    check(adaptive.step(dark, blank).mode == Mode::weak_flow, "featureless target");
    check(adaptive.step(light, blank).mode == Mode::scene_change, "cut takes priority");
    check(calls == 3, "adaptive detector calls");
    Tracker fixed;
    fixed.step(dark, blank);
    check(fixed.step(light, blank).boxes.empty() && calls == 4, "fixed mode on lost target");
    fixed.reset();
    check(fixed.step(light, blank).mode == Mode::detect, "reset");
    try {
        fixed.step(scene::render(0), unexpected);
        check(false, "accepted a new frame size without reset");
    } catch (const std::invalid_argument&) {}
    try {
        Tracker invalid({0});
        check(false, "accepted zero interval");
    } catch (const std::invalid_argument&) {}
    std::cout << "All tracker checks passed\n";
}
