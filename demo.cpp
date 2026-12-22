#include "scene.hpp"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    using namespace keyframe;
    Tracker tracker;
    int calls = 0;
    cv::Mat strip(292, 1280, CV_8UC3, cv::Scalar(39, 29, 20));
    for (int i = 0; i <= 12; ++i) {
        cv::Mat image = scene::render(i);
        const Frame result = tracker.step(image, [&](const cv::Mat&) {
            ++calls;
            return std::vector<Box>{scene::target(i)};
        });
        if (result.boxes.empty()) {
            std::cerr << "Track lost at frame " << i << '\n';
            return 1;
        }
        if (i % 4 != 0) continue;
        const bool detect = result.mode == Mode::detect;
        const auto& box = result.boxes.front();
        std::cout << "frame " << i << (detect ? "  detect" : "  track ")
                  << "  x=" << box.bounds.x << "  y=" << box.bounds.y << '\n';
        // Annotations are applied only after tracking.
        const cv::Scalar ink(244, 235, 222), muted(194, 167, 143);
        const cv::Scalar accent = detect ? cv::Scalar(100, 181, 255) : cv::Scalar(194, 223, 80);
        const int left = (i / 4) * image.cols;
        cv::Mat panel = strip(cv::Rect(left, 0, image.cols, strip.rows));
        image.copyTo(panel(cv::Rect(0, 42, image.cols, image.rows)));
        cv::rectangle(panel, {16, 9, 288, 4}, accent, cv::FILLED);
        auto label = [&](const std::string& text, int x, int y, cv::Scalar color) {
            cv::putText(panel, text, {x, y}, cv::FONT_HERSHEY_DUPLEX, 0.68, color, 1, cv::LINE_AA);
        };
        label(i < 10 ? "0" + std::to_string(i) : "12", 18, 48, ink);
        label(detect ? "DETECT" : "TRACK", 200, 48, accent);
        const int x = cvRound(box.bounds.x), y = cvRound(box.bounds.y) + 42;
        cv::rectangle(panel, {x - 5, y - 5, 110, 74}, accent, 2);
        cv::line(panel, {18, 230}, {302, 230}, muted);
        cv::circle(panel, {x + 50, 230}, 5, accent, cv::FILLED);
        label("x = " + std::to_string(x) + " px", 18, 269, ink);
        label("s " + cv::format("%.2f", box.score), 213, 269, muted);
    }
    std::cout << calls << " detector calls in 13 frames\n";
    if (argc == 2 && !cv::imwrite(argv[1], strip)) return 1;
}
