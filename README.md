[← Shikoh Akashi](https://github.com/SAkashi17)

# Keyframe tracking on a Kria KV260

**Semiconductor Hackathon · Team Idea Award**

Full YOLOv3 took about 68 ms for a single accelerator call. A 60 FPS input leaves 16.7 ms per frame. I implemented a tracker that reuses a detection across frames instead of trying to fit the same neural network into every time slot.

![Portable C++ demo: detector refresh in orange and optical flow in green.](trace.png)

The frames above come from a **synthetic test**, not the benchmark video. The box moves 8 pixels right and 2 down per frame. The tracker receives the reference box only on frames 0 and 12. The displayed score decays by a factor of 0.98 on each tracked frame; it is a heuristic, not a calibrated probability.

## Why 12 frames?

Here K is the number of frames between scheduled detector calls. The table compares three detection intervals using the **same full-size model** on one 1,616-frame road video. For fixed K, the first frame is always a detection.

| K | Detector calls | Processing FPS | mAP vs. teacher |
|---:|---:|---:|---:|
| 1 | 1,616 | 13.411 | 25.392% |
| **12** | **135** | **121.174** | **26.197%** |
| 32 | 51 | 224.559 | 18.269% |

At K = 12, one detector call followed by eleven optical-flow steps gave **9.04×** the throughput of the K = 1 baseline. K = 32 was faster but lost 7.928 percentage points of agreement relative to K = 12. New objects can also go unnoticed until the next detection.

- **Platform:** AMD Kria KV260, DPUCZDX8G B4096, INT8 YOLOv3, three classes, 416 × 416 input.
- **Timing:** 512 × 256 VP9 video at 60 FPS. Processing FPS excludes pre-decoding, warm-up and display. The K = 12 figure is the median of three runs. Counting decode time gives **71.262 FPS**. These are throughput measurements, not a bound on per-frame latency.
- **Accuracy:** YOLO11s pseudo-labels, not human ground truth. The small increase at K = 12 is not evidence that tracking improved accuracy. A separate still-image evaluation is not comparable to these video scores.

## What runs between detections

1. Pick up to 24 Shi–Tomasi features inside each detected box.
2. Track all boxes' points in one pyramidal Lucas–Kanade call. Discard failed, out-of-frame or high-error matches.
3. Require at least four surviving points and half of the original set. Take the median displacement independently along x and y to reduce the effect of outliers.
4. Translate the box without changing its scale. In fixed mode a failed track drops out until the next keyframe. Optional adaptive mode requests a fresh detection on a scene cut or failing track.

## Run the portable version

C++17, CMake 3.16+ and OpenCV development libraries are required. From this directory:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
(cd build && ctest --output-on-failure)
./build/demo replay.png
```

The [demo](demo.cpp) synthesizes 13 frames and prints four samples. Expect two detector calls and x positions near 46, 78, 110 and 142. No camera, dataset, model weights or accelerator required.

### Scope and verification

I separated tracking from the board-specific runtime and display. [Tracker::step](tracker.cpp) takes one BGR image and a detector callback. The callback returns valid, clipped boxes in the original frame coordinates. Call `reset()` between videos. The demo only supplies synthetic detections; it does not reproduce the hardware benchmark.

The [portable tests](tests.cpp) check detection cadence, motion after resizing, score decay, scene changes, lost tracks and resets. During extraction I also compared against the original tracking functions locally on 1,040 synthetic frames (four intervals × two modes × two tracking widths × 65 frames). Frame decisions, box counts, coordinates, labels and scores matched in that comparison. The original board code, third-party video, and detector are not distributed here.

**Next experiment:** compare fixed and adaptive refresh on manually annotated sequences with occlusions, rapid camera motion and objects entering the frame.
