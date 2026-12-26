#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "armor_detector.hpp"

using namespace cv;

struct Counters
{
    int correct = 0;
    int falsePositive = 0;
    int merged = 0;
    int missed = 0;

    void apply(char kind, int delta)
    {
        if (kind == 'Y') correct += delta;
        else if (kind == 'F') falsePositive += delta;
        else if (kind == 'M') merged += delta;
        else if (kind == 'N') missed += delta;
    }

    int total() const { return correct + falsePositive + merged + missed; }
};

struct Label
{
    char kind = 0;
    DetectionParams params{};
    bool found = false;
    Point2f center;
};

struct LabelChange
{
    int frame;
    Label previous;
    char newKind;
};

static int colorIndex(ColorMode mode)
{
    return mode == ColorMode::RED ? 1 : 0;
}

static const char *colorName(ColorMode mode)
{
    return mode == ColorMode::RED ? "RED" : "BLUE";
}

static void markDirty(int, void *userdata)
{
    *static_cast<bool *>(userdata) = true;
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: manual_test <video> [red|blue]" << std::endl;
        return 2;
    }

    ColorMode mode = ColorMode::RED; // 与主程序默认一致
    if (argc > 2)
    {
        const std::string c = argv[2];
        if (c == "red") mode = ColorMode::RED;
        else if (c == "blue") mode = ColorMode::BLUE;
        else
        {
            std::cerr << "Unknown color: " << c << " (expected red or blue)" << std::endl;
            return 2;
        }
    }

    if (std::getenv("DISPLAY") == nullptr)
    {
        std::cerr << "No DISPLAY; run this in the VNC desktop" << std::endl;
        return 1;
    }

    VideoCapture capture(argv[1]);
    if (!capture.isOpened())
    {
        std::cerr << "Cannot open video: " << argv[1] << std::endl;
        return 1;
    }

    const int frameCount = static_cast<int>(capture.get(CAP_PROP_FRAME_COUNT));
    if (frameCount <= 0)
    {
        std::cerr << "Cannot determine frame count: " << argv[1] << std::endl;
        return 1;
    }

    DetectionParams params = defaultDetectionParams(mode);

    int targetBrightness = params.minTargetBrightness;
    int colorDifference = params.minColorDifference;
    int localContrast = params.minLocalContrast;
    int aspectX10 = static_cast<int>(params.minBarAspect * 10.0f);
    int minArea = static_cast<int>(params.minBarArea);
    bool dirty = true;

    namedWindow("1 target channel", WINDOW_NORMAL);
    namedWindow("2 color mask", WINDOW_NORMAL);
    namedWindow("3 detection", WINDOW_NORMAL);
    namedWindow("Parameters", WINDOW_NORMAL);
    resizeWindow("Parameters", 440, 300);
    createTrackbar("Target brightness", "Parameters", &targetBrightness, 255, markDirty, &dirty);
    createTrackbar("Color difference", "Parameters", &colorDifference, 150, markDirty, &dirty);
    createTrackbar("Local contrast", "Parameters", &localContrast, 150, markDirty, &dirty);
    createTrackbar("Bar aspect x10", "Parameters", &aspectX10, 60, markDirty, &dirty);
    createTrackbar("Bar min area", "Parameters", &minArea, 500, markDirty, &dirty);

    namespace fs = std::filesystem;
    const fs::path video(argv[1]);
    const fs::path root = video.parent_path() / "manual_runs";
    std::error_code error;
    fs::create_directories(root, error);
    std::string folder = (root / (video.filename().string() + "-XXXXXX")).string();
    if (error || !mkdtemp(folder.data()))
    {
        std::cerr << "Cannot create review directory under " << root << std::endl;
        return 1;
    }
    const fs::path run(folder);
    int frameIndex = 0;
    int loadedFrame = -1;
    int saveSeq = 0;
    Mat frame;
    DetectionResult detection;
    Counters counters[2];
    std::map<int, Label> labels[2];
    std::vector<LabelChange> history[2];

    // 每次标记或撤销都更新同一份清单，保留该帧当时的参数，而非退出时的滑块值。
    auto saveLabels = [&]() {
        std::ofstream csv(run / "labels.tmp");
        csv << "color,frame,label,TB,CD,LC,Aspect_x10,Area,found,center_x,center_y\n";
        for (ColorMode c : {ColorMode::BLUE, ColorMode::RED})
        {
            for (const auto &[idx, item] : labels[colorIndex(c)])
            {
                const auto &p = item.params;
                csv << colorName(c) << ',' << idx + 1 << ',' << item.kind << ','
                    << p.minTargetBrightness << ',' << p.minColorDifference << ','
                    << p.minLocalContrast << ',' << cvRound(p.minBarAspect * 10) << ','
                    << p.minBarArea << ',' << item.found << ',' << item.center.x << ','
                    << item.center.y << '\n';
            }
        }
        csv.close();
        if (csv) fs::rename(run / "labels.tmp", run / "labels.csv", error);
        if (!csv || error)
            std::cerr << "Could not save labels in " << run << std::endl;
    };

    std::cout << "Keys: LEFT/RIGHT prev/next; Y correct, F false detection, "
                 "M merged targets, N missed target; "
                 "R/B switch color (resets sliders); U undo last label; "
                 "S save one comparison image; Esc quit." << std::endl;
    std::cout << "Labels and manual snapshots: " << run << std::endl;

    while (true)
    {
        if (dirty)
        {
            // 滑块变化或切色只重算当前帧；顺序播放也不必反复 seek。
            if (loadedFrame != frameIndex)
            {
                if ((frameIndex != loadedFrame + 1 && !capture.set(CAP_PROP_POS_FRAMES, frameIndex)) ||
                    !capture.read(frame) || frame.empty())
                {
                    std::cerr << "Frame read failed at " << frameIndex + 1 << std::endl;
                    break;
                }
                if (frame.size() != Size(640, 480))
                    resize(frame, frame, Size(640, 480));
                loadedFrame = frameIndex;
            }

            params.minTargetBrightness = targetBrightness;
            params.minColorDifference = colorDifference;
            params.minLocalContrast = localContrast;
            params.minBarAspect = aspectX10 / 10.0f;
            params.minBarArea = minArea;
            detection = detectFrame(frame, mode, params);

            char text[256];
            std::snprintf(text, sizeof(text), "%s frame %d/%d bars=%zu pair=%s",
                          colorName(mode), frameIndex + 1, frameCount,
                          detection.bars.size(),
                          detection.found ? "FOUND" : detection.rejectReason.c_str());
            putText(detection.result, text, Point(6, 20), FONT_HERSHEY_SIMPLEX,
                    0.48, Scalar(0, 255, 0), 1, LINE_AA);

            const int ci = colorIndex(mode);
            auto lit = labels[ci].find(frameIndex);
            char pline[160];
            std::snprintf(pline, sizeof(pline),
                          "TB=%d CD=%d LC=%d Asp=%.1f Area=%d label=%c",
                          targetBrightness, colorDifference, localContrast,
                          aspectX10 / 10.0f, minArea,
                          lit == labels[ci].end() ? '-' : lit->second.kind);
            putText(detection.result, pline, Point(6, 42), FONT_HERSHEY_SIMPLEX,
                    0.40, Scalar(0, 255, 255), 1, LINE_AA);
            dirty = false;
        }

        imshow("1 target channel", detection.channelMask);
        imshow("2 color mask", detection.colorMask);
        imshow("3 detection", detection.result);
        const int rawKey = waitKeyEx(20);
        if (rawKey == -1) continue;
        // GTK 在高 16 位附带 NumLock 等状态；低 16 位保留完整方向键码。
        const int key = rawKey & 0xffff;
        if (key == 27)
            break;

        const bool rightKey = key == 65363 || rawKey == 2555904;
        const bool leftKey = key == 65361 || rawKey == 2424832;

        if (rightKey)
        {
            frameIndex = std::min(frameIndex + 1, frameCount - 1);
            dirty = true;
        }
        else if (leftKey)
        {
            frameIndex = std::max(frameIndex - 1, 0);
            dirty = true;
        }
        else if (key == 'r' || key == 'R' || key == 'b' || key == 'B')
        {
            mode = (key == 'r' || key == 'R') ? ColorMode::RED : ColorMode::BLUE;
            params = defaultDetectionParams(mode);
            targetBrightness = params.minTargetBrightness;
            colorDifference = params.minColorDifference;
            localContrast = params.minLocalContrast;
            aspectX10 = static_cast<int>(params.minBarAspect * 10.0f);
            minArea = static_cast<int>(params.minBarArea);
            setTrackbarPos("Target brightness", "Parameters", targetBrightness);
            setTrackbarPos("Color difference", "Parameters", colorDifference);
            setTrackbarPos("Local contrast", "Parameters", localContrast);
            setTrackbarPos("Bar aspect x10", "Parameters", aspectX10);
            setTrackbarPos("Bar min area", "Parameters", minArea);
            dirty = true;
            std::cout << "Color -> " << colorName(mode) << std::endl;
        }
        else if (key == 'u' || key == 'U')
        {
            const int ci = colorIndex(mode);
            if (history[ci].empty())
            {
                std::cout << "Nothing to undo for " << colorName(mode) << std::endl;
            }
            else
            {
                const LabelChange change = history[ci].back();
                history[ci].pop_back();
                counters[ci].apply(change.newKind, -1);
                if (change.previous.kind)
                {
                    labels[ci][change.frame] = change.previous;
                    counters[ci].apply(change.previous.kind, 1);
                }
                else
                {
                    labels[ci].erase(change.frame);
                }
                saveLabels();
                frameIndex = change.frame;
                dirty = true;
                std::cout << "Undo frame " << change.frame + 1
                          << " (" << colorName(mode) << "): removed "
                          << change.newKind << std::endl;
            }
        }
        else if (key == 'y' || key == 'Y' || key == 'f' || key == 'F' ||
                 key == 'm' || key == 'M' || key == 'n' || key == 'N')
        {
            const char kind = static_cast<char>(std::toupper(key));
            const int ci = colorIndex(mode);
            Label &item = labels[ci][frameIndex];
            history[ci].push_back({frameIndex, item, kind});
            if (item.kind)
                counters[ci].apply(item.kind, -1);
            counters[ci].apply(kind, 1);
            item = {kind, params, detection.found, detection.center};
            saveLabels();
            dirty = true;
            std::cout << "frame " << frameIndex + 1 << " ("
                      << colorName(mode) << "): " << kind << std::endl;
            if (frameIndex < frameCount - 1) ++frameIndex;
        }
        else if (key == 's' || key == 'S')
        {
            // 一次只存一张：上排原图和结果，下排通道阈值和颜色掩膜。
            Mat channel, color, top, bottom, panel;
            cvtColor(detection.channelMask, channel, COLOR_GRAY2BGR);
            cvtColor(detection.colorMask, color, COLOR_GRAY2BGR);
            hconcat(frame, detection.result, top);
            hconcat(channel, color, bottom);
            vconcat(top, bottom, panel);
            const auto file = run / format("%s_f%06d_%03d.png", colorName(mode), frameIndex + 1, ++saveSeq);
            if (imwrite(file.string(), panel))
                std::cout << "Saved " << file << std::endl;
            else
                std::cerr << "Save failed: " << file << std::endl;
        }
    }

    for (int ci = 0; ci < 2; ++ci)
    {
        const ColorMode m = ci == 1 ? ColorMode::RED : ColorMode::BLUE;
        std::cout << "\nManual labels [" << colorName(m) << "]: total=" << counters[ci].total()
                  << " correct=" << counters[ci].correct
                  << " false=" << counters[ci].falsePositive
                  << " merged=" << counters[ci].merged
                  << " missed=" << counters[ci].missed << std::endl;

    }
    std::cout << "Review directory: " << run << std::endl;
    destroyAllWindows();
    return 0;
}
