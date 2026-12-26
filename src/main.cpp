#include <chrono>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>

#include "armor_detector.hpp"

using namespace cv;

int main(int argc, char **argv)
{
    bool debugMode = false;
    ColorMode mode = ColorMode::RED;
    std::string videoPath;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--debug")
            debugMode = true;
        else if (arg == "--color" && i + 1 < argc)
        {
            const std::string color = argv[++i];
            if (color == "red") mode = ColorMode::RED;
            else if (color == "blue") mode = ColorMode::BLUE;
            else
            {
                std::cerr << "Unknown color: " << color << " (expected red or blue)" << std::endl;
                return 2;
            }
        }
        else if (arg == "--video" && i + 1 < argc)
            videoPath = argv[++i];
    }

    VideoCapture capture;
    if (!videoPath.empty())
    {
        if (!capture.open(videoPath))
        {
            std::cerr << "Cannot open video: " << videoPath << std::endl;
            return 1;
        }
    }
    else
    {
        const std::string pipeline =
            "libcamerasrc ! video/x-raw,width=640,height=480,format=BGRx ! "
            "videoconvert ! video/x-raw,format=BGR ! appsink drop=1 max-buffers=2";
        if (!capture.open(pipeline, CAP_GSTREAMER) && !capture.open(0, CAP_V4L2))
        {
            std::cerr << "Cannot open camera" << std::endl;
            return 1;
        }
        capture.set(CAP_PROP_FRAME_WIDTH, 640);
        capture.set(CAP_PROP_FRAME_HEIGHT, 480);
    }

    DetectionParams params = defaultDetectionParams(mode);
    Mat frame;
    if (videoPath.empty())
        for (int i = 0; i < 30; ++i) capture >> frame;

    if (!debugMode)
    {
        const int frameLimit = videoPath.empty() ? 100 : INT_MAX;
        int processed = 0;
        int candidatePairs = 0;
        auto start = std::chrono::steady_clock::now();
        while (processed < frameLimit && capture.read(frame))
        {
            if (frame.empty()) break;
            if (!videoPath.empty() && frame.size() != Size(640, 480))
                resize(frame, frame, Size(640, 480));
            DetectionResult detection = detectFrame(frame, mode, params);
            candidatePairs += detection.found;
            ++processed;
        }
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        if (processed > 0)
            std::cout << "processed=" << processed << " candidate_pairs=" << candidatePairs
                      << " fps=" << processed / seconds << std::endl;
        return 0;
    }

    if (std::getenv("DISPLAY") == nullptr)
    {
        std::cerr << "Run debug mode in the VNC desktop" << std::endl;
        return 1;
    }

    namedWindow("1 target channel", WINDOW_NORMAL);
    namedWindow("2 color mask", WINDOW_NORMAL);
    namedWindow("3 detection", WINDOW_NORMAL);
    namedWindow("Parameters", WINDOW_NORMAL);

    int targetBrightness = params.minTargetBrightness;
    int colorDifference = params.minColorDifference;
    int contrast = params.minLocalContrast;
    int aspectX10 = static_cast<int>(params.minBarAspect * 10.0f);
    int area = static_cast<int>(params.minBarArea);
    createTrackbar("Target brightness", "Parameters", &targetBrightness, 255);
    createTrackbar("Color difference", "Parameters", &colorDifference, 150);
    createTrackbar("Local contrast", "Parameters", &contrast, 150);
    createTrackbar("Bar aspect x10", "Parameters", &aspectX10, 60);
    createTrackbar("Bar min area", "Parameters", &area, 500);

    while (true)
    {
        if (!capture.read(frame))
        {
            if (videoPath.empty()) break;
            capture.set(CAP_PROP_POS_FRAMES, 0);
            if (!capture.read(frame)) break;
        }
        if (!videoPath.empty() && frame.size() != Size(640, 480))
            resize(frame, frame, Size(640, 480));
        params.minTargetBrightness = targetBrightness;
        params.minColorDifference = colorDifference;
        params.minLocalContrast = contrast;
        params.minBarAspect = aspectX10 / 10.0f;
        params.minBarArea = area;
        DetectionResult detection = detectFrame(frame, mode, params);
        imshow("1 target channel", detection.channelMask);
        imshow("2 color mask", detection.colorMask);
        imshow("3 detection", detection.result);
        const int key = waitKey(1);
        if (key == 27) break;
        if (key == 'r' || key == 'R' || key == 'b' || key == 'B')
        {
            mode = (key == 'r' || key == 'R') ? ColorMode::RED : ColorMode::BLUE;
            params = defaultDetectionParams(mode);
            targetBrightness = params.minTargetBrightness;
            colorDifference = params.minColorDifference;
            contrast = params.minLocalContrast;
            aspectX10 = static_cast<int>(params.minBarAspect * 10.0f);
            area = static_cast<int>(params.minBarArea);
            setTrackbarPos("Target brightness", "Parameters", targetBrightness);
            setTrackbarPos("Color difference", "Parameters", colorDifference);
            setTrackbarPos("Local contrast", "Parameters", contrast);
            setTrackbarPos("Bar aspect x10", "Parameters", aspectX10);
            setTrackbarPos("Bar min area", "Parameters", area);
        }
    }
    destroyAllWindows();
    return 0;
}
