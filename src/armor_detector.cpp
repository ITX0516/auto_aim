#include "armor_detector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace cv;

static float barTilt(const RotatedRect &rect)
{
    Point2f corners[4];
    rect.points(corners);
    const Point2f edgeA = corners[1] - corners[0];
    const Point2f edgeB = corners[2] - corners[1];
    Point2f axis = edgeA.dot(edgeA) >= edgeB.dot(edgeB) ? edgeA : edgeB;
    // 长轴统一指向下方，左右倾才有不同符号。
    if (axis.y < 0) axis = -axis;
    return static_cast<float>(std::atan2(axis.x, axis.y) * 180.0 / CV_PI);
}

static double localContrast(const Mat &target, const std::vector<Point> &contour,
                            int margin)
{
    const Rect bounds(0, 0, target.cols, target.rows);
    const Rect box = boundingRect(contour);
    const Rect outer = Rect(box.x - margin, box.y - margin,
                            box.width + 2 * margin, box.height + 2 * margin) & bounds;
    if (outer.empty())
        return 0.0;

    Mat inside = Mat::zeros(outer.size(), CV_8UC1);
    std::vector<Point> shifted;
    shifted.reserve(contour.size());
    for (const Point &point : contour)
        shifted.emplace_back(point.x - outer.x, point.y - outer.y);
    const std::vector<std::vector<Point>> localContours{shifted};
    drawContours(inside, localContours, 0, Scalar(255), FILLED);

    Mat ring(outer.size(), CV_8UC1, Scalar(255));
    ring.setTo(0, inside);
    if (countNonZero(ring) == 0)
        return 0.0;

    const Mat patch = target(outer);
    return mean(patch, inside)[0] - mean(patch, ring)[0];
}

// LED 灯芯会偏白；蓝灯常有 B≈G，不能要求 B 明显高于 G。
static Mat makeMasks(const Mat &bgr, ColorMode mode, const DetectionParams &params,
                     Mat &channelMask, Mat &colorMask)
{
    std::vector<Mat> channels;  // split 按输入通道数分配，BGRA 的第 4 通道不参与检测。
    split(bgr, channels);
    const bool red = mode == ColorMode::RED;
    const Mat &target = channels[red ? 2 : 0];
    const Mat &opposite = channels[red ? 0 : 2];
    compare(target, params.minTargetBrightness, channelMask, CMP_GE);
    Mat diff, greenLimit, hueMask;
    subtract(target, opposite, diff);
    compare(diff, params.minColorDifference, colorMask, CMP_GT);
    // 红灯的 G 接近 B，橙色背景的 G 则明显高于 B。蓝灯允许轻微偏青。
    if (red)
        addWeighted(target, 0.30, opposite, 0.70, 3, greenLimit);
    else
        add(target, Scalar(6), greenLimit);
    compare(channels[1], greenLimit, hueMask, CMP_LE);
    bitwise_and(channelMask, colorMask, colorMask);
    bitwise_and(hueMask, colorMask, colorMask);
    return target;
}

static std::vector<LightBar> filterBars(const std::vector<std::vector<Point>> &contours,
                                        const Mat &target,
                                        const DetectionParams &params)
{
    std::vector<LightBar> bars;
    bars.reserve(contours.size());

    for (const std::vector<Point> &contour : contours)
    {
        const double area = contourArea(contour);
        if (area < params.minBarArea || area > BAR_MAX_AREA)
            continue;

        const RotatedRect rect = minAreaRect(contour);
        const float length = std::max(rect.size.width, rect.size.height);
        const float width = std::min(rect.size.width, rect.size.height);
        if (width < 1.0f || length / width < params.minBarAspect)
            continue;

        const float tilt = barTilt(rect);
        if (std::abs(tilt) > params.maxBarTilt)
            continue;

        const double contrast = localContrast(target, contour, params.contrastMargin);
        if (contrast < params.minLocalContrast)
            continue;

        LightBar bar{};
        bar.rect = rect;
        bar.bbox = boundingRect(contour);
        bar.center = rect.center;
        bar.length = length;
        bar.width = width;
        bar.tilt = tilt;
        bar.area = area;
        bar.localContrast = contrast;
        bars.push_back(bar);
    }
    return bars;
}

static bool choosePair(const std::vector<LightBar> &bars, const DetectionParams &params,
                       int &bestLeft, int &bestRight)
{
    bestLeft = -1;
    bestRight = -1;
    double bestScore = std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < bars.size(); ++i)
    {
        for (size_t j = i + 1; j < bars.size(); ++j)
        {
            int leftIndex = static_cast<int>(i);
            int rightIndex = static_cast<int>(j);
            if (bars[leftIndex].center.x > bars[rightIndex].center.x)
                std::swap(leftIndex, rightIndex);

            const LightBar &left = bars[leftIndex];
            const LightBar &right = bars[rightIndex];
            const float shortLength = std::min(left.length, right.length);
            const float longLength = std::max(left.length, right.length);
            const float averageLength = 0.5f * (left.length + right.length);
            const float lengthRatio = shortLength / longLength;
            const float tiltDifference = std::abs(left.tilt - right.tilt);
            if (lengthRatio < params.minLengthRatio || tiltDifference > params.maxTiltDifference)
                continue;

            // 沿平均灯条方向测错位，沿垂直于灯条的方向测间距，允许整块板随相机转动。
            const float rad = (left.tilt + right.tilt) * static_cast<float>(CV_PI / 360);
            const Point2f down(std::sin(rad), std::cos(rad));
            const Point2f delta = right.center - left.center;
            const float offset = std::abs(delta.dot(down)) / averageLength;
            const float gap = delta.dot(Point2f(down.y, -down.x)) / averageLength;
            if (gap < params.minGapRatio || gap > params.maxGapRatio ||
                offset > params.maxVerticalOffsetRatio)
                continue;

            // 常见小板正视时约 2.4，侧视会变窄；宽板仍可通过，不让两端恰好水平就胜出。
            const float gapCost = std::max({1.55f - gap, 0.f, gap - 2.4f});
            const double score = gapCost + tiltDifference / 30.f + (1.f - lengthRatio)
                               + 0.5f * offset - std::min({left.localContrast, right.localContrast, 120.0}) / 240.0;
            if (score < bestScore)
            {
                bestScore = score;
                bestLeft = leftIndex;
                bestRight = rightIndex;
            }
        }
    }
    return bestLeft >= 0;
}

DetectionResult detectFrame(const Mat &bgr, ColorMode mode,
                            const DetectionParams &params)
{
    DetectionResult detection;
    if (bgr.empty())
        return detection;
    if (bgr.type() != CV_8UC3 && bgr.type() != CV_8UC4)
    {
        detection.rejectReason = "expected 8-bit BGR or BGRA";
        return detection;
    }

    detection.result = bgr.clone();

    const Mat target = makeMasks(bgr, mode, params, detection.channelMask, detection.colorMask);
    std::vector<std::vector<Point>> contours;
    findContours(detection.colorMask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    detection.bars = filterBars(contours, target, params);

    for (const LightBar &bar : detection.bars)
        rectangle(detection.result, bar.bbox, Scalar(255, 0, 0), 1);

    detection.found = choosePair(detection.bars, params,
                                 detection.leftBar, detection.rightBar);
    if (detection.found)
    {
        const LightBar &left = detection.bars[detection.leftBar];
        const LightBar &right = detection.bars[detection.rightBar];
        const Rect armorBox = left.bbox | right.bbox;
        detection.center = (left.center + right.center) * 0.5f;
        rectangle(detection.result, armorBox, Scalar(0, 255, 0), 2);
        circle(detection.result, left.center, 3, Scalar(0, 255, 255), FILLED);
        circle(detection.result, right.center, 3, Scalar(0, 255, 255), FILLED);
        line(detection.result, left.center, right.center, Scalar(0, 255, 0), 1);
        circle(detection.result, detection.center, 4, Scalar(0, 0, 255), FILLED);
    }
    else if (detection.bars.empty())
        detection.rejectReason = "need 2 bars";
    else if (detection.bars.size() == 1)
        detection.rejectReason = "only 1 bar";
    else
        detection.rejectReason = "no valid pair";

    return detection;
}
