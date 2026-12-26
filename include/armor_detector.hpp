#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "detection_params.hpp"

struct LightBar
{
    cv::RotatedRect rect;
    cv::Rect bbox;
    cv::Point2f center;
    float length;
    float width;
    float tilt;
    double area;
    double localContrast;
};

struct DetectionResult
{
    cv::Mat channelMask;  // 目标颜色通道阈值后的二值图
    cv::Mat colorMask;    // 再叠加通道差筛选后的二值图（真正找轮廓用的）
    cv::Mat result;
    std::vector<LightBar> bars;
    int leftBar = -1;
    int rightBar = -1;
    bool found = false;
    cv::Point2f center{-1.f, -1.f};
    std::string rejectReason;
};

DetectionResult detectFrame(const cv::Mat &bgr, ColorMode mode,
                            const DetectionParams &params);
