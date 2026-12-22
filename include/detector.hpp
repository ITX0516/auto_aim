#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

// 一条灯条候选：由轮廓的最小外接旋转矩形得到
struct LightBar
{
    cv::RotatedRect rect; // 最小外接旋转矩形
    cv::Rect bbox;        // 正外接框（画图/合并用）
    cv::Point2f center;   // 中心
    float length;         // 长边（灯条长度方向）
    float width;          // 短边（灯条宽度方向）
    float tilt;           // 长边偏离竖直方向的角度（度，0 = 完全竖直）
    double area;          // 轮廓面积
};

// 从轮廓里筛出灯条候选并画蓝框（minAspect / minArea 由调用方给，调试模式用滑块值）
std::vector<LightBar> filterLightBars(const std::vector<std::vector<cv::Point>> &contours,
                                      cv::Mat &result, float minAspect, double minArea);

// 两两配对，找最像装甲板的一对灯条（返回是否找到；bestI / bestJ 是 bars 的下标）
bool findArmorPair(const std::vector<LightBar> &bars, int &bestI, int &bestJ);

// 检查一对灯条（L 左 R 右）为什么不能配对，返回带数值的原因；能配对返回空字符串
std::string pairRejectReason(const LightBar &L, const LightBar &R);

// 画装甲板（绿框/黄点/红点），返回装甲板中心
cv::Point2f drawArmor(cv::Mat &result, const LightBar &L, const LightBar &R);
