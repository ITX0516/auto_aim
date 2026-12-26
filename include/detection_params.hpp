#pragma once

enum class ColorMode
{
    RED,
    BLUE
};

struct DetectionParams
{
    int minTargetBrightness;   // 目标颜色通道阈值：红用 R，蓝用 B
    int minColorDifference;    // 目标与反色通道的最小差值（红 R-B，蓝 B-R）
    int minLocalContrast;      // 灯条比周围一圈亮多少（按目标通道计算）
    int contrastMargin;
    float minBarAspect;
    double minBarArea;
    float maxBarTilt;
    float minLengthRatio;
    float maxTiltDifference;
    float maxVerticalOffsetRatio;
    float minGapRatio;
    float maxGapRatio;
};

inline DetectionParams defaultDetectionParams(ColorMode mode)
{
    const bool red = mode == ColorMode::RED;
    return {red ? 165 : 205,
            14, 70, 5,
            red ? 1.5f : 1.3f, 5.0, 45.0f,
            0.58f, 25.0f, 1.25f, 0.8f, 3.5f};
}

constexpr double BAR_MAX_AREA = 20000.0;
