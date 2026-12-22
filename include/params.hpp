#pragma once

// ===================== 颜色模式（红蓝互斥） =====================
// 同一时刻只识别一种颜色：每一帧只按当前颜色生成一种 mask，不会同时识别红蓝
enum class ColorMode
{
    RED = 0,  // 红：H 0~25 与 170~179 两段（跨 0 度）
    BLUE = 1  // 蓝：H 95~130 一段（blue_armor.jpg 实测 H 103~125）
};

// HSV 阈值（基准模式用；调试模式里用滑块实时改）
constexpr int HSV_S_MIN = 80;        // 饱和度下限
constexpr int HSV_V_MIN = 150;       // 亮度下限
constexpr int RED_H_LOW_MAX = 25;    // 红：低段 H 上限（0~25）
constexpr int RED_H_HIGH_MIN = 170;  // 红：高段 H 下限（170~179）
constexpr int BLUE_H_MIN = 95;       // 蓝：H 下限
constexpr int BLUE_H_MAX = 130;      // 蓝：H 上限

// ===================== 灯条筛选 / 配对阈值 =====================
// 灯条筛选阈值
constexpr double BAR_MIN_AREA   = 30;    // 灯条最小面积（像素²）
constexpr double BAR_MAX_AREA   = 20000; // 灯条最大面积
constexpr float  BAR_MIN_ASPECT = 2.0f;  // 长/短 >= 2 才算细长灯条
constexpr float  BAR_MAX_TILT   = 25.0f; // 长边偏离竖直 <= 25°

// 配对条件（两条灯条 -> 一块装甲板）
constexpr float PAIR_MIN_LEN_RATIO = 0.5f;  // 短的/长的 >= 0.5（高度不能差太多）
constexpr float PAIR_MAX_TILT_DIFF = 15.0f; // 两条倾角差 <= 15°
constexpr float PAIR_MAX_DY_RATIO  = 0.5f;  // 中心高度差 <= 0.5×平均灯条长
constexpr float PAIR_MIN_GAP_RATIO = 1.0f;  // 水平间距 >= 1.0×平均灯条长
constexpr float PAIR_MAX_GAP_RATIO = 8.0f;  // 水平间距 <= 8.0×平均灯条长
