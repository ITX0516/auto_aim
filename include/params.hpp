#pragma once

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
