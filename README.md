# auto_aim

RoboMaster 大考核视觉端：树莓派 3B + OV5647 摄像头识别装甲板（红/蓝互斥切换），后续把目标偏差通过串口发给电控驱动二轴云台。

## 架构

```
OV5647 摄像头 (CSI, 640×480)
        │  GStreamer / libcamera
        ▼
   main.cpp ── 解析参数、取帧、主循环、--debug 调试模式
        │ 调用
        ▼
   armor_detector.cpp  ───────────── 阈值/常量在 detection_params.hpp
        │
        ├─ makeMasks       按颜色生成 mask
        ├─ findContours     找轮廓
        ├─ filterBars      按面积 / 长宽比 / 倾角 / 对比度筛灯条
        ├─ choosePair      两根灯条配对
        └─ detectFrame     返回检测结果并画框
        │
        ▼
   （待做）dx, dy 偏差 → 串口 UART → 电控 STM32 → 二轴云台舵机
```

## 文件

| 文件 | 作用 |
|---|---|
| `include/detection_params.hpp` | 常量：红/蓝 HSV 阈值、灯条筛选与配对阈值、颜色模式 |
| `include/armor_detector.hpp` | 检测相关函数声明 |
| `src/armor_detector.cpp` | 检测算法：mask → 轮廓 → 灯条 → 配对 → 画框 |
| `src/main.cpp` | 入口：解析参数、摄像头、主循环（基准模式 / `--debug`） |

## 常用名字

代码里的英文名不用死记，先知道大概意思就行。

| 英文名 | 中文意思 | 简单说明 |
|---|---|---|
| `ColorMode` | 颜色模式 | 选红色或蓝色 |
| `DetectionParams` | 检测参数 | 放亮度、颜色差、灯条和配对阈值 |
| `LightBar` | 灯条信息 | 记录一根候选灯条的位置、角度、面积等 |
| `DetectionResult` | 检测结果 | 保存 mask、灯条、中心点和结果图 |
| `defaultDetectionParams` | 默认检测参数 | 按所选颜色给一组默认参数 |
| `makeMasks` | 生成掩膜 | 按红/蓝和颜色条件筛像素 |
| `localContrast` | 局部对比度 | 比较灯条区域和周围亮度 |
| `filterBars` | 筛选灯条 | 从轮廓里留下符合条件的灯条 |
| `choosePair` | 选择灯条配对 | 从候选灯条里找一对合适的 |
| `detectFrame` | 检测单帧 | 检测一张图，返回结果 |
