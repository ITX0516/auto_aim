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
   detector.cpp  ───────────── 阈值/常量在 params.hpp
        │
        ├─ buildColorMask   HSV 阈值 → 当前颜色(红/蓝)的 mask
        ├─ findContours     找轮廓
        ├─ filterLightBars  面积 / 长宽比 / 倾角 → 灯条候选
        ├─ findArmorPair    两两配对 → 装甲板
        └─ drawArmor        画绿框 + 中心点
        │
        ▼
   （待做）dx, dy 偏差 → 串口 UART → 电控 STM32 → 二轴云台舵机
```

## 文件

| 文件 | 作用 |
|---|---|
| `include/params.hpp` | 常量：红/蓝 HSV 阈值、灯条筛选与配对阈值、颜色模式 |
| `include/detector.hpp` | 检测相关函数声明 |
| `src/detector.cpp` | 检测算法：mask → 轮廓 → 灯条 → 配对 → 画框 |
| `src/main.cpp` | 入口：解析参数、摄像头、主循环（基准模式 / `--debug`） |
