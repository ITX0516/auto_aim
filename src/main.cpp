#include <iostream>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <string>
#include <cstdlib>   // std::getenv

#include "detector.hpp"
#include "params.hpp"

using namespace cv;

int main(int argc, char **argv) // [改动] 加了命令行参数（原来是 int main()）
{
    // [新增] 命令行参数：--debug 进入 VNC 桌面实时调试模式；--color red|blue 指定识别颜色（默认红）
    bool debugMode = false;
    ColorMode colorMode = ColorMode::RED;
    for (int k = 1; k < argc; ++k)
    {
        std::string arg = argv[k];
        if (arg == "--debug")
        {
            debugMode = true;
        }
        else if (arg == "--color" && k + 1 < argc)
        {
            std::string v = argv[++k];
            if (v == "red")
                colorMode = ColorMode::RED;
            else if (v == "blue")
                colorMode = ColorMode::BLUE;
            else
            {
                std::cout << "未知颜色: " << v << "（可选 red / blue）" << std::endl;
                return -1;
            }
        }
    }
    // 当前颜色对应的 H 上限（滑块 H_max 的默认值）：红 25，蓝 130
    auto defaultHMax = [](ColorMode m)
    { return m == ColorMode::RED ? RED_H_LOW_MAX : BLUE_H_MAX; };
    std::cout << "识别颜色: " << (colorMode == ColorMode::RED ? "红 (red)" : "蓝 (blue)") << std::endl;

    // 调用摄像头
    VideoCapture cap;
    std::string pipe = "libcamerasrc ! video/x-raw,width=640,height=480,format=BGRx "
                       "! videoconvert ! video/x-raw,format=BGR ! "
                       "appsink drop=1 max-buffers=2";
    if (!cap.open(pipe, CAP_GSTREAMER))
    {
        if (!cap.open(0, CAP_V4L2))
        {
            std::cout << "摄像头打开失败" << std::endl;
            return -1;
        }
        cap.set(CAP_PROP_FRAME_WIDTH, 640);
        cap.set(CAP_PROP_FRAME_HEIGHT, 480);
        std::cout << "打开方式:V4L2" << std::endl;
    }
    else
    {
        std::cout << "打开方式:GStreamer(libcamera)" << std::endl;
    }

    /*读取图片
    Mat src = imread("material/red_armor.png", IMREAD_COLOR);
    if (src.empty())
    {
        std::cout << "读取图片失败,请检查图片路径" << std::endl;
        return -1;
    }*/

    // 预热+测试
    Mat src;
    for (int i = 0; i < 30; ++i)
    {
        cap >> src;
    }
    std::cout << "预热完成" << std::endl;

    // ===================== [新增] 调试模式（VNC 桌面） =====================
    // 用法：在 VNC 桌面里打开终端，cd ~/auto_aim && ./build/auto_aim --debug
    //   - 摄像头持续取帧，实时显示 1_src / 2_mask / 3_result 三个窗口
    //   - 0_ctrl 窗口里的滑块实时调：S下限、V下限、H上限、长宽比×10、最小面积
    //   - ESC 退出；按 s 保存快照到 /tmp/dbg_N_{frame,mask,res}.jpg
    //   - 识别到装甲板会自动存图到 /tmp/auto_N_{frame,mask,res}.jpg：
    //     命中第 1 帧存一张，持续命中每 15 帧存一张；丢失后重置，下次命中重新存第一帧
    //   - 按 r 切红色、按 b 切蓝色（随时可切，同一帧只识别一种颜色）
    //   - 调试模式下帧率会低一些（VNC 桌面占 CPU），正常
    if (debugMode)
    {
        if (std::getenv("DISPLAY") == nullptr)
        {
            std::cout << "当前没有 DISPLAY（SSH 里 imshow 用不了）；请在 VNC 桌面的终端里运行" << std::endl;
            return -1;
        }

        namedWindow("0_ctrl", WINDOW_NORMAL);
        resizeWindow("0_ctrl", 320, 220);
        int sMin = HSV_S_MIN, vMin = HSV_V_MIN, hMax = defaultHMax(colorMode), aspectX10 = 20, minArea = 30;
        createTrackbar("S_min", "0_ctrl", &sMin, 255);
        createTrackbar("V_min", "0_ctrl", &vMin, 255);
        createTrackbar("H_max", "0_ctrl", &hMax, 179);
        createTrackbar("Aspect_x10", "0_ctrl", &aspectX10, 60);
        createTrackbar("Area_min", "0_ctrl", &minArea, 500);

        namedWindow("1_src", WINDOW_NORMAL);
        namedWindow("2_mask", WINDOW_NORMAL);
        namedWindow("3_result", WINDOW_NORMAL);
        resizeWindow("1_src", 480, 360);
        resizeWindow("2_mask", 480, 360);
        resizeWindow("3_result", 480, 360);

        std::cout << "调试模式：ESC 退出；按 s 存快照；按 r/b 切换红/蓝；拖 0_ctrl 滑块调阈值；识别到装甲板自动存图 /tmp/auto_N_*" << std::endl;

        auto prevT = std::chrono::steady_clock::now();
        int snapId = 0;
        // [新增·自动保存] 识别到装甲板时自动存图的状态：
        //   autoCountdown == 0 表示下一帧命中就存（第一帧），存完置 15，之后每 15 帧存一次；
        //   丢失（没命中）时清 0 -> 下次命中重新从“第一帧”开始存
        int autoId = 0;
        int autoCountdown = 0;
        while (true)
        {
            Mat frame;
            cap >> frame;
            if (frame.empty())
            {
                std::cout << "读到空帧" << std::endl;
                break;
            }

            // 解码（阈值来自滑块；只按当前颜色生成一种 mask）
            Mat hsv;
            cvtColor(frame, hsv, COLOR_BGR2HSV);
            Mat m = buildColorMask(hsv, colorMode, sMin, vMin, hMax);

            std::vector<std::vector<Point>> contours;
            std::vector<Vec4i> hierarchy;
            findContours(m, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

            Mat res = frame.clone();
            std::vector<LightBar> bars = filterLightBars(contours, res, aspectX10 / 10.0f, minArea);

            int bestI = -1, bestJ = -1;
            bool found = findArmorPair(bars, bestI, bestJ);
            Point2f center(-1, -1);
            if (found)
            {
                center = drawArmor(res, bars[bestI], bars[bestJ]);
            }

            // 实时帧率 + 状态文字
            auto nowT = std::chrono::steady_clock::now();
            double dtMs = std::chrono::duration<double, std::milli>(nowT - prevT).count();
            prevT = nowT;
            int fps = (dtMs > 0) ? (int)(1000.0 / dtMs + 0.5) : 0;

            std::string msg = std::string(colorMode == ColorMode::RED ? "RED" : "BLUE")
                            + "  fps " + std::to_string(fps)
                            + "  bars " + std::to_string((int)bars.size());
            if (found)
            {
                msg += "  armor (" + std::to_string((int)center.x) + "," + std::to_string((int)center.y) + ")";
            }
            else
            {
                msg += "  armor NO";
            }
            putText(res, msg, Point(8, 24), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 255), 2);

            // [新增·调试] 没配上时，在第二行显示“哪条配对条件卡住了”（带数值）
            if (!found)
            {
                std::string why = "";
                if (bars.size() < 2)
                {
                    why = "need 2 bars (have " + std::to_string((int)bars.size()) + ")";
                }
                else
                {
                    for (size_t a = 0; a < bars.size() && why.empty(); ++a)
                    {
                        for (size_t b = a + 1; b < bars.size() && why.empty(); ++b)
                        {
                            const LightBar *pL = &bars[a];
                            const LightBar *pR = &bars[b];
                            if (pL->center.x > pR->center.x)
                            {
                                const LightBar *tmp = pL;
                                pL = pR;
                                pR = tmp;
                            }
                            std::string r = pairRejectReason(*pL, *pR);
                            if (!r.empty())
                            {
                                why = "FAIL: " + r;
                            }
                        }
                    }
                    if (why.empty())
                    {
                        why = "FAIL: ?";
                    }
                }
                putText(res, why, Point(8, 48), FONT_HERSHEY_SIMPLEX, 0.55, Scalar(0, 128, 255), 2);
            }

            // [新增·自动保存] 命中第 1 帧存一张；持续命中每隔 15 帧存一张；丢失后重置，下次命中重新存第一帧
            if (found)
            {
                if (autoCountdown > 0)
                {
                    --autoCountdown;
                }
                if (autoCountdown == 0)
                {
                    std::string tag = "auto_" + std::to_string(autoId++);
                    imwrite("/tmp/" + tag + "_frame.jpg", frame);
                    imwrite("/tmp/" + tag + "_mask.jpg", m);
                    imwrite("/tmp/" + tag + "_res.jpg", res);
                    std::cout << "自动保存 /tmp/" << tag << "_{frame,mask,res}.jpg" << std::endl;
                    autoCountdown = 15; // 下一个 15 帧后再存
                }
            }
            else
            {
                autoCountdown = 0; // 丢失：下次识别到装甲板立即保存为第一帧
            }

            imshow("1_src", frame);
            imshow("2_mask", m);
            imshow("3_result", res);

            int key = waitKey(1);
            if (key == 27) // ESC
            {
                break;
            }
            if (key == 's' || key == 'S')
            {
                std::string tag = "dbg_" + std::to_string(snapId++);
                imwrite("/tmp/" + tag + "_frame.jpg", frame);
                imwrite("/tmp/" + tag + "_mask.jpg", m);
                imwrite("/tmp/" + tag + "_res.jpg", res);
                std::cout << "已保存 /tmp/" << tag << "_{frame,mask,res}.jpg" << std::endl;
            }
            // [新增·红蓝切换] 随时切换识别颜色：同一帧只按一种颜色生成 mask，不会同时识别红蓝
            if (key == 'r' || key == 'R')
            {
                colorMode = ColorMode::RED;
                hMax = RED_H_LOW_MAX;
                setTrackbarPos("H_max", "0_ctrl", hMax); // 滑块也回到红色默认值
                autoCountdown = 0;                       // 换颜色后重新开始自动保存
                std::cout << "切换为红色" << std::endl;
            }
            if (key == 'b' || key == 'B')
            {
                colorMode = ColorMode::BLUE;
                hMax = BLUE_H_MAX;
                setTrackbarPos("H_max", "0_ctrl", hMax); // 滑块也回到蓝色默认值
                autoCountdown = 0;                       // 换颜色后重新开始自动保存
                std::cout << "切换为蓝色" << std::endl;
            }
        }
        destroyAllWindows();
        return 0;
    }
    // ===================== [新增] 调试模式结束 =====================

    // [改动] 形态学已注释（见循环里），kernel 暂时不用；要恢复形态学时再用
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));

    const int N = 100;
    int savedHit = 0;
    int savedMiss = 0;            // 区分是否识别成功
    int hitCount = 0;             // [新增] 命中装甲板的帧数（打印成功率用）
    double capMs = 0, procMs = 0; // 区分摄像头和程序处理速度
    const int MAX_SAVE = 5;
    auto t0 = std::chrono::steady_clock::now();
    int procCount = 0;
    auto dur = [](auto a, auto b)
    {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    // [新增·调试] 各阶段耗时累加器（调完性能后可以删掉）
    double d_cvt = 0, d_inr = 0, d_mor = 0, d_cnt = 0, d_drw = 0;
    //开始循环
    for (int i = 0; i < N; ++i)
    {
        // 正式读取第一帧
        auto ta = std::chrono::steady_clock::now();
        cap >> src;
        auto tb = std::chrono::steady_clock::now();
        if (src.empty())
        {
            std::cout << "读到空帧" << std::endl;
            break;
        }

        // hsv转换
        auto p0 = std::chrono::steady_clock::now();
        Mat hsv;
        cvtColor(src, hsv, COLOR_BGR2HSV);

        // hsv阈值处理（只按当前颜色生成一种 mask，红蓝互斥）
        auto p1 = std::chrono::steady_clock::now();
        Mat mask = buildColorMask(hsv, colorMode, HSV_S_MIN, HSV_V_MIN, defaultHMax(colorMode));

        // 形态学去噪
        auto p2 = std::chrono::steady_clock::now();
        // [改动·性能] 原来这里有两行 5x5 形态学：
        //     morphologyEx(mask, mask, MORPH_OPEN, kernel);
        //     morphologyEx(mask, mask, MORPH_CLOSE, kernel);
        // 实测它们占 57 ms / 85 ms（Pi 3B 上两次 5x5 太慢），注释掉后处理 ~30 ms -> ~28 fps。
        // 去掉后 mask 有少量噪点/断口，靠下面的灯条筛选（面积/长宽比/倾角）过滤。
        // 若之后发现噪点太多，可以只恢复一次轻量的：
        //   morphologyEx(mask, mask, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(3, 3)));

        // 找轮廓
        auto p3 = std::chrono::steady_clock::now();
        std::vector<std::vector<Point>> contours;
        std::vector<Vec4i> hierarchy;
        findContours(mask, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

        // 画出轮廓
        auto p4 = std::chrono::steady_clock::now();
        Mat result = src.clone();

        // [改动] 第 1 步：筛灯条（逻辑抽成 filterLightBars，阈值用顶部常量）
        std::vector<LightBar> bars = filterLightBars(contours, result, BAR_MIN_ASPECT, BAR_MIN_AREA);

        // [改动] 第 2 步：配对（逻辑抽成 findArmorPair）
        int bestI = -1, bestJ = -1;
        bool found = findArmorPair(bars, bestI, bestJ);

        // [改动] 第 3 步：画装甲板（逻辑抽成 drawArmor）
        if (found)
        {
            drawArmor(result, bars[bestI], bars[bestJ]);
        }
        if (found) ++hitCount; // [新增]

        // [新增·调试] 每帧在这里累加一次，p5 放在画框之后
        auto p5 = std::chrono::steady_clock::now();
        d_cvt += dur(p0, p1);
        d_inr += dur(p1, p2);
        d_mor += dur(p2, p3);
        d_cnt += dur(p3, p4);
        d_drw += dur(p4, p5); // 含 src.clone() + 画框

        // 处理时间
        auto tc = std::chrono::steady_clock::now();
        capMs += std::chrono::duration<double, std::milli>(tb - ta).count();
        procMs += std::chrono::duration<double, std::milli>(tc - tb).count();
        ++procCount; // 记录实际处理的帧数

        // 命中/未命中分开存图
        if (found) // [改动] 原来是 if (valid > 0)
        {
            if (savedHit < MAX_SAVE)
            {
                std::string tag = "hit_" + std::to_string(savedHit);
                imwrite("/tmp/frame_" + tag + ".jpg", src);
                imwrite("/tmp/mask_" + tag + ".jpg", mask);
                imwrite("/tmp/res_" + tag + ".jpg", result);
                ++savedHit;
            }
        }
        else
        {
            if (savedMiss < MAX_SAVE)
            {
                std::string tag = "miss_" + std::to_string(savedMiss);
                imwrite("/tmp/frame_" + tag + ".jpg", src);
                imwrite("/tmp/mask_" + tag + ".jpg", mask);
                imwrite("/tmp/res_" + tag + ".jpg", result);
                ++savedMiss;
            }
        }
        if (i % 50 == 0) // 每 50 帧无条件存一张快照
        {
            imwrite("/tmp/snap_" + std::to_string(i / 50) + ".jpg", src);
        }
    }
    // fps统计
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (procCount > 0)
    {
        // [纠错] 阶段耗时打印原来在 if (procCount > 0) 外面，一帧都没处理时除以 0 会打出 nan；
        //        现在挪进 if 里面。
        std::cout << "cvtColor " << d_cvt / procCount << " ms\n"
                  << "inRange  " << d_inr / procCount << " ms\n"
                  << "morph    " << d_mor / procCount << " ms\n"
                  << "findCont " << d_cnt / procCount << " ms\n"
                  << "draw     " << d_drw / procCount << " ms\n";
        std::cout << "处理 " << procCount << " 帧, 平均 " << ms / procCount
                  << " ms/帧 -> " << 1000.0 * procCount / ms << " fps" << std::endl;
        std::cout << "等帧平均 " << capMs / procCount << " ms\n";
        std::cout << "处理平均 " << procMs / procCount << " ms -> 处理上限 "
                  << 1000.0 * procCount / procMs << " fps\n";
        std::cout << "装甲板命中 " << hitCount << "/" << procCount << " 帧\n"; // [新增]
    }

    // 如需实时看画面（VNC 桌面）：./build/auto_aim --debug
    return 0;
}
