#include <iostream>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <string>
#include <cmath>     // [新增] atan2 / fabs
#include <algorithm> // [新增] std::min / std::max
#include <cstdlib>   // [新增] std::getenv

using namespace cv;

// ===================== [新增] 灯条筛选 + 配对 =====================
// 一条灯条候选：由轮廓的最小外接旋转矩形得到
struct LightBar
{
    RotatedRect rect; // 最小外接旋转矩形
    Rect bbox;        // 正外接框（画图/合并用）
    Point2f center;   // 中心
    float length;     // 长边（灯条长度方向）
    float width;      // 短边（灯条宽度方向）
    float tilt;       // 长边偏离竖直方向的角度（度，0 = 完全竖直）
    double area;      // 轮廓面积
};

// [新增] 求旋转矩形“长边”与竖直方向的夹角（0~90 度）。
// 不用 RotatedRect::angle，因为它在不同 OpenCV 版本里的取值范围改过，用顶点算更稳。
static float barTilt(const RotatedRect &r)
{
    Point2f p[4];
    r.points(p);
    Point2f e1 = p[1] - p[0];
    Point2f e2 = p[2] - p[1];
    Point2f axis = (e1.dot(e1) >= e2.dot(e2)) ? e1 : e2; // 较长的那条边 = 灯条长轴
    return (float)(std::atan2(std::fabs(axis.x), std::fabs(axis.y)) * 180.0 / CV_PI);
}

// [新增] 可调参数：先给一组初值，后面按实测调
const double BAR_MIN_AREA   = 30;    // 灯条最小面积（像素²）
const double BAR_MAX_AREA   = 20000; // 灯条最大面积
const float  BAR_MIN_ASPECT = 2.0f;  // 长/短 >= 2 才算细长灯条
const float  BAR_MAX_TILT   = 25.0f; // 长边偏离竖直 <= 25°
// 配对条件（两条灯条 -> 一块装甲板）
const float  PAIR_MIN_LEN_RATIO = 0.5f;  // 短的/长的 >= 0.5（高度不能差太多）
const float  PAIR_MAX_TILT_DIFF = 15.0f; // 两条倾角差 <= 15°
const float  PAIR_MAX_DY_RATIO  = 0.5f;  // 中心高度差 <= 0.5×平均灯条长
const float  PAIR_MIN_GAP_RATIO = 1.0f;  // 水平间距 >= 1.0×平均灯条长
const float  PAIR_MAX_GAP_RATIO = 8.0f;  // 水平间距 <= 8.0×平均灯条长

// [改动] 从基准模式的循环里抽出来的函数：从轮廓里筛出灯条候选并画蓝框。
// minAspect / minArea 做成参数，调试模式里可以用滑块实时改。
static std::vector<LightBar> filterLightBars(const std::vector<std::vector<Point>> &contours,
                                             Mat &result, float minAspect, double minArea)
{
    std::vector<LightBar> bars;
    for (size_t j = 0; j < contours.size(); ++j)
    {
        double area = contourArea(contours[j]);
        if (area < minArea || area > BAR_MAX_AREA)
        {
            continue;
        }
        RotatedRect rr = minAreaRect(contours[j]);
        float len = std::max(rr.size.width, rr.size.height);
        float wid = std::min(rr.size.width, rr.size.height);
        if (wid < 1.0f)
        {
            continue; // 防止除 0
        }
        float aspect = len / wid;
        float tilt = barTilt(rr);
        if (aspect < minAspect || tilt > BAR_MAX_TILT)
        {
            continue; // 不够细长 / 不够竖直
        }
        LightBar b;
        b.rect = rr;
        b.bbox = boundingRect(contours[j]);
        b.center = rr.center;
        b.length = len;
        b.width = wid;
        b.tilt = tilt;
        b.area = area;
        bars.push_back(b);

        rectangle(result, b.bbox, Scalar(255, 0, 0), 1); // 蓝框：灯条候选
    }
    return bars;
}

// [改动] 从基准模式的循环里抽出来的函数：两两配对，找最像装甲板的一对灯条
static bool findArmorPair(const std::vector<LightBar> &bars, int &bestI, int &bestJ)
{
    bestI = -1;
    bestJ = -1;
    double bestScore = 1e9;
    for (size_t i = 0; i < bars.size(); ++i)
    {
        for (size_t j = i + 1; j < bars.size(); ++j)
        {
            // [纠错] 原来写的是 `if (L.center.x > R.center.x) continue;`
            //        但 i<j 只是 vector 的下标顺序，findContours 给出的轮廓顺序并不保证左灯条在前；
            //        如果右边灯条先被找到，这一对就会被直接跳过 -> 静止时画面不变、顺序固定 -> 一直 NO，
            //        动起来时轮廓顺序偶尔变了才有命中（这就是“动起来识别更多”的 bug 来源）。
            //        现在改为自己按 x 坐标决定谁是左、谁是右。
            const LightBar *pL = &bars[i];
            const LightBar *pR = &bars[j];
            if (pL->center.x > pR->center.x)
            {
                const LightBar *tmp = pL;
                pL = pR;
                pR = tmp;
            }
            const LightBar &L = *pL;
            const LightBar &R = *pR;

            float lenMin = std::min(L.length, R.length);
            float lenMax = std::max(L.length, R.length);
            float lenAvg = 0.5f * (L.length + R.length);
            float dy = std::fabs(L.center.y - R.center.y);
            float gap = R.center.x - L.center.x;

            if (lenMin / lenMax < PAIR_MIN_LEN_RATIO) continue;            // 高度不搭
            if (std::fabs(L.tilt - R.tilt) > PAIR_MAX_TILT_DIFF) continue; // 倾斜不搭
            if (dy > PAIR_MAX_DY_RATIO * lenAvg) continue;                 // 上下错位太多
            if (gap < PAIR_MIN_GAP_RATIO * lenAvg) continue;               // 太近
            if (gap > PAIR_MAX_GAP_RATIO * lenAvg) continue;               // 太远

            // 打分：角度差、长度差、上下错位，越小越好
            double score = std::fabs(L.tilt - R.tilt) / PAIR_MAX_TILT_DIFF
                         + (1.0 - lenMin / lenMax) / (1.0 - PAIR_MIN_LEN_RATIO)
                         + dy / (PAIR_MAX_DY_RATIO * lenAvg);
            if (score < bestScore)
            {
                bestScore = score;
                bestI = (int)i;
                bestJ = (int)j;
            }
        }
    }
    return bestI >= 0;
}

// [新增·调试] 检查一对灯条（L 左 R 右）为什么不能配对，返回带数值的原因；能配对返回空字符串
static std::string pairRejectReason(const LightBar &L, const LightBar &R)
{
    float lenMin = std::min(L.length, R.length);
    float lenMax = std::max(L.length, R.length);
    float lenAvg = 0.5f * (L.length + R.length);
    float dy = std::fabs(L.center.y - R.center.y);
    float gap = R.center.x - L.center.x;
    if (lenMin / lenMax < PAIR_MIN_LEN_RATIO)
        return "len " + std::to_string((int)lenMin) + "/" + std::to_string((int)lenMax);
    if (std::fabs(L.tilt - R.tilt) > PAIR_MAX_TILT_DIFF)
        return "tilt " + std::to_string((int)L.tilt) + "/" + std::to_string((int)R.tilt);
    if (dy > PAIR_MAX_DY_RATIO * lenAvg)
        return "dy " + std::to_string((int)dy);
    if (gap < PAIR_MIN_GAP_RATIO * lenAvg)
        return "gap-small " + std::to_string((int)gap);
    if (gap > PAIR_MAX_GAP_RATIO * lenAvg)
        return "gap-big " + std::to_string((int)gap);
    return "";
}

// [改动] 从基准模式的循环里抽出来的函数：画装甲板（绿框/黄点/红点），返回装甲板中心
static Point2f drawArmor(Mat &result, const LightBar &L, const LightBar &R)
{
    Rect armorBox = L.bbox | R.bbox; // 两个灯条外框合并 = 装甲板外框
    Point2f armorCenter(armorBox.x + armorBox.width / 2.0f,
                        armorBox.y + armorBox.height / 2.0f);

    rectangle(result, armorBox, Scalar(0, 255, 0), 2);     // 绿框：装甲板
    circle(result, L.center, 3, Scalar(0, 255, 255), -1);  // 黄点：灯条中心
    circle(result, R.center, 3, Scalar(0, 255, 255), -1);
    line(result, L.center, R.center, Scalar(0, 255, 0), 1);
    circle(result, armorCenter, 4, Scalar(0, 0, 255), -1); // 红点：装甲板中心
    return armorCenter;
}
// ==================================================================

int main(int argc, char **argv) // [改动] 加了命令行参数（原来是 int main()）
{
    // [新增] 命令行参数：--debug 进入 VNC 桌面实时调试模式
    bool debugMode = false;
    for (int k = 1; k < argc; ++k)
    {
        if (std::string(argv[k]) == "--debug")
        {
            debugMode = true;
        }
    }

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
    //   - 0_ctrl 窗口里的滑块实时调：S下限、V下限、红H上限、长宽比×10、最小面积
    //   - ESC 退出；按 s 保存快照到 /tmp/dbg_N_{frame,mask,res}.jpg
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
        int sMin = 80, vMin = 150, hMax = 25, aspectX10 = 20, minArea = 30;
        createTrackbar("S_min", "0_ctrl", &sMin, 255);
        createTrackbar("V_min", "0_ctrl", &vMin, 255);
        createTrackbar("H_red_max", "0_ctrl", &hMax, 60);
        createTrackbar("Aspect_x10", "0_ctrl", &aspectX10, 60);
        createTrackbar("Area_min", "0_ctrl", &minArea, 500);

        namedWindow("1_src", WINDOW_NORMAL);
        namedWindow("2_mask", WINDOW_NORMAL);
        namedWindow("3_result", WINDOW_NORMAL);
        resizeWindow("1_src", 480, 360);
        resizeWindow("2_mask", 480, 360);
        resizeWindow("3_result", 480, 360);

        std::cout << "调试模式：ESC 退出；按 s 存快照；拖 0_ctrl 滑块调阈值" << std::endl;

        auto prevT = std::chrono::steady_clock::now();
        int snapId = 0;
        while (true)
        {
            Mat frame;
            cap >> frame;
            if (frame.empty())
            {
                std::cout << "读到空帧" << std::endl;
                break;
            }

            // 解码（阈值来自滑块）
            Mat hsv;
            cvtColor(frame, hsv, COLOR_BGR2HSV);
            Mat m1, m2, m;
            inRange(hsv, Scalar(0, sMin, vMin), Scalar(hMax, 255, 255), m1);
            inRange(hsv, Scalar(170, sMin, vMin), Scalar(179, 255, 255), m2);
            m = m1 | m2;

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

            std::string msg = "fps " + std::to_string(fps)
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

        // hsv阈值处理
        auto p1 = std::chrono::steady_clock::now();
        Mat mask, mask1, mask2;
        inRange(hsv, Scalar(0, 80, 150), Scalar(25, 255, 255), mask1);
        inRange(hsv, Scalar(170, 80, 150), Scalar(179, 255, 255), mask2);
        mask = mask1 | mask2;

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
