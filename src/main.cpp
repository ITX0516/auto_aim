#include <iostream>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <string>
#include <cmath>     // [新增] atan2 / fabs
#include <algorithm> // [新增] std::min / std::max

using namespace cv;

// ===================== [新增] 灯条筛选 + 配对（本次改动） =====================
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
// ============================================================================

int main()
{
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

        // [新增] 第 1 步：从所有轮廓里筛出“灯条候选”
        std::vector<LightBar> bars;
        for (size_t j = 0; j < contours.size(); ++j)
        {
            double area = contourArea(contours[j]);
            if (area < BAR_MIN_AREA || area > BAR_MAX_AREA)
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
            if (aspect < BAR_MIN_ASPECT || tilt > BAR_MAX_TILT)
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

        // [新增] 第 2 步：两两配对，找得分最高（最像装甲板）的一对灯条
        int bestI = -1, bestJ = -1;
        double bestScore = 1e9;
        for (size_t i = 0; i < bars.size(); ++i)
        {
            for (size_t j = i + 1; j < bars.size(); ++j)
            {
                const LightBar &L = bars[i];
                const LightBar &R = bars[j];
                if (L.center.x > R.center.x)
                {
                    continue; // 保证 L 在左、R 在右
                }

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

        // [新增] 第 3 步：找到一对 → 画装甲板框和中心（后面发给电控的就是这个中心）
        bool found = false; // [改动] 原来用 int valid 表示有轮廓；现在表示是否配到装甲板
        if (bestI >= 0)
        {
            found = true;
            const LightBar &L = bars[bestI];
            const LightBar &R = bars[bestJ];

            Rect armorBox = L.bbox | R.bbox; // 两个灯条外框合并 = 装甲板外框
            Point2f armorCenter(armorBox.x + armorBox.width / 2.0f,
                                armorBox.y + armorBox.height / 2.0f);

            rectangle(result, armorBox, Scalar(0, 255, 0), 2);     // 绿框：装甲板
            circle(result, L.center, 3, Scalar(0, 255, 255), -1);  // 黄点：灯条中心
            circle(result, R.center, 3, Scalar(0, 255, 255), -1);
            line(result, L.center, R.center, Scalar(0, 255, 0), 1);
            circle(result, armorCenter, 4, Scalar(0, 0, 255), -1); // 红点：装甲板中心
        }
        if (found) ++hitCount; // [新增]

        // [新增·调试] 每帧在这里累加一次，p5 放在画框循环之后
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

    // 如需实时看画面（VNC 桌面）：循环内加
    //   imshow("result", result); waitKey(1);
    return 0;
}
