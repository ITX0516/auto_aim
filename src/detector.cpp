#include "detector.hpp"
#include "params.hpp"

#include <algorithm> // std::min / std::max
#include <cmath>     // atan2 / fabs

using namespace cv;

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

// [新增·红蓝切换] 按当前颜色生成 HSV 掩膜：只生成一种颜色 -> 天然红蓝互斥
Mat buildColorMask(const Mat &hsv, ColorMode mode, int sMin, int vMin, int hMax)
{
    Mat mask;
    if (mode == ColorMode::RED)
    {
        // 红色在 HSV 色环上跨 0 度：H 0~hMax 和 170~179 两段，按位或合并
        Mat m1, m2;
        inRange(hsv, Scalar(0, sMin, vMin), Scalar(hMax, 255, 255), m1);
        inRange(hsv, Scalar(RED_H_HIGH_MIN, sMin, vMin), Scalar(179, 255, 255), m2);
        mask = m1 | m2;
    }
    else
    {
        // 蓝色不跨 0 度，一段就够（blue_armor.jpg 实测 H 103~125）
        inRange(hsv, Scalar(BLUE_H_MIN, sMin, vMin), Scalar(hMax, 255, 255), mask);
    }
    return mask;
}

// [改动] 从基准模式的循环里抽出来的函数：从轮廓里筛出灯条候选并画蓝框。
// minAspect / minArea 做成参数，调试模式里可以用滑块实时改。
std::vector<LightBar> filterLightBars(const std::vector<std::vector<Point>> &contours,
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
bool findArmorPair(const std::vector<LightBar> &bars, int &bestI, int &bestJ)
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
std::string pairRejectReason(const LightBar &L, const LightBar &R)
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
Point2f drawArmor(Mat &result, const LightBar &L, const LightBar &R)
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
