#include <iostream>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <string>

using namespace cv;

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
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5)); // 放前面避免重复建帧

    const int N = 100;
    int savedHit = 0;
    int savedMiss = 0;            // 区分是否识别成功
    double capMs = 0, procMs = 0; // 区分摄像头和程序处理速度
    const int MAX_SAVE = 5;
    auto t0 = std::chrono::steady_clock::now();
    int procCount = 0;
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
        Mat hsv;
        cvtColor(src, hsv, COLOR_BGR2HSV);

        // hsv阈值处理
        Mat mask, mask1, mask2;
        inRange(hsv, Scalar(0, 80, 150), Scalar(25, 255, 255), mask1);
        inRange(hsv, Scalar(170, 80, 150), Scalar(179, 255, 255), mask2);
        mask = mask1 | mask2;

        // 形态学去噪
        morphologyEx(mask, mask, MORPH_OPEN, kernel);
        morphologyEx(mask, mask, MORPH_CLOSE, kernel);

        // 找轮廓
        std::vector<std::vector<Point>> contours;
        std::vector<Vec4i> hierarchy;
        findContours(mask, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

        // 画出轮廓
        Mat result = src.clone();
        int valid = 0;
        for (size_t j = 0; j < contours.size(); ++j) // 记得 i 改 j 冲突
        {
            double area = contourArea(contours[j]);
            if (area < 100)
            {
                continue; // 噪点继续
            }
            drawContours(result, contours, (int)j, Scalar(0, 255, 0), 2);
            Rect r = boundingRect(contours[j]);
            rectangle(result, r, Scalar(255, 0, 0), 2);
            ++valid;
        } // 读帧+处理循环结束

        // 处理时间
        auto tc = std::chrono::steady_clock::now();
        capMs += std::chrono::duration<double, std::milli>(tb - ta).count();
        procMs += std::chrono::duration<double, std::milli>(tc - tb).count();
        ++procCount; // 记录实际处理的帧数

        // 命中/未命中分开存图
        if (valid > 0)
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
        std::cout << "处理 " << procCount << " 帧, 平均 " << ms / procCount
                  << " ms/帧 -> " << 1000.0 * procCount / ms << " fps" << std::endl;
        std::cout << "等帧平均 " << capMs / procCount << " ms\n";
        std::cout << "处理平均 " << procMs / procCount << " ms -> 处理上限 "
                  << 1000.0 * procCount / procMs << " fps\n";
    }

    // 如需实时看画面（VNC 桌面）：循环内加
    //   imshow("result", result); waitKey(1);
    return 0;
}
