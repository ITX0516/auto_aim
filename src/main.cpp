#include <iostream>
#include <opencv2/opencv.hpp>

using namespace cv;

int main()
{
    // 读取图片
    Mat src = imread("material/red_armor.png", IMREAD_COLOR);
    if (src.empty())
    {
        std::cout << "读取图片失败,请检查图片路径" << std::endl;
        return -1;
    }

    // hsv转换
    Mat hsv;
    cvtColor(src, hsv, COLOR_BGR2HSV);

    // hsv阈值处理
    Mat mask, mask1, mask2;
    cv::inRange(hsv, cv::Scalar(0, 100, 150), cv::Scalar(15, 255, 255), mask1);
    cv::inRange(hsv, cv::Scalar(170, 100, 150), cv::Scalar(179, 255, 255), mask2);
    mask = mask1 | mask2;

    // 形态学去噪
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    morphologyEx(mask, mask, MORPH_OPEN, kernel);
    morphologyEx(mask, mask, MORPH_CLOSE, kernel);

    // 找轮廓
    std::vector<std::vector<Point>> contours;
    std::vector<Vec4i> hierarchy;
    findContours(mask, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    //画出轮廓
    Mat result = src.clone();
    int valid = 0;
    for (size_t i = 0; i < contours.size(); ++i)
    {
        double area = contourArea(contours[i]);
        if (area < 100)
        {
            continue;//噪点继续
        }
        drawContours(result,contours,(int)i,Scalar(0,255,0),2);
        Rect r = boundingRect(contours[i]);
        rectangle(result,r,Scalar(255,0,0),2);
        ++ valid;  
    }
    std::cout << "找到轮廓数为:" << valid << std::endl;
    
    //显示
    namedWindow("1_src", WINDOW_NORMAL);
    namedWindow("2_hsv_mask", WINDOW_NORMAL);
    namedWindow("3_contours", WINDOW_NORMAL);
    imshow("1_src",src);
    imshow("2_hsv_mask",mask);
    imshow("3_contours", result);
    waitKey(0);
    
    return 0;
    
}
