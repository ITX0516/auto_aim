cmake_minimum_required(VERSION 3.10)
project(auto_aim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
message(STATUS "OpenCV: ${OpenCV_VERSION}")

add_executable(auto_aim
    src/main.cpp
    src/armor_detector.cpp
)
target_include_directories(auto_aim PRIVATE include)
target_link_libraries(auto_aim PRIVATE ${OpenCV_LIBS})

# 人工逐帧测试工具：与主程序共用 src/armor_detector.cpp
add_executable(manual_test
    test/manual_test.cpp
    src/armor_detector.cpp
)
target_include_directories(manual_test PRIVATE include)
target_link_libraries(manual_test PRIVATE ${OpenCV_LIBS})
