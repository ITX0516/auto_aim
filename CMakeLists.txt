cmake_minimum_required(VERSION 3.10)
project(auto_aim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
message(STATUS "OpenCV: ${OpenCV_VERSION}")

# 以后新增 .cpp 文件，在这里加一行
add_executable(auto_aim
    src/main.cpp
    src/detector.cpp
)

target_include_directories(auto_aim PRIVATE include)
target_link_libraries(auto_aim PRIVATE ${OpenCV_LIBS})
