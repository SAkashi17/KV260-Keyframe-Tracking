cmake_minimum_required(VERSION 3.16)
project(keyframe LANGUAGES CXX)

find_package(OpenCV REQUIRED COMPONENTS core imgproc video imgcodecs OPTIONAL_COMPONENTS features)
add_library(keyframe tracker.cpp)
target_compile_features(keyframe PUBLIC cxx_std_17)
target_include_directories(keyframe PUBLIC ${OpenCV_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(keyframe PUBLIC ${OpenCV_LIBS})

add_executable(demo demo.cpp)
target_link_libraries(demo PRIVATE keyframe)

include(CTest)
if(BUILD_TESTING)
  add_executable(test_tracker tests.cpp)
  target_link_libraries(test_tracker PRIVATE keyframe)
  add_test(NAME tracker COMMAND test_tracker)
endif()
