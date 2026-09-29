cmake_minimum_required(VERSION 3.20)

project(hpxfft VERSION 0.1.0 LANGUAGES CXX)

option(HPXFFT_BUILD_EXAMPLES "Build the layout-planner demonstration" ON)

add_library(hpxfft_layout_planner
    src/layout_planner.cpp
)

add_library(hpxfft::layout_planner ALIAS hpxfft_layout_planner)

target_include_directories(hpxfft_layout_planner
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(hpxfft_layout_planner PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(hpxfft_layout_planner PRIVATE -Wall -Wextra -Wpedantic)
elseif(MSVC)
    target_compile_options(hpxfft_layout_planner PRIVATE /W4)
endif()

include(CTest)

if(BUILD_TESTING)
    add_executable(layout_planner_test
        tests/layout_planner_test.cpp
    )
    target_link_libraries(layout_planner_test PRIVATE hpxfft_layout_planner)
    add_test(NAME layout_planner_test COMMAND layout_planner_test)

endif()

if(HPXFFT_BUILD_EXAMPLES)
    add_executable(layout_planner_demo
        examples/layout_planner_demo.cpp
    )
    target_link_libraries(layout_planner_demo PRIVATE hpxfft::layout_planner)

    if(BUILD_TESTING)
        add_test(NAME layout_planner_demo COMMAND layout_planner_demo)
    endif()
endif()
