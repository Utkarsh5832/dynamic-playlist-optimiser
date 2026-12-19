cmake_minimum_required(VERSION 3.24)
project(dpo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(DPO_BUILD_TESTS "Build unit tests" ON)

add_library(dpo_core
  src/csv.cpp
  src/catalog.cpp
  src/recommender.cpp
  src/ranker.cpp
  src/session.cpp
  src/ordering.cpp
)
target_include_directories(dpo_core PUBLIC include)
target_compile_options(dpo_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(dpo src/main.cpp)
target_link_libraries(dpo PRIVATE dpo_core)
target_compile_options(dpo PRIVATE -Wall -Wextra -Wpedantic)

add_executable(dpo_bench bench/bench_ranker.cpp)
target_link_libraries(dpo_bench PRIVATE dpo_core)
target_compile_options(dpo_bench PRIVATE -Wall -Wextra -Wpedantic)

if(DPO_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    FIND_PACKAGE_ARGS NAMES GTest
  )
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(dpo_tests
    tests/test_csv.cpp
    tests/test_catalog.cpp
    tests/test_recommender.cpp
    tests/test_ranker.cpp
    tests/test_session.cpp
    tests/test_ordering.cpp
  )
  target_link_libraries(dpo_tests PRIVATE dpo_core GTest::gtest_main)
  target_compile_definitions(dpo_tests PRIVATE DPO_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  include(GoogleTest)
  gtest_discover_tests(dpo_tests)
endif()
