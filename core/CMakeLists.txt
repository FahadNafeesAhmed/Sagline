cmake_minimum_required(VERSION 3.24)
# 87 = Jetson Orin, 120 = RTX 50 series (the development laptop). Must be set
# before project(), which otherwise fills in the compiler default (sm_75) and
# leaves the GPU to JIT-compile PTX at every start.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 87 120)
endif()
project(sagline_core LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_library(sagline STATIC
  src/config.cpp
  src/stream.cpp
  src/physics.cpp
  src/ground.cpp
  src/mlp.cpp
  src/classify.cu
  src/geo.cpp
  src/catenary_fit.cpp
  src/wires.cpp
  src/supports.cpp
  src/leftovers.cpp
  src/orphans.cpp
  src/trees.cpp
  src/risk.cpp
  src/pipeline.cpp
  src/pipeline_trees.cpp
  src/assess.cpp
  src/outputs.cpp
)
target_include_directories(sagline PUBLIC include)
target_link_libraries(sagline PUBLIC OpenMP::OpenMP_CXX CUDA::cudart)
target_compile_options(sagline PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --extended-lambda --expt-relaxed-constexpr -Xcompiler=-fopenmp>)

add_executable(sagline_features apps/sagline_features.cpp)
target_link_libraries(sagline_features PRIVATE sagline)
add_executable(sagline_onboard apps/sagline_onboard.cpp)
target_link_libraries(sagline_onboard PRIVATE sagline)

enable_testing()
foreach(t test_physics test_classify test_geo test_fit test_wires test_trees test_risk test_orphans)
  add_executable(${t} tests/${t}.cpp)
  target_link_libraries(${t} PRIVATE sagline)
  add_test(NAME ${t} COMMAND ${t})
endforeach()
