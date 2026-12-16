cmake_minimum_required(VERSION 3.20)

project(ocl_resource VERSION 0.1.0 LANGUAGES C CXX)

add_library(ocl_resource STATIC
  src/data_provider.cpp
  src/resource_frame.cpp
)

target_include_directories(ocl_resource
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(ocl_resource PUBLIC cxx_std_20)

if(MSVC)
  target_compile_options(ocl_resource PRIVATE /W4)
else()
  target_compile_options(ocl_resource PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(OCL_RESOURCE_BUILD_TESTS "Build OCL resource frame tests" ON)

if(OCL_RESOURCE_BUILD_TESTS)
  enable_testing()
  add_executable(ocl_resource_test
    tests/resource_frame_test.cpp
  )
  target_link_libraries(ocl_resource_test PRIVATE ocl_resource)
  add_test(NAME ocl_resource_test COMMAND ocl_resource_test)

  add_executable(ocl_data_provider_test
    tests/data_provider_test.cpp
  )
  target_link_libraries(ocl_data_provider_test PRIVATE ocl_resource)
  add_test(NAME ocl_data_provider_test COMMAND ocl_data_provider_test)

  add_executable(ocl_data_provider_c_header_test
    tests/data_provider_c_header_test.c
  )
  target_link_libraries(ocl_data_provider_c_header_test PRIVATE ocl_resource)
  set_target_properties(ocl_data_provider_c_header_test PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME ocl_data_provider_c_header_test COMMAND ocl_data_provider_c_header_test)
endif()
