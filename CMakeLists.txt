cmake_minimum_required(VERSION 3.20)

project(phos VERSION 0.1.0 LANGUAGES C CXX)

enable_testing()

set(OCL_DIGEST_BUILD_TESTS OFF CACHE BOOL "Build bundled OCL digest tests" FORCE)
set(OCL_RESOURCE_BUILD_TESTS OFF CACHE BOOL "Build bundled OCL resource tests" FORCE)
set(OCL_COLORAGENT_BUILD_TESTS OFF CACHE BOOL "Build bundled OCL ColorAgent tests" FORCE)

add_subdirectory(third_party/ocl/digest)
add_subdirectory(third_party/ocl/resource)
add_subdirectory(third_party/ocl/coloragent)

add_library(ocl_phos STATIC
  src/phos.cpp
)

target_include_directories(ocl_phos
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(ocl_phos PUBLIC cxx_std_20)
target_link_libraries(ocl_phos PUBLIC ocl_digest ocl_coloragent ocl_resource)

if(MSVC)
  target_compile_options(ocl_phos PRIVATE /W4)
else()
  target_compile_options(ocl_phos PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ocl_phos_prism_metal_source
  tools/ocl-phos-prism-metal-source.cpp
)
set_target_properties(ocl_phos_prism_metal_source PROPERTIES
  OUTPUT_NAME ocl-phos-prism-metal-source
)
target_link_libraries(ocl_phos_prism_metal_source PRIVATE ocl_phos)

option(OCL_PHOS_BUILD_TESTS "Build Phos tests" ON)

if(OCL_PHOS_BUILD_TESTS)
  add_executable(ocl_phos_test
    tests/phos_test.cpp
  )
  target_compile_definitions(ocl_phos_test PRIVATE
    OCL_PHOS_MODULE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/modules/apict"
  )
  target_link_libraries(ocl_phos_test PRIVATE ocl_phos)
  add_test(NAME ocl_phos_test COMMAND ocl_phos_test)

  if(APPLE)
    enable_language(OBJCXX)
    find_library(OCL_PHOS_METAL_FRAMEWORK Metal REQUIRED)
    find_library(OCL_PHOS_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    add_executable(ocl_phos_callable_metal_test
      tests/phos_callable_metal_test.mm
    )
    target_compile_definitions(ocl_phos_callable_metal_test PRIVATE
      OCL_PHOS_MODULE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/modules/apict"
    )
    target_link_libraries(
      ocl_phos_callable_metal_test
      PRIVATE
        ocl_phos
        ${OCL_PHOS_METAL_FRAMEWORK}
        ${OCL_PHOS_FOUNDATION_FRAMEWORK}
    )
    target_compile_features(ocl_phos_callable_metal_test PRIVATE cxx_std_20)
    add_test(NAME ocl_phos_callable_metal_test COMMAND ocl_phos_callable_metal_test)
  endif()
endif()
