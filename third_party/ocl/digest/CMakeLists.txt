cmake_minimum_required(VERSION 3.20)

project(ocl_digest VERSION 0.1.0 LANGUAGES C CXX)

add_library(ocl_blake3_portable STATIC
  vendor/blake3/blake3.c
  vendor/blake3/blake3_dispatch.c
  vendor/blake3/blake3_portable.c
)

set(OCL_BLAKE3_X86_PROCESSORS
  AMD64
  amd64
  x86_64
  X86
  x86
  i686
)

if(CMAKE_SYSTEM_PROCESSOR IN_LIST OCL_BLAKE3_X86_PROCESSORS)
  target_sources(ocl_blake3_portable PRIVATE
    vendor/blake3/blake3_avx2.c
    vendor/blake3/blake3_sse2.c
    vendor/blake3/blake3_sse41.c
  )

  if(MSVC)
    set_source_files_properties(vendor/blake3/blake3_avx2.c PROPERTIES COMPILE_FLAGS "/arch:AVX2")
    set_source_files_properties(vendor/blake3/blake3_sse2.c PROPERTIES COMPILE_FLAGS "/arch:SSE2")
    set_source_files_properties(vendor/blake3/blake3_sse41.c PROPERTIES COMPILE_FLAGS "/arch:AVX")
  else()
    set_source_files_properties(vendor/blake3/blake3_avx2.c PROPERTIES COMPILE_FLAGS "-mavx2")
    set_source_files_properties(vendor/blake3/blake3_sse2.c PROPERTIES COMPILE_FLAGS "-msse2")
    set_source_files_properties(vendor/blake3/blake3_sse41.c PROPERTIES COMPILE_FLAGS "-msse4.1")
  endif()
else()
  target_compile_definitions(ocl_blake3_portable
    PUBLIC
      BLAKE3_NO_SSE2=1
      BLAKE3_NO_SSE41=1
      BLAKE3_NO_AVX2=1
  )
endif()

target_include_directories(ocl_blake3_portable
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/vendor/blake3>
)

target_compile_definitions(ocl_blake3_portable
  PUBLIC
    BLAKE3_NO_AVX512=1
    BLAKE3_USE_NEON=0
)

add_library(ocl_digest STATIC
  src/digest.cpp
)

target_include_directories(ocl_digest
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(ocl_digest PUBLIC cxx_std_20)
target_link_libraries(ocl_digest PUBLIC ocl_blake3_portable)

if(MSVC)
  target_compile_options(ocl_digest PRIVATE /W4)
else()
  target_compile_options(ocl_digest PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(OCL_DIGEST_BUILD_TESTS "Build OCL digest tests" ON)

if(OCL_DIGEST_BUILD_TESTS)
  enable_testing()
  add_executable(ocl_digest_test
    tests/digest_test.cpp
  )
  target_link_libraries(ocl_digest_test PRIVATE ocl_digest)
  add_test(NAME ocl_digest_test COMMAND ocl_digest_test)
endif()
