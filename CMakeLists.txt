cmake_minimum_required(VERSION 3.25)

# Built with clang on every OS. As the top-level project, find it unless the user chose a compiler.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT CMAKE_CXX_COMPILER
   AND NOT DEFINED ENV{CXX})
  find_program(ML_CLANGXX NAMES clang++ clang++-20 clang++-19 clang++-18 REQUIRED)
  set(CMAKE_CXX_COMPILER ${ML_CLANGXX} CACHE FILEPATH "C++ compiler")
endif()
project(mllib VERSION 0.1.0 LANGUAGES CXX)

# One static library, target ml::ml. Works as the top-level project, through add_subdirectory()
# / FetchContent, or installed (find_package(mllib)). See docs/vendoring.md.

if(PROJECT_IS_TOP_LEVEL)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ML_NATIVE "Optimize the library for this machine (-march=native)" ON)
option(ML_IGPU "Build the iGPU backend when the toolchain is found" ON)
option(ML_BUILD_EXAMPLES "Build the examples" ${PROJECT_IS_TOP_LEVEL})
option(ML_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(ML_INSTALL "Generate the install rules" ${PROJECT_IS_TOP_LEVEL})
option(ML_WERROR "Warnings are errors (library, examples, tests)" ${PROJECT_IS_TOP_LEVEL})
set(ML_SANITIZE "" CACHE STRING "Sanitizers, e.g. address,undefined")
set(ML_TOOLCHAIN_DIR "${PROJECT_SOURCE_DIR}/.toolchain" CACHE PATH
  "OpenCL headers and iga64 (scripts/setup_toolchain.sh)")

# Flags of our own targets only: linked PRIVATE, users of ml::ml do not get them.
add_library(ml_options INTERFACE)
target_compile_options(ml_options INTERFACE
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast
  -Wnon-virtual-dtor -Woverloaded-virtual -Wimplicit-fallthrough)
if(ML_WERROR)
  target_compile_options(ml_options INTERFACE -Werror)
endif()
if(ML_NATIVE)
  target_compile_options(ml_options INTERFACE -march=native)
endif()
if(WIN32)  # Microsoft's headers mark std::fopen, std::getenv, ... as deprecated
  target_compile_definitions(ml_options INTERFACE _CRT_SECURE_NO_WARNINGS)
endif()

add_library(ml STATIC
  src/base.cpp
  src/platform.cpp
  src/tensor.cpp
  src/kernels_cpu.cpp
  src/ops.cpp
  src/module.cpp
  src/layers.cpp
  src/ngpt.cpp
  src/recurrent.cpp
  src/llama.cpp
  src/moe.cpp
  src/profile.cpp
  src/optim.cpp
  src/data.cpp
  src/callbacks.cpp
  src/model.cpp
  src/io.cpp
  src/json.cpp
  src/config.cpp
  src/run.cpp
  src/serve.cpp
  src/igpu/backend.cpp)
add_library(ml::ml ALIAS ml)
target_compile_features(ml PUBLIC cxx_std_20)
set_target_properties(ml PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_include_directories(ml
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE src)
find_package(Threads REQUIRED)  # the server: one thread per connection
target_link_libraries(ml PRIVATE $<BUILD_INTERFACE:ml_options> Threads::Threads)
if(WIN32)
  target_link_libraries(ml PRIVATE ws2_32)
endif()
if(ML_SANITIZE)
  target_compile_options(ml PUBLIC -fsanitize=${ML_SANITIZE} -fno-omit-frame-pointer)
  target_link_options(ml PUBLIC -fsanitize=${ML_SANITIZE})
endif()

# ---- iGPU backend (Intel Iris Xe: OpenCL + hand-written Xe-LP assembly GEMMs) --------------
# Needs the OpenCL headers and iga64 in ML_TOOLCHAIN_DIR (or installed) and libOpenCL. Without
# them mllib builds CPU-only. Kernels and assembly are embedded in the library.
find_program(ML_IGA64 iga64 HINTS ${ML_TOOLCHAIN_DIR} PATH_SUFFIXES igc-tools/usr/bin bin)
# libOpenCL.so.1: Linux without the -dev package. lib/OpenCL.lib: the import library on Windows.
find_library(ML_OPENCL_LIB NAMES OpenCL libOpenCL.so.1 HINTS ${ML_TOOLCHAIN_DIR}/lib
  PATHS /usr/lib/x86_64-linux-gnu)
find_path(ML_OPENCL_INCLUDE CL/cl.h HINTS ${ML_TOOLCHAIN_DIR} PATH_SUFFIXES opencl-headers include)
set(ML_HAVE_IGPU OFF)
if(ML_IGPU AND ML_IGA64 AND ML_OPENCL_LIB AND ML_OPENCL_INCLUDE)
  set(ML_HAVE_IGPU ON)
  message(STATUS "mllib: iGPU backend ON (iga64 ${ML_IGA64})")
  add_executable(ml_isagen tools/isagen.cpp)
  target_compile_features(ml_isagen PRIVATE cxx_std_20)
  set(isa_dir ${PROJECT_BINARY_DIR}/isa)
  set(embed_files
    ${PROJECT_SOURCE_DIR}/kernels/gemm.cl
    ${PROJECT_SOURCE_DIR}/kernels/ml.cl
    ${PROJECT_SOURCE_DIR}/kernels/jobs.cl)
  foreach(k ml_gemm ml_gemm_add ml_gemmt ml_gemmt_add ml_gemmt_merge)
    add_custom_command(
      OUTPUT ${isa_dir}/${k}.bin
      COMMAND ${CMAKE_COMMAND} -E make_directory ${isa_dir}
      COMMAND $<TARGET_FILE:ml_isagen> ${k} > ${isa_dir}/${k}.iga
      COMMAND ${ML_IGA64} -p=12p1 -a -Xauto-deps ${isa_dir}/${k}.iga -o ${isa_dir}/${k}.bin
      DEPENDS ml_isagen
      COMMENT "ISA ${k}"
      VERBATIM)
    list(APPEND embed_files ${isa_dir}/${k}.bin)
  endforeach()
  set(embed_cpp ${PROJECT_BINARY_DIR}/embedded.cpp)
  list(JOIN embed_files "," embed_arg)
  add_custom_command(
    OUTPUT ${embed_cpp}
    COMMAND ${CMAKE_COMMAND} -DOUT=${embed_cpp} -DFILES=${embed_arg}
            -P ${PROJECT_SOURCE_DIR}/cmake/embed.cmake
    DEPENDS ${embed_files} cmake/embed.cmake
    COMMENT "Embedding GPU kernels"
    VERBATIM)
  target_sources(ml PRIVATE src/igpu/runtime.cpp src/igpu/gemm.cpp src/igpu/ops_igpu.cpp ${embed_cpp})
  target_include_directories(ml SYSTEM PRIVATE ${ML_OPENCL_INCLUDE})
  target_compile_definitions(ml PRIVATE ML_HAVE_IGPU)
  target_link_libraries(ml PRIVATE ${ML_OPENCL_LIB})
  # Offset arithmetic over uint32 arena offsets and int shapes: implicit conversions allowed.
  set_source_files_properties(src/igpu/runtime.cpp src/igpu/gemm.cpp src/igpu/ops_igpu.cpp PROPERTIES COMPILE_OPTIONS
    "-Wno-conversion;-Wno-sign-conversion;-Wno-old-style-cast;-Wno-cast-align;-Wno-shorten-64-to-32;-Wno-implicit-int-float-conversion")
else()
  message(STATUS "mllib: iGPU backend OFF, CPU only (iga64=${ML_IGA64} OpenCL=${ML_OPENCL_LIB} headers=${ML_OPENCL_INCLUDE}); see docs/vendoring.md")
endif()

# ---- examples, tests (top-level builds) ----------------------------------------------------
if(ML_BUILD_EXAMPLES)
  foreach(e logreg induction ngpt_copy ngpt_arith llama)
    add_executable(${e} examples/${e}/main.cpp)
    target_link_libraries(${e} PRIVATE ml::ml ml_options)
    target_compile_definitions(${e} PRIVATE ML_EXAMPLES_DIR="${PROJECT_SOURCE_DIR}/examples")
  endforeach()
  # experiments/: research code kept next to the library but not in its repository
  if(EXISTS ${PROJECT_SOURCE_DIR}/experiments)
    foreach(e row_arith word_model serve)
      add_executable(${e} experiments/${e}/main.cpp)
      target_link_libraries(${e} PRIVATE ml::ml ml_options)
      target_compile_definitions(${e} PRIVATE ML_EXPERIMENTS_DIR="${PROJECT_SOURCE_DIR}/experiments")
    endforeach()
  endif()
  if(ML_HAVE_IGPU)
    foreach(b attention embedding rmsnorm loss optimizer recurrence matmul)
      add_executable(bench_${b} bench/${b}.cpp)
      target_link_libraries(bench_${b} PRIVATE ml::ml ml_options)
    endforeach()
  endif()
endif()

if(ML_BUILD_TESTS)
  enable_testing()
  set(ml_tests test_core test_layers test_model test_serve)
  if(ML_HAVE_IGPU)
    list(APPEND ml_tests test_igpu)
  endif()
  foreach(t ${ml_tests})
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE ml::ml ml_options)
    target_compile_options(${t} PRIVATE -Wno-sign-conversion -Wno-conversion)  # index-heavy
    add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  endforeach()
  if(ML_BUILD_EXAMPLES AND EXISTS ${PROJECT_SOURCE_DIR}/experiments)  # tests of experiments/
    add_executable(test_grpo experiments/word_model/test_grpo.cpp)
    target_link_libraries(test_grpo PRIVATE ml::ml ml_options)
    target_include_directories(test_grpo PRIVATE tests)
    target_compile_definitions(test_grpo PRIVATE ML_EXPERIMENTS_DIR="${PROJECT_SOURCE_DIR}/experiments")
    target_compile_options(test_grpo PRIVATE -Wno-sign-conversion -Wno-conversion)
    add_test(NAME test_grpo COMMAND test_grpo WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
    add_executable(test_row experiments/row_arith/test_row.cpp)
    target_link_libraries(test_row PRIVATE ml::ml ml_options)
    target_include_directories(test_row PRIVATE tests)
    target_compile_options(test_row PRIVATE -Wno-sign-conversion -Wno-conversion)
    add_test(NAME test_row COMMAND test_row WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
    add_executable(test_trace experiments/word_model/test_trace.cpp)
    target_link_libraries(test_trace PRIVATE ml::ml ml_options)
    target_include_directories(test_trace PRIVATE tests)
    target_compile_definitions(test_trace PRIVATE ML_EXPERIMENTS_DIR="${PROJECT_SOURCE_DIR}/experiments")
    add_test(NAME test_trace COMMAND test_trace WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  endif()
  if(ML_HAVE_IGPU)
    set_tests_properties(test_igpu PROPERTIES LABELS igpu)  # not under ASan (OpenCL driver)
  endif()
endif()

# ---- install: find_package(mllib) -> ml::ml ------------------------------------------------
if(ML_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)
  set(ml_cmake_dir ${CMAKE_INSTALL_LIBDIR}/cmake/mllib)
  install(TARGETS ml EXPORT mllibTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(DIRECTORY include/ml DESTINATION include)
  install(EXPORT mllibTargets NAMESPACE ml:: DESTINATION ${ml_cmake_dir})
  configure_package_config_file(cmake/mllibConfig.cmake.in
    ${PROJECT_BINARY_DIR}/mllibConfig.cmake INSTALL_DESTINATION ${ml_cmake_dir})
  write_basic_package_version_file(${PROJECT_BINARY_DIR}/mllibConfigVersion.cmake
    COMPATIBILITY SameMinorVersion)
  install(FILES ${PROJECT_BINARY_DIR}/mllibConfig.cmake
    ${PROJECT_BINARY_DIR}/mllibConfigVersion.cmake DESTINATION ${ml_cmake_dir})
endif()

# ---- a separate project that uses the library, vendored and installed ----------------------
if(ML_BUILD_TESTS AND ML_INSTALL AND NOT ML_SANITIZE)
  set(consumer_dir ${PROJECT_BINARY_DIR}/consumer)
  add_test(NAME consumer_install
    COMMAND ${CMAKE_COMMAND} --install ${PROJECT_BINARY_DIR} --prefix ${consumer_dir}/prefix)
  foreach(mode vendored installed)
    add_test(NAME consumer_${mode}
      COMMAND ${CMAKE_CTEST_COMMAND}
        --build-and-test ${PROJECT_SOURCE_DIR}/tests/consumer ${consumer_dir}/${mode}
        --build-generator ${CMAKE_GENERATOR}
        --build-options -DMODE=${mode} -DMLLIB_DIR=${PROJECT_SOURCE_DIR}
          -DCMAKE_PREFIX_PATH=${consumer_dir}/prefix -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
          -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} --no-warn-unused-cli
        --test-command app)
  endforeach()
  set_tests_properties(consumer_install PROPERTIES FIXTURES_SETUP consumer_prefix)
  set_tests_properties(consumer_installed PROPERTIES FIXTURES_REQUIRED consumer_prefix)
  set_tests_properties(consumer_install consumer_vendored consumer_installed
    PROPERTIES LABELS consumer)
endif()

# ---- developer targets: format, format-check, lint -----------------------------------------
if(PROJECT_IS_TOP_LEVEL)
  find_program(ML_CLANG_FORMAT NAMES clang-format clang-format-20 clang-format-19 clang-format-18)
  find_program(ML_CLANG_TIDY NAMES clang-tidy clang-tidy-20 clang-tidy-19 clang-tidy-18)
  file(GLOB_RECURSE ml_sources RELATIVE ${PROJECT_SOURCE_DIR} CONFIGURE_DEPENDS
    include/*.hpp src/*.hpp src/*.cpp tests/*.hpp tests/*.cpp examples/*.cpp bench/*.hpp bench/*.cpp
    experiments/*.hpp experiments/*.cpp)
  set(ml_tidy_sources ${ml_sources})
  list(FILTER ml_tidy_sources INCLUDE REGEX "^(src|examples|experiments|bench|tests/test_).*\\.cpp$")
  if(ML_CLANG_FORMAT)
    add_custom_target(format COMMAND ${ML_CLANG_FORMAT} -i --style=file ${ml_sources}
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} VERBATIM)
    add_custom_target(format-check
      COMMAND ${ML_CLANG_FORMAT} --dry-run --Werror --style=file ${ml_sources}
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} VERBATIM)
  endif()
  if(ML_CLANG_TIDY)
    add_custom_target(lint
      COMMAND ${ML_CLANG_TIDY} -p ${PROJECT_BINARY_DIR} --quiet ${ml_tidy_sources}
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} VERBATIM)
  endif()
endif()
