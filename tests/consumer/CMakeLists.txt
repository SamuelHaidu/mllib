# A separate project that uses mllib the two supported ways (the consumer_* tests):
#   -DMODE=vendored    add_subdirectory(MLLIB_DIR)
#   -DMODE=installed   find_package(mllib) from CMAKE_PREFIX_PATH
cmake_minimum_required(VERSION 3.25)
project(mllib_consumer LANGUAGES CXX)

if(MODE STREQUAL "vendored")
  add_subdirectory(${MLLIB_DIR} mllib)
else()
  find_package(mllib 0.1 REQUIRED CONFIG)
endif()

add_executable(app main.cpp)
target_link_libraries(app PRIVATE ml::ml)
