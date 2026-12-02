# ESP-IDF 6.x project (also valid for 5.3+). idf.py set-target esp32s3 && idf.py build flash monitor
# NOT BUILT IN THIS REPOSITORY: the block itself is compiled and parity-tested on the host.
cmake_minimum_required(VERSION 3.16)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../looped_block")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(looped_esp32)
