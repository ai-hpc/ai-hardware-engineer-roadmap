# ESP-IDF 6.x project (also valid for 5.3+). Build: idf.py set-target esp32s3 && idf.py build
# NOT BUILT IN THIS REPOSITORY: the shared filter core (../kf_core) is compiled and tested on the host.
cmake_minimum_required(VERSION 3.16)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../kf_core")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(esp32_kf)
