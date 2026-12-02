# One source tree, two builds:
#  * inside ESP-IDF (ESP_PLATFORM is set by the IDF build system) this directory is a component,
#    pulled in by esp32_kf/CMakeLists.txt through EXTRA_COMPONENT_DIRS;
#  * elsewhere (Jetson, host) it is a plain static library.
if(ESP_PLATFORM)
  idf_component_register(SRCS "kf_core.c" "kf_frame.c" INCLUDE_DIRS ".")
  target_compile_options(${COMPONENT_LIB} PRIVATE -Wdouble-promotion -Werror=double-promotion)
else()
  cmake_minimum_required(VERSION 3.16)
  project(kf_core C)
  add_library(kf_core STATIC kf_core.c kf_frame.c)
  target_include_directories(kf_core PUBLIC ${CMAKE_CURRENT_LIST_DIR})
  target_compile_features(kf_core PRIVATE c_std_11)
  target_compile_options(kf_core PRIVATE -Wall -Wextra -Wdouble-promotion)
  target_link_libraries(kf_core PUBLIC m)
endif()
