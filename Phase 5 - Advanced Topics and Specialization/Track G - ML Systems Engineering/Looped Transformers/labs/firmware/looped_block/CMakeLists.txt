# ESP-IDF component when ESP_PLATFORM is set (pulled in by ../looped_esp32 via EXTRA_COMPONENT_DIRS),
# otherwise a plain static library for host builds.
if(ESP_PLATFORM)
  idf_component_register(SRCS "looped_block.c" INCLUDE_DIRS ".")
  target_compile_options(${COMPONENT_LIB} PRIVATE -Wdouble-promotion -Werror=double-promotion)
else()
  cmake_minimum_required(VERSION 3.16)
  project(looped_block C)
  add_library(looped_block STATIC looped_block.c)
  target_include_directories(looped_block PUBLIC ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(looped_block PUBLIC m)
endif()
