idf_component_register(SRCS "app_main.c" INCLUDE_DIRS "." REQUIRES looped_block esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE -Wdouble-promotion)
