idf_component_register(SRCS "app_main.c" "mpu6050.c"
                       INCLUDE_DIRS "."
                       REQUIRES kf_core esp_driver_i2c esp_driver_uart esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE -Wdouble-promotion)
