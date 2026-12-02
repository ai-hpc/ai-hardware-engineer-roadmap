/* Minimal MPU-6050 driver on the ESP-IDF i2c_master API (ESP-IDF 5.2+). Not built in this repository. */
#pragma once

#include "driver/i2c_master.h"
#include "esp_err.h"

typedef struct {
    i2c_master_dev_handle_t dev;
    uint8_t who_am_i;
} mpu6050_t;

/* Adds the device to the bus, checks WHO_AM_I, wakes the part and selects
 * +-2 g, +-250 deg/s, DLPF about 44 Hz and a 200 Hz output data rate. */
esp_err_t mpu6050_init(mpu6050_t *m, i2c_master_bus_handle_t bus, uint8_t address);

/* Burst-reads accel, temperature and gyro (14 bytes from 0x3B) in one transaction, so all
 * axes come from the same sample. Outputs specific force in m/s^2 and angular rate in rad/s,
 * in the sensor's own axes (z points out of the package top: +g when lying flat). */
esp_err_t mpu6050_read(mpu6050_t *m, float acc[3], float gyro[3]);
