/* Minimal MPU-6050 driver. Register map from the InvenSense MPU-6000/6050 register map, rev 4.2. */
#include "mpu6050.h"

#include "esp_check.h"
#include "esp_log.h"

#define REG_SMPLRT_DIV 0x19
#define REG_CONFIG 0x1A
#define REG_GYRO_CONFIG 0x1B
#define REG_ACCEL_CONFIG 0x1C
#define REG_ACCEL_XOUT_H 0x3B
#define REG_PWR_MGMT_1 0x6B
#define REG_WHO_AM_I 0x75

#define TIMEOUT_MS 10
#define G_PER_LSB (1.0f / 16384.0f)                  /* +-2 g full scale */
#define DPS_PER_LSB (1.0f / 131.0f)                  /* +-250 deg/s full scale */
#define STANDARD_GRAVITY 9.80665f
#define DEG_TO_RAD 0.017453292519943295f

static const char *TAG = "mpu6050";

static esp_err_t write_reg(mpu6050_t *m, uint8_t reg, uint8_t value) {
    const uint8_t buf[2] = {reg, value};
    return i2c_master_transmit(m->dev, buf, sizeof buf, TIMEOUT_MS);
}

esp_err_t mpu6050_init(mpu6050_t *m, i2c_master_bus_handle_t bus, uint8_t address) {
    const i2c_device_config_t cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = address,
        .scl_speed_hz = 400000,
    };
    ESP_RETURN_ON_ERROR(i2c_master_bus_add_device(bus, &cfg, &m->dev), TAG, "add device");
    const uint8_t reg = REG_WHO_AM_I;
    ESP_RETURN_ON_ERROR(i2c_master_transmit_receive(m->dev, &reg, 1, &m->who_am_i, 1, TIMEOUT_MS), TAG, "who_am_i");
    if (m->who_am_i != 0x68) {
        /* Many boards sold as "MPU-6050" carry a different part or clone; their registers may differ. */
        ESP_LOGW(TAG, "WHO_AM_I = 0x%02x (expected 0x68): verify the part before trusting its data", m->who_am_i);
    }
    ESP_RETURN_ON_ERROR(write_reg(m, REG_PWR_MGMT_1, 0x01), TAG, "wake, PLL on X gyro");
    ESP_RETURN_ON_ERROR(write_reg(m, REG_CONFIG, 0x03), TAG, "DLPF ~44 Hz");
    ESP_RETURN_ON_ERROR(write_reg(m, REG_SMPLRT_DIV, 0x04), TAG, "1 kHz / (1 + 4) = 200 Hz");
    ESP_RETURN_ON_ERROR(write_reg(m, REG_GYRO_CONFIG, 0x00), TAG, "+-250 dps");
    ESP_RETURN_ON_ERROR(write_reg(m, REG_ACCEL_CONFIG, 0x00), TAG, "+-2 g");
    return ESP_OK;
}

esp_err_t mpu6050_read(mpu6050_t *m, float acc[3], float gyro[3]) {
    const uint8_t reg = REG_ACCEL_XOUT_H;
    uint8_t raw[14];
    ESP_RETURN_ON_ERROR(i2c_master_transmit_receive(m->dev, &reg, 1, raw, sizeof raw, TIMEOUT_MS), TAG, "burst read");
    int16_t v[7];
    for (int i = 0; i < 7; ++i) v[i] = (int16_t)((raw[2 * i] << 8) | raw[2 * i + 1]);
    for (int i = 0; i < 3; ++i) {
        acc[i] = (float)v[i] * G_PER_LSB * STANDARD_GRAVITY;     /* v[3] is temperature */
        gyro[i] = (float)v[4 + i] * DPS_PER_LSB * DEG_TO_RAD;
    }
    return ESP_OK;
}
