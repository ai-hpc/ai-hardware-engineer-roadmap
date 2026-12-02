/*
 * ESP32 Kalman filter firmware (ESP-IDF 6.x; target ESP32-S3). NOT BUILT IN THIS REPOSITORY.
 *
 * SENSOR mode: a 200 Hz esp_timer tick notifies a task pinned to core 1, which
 *   burst-reads an MPU-6050 over I2C and runs the attitude ESKF (kf_core).
 * HIL mode: the same task consumes $KF frames from UART (a replayed Isaac Sim or
 *   synthetic log, see labs/hil_protocol.py) and runs the planar EKF, answering
 *   every IMU frame with an EST frame.
 * Both modes log cycle counts, period jitter and overruns once per second.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "driver/i2c_master.h"
#include "driver/uart.h"
#include "esp_cpu.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#include "kf_core.h"
#include "kf_frame.h"
#include "mpu6050.h"

#define PERIOD_US 5000                  /* 200 Hz */
#define WHEEL_RADIUS 0.033f             /* must match the replayed log's manifest */
#define TRACK_WIDTH 0.16f

#if defined(configNUMBER_OF_CORES) && configNUMBER_OF_CORES > 1
#define KF_CORE_ID 1                    /* keep Wi-Fi/BT and the esp_timer task on core 0 */
#else
#define KF_CORE_ID tskNO_AFFINITY
#endif

static const char *TAG = "kf";
static TaskHandle_t s_task;

typedef struct {
    uint32_t steps, overruns, read_errors, rejected;
    uint32_t max_cycles;
    uint64_t sum_cycles;
    int64_t max_jitter_us;
} stats_t;

/* Runs in the esp_timer task (ESP_TIMER_TASK dispatch), not in an ISR: use the task API. */
static void on_tick(void *arg) {
    (void)arg;
    xTaskNotifyGive(s_task);
}

static void account(stats_t *s, uint32_t cycles, int64_t period_us) {
    s->steps++;
    s->sum_cycles += cycles;
    if (cycles > s->max_cycles) s->max_cycles = cycles;
    int64_t jitter = period_us > PERIOD_US ? period_us - PERIOD_US : PERIOD_US - period_us;
    if (jitter > s->max_jitter_us) s->max_jitter_us = jitter;
}

static void report(stats_t *s) {
    if (!s->steps) return;
    ESP_LOGI(TAG, "steps=%lu cycles avg=%lu max=%lu (%.1f us at %d MHz) jitter max=%lld us overruns=%lu "
             "read_errors=%lu rejected=%lu", (unsigned long)s->steps,
             (unsigned long)(s->sum_cycles / s->steps), (unsigned long)s->max_cycles,
             (double)s->max_cycles / CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
             (long long)s->max_jitter_us, (unsigned long)s->overruns, (unsigned long)s->read_errors,
             (unsigned long)s->rejected);
    memset(s, 0, sizeof *s);
}

#if CONFIG_KF_MODE_SENSOR
static void kf_task(void *arg) {
    (void)arg;
    i2c_master_bus_handle_t bus;
    const i2c_master_bus_config_t bus_cfg = {
        .i2c_port = -1,                                  /* any free controller */
        .sda_io_num = CONFIG_KF_I2C_SDA,
        .scl_io_num = CONFIG_KF_I2C_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,            /* use external 4.7k pull-ups on real wiring */
    };
    ESP_ERROR_CHECK(i2c_new_master_bus(&bus_cfg, &bus));
    mpu6050_t imu;
    ESP_ERROR_CHECK(mpu6050_init(&imu, bus, 0x68));

    /* trapezoid = 1 assumes instantaneous rate samples; if your IMU averages over the output
     * interval (check its filter/FIFO settings), compare against 0 on a logged run first. */
    const kf_att_params_t p = {1.7e-4f, 1.0e-4f, 0.03f, 9.80665f, 0.5f, 16.27f /* chi2(3), 0.999 */, 1};
    const float q0[4] = {1, 0, 0, 0}, b0[3] = {0, 0, 0};
    kf_att_t f;
    kf_att_init(&f, &p, q0, b0, 0.05f * 0.05f, 0.02f * 0.02f);
    stats_t s = {0};
    int64_t last = esp_timer_get_time(), last_report = last;
    for (;;) {
        uint32_t ticks = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(50));
        if (ticks == 0) { ESP_LOGW(TAG, "no tick for 50 ms"); continue; }
        if (ticks > 1) s.overruns += ticks - 1;          /* periods we never ran */
        float acc[3], gyro[3], nis = 0.0f;
        if (mpu6050_read(&imu, acc, gyro) != ESP_OK) { s.read_errors++; continue; }
        int64_t now = esp_timer_get_time();              /* stamp at the read, not at the tick */
        float dt = (float)(now - last) * 1e-6f;
        last = now;
        uint32_t c0 = esp_cpu_get_cycle_count();
        kf_att_predict(&f, gyro, dt);
        if (kf_att_update_accel(&f, acc, &nis) != KF_OK) s.rejected++;
        account(&s, esp_cpu_get_cycle_count() - c0, (int64_t)(dt * 1e6f));
        if (now - last_report >= 1000000) {
            const float *q = f.q;
            float roll = atan2f(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] * q[1] + q[2] * q[2]));
            float pitch = asinf(fmaxf(-1.0f, fminf(1.0f, 2 * (q[0] * q[2] - q[3] * q[1]))));
            ESP_LOGI(TAG, "roll=%.2f pitch=%.2f deg  bias=(%.4f %.4f %.4f) rad/s",
                     (double)(roll * 57.29578f), (double)(pitch * 57.29578f), (double)f.b[0], (double)f.b[1], (double)f.b[2]);
            report(&s);
            last_report = now;
        }
    }
}
#else
static void kf_task(void *arg) {
    (void)arg;
    const uart_config_t uc = {
        .baud_rate = CONFIG_KF_HIL_BAUD,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_1, 4096, 4096, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(UART_NUM_1, &uc));
    ESP_ERROR_CHECK(uart_set_pin(UART_NUM_1, CONFIG_KF_HIL_TX, CONFIG_KF_HIL_RX, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));

    const kf_planar_params_t p = {0.5f, 1.0f, 1e-4f, 1.7e-4f / sqrtf(0.005f), 0.0012f, 0.0146f, 0.10f,
                                  13.8155f, 10.8276f, 13.8155f};     /* chi2 gates at 0.999, from the host */
    const float x0[KF_N] = {0}, p0[KF_N] = {0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 4e-4f};
    kf_planar_t f;
    kf_planar_init(&f, &p, x0, p0);
    char line[KF_FRAME_MAX_LINE + 2], out[KF_FRAME_MAX_LINE + 2];
    size_t len = 0;
    float last_t = NAN;
    uint16_t tx_seq = 0;
    stats_t s = {0};
    int64_t last_report = esp_timer_get_time();
    for (;;) {
        uint8_t byte;
        if (uart_read_bytes(UART_NUM_1, &byte, 1, pdMS_TO_TICKS(100)) != 1) continue;
        if (byte != '\n') {
            if (len < sizeof line - 1) line[len++] = (char)byte; else len = sizeof line;  /* overflow: drop line */
            continue;
        }
        kf_frame_t fr;
        int bad = (len >= sizeof line) || kf_frame_parse(line, len, &fr) != KF_FRAME_OK;
        len = 0;
        if (bad) { s.read_errors++; continue; }
        float nis = 0.0f;
        uint32_t c0 = esp_cpu_get_cycle_count();
        if (fr.kind == KF_FRAME_IMU) {
            if (isfinite(last_t) && fr.values[0] > last_t) kf_planar_predict(&f, fr.values[0] - last_t);
            last_t = fr.values[0];
            if (kf_planar_update_gyro(&f, fr.values[3], &nis) != KF_OK) s.rejected++;
        } else if (fr.kind == KF_FRAME_WHL) {
            float v = WHEEL_RADIUS * (fr.values[1] + fr.values[2]) / 2.0f;
            float w = WHEEL_RADIUS * (fr.values[2] - fr.values[1]) / TRACK_WIDTH;
            if (kf_planar_update_wheels(&f, v, w, &nis) != KF_OK) s.rejected++;
        } else if (fr.kind == KF_FRAME_FIX) {
            /* Applied on arrival. A delayed fix needs the state-history replay of Lecture 08. */
            if (kf_planar_update_fix(&f, fr.values[1], fr.values[2], &nis) != KF_OK) s.rejected++;
        }
        account(&s, esp_cpu_get_cycle_count() - c0, PERIOD_US);
        if (fr.kind == KF_FRAME_IMU) {
            const float est[9] = {last_t, f.x[0], f.x[1], f.x[2], f.x[3], f.x[4], f.x[5],
                                  f.P[0] + f.P[KF_N + 1], f.P[2 * KF_N + 2]};
            int n = kf_frame_format_est(out, sizeof out, tx_seq++, est);
            if (n > 0) uart_write_bytes(UART_NUM_1, out, (size_t)n);
        }
        int64_t now = esp_timer_get_time();
        if (now - last_report >= 1000000) { report(&s); last_report = now; }
    }
}
#endif

void app_main(void) {
    xTaskCreatePinnedToCore(kf_task, "kf", 8192, NULL, 10, &s_task, KF_CORE_ID);
#if CONFIG_KF_MODE_SENSOR
    const esp_timer_create_args_t args = {.callback = on_tick, .dispatch_method = ESP_TIMER_TASK, .name = "kf_tick"};
    esp_timer_handle_t timer;
    ESP_ERROR_CHECK(esp_timer_create(&args, &timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(timer, PERIOD_US));
#endif
}
