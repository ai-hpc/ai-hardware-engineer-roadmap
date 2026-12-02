/*
 * Looped-block microbenchmark for ESP32-S3 (ESP-IDF 6.x). NOT BUILT IN THIS REPOSITORY.
 *
 * Runs the same tiny block (looped_weights.h, d=16, 2 heads, ff=32: 2,096 parameters, about 8.4 KB
 * of float32) for 1..8 loops on an 8-token input and prints CPU cycles per call and per loop.
 * Then it repeats with the weights copied to a PSRAM buffer (if the module has PSRAM enabled in
 * menuconfig), so you can see what re-reading weights every loop costs when they are not in
 * internal SRAM. Finally it runs with a residual tolerance to show early exit.
 */
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "looped_block.h"
#include "looped_weights.h"

static const char *TAG = "looped";
static lb_workspace_t s_ws;
static float s_in[8 * LB_D], s_out[8 * LB_D];

static void bench(const char *where, const lb_params_t *p) {
    for (int loops = 1; loops <= 8; ++loops) {
        lb_report_t rep;
        uint32_t best = UINT32_MAX;
        for (int trial = 0; trial < 5; ++trial) {            /* best of 5: ignore interrupt noise */
            uint32_t c0 = esp_cpu_get_cycle_count();
            lb_looped_forward(p, s_in, 8, loops, 1, 1, 0.0f, s_out, &s_ws, &rep);
            uint32_t c = esp_cpu_get_cycle_count() - c0;
            if (c < best) best = c;
        }
        ESP_LOGI(TAG, "%s loops=%d cycles=%" PRIu32 " per_loop=%" PRIu32, where, loops, best, best / (uint32_t)loops);
    }
}

static float *copy_to(uint32_t caps, const float *src, size_t n) {
    float *dst = heap_caps_malloc(n * sizeof(float), caps);
    if (dst) memcpy(dst, src, n * sizeof(float));
    return dst;
}

void app_main(void) {
    for (int i = 0; i < 8 * LB_D; ++i) s_in[i] = 0.1f * (float)((i * 7) % 13 - 6);
    const lb_params_t flash = {LB_D, LB_HEADS, LB_FF, looped_weights_wq, looped_weights_wk, looped_weights_wv,
                               looped_weights_wo, looped_weights_w1, looped_weights_w2, looped_weights_g_attn,
                               looped_weights_g_mlp, looped_weights_g_loop};
    bench("flash(const, cached)", &flash);   /* const arrays live in flash, read through the cache */

    const size_t dd = LB_D * LB_D, fd = LB_FF * LB_D;
    lb_params_t sram = flash;
    sram.wq = copy_to(MALLOC_CAP_INTERNAL, flash.wq, dd);
    sram.wk = copy_to(MALLOC_CAP_INTERNAL, flash.wk, dd);
    sram.wv = copy_to(MALLOC_CAP_INTERNAL, flash.wv, dd);
    sram.wo = copy_to(MALLOC_CAP_INTERNAL, flash.wo, dd);
    sram.w1 = copy_to(MALLOC_CAP_INTERNAL, flash.w1, fd);
    sram.w2 = copy_to(MALLOC_CAP_INTERNAL, flash.w2, fd);
    const int sram_ok = sram.wq && sram.wk && sram.wv && sram.wo && sram.w1 && sram.w2;
    if (sram_ok) bench("internal SRAM", &sram);

    lb_params_t psram = flash;
    psram.wq = copy_to(MALLOC_CAP_SPIRAM, flash.wq, dd);
    psram.wk = copy_to(MALLOC_CAP_SPIRAM, flash.wk, dd);
    psram.wv = copy_to(MALLOC_CAP_SPIRAM, flash.wv, dd);
    psram.wo = copy_to(MALLOC_CAP_SPIRAM, flash.wo, dd);
    psram.w1 = copy_to(MALLOC_CAP_SPIRAM, flash.w1, fd);
    psram.w2 = copy_to(MALLOC_CAP_SPIRAM, flash.w2, fd);
    if (psram.wq && psram.wk && psram.wv && psram.wo && psram.w1 && psram.w2) bench("PSRAM", &psram);
    else ESP_LOGW(TAG, "no PSRAM allocation: enable PSRAM in menuconfig to run this comparison");

    lb_report_t rep;
    lb_looped_forward(sram_ok ? &sram : &flash, s_in, 8, 32, 1, 1, 1e-3f, s_out, &s_ws, &rep);
    ESP_LOGI(TAG, "early exit at tol 1e-3: %d loops, last residual %.2e", rep.loops_run,
             (double)rep.residuals[rep.loops_run - 1]);
}
