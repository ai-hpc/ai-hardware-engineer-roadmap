/*
 * HIL frame codec, the C side of labs/hil_protocol.py:
 *     $KF,<seq>,<kind>,<v1>,...,<vn>*HH\r\n   (HH = XOR of the bytes between '$' and '*')
 * Pure C11, no allocation, no I/O. Parsing never writes past the output struct.
 */
#ifndef KF_FRAME_H
#define KF_FRAME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KF_FRAME_MAX_LINE 160
#define KF_FRAME_MAX_VALUES 9

typedef enum { KF_FRAME_IMU, KF_FRAME_WHL, KF_FRAME_FIX, KF_FRAME_EST, KF_FRAME_ACK, KF_FRAME_ERR } kf_frame_kind_t;

typedef enum {
    KF_FRAME_OK = 0,
    KF_FRAME_E_LENGTH = 1,
    KF_FRAME_E_FRAMING = 2,
    KF_FRAME_E_CHECKSUM = 3,
    KF_FRAME_E_HEADER = 4,
    KF_FRAME_E_FIELDS = 5,
    KF_FRAME_E_NUMBER = 6
} kf_frame_status_t;

typedef struct {
    uint16_t seq;
    kf_frame_kind_t kind;
    int count;
    float values[KF_FRAME_MAX_VALUES];
} kf_frame_t;

/* Parse one line (with or without the trailing CR/LF). */
kf_frame_status_t kf_frame_parse(const char *line, size_t len, kf_frame_t *out);

/* Format an EST frame: t, px, py, th, v, w, bg, p_pp, p_thth. Returns bytes written or -1. */
int kf_frame_format_est(char *buf, size_t size, uint16_t seq, const float values[9]);

#ifdef __cplusplus
}
#endif

#endif /* KF_FRAME_H */
