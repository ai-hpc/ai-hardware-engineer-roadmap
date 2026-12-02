/* HIL frame codec. See kf_frame.h. */
#include "kf_frame.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const struct {
    const char *name;
    kf_frame_kind_t kind;
    int count;
} KINDS[] = {
    {"IMU", KF_FRAME_IMU, 7}, {"WHL", KF_FRAME_WHL, 3}, {"FIX", KF_FRAME_FIX, 3},
    {"EST", KF_FRAME_EST, 9}, {"ACK", KF_FRAME_ACK, 1}, {"ERR", KF_FRAME_ERR, 1},
};

static int hex_value(char c) {               /* uppercase only, as in NMEA: a case flip is corruption */
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

kf_frame_status_t kf_frame_parse(const char *line, size_t len, kf_frame_t *out) {
    char body[KF_FRAME_MAX_LINE + 1];
    while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) --len;
    if (len > KF_FRAME_MAX_LINE) return KF_FRAME_E_LENGTH;
    if (len < 4 || line[0] != '$' || line[len - 3] != '*') return KF_FRAME_E_FRAMING;
    size_t body_len = len - 4;                      /* between '$' and '*' */
    unsigned char sum = 0;
    for (size_t i = 0; i < body_len; ++i) {
        unsigned char c = (unsigned char)line[1 + i];
        if (c == '*' || c == '$' || c < 0x20 || c > 0x7e) return KF_FRAME_E_FRAMING;
        sum ^= c;
    }
    int hi = hex_value(line[len - 2]), lo = hex_value(line[len - 1]);
    if (hi < 0 || lo < 0) return KF_FRAME_E_FRAMING;
    if (sum != (unsigned char)(hi * 16 + lo)) return KF_FRAME_E_CHECKSUM;
    memcpy(body, line + 1, body_len);
    body[body_len] = '\0';

    char *fields[3 + KF_FRAME_MAX_VALUES + 1];
    int n = 0;
    char *cursor = body;
    for (;;) {
        if (n == (int)(sizeof fields / sizeof fields[0])) return KF_FRAME_E_FIELDS;
        fields[n++] = cursor;
        char *comma = strchr(cursor, ',');
        if (!comma) break;
        *comma = '\0';
        cursor = comma + 1;
    }
    if (n < 3 || strcmp(fields[0], "KF") != 0) return KF_FRAME_E_HEADER;
    int kind_index = -1;
    for (size_t i = 0; i < sizeof KINDS / sizeof KINDS[0]; ++i)
        if (strcmp(fields[2], KINDS[i].name) == 0) kind_index = (int)i;
    if (kind_index < 0) return KF_FRAME_E_HEADER;
    if (n - 3 != KINDS[kind_index].count) return KF_FRAME_E_FIELDS;

    char *end = NULL;
    errno = 0;
    long seq = strtol(fields[1], &end, 10);
    if (errno || end == fields[1] || *end != '\0' || seq < 0 || seq > 0xFFFF) return KF_FRAME_E_NUMBER;
    kf_frame_t frame;
    frame.seq = (uint16_t)seq;
    frame.kind = KINDS[kind_index].kind;
    frame.count = KINDS[kind_index].count;
    for (int i = 0; i < frame.count; ++i) {
        errno = 0;
        float v = strtof(fields[3 + i], &end);
        if (errno || end == fields[3 + i] || *end != '\0' || !isfinite(v)) return KF_FRAME_E_NUMBER;
        frame.values[i] = v;
    }
    *out = frame;
    return KF_FRAME_OK;
}

int kf_frame_format_est(char *buf, size_t size, uint16_t seq, const float v[9]) {
    char body[KF_FRAME_MAX_LINE];
    int n = snprintf(body, sizeof body, "KF,%u,EST,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g",
                     (unsigned)seq, (double)v[0], (double)v[1], (double)v[2], (double)v[3], (double)v[4],
                     (double)v[5], (double)v[6], (double)v[7], (double)v[8]);
    if (n < 0 || (size_t)n >= sizeof body) return -1;
    unsigned char sum = 0;
    for (int i = 0; i < n; ++i) sum ^= (unsigned char)body[i];
    int m = snprintf(buf, size, "$%s*%02X\r\n", body, (unsigned)sum);
    return (m < 0 || (size_t)m >= size || m > KF_FRAME_MAX_LINE) ? -1 : m;
}
