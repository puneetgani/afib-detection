/*
 * osea_driver.c - minimal stdin/stdout driver for the OSEA / newOseaClassifier beat detector & classifier.
 *
 * Copyright (c) 2026 Puneet Gani. MIT License (this file only).
 *
 * This file contains no code from OSEA or newOseaClassifier. At build time (scripts/build_osea.sh) it is linked
 * against the GPL-2 sources of https://github.com/ruipimenta/newOseaClassifier (derived from OSEA by
 * Patrick S. Hamilton, E.P. Limited), which are cloned into the git-ignored reference/ directory. The resulting
 * binary is a local build artefact and is never committed or distributed.
 *
 * Input : little-endian int16 ECG samples on stdin, at 200 Hz, scaled to 200 units/mV (OSEA convention).
 * Output: one line per detected beat: "<sample_index_at_200Hz> <beat_type>" (WFDB codes: 1 normal, 5 PVC,
 *         13 unknown).
 */
#include <stdio.h>
#include <stdint.h>

int BeatDetectAndClassify(int ecgSample, int *beatType, int *beatMatch);
void ResetBDAC(void);

int main(void) {
    int16_t buf[4096];
    long count = 0;
    int beatType = 0, beatMatch = 0, delay;
    size_t n, i;
    ResetBDAC();
    while ((n = fread(buf, sizeof(int16_t), 4096, stdin)) > 0) {
        for (i = 0; i < n; i++) {
            ++count;
            delay = BeatDetectAndClassify((int)buf[i], &beatType, &beatMatch);
            if (delay != 0) printf("%ld %d\n", count - delay, beatType);
        }
    }
    return 0;
}
