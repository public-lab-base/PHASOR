#ifndef STAGING_H
#define STAGING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    STAGING_BACKEND_PHASOR = 0,
    STAGING_BACKEND_MMAP_GPU,
    STAGING_BACKEND_MMAP_CPU,
    STAGING_BACKEND_PREAD_COPY,
    STAGING_BACKEND_CUFILE,
    STAGING_BACKEND_UVM,
    STAGING_BACKEND_MMAP_HINT,

    STAGING_BACKEND_COUNT
} staging_backend;

const char *staging_backend_name(staging_backend b);

typedef struct {
    staging_backend backend;
    size_t slot_bytes;
    int    slots;
    int    queue_depth;
    size_t merge_gap;

    int    cache_policy;
    int    cache_blocks;
    int    admit_after;

    int    max_fetch_ranges;

    int    ablate_copy;
} staging_config;

typedef enum {
    STAGING_CACHE_NONE = 0,
    STAGING_CACHE_BLOCK,
    STAGING_CACHE_HYBRID,

    STAGING_CACHE_ADAPTIVE,

    STAGING_CACHE_PIN,
} staging_cache_policy;

typedef struct staging staging;

typedef struct {
    uint64_t off;
    size_t   len;
} staging_range;

staging *staging_open(const char *path, const staging_config *cfg);

int staging_add_file(staging *g, const char *path);
#define STAGING_FILE_SHIFT 48
#define STAGING_FILE_OFF(f, off) ((((uint64_t)(f)) << STAGING_FILE_SHIFT) | (uint64_t)(off))
void   staging_close(staging *g);

#define STAGING_MAX_INFLIGHT 4

typedef struct { int id; int n; } staging_ticket;

int staging_submit(staging *g, const staging_range *r, int n, staging_ticket *t);
int staging_wait(staging *g, staging_ticket *t, void **dev_out);

int  staging_fetch(staging *g, const staging_range *r, int n, void **dev_out);

int  staging_hint(staging *g, const staging_range *r, int n);

size_t staging_calibrate_merge_gap(staging *g);

typedef struct {
    uint64_t ranges_requested;
    uint64_t reads_issued;
    uint64_t bytes_useful;
    uint64_t bytes_read;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t admitted;
    uint64_t exact_fetches;
    uint64_t switches;
    double   seconds;
} staging_stats;
void staging_get_stats(const staging *g, staging_stats *out);
void staging_reset_stats(staging *g);

#ifdef __cplusplus
}
#endif
#endif
