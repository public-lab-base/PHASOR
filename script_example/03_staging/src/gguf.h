#ifndef GGUF_H
#define GGUF_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char     name[128];
    uint64_t offset;
    uint64_t size;
    int      layer;
    int      expert;
    int      is_ffn;
} gguf_tensor;

typedef struct {
    gguf_tensor *t;
    int n;
    uint64_t data_offset;
    uint64_t file_bytes;
    int n_layers;

    int stacked_experts;
} gguf_model;

int  gguf_load(const char *path, gguf_model *m);
int  safetensors_load(const char *path, gguf_model *m);
void gguf_free(gguf_model *m);

#ifdef __cplusplus
}
#endif
#endif
