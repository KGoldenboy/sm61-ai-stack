/* Stub minimal nvml.h pour compiler ggml-cuda sur cette machine :
   le toolkit CUDA 12.8 local ne fournit pas l'en-tete NVML et l'ancien
   include (ringloop-llamacpp/nvml_inc) a disparu. ggml ne fait que
   dlopen libnvidia-ml et resoudre ces 4 symboles ; aucun lien statique. */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NVML_SUCCESS = 0,
} nvmlReturn_t;

typedef struct nvmlDevice_st *nvmlDevice_t;

typedef enum {
    NVML_BRAND_UNKNOWN = 0,
    NVML_BRAND_QUADRO = 1,
    NVML_BRAND_TESLA = 2,
    NVML_BRAND_NVIDIA = 3,
    NVML_BRAND_GRID = 4,
    NVML_BRAND_GE_FORCE = 5,
    NVML_BRAND_NVIDIA_RTX = 6,
    NVML_BRAND_QUADRO_RTX = 7,
} nvmlBrandType_t;

nvmlReturn_t nvmlInit_v2(void);
nvmlReturn_t nvmlShutdown(void);
nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char *pciBusId, nvmlDevice_t *device);
nvmlReturn_t nvmlDeviceGetBrand(nvmlDevice_t device, nvmlBrandType_t *type);

#ifdef __cplusplus
}
#endif
