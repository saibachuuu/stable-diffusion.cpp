#ifndef SD_TE_RUNTIME_H
#define SD_TE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define SD_TE_API __declspec(dllexport)
#else
#define SD_TE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sd_te_session sd_te_session;

typedef struct sd_te_image {
    uint32_t width;
    uint32_t height;
    const float* rgb; /* Contiguous [height, width, 3] in [0, 1]. */
} sd_te_image;

typedef struct sd_te_result {
    const float* hidden; /* Contiguous [n_tokens, width]. */
    const int32_t* tags; /* Includes the vision start/end markers. */
    size_t n_tokens;
    size_t width;
    double tokenize_s;
} sd_te_result;

typedef enum sd_te_status {
    SD_TE_OK = 0,
    SD_TE_INVALID = 1,
    SD_TE_LOAD_FAILED = 2,
    SD_TE_NOT_RESIDENT = 3,
    SD_TE_ENCODE_FAILED = 4,
    SD_TE_OUT_OF_MEMORY = 5,
} sd_te_status;

SD_TE_API uint32_t sd_te_abi_version(void);
SD_TE_API const char* sd_te_last_error(void);
/* Open only validates and retains the catalog. Calls on a session must be serialized. */
SD_TE_API sd_te_status sd_te_open(const char* model, const char* mmproj, const char* tokenizer, int tap, sd_te_session** out);
SD_TE_API sd_te_status sd_te_set_cuda(sd_te_session* session, int resident);
SD_TE_API sd_te_status sd_te_inspect(sd_te_session* session, size_t* cuda_bytes, uint64_t* allocation_id);
SD_TE_API sd_te_status sd_te_encode(sd_te_session* session, const char* prompt, const sd_te_image* images,
                                   size_t n_images, int threads, sd_te_result** out);
/* Results own their memory independently of the session. */
SD_TE_API void sd_te_free_result(sd_te_result* result);
SD_TE_API void sd_te_close(sd_te_session* session);

#ifdef __cplusplus
}
#endif
#endif
