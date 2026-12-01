#include "runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-cuda.h"
#include "stable-diffusion.h"

#include "conditioning/conditioner.hpp"
#include "model_loader.h"
#include "model_manager.h"

namespace {
constexpr auto version = VERSION_MINIMAX_H3;
constexpr const char* prefix = "text_encoders.llm.";
thread_local char last_error[1024]{};

sd_te_status error(sd_te_status status, const char* text) {
    std::snprintf(last_error, sizeof(last_error), "%s", text);
    return status;
}

// Keep details from ggml and the catalog validator for the current caller.
void setup_logging() {
    static std::once_flag once;
    std::call_once(once, [] {
        sd_set_log_callback([](sd_log_level_t level, const char* text, void*) {
            if (level == SD_LOG_ERROR) {
                error(SD_TE_LOAD_FAILED, text);
            }
        }, nullptr);
        ggml_log_set(sd_ggml_log_callback, nullptr);
    });
}

sd_te_status failure(sd_te_status status, const char* fallback) {
    if (!last_error[0]) {
        return error(status, fallback);
    }
    return status;
}

template <typename F>
sd_te_status call(sd_te_status failure_status, F&& fn) noexcept {
    last_error[0] = '\0';
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return error(SD_TE_OUT_OF_MEMORY, "TE allocation failed");
    } catch (const std::exception& ex) {
        return error(failure_status, ex.what());
    } catch (...) {
        return error(failure_status, "unexpected native TE error");
    }
}

struct Weights {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend;
    // The manager owns buffers but borrows the embedder's tensor descriptors.
    std::unique_ptr<LLMEmbedder> embedder;
    std::shared_ptr<ModelManager> manager;
    std::vector<ggml_tensor*> params;

    explicit Weights(ggml_backend_t device) : backend(device, ggml_backend_free) {}

    bool configure(const ModelLoader& loader, const TokenizerConfig& tokenizer, int tap) {
        manager = std::make_shared<ModelManager>();
        embedder = std::make_unique<LLMEmbedder>(backend.get(), loader.get_tensor_storage_map(),
                                                 version, "", true, manager, tokenizer, true);
        embedder->raw_tap = tap;
        if (!manager->set_loader(loader)) {
            return false;
        }
        std::map<std::string, ggml_tensor*> tensors;
        embedder->get_param_tensors(tensors);
        params.reserve(tensors.size());
        for (const auto& item : tensors) {
            params.push_back(item.second);
        }
        return manager->register_param_tensors(ModelComponent::Conditioner, std::move(tensors),
                                                ModelManager::ResidencyMode::ParamBackend,
                                                backend.get(), backend.get()) &&
               manager->validate_registered_tensors();
    }

    ~Weights() {
        if (embedder) {
            embedder->llm->runner_end();
        }
    }

    size_t cuda_bytes() const {
        std::set<ggml_backend_buffer_t> buffers;
        size_t bytes = 0;
        for (const auto* tensor : params) {
            if (!tensor->buffer || !tensor->data || ggml_backend_buffer_is_host(tensor->buffer)) {
                throw std::runtime_error("registered TE parameter is not on CUDA");
            }
            if (buffers.insert(tensor->buffer).second) {
                bytes += ggml_backend_buffer_get_size(tensor->buffer);
            }
        }
        return bytes;
    }
};

struct ResultStorage : sd_te_result {
    SDCondition condition;

    ResultStorage(SDCondition data, double elapsed) : condition(std::move(data)) {
        hidden     = condition.c_crossattn.data();
        tags       = condition.c_token_types.data();
        width      = static_cast<size_t>(condition.c_crossattn.shape()[0]);
        n_tokens   = static_cast<size_t>(condition.c_crossattn.shape()[1]);
        tokenize_s = elapsed;
    }
};

sd::Tensor<float> to_tensor(const sd_te_image& input) {
    sd::Tensor<float> rgb({input.width, input.height, 3, 1});
    const auto area = static_cast<size_t>(input.width) * input.height;
    float* planes[] = {rgb.data(), rgb.data() + area, rgb.data() + 2 * area};
    for (size_t i = 0; i < area; ++i) {
        for (size_t channel = 0; channel < 3; ++channel) {
            planes[channel][i] = input.rgb[3 * i + channel];
        }
    }
    return rgb;
}
}  // namespace

struct sd_te_session {
    ModelLoader catalog;
    TokenizerConfig tokenizer;
    std::unique_ptr<Weights> weights;
    uint64_t allocation_id = 0;
    int tap;

    sd_te_session(const char* tokenizer_path, int tap) : tokenizer(tokenizer_path), tap(tap) {}
};

uint32_t sd_te_abi_version(void) {
    return 1;
}

const char* sd_te_last_error(void) {
    return last_error;
}

sd_te_status sd_te_open(const char* model, const char* mmproj, const char* tokenizer, int tap, sd_te_session** out) {
    if (out) {
        *out = nullptr;
    }
    return call(SD_TE_LOAD_FAILED, [&] {
        if (!out || !model || !*model || tap < 0) {
            return error(SD_TE_INVALID, "TE model and a nonnegative tap are required");
        }
        setup_logging();
        auto session = std::make_unique<sd_te_session>(tokenizer ? tokenizer : "", tap);
        if (!session->catalog.init_from_file_and_convert_name(model, prefix, version) ||
            (mmproj && *mmproj && !session->catalog.init_from_file(mmproj, "text_encoders.llm.visual."))) {
            return failure(SD_TE_LOAD_FAILED, "could not read the TE catalog");
        }
        bool vision = true;
        const auto config = LLM::LLMConfig::detect_from_weights(session->catalog.get_tensor_storage_map(),
                                                               "text_encoders.llm", LLM::LLMArch::QWEN3_VL, vision);
        if (!vision || config.vision.deepstack_visual_indexes.size() != 3 ||
            config.hidden_size != 2560 || config.num_layers != 36 || tap >= config.num_layers) {
            return error(SD_TE_INVALID, "expected a Qwen3-VL-4B vision catalog and a valid decoder tap");
        }
        // Validate actual shapes and names with a CPU skeleton; allocate no model weights.
        Weights metadata(sd_backend_cpu_init());
        if (!metadata.backend || !metadata.configure(session->catalog, session->tokenizer, tap)) {
            return failure(SD_TE_LOAD_FAILED, "could not register TE tensor metadata");
        }
        *out = session.release();
        return SD_TE_OK;
    });
}

sd_te_status sd_te_set_cuda(sd_te_session* session, int resident) {
    return call(SD_TE_LOAD_FAILED, [&] {
        if (!session || (resident != 0 && resident != 1)) {
            return error(SD_TE_INVALID, "invalid TE residency request");
        }
        if (!resident) {
            session->weights.reset();
            return SD_TE_OK;
        }
        if (session->weights) {
            return SD_TE_OK;
        }
        if (!session->catalog.validate_sources()) {
            return failure(SD_TE_LOAD_FAILED, "TE source changed after disk2ram");
        }
        auto weights = std::make_unique<Weights>(ggml_backend_cuda_init(0));
        if (!weights->backend || !weights->configure(session->catalog, session->tokenizer, session->tap)) {
            return failure(SD_TE_LOAD_FAILED, "could not configure the CUDA text encoder");
        }
        DeviceMemoryRequest request;
        request.compute_backend = weights->backend.get();
        const auto capacity = weights->manager->inspect_compute_backend_capacity(request, weights->params);
        if (!capacity.fits()) {
            return failure(SD_TE_OUT_OF_MEMORY, "not enough CUDA memory for TE weights");
        }
        if (!weights->manager->load_all_params_eagerly()) {
            return failure(SD_TE_LOAD_FAILED, "could not load TE weights onto CUDA");
        }
        if (weights->cuda_bytes() == 0) {
            return error(SD_TE_LOAD_FAILED, "text encoder has no CUDA weight buffers");
        }
        session->weights = std::move(weights);
        ++session->allocation_id;
        return SD_TE_OK;
    });
}

sd_te_status sd_te_inspect(sd_te_session* session, size_t* cuda_bytes, uint64_t* allocation_id) {
    return call(SD_TE_LOAD_FAILED, [&] {
        if (!session || !cuda_bytes || !allocation_id) {
            return error(SD_TE_INVALID, "invalid TE inspection request");
        }
        *cuda_bytes    = session->weights ? session->weights->cuda_bytes() : 0;
        *allocation_id = session->weights ? session->allocation_id : 0;
        return SD_TE_OK;
    });
}

sd_te_status sd_te_encode(sd_te_session* session, const char* prompt, const sd_te_image* images,
                          size_t n_images, int threads, sd_te_result** out) {
    if (out) {
        *out = nullptr;
    }
    return call(SD_TE_ENCODE_FAILED, [&] {
        if (!session || !prompt || !*prompt || !out || n_images > 9 || (n_images && !images) || threads <= 0) {
            return error(SD_TE_INVALID, "invalid TE prompt, reference images, or thread count");
        }
        if (!session->weights) {
            return error(SD_TE_NOT_RESIDENT, "TE is not resident on CUDA");
        }
        std::vector<sd::Tensor<float>> references;
        references.reserve(n_images);
        for (size_t i = 0; i < n_images; ++i) {
            const auto& image = images[i];
            if (!image.rgb || !image.width || !image.height || SIZE_MAX / 3 / image.width < image.height) {
                return error(SD_TE_INVALID, "invalid RGB reference image");
            }
            references.push_back(to_tensor(image));
        }
        ConditionerParams params;
        params.text       = prompt;
        params.ref_images = &references;
        auto& runner = *session->weights->embedder;
        struct EndRun {
            LLM::LLMRunner& llm;
            ~EndRun() { llm.runner_end(); }
        } end{*runner.llm};
        auto condition = runner.get_learned_condition(threads, params);
        const auto& hidden = condition.c_crossattn;
        if (hidden.empty() || hidden.dim() != 2 || hidden.shape()[1] != condition.c_token_types.numel() ||
            !std::all_of(hidden.values().begin(), hidden.values().end(), [](float v) { return std::isfinite(v); })) {
            return failure(SD_TE_ENCODE_FAILED, "TE output is missing or nonfinite");
        }
        *out = new ResultStorage(std::move(condition), runner.raw_tokenize_s);
        return SD_TE_OK;
    });
}

void sd_te_free_result(sd_te_result* result) {
    delete static_cast<ResultStorage*>(result);
}

void sd_te_close(sd_te_session* session) {
    delete session;
}
