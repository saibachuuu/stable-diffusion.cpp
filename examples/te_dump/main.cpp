// sdcpp-te: dump raw tap hidden of a Qwen3-VL TE for external projection.
//
// Usage:
//   sdcpp-te --model <te.safetensors|te.gguf> [--tokenizer tok.json]
//            --tap 24 --prompt "..." --out hidden.bin [--image ref.png]... [--threads N] [--verbose]
//
// Output: hidden.bin (fp32 LE [n_token, hidden]) + hidden.bin.json sidecar.
// Tap N is the input to zero-based decoder block N (no final norm). Python applies
// the celeb-mlp projection (see te_sdcpp.apply_celeb_projection).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "ggml.h"
#include "stable-diffusion.h"
#include "ggml-cuda.h"

#include "conditioning/conditioner.hpp"
#include "model/te/llm.hpp"
#include "model_loader.h"
#include "model_manager.h"
#include "tokenizers/tokenizer_config.h"
#include "core/util.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

static void usage() {
    printf("usage: sdcpp-te --model FILE [--tokenizer FILE] --tap N --prompt TEXT --out FILE [--image FILE]... [--threads N] [--verbose]\n");
}

int main(int argc, char** argv) {
    bool verbose = false;
    std::string model, tokenizer_path, prompt, out;
    std::vector<std::string> image_paths;
    int tap = 24, threads = 8;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](const char* k) -> std::string {
            if (i + 1 >= argc) {
                printf("missing value for %s\n", k);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") {
            model = need("--model");
        } else if (a == "--tokenizer") {
            tokenizer_path = need("--tokenizer");
        } else if (a == "--tap") {
            tap = std::stoi(need("--tap"));
        } else if (a == "--prompt") {
            prompt = need("--prompt");
        } else if (a == "--out") {
            out = need("--out");
        } else if (a == "--image") {
            image_paths.push_back(need("--image"));
        } else if (a == "--threads") {
            threads = std::stoi(need("--threads"));
        } else if (a == "--verbose") {
            verbose = true;
        } else {
            usage();
            return 1;
        }
    }
    if (model.empty() || prompt.empty() || out.empty() || tap < 0) {
        usage();
        return 1;
    }

    sd_set_log_callback([](sd_log_level_t level, const char* text, void* data) {
        if (level >= SD_LOG_INFO || *static_cast<bool*>(data)) {
            fputs(text, stderr);
        }
    }, &verbose);

    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> device(ggml_backend_cuda_init(0), ggml_backend_free);
    if (!device) {
        fprintf(stderr, "sdcpp-te: CUDA backend unavailable, using CPU\n");
        device.reset(sd_backend_cpu_init());
    }
    if (!device) {
        fprintf(stderr, "sdcpp-te: no backend available\n");
        return 1;
    }

    // A standalone TE has no DiT keys from which to infer the H3 naming rules.
    constexpr SDVersion version = VERSION_MINIMAX_H3;
    ModelLoader loader;
    if (!loader.init_from_file_and_convert_name(model, "text_encoders.llm.", version)) {
        return 1;
    }
    const auto& tensors = loader.get_tensor_storage_map();
    constexpr const char* vision_prefix = "text_encoders.llm.visual.";
    size_t vision_count = 0;
    for (const auto& [name, storage] : tensors) {
        if (starts_with(name, vision_prefix)) {
            ++vision_count;
        }
    }
    fprintf(stderr, "sdcpp-te: %s catalog: %zu tensors, %zu visual\n",
            sd_version_name(version), tensors.size(), vision_count);

    TokenizerConfig tokcfg(tokenizer_path.c_str());
    // The manager clears the tensor descriptors when releasing its buffers.
    // Destroy it before freeing the runner context that owns the descriptors.
    std::unique_ptr<LLMEmbedder> embedder;
    auto model_manager = std::make_shared<ModelManager>();
    auto backend = device.get();
    try {
        embedder = std::make_unique<LLMEmbedder>(backend, tensors, version, "", !image_paths.empty(),
                                                 model_manager, tokcfg, true /*allow_missing_connector*/);
    } catch (const std::exception& e) {
        fprintf(stderr, "sdcpp-te: %s\n", e.what());
        return 1;
    }
    const auto& config = embedder->llm->config;
    if (tap >= config.num_layers) {
        fprintf(stderr, "sdcpp-te: raw tap %d is outside the text blocks\n", tap);
        return 1;
    }
    if (!image_paths.empty()) {
        if (!embedder->supports_prompt_images()) {
            fprintf(stderr, "sdcpp-te: reference images require a compatible vision tower\n");
            return 1;
        }
        fprintf(stderr, "sdcpp-te: %d vision blocks; DeepStack tap indices:", config.vision.num_layers);
        for (int index : config.vision.deepstack_visual_indexes) {
            fprintf(stderr, " %d", index);
        }
        fputc('\n', stderr);
    }

    if (!model_manager->set_loader(std::move(loader))) {
        printf("sdcpp-te: set_loader failed\n");
        return 1;
    }
    if (!model_manager->register_runner_params(ModelComponent::Conditioner,
                                               *embedder,
                                               ModelManager::ResidencyMode::ParamBackend,
                                               backend,
                                               backend)) {
        printf("sdcpp-te: register TE tensors failed\n");
        return 1;
    }
    if (!model_manager->validate_registered_tensors()) {
        return 1;
    }

    embedder->raw_tap = tap;
    std::vector<sd::Tensor<float>> ref_images;
    ref_images.reserve(image_paths.size());
    for (const auto& image_path : image_paths) {
        int width = 0, height = 0, channels = 0;
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
            stbi_load(image_path.c_str(), &width, &height, &channels, 3), stbi_image_free);
        if (!pixels) {
            fprintf(stderr, "sdcpp-te: image load failed: %s (%s)\n",
                    image_path.c_str(), stbi_failure_reason());
            return 1;
        }
        ref_images.push_back(sd_image_to_tensor({static_cast<uint32_t>(width),
                                                 static_cast<uint32_t>(height), 3,
                                                 pixels.get()}));
    }

    ConditionerParams params;
    params.text = prompt;
    if (!ref_images.empty()) {
        params.ref_images = &ref_images;
    }
    auto cond = embedder->get_learned_condition(threads, params);
    embedder->llm->runner_end();
    const auto& hidden = cond.c_crossattn;
    if (hidden.empty() || !std::all_of(hidden.values().begin(), hidden.values().end(),
                                       [](float value) { return std::isfinite(value); })) {
        fprintf(stderr, "sdcpp-te: encoding produced no finite hidden tensor\n");
        return 1;
    }

    std::ofstream data(out, std::ios::binary);
    data.write(reinterpret_cast<const char*>(hidden.data()), hidden.numel() * sizeof(float));
    data.close();
    if (!data) {
        fprintf(stderr, "sdcpp-te: cannot write %s\n", out.c_str());
        return 1;
    }
    std::ofstream meta(out + ".json");
    meta << "{\"n_tokens\":" << hidden.shape()[1] << ",\"hidden\":" << hidden.shape()[0]
         << ",\"tap\":" << tap << ",\"arch\":\"qwen3vl\"}\n";
    meta.close();
    if (!meta) {
        fprintf(stderr, "sdcpp-te: cannot write %s.json\n", out.c_str());
        return 1;
    }
    printf("sdcpp-te: wrote %s (+ .json)\n", out.c_str());
    return 0;
}
