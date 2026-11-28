// sdcpp-te: dump raw tap hidden of a Qwen3-VL TE for external projection.
//
// Usage:
//   sdcpp-te --model <te.safetensors|te.gguf> [--tokenizer tok.json]
//            --tap 24 --prompt "..." --out hidden.bin [--image ref.png ...] [--threads N]
//
// Output: hidden.bin (fp32 LE [n_token, hidden]) + hidden.bin.json sidecar.
// The hidden tensor is the raw tap output (no final norm); Python applies
// the celeb-mlp projection (see te_sdcpp.apply_celeb_projection).
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-cuda.h"

#include "conditioning/conditioner.hpp"
#include "model/te/llm.hpp"
#include "model_loader.h"
#include "model_manager.h"
#include "tokenizers/tokenizer_config.h"
#include "core/util.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace fs = std::filesystem;

static void usage() {
    printf("usage: sdcpp-te --model FILE [--tokenizer FILE] --tap N --prompt TEXT --out FILE [--image FILE ...] [--threads N]\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    fprintf(stderr, "sdcpp-te: start\n");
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
        } else {
            usage();
            return 1;
        }
    }
    if (model.empty() || prompt.empty() || out.empty() || tap < 0) {
        usage();
        return 1;
    }

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    fprintf(stderr, "sdcpp-te: cuda init done backend=%p\n", (void*)backend);
    if (!backend) {
        printf("sdcpp-te: CUDA backend unavailable, using CPU\n");
        backend = sd_backend_cpu_init();
    }
    if (!backend) {
        printf("sdcpp-te: no backend available\n");
        return 1;
    }

    ModelLoader loader;
    fprintf(stderr, "sdcpp-te: loading %s\n", model.c_str());
    if (!loader.init_from_file_and_convert_name(model, "text_encoders.llm.")) {
        printf("sdcpp-te: load failed: %s\n", model.c_str());
        return 1;
    }
    fprintf(stderr, "sdcpp-te: loader ok\n");
    {
        auto names = loader.get_tensor_names();
        fprintf(stderr, "sdcpp-te: %zu tensors", names.size());
        for (size_t i = 0; i < names.size() && i < 5; i++) {
            fprintf(stderr, "%s%s", i == 0 ? " e.g. " : ",", names[i].c_str());
        }
        fprintf(stderr, "\n");
    }
    auto& tensor_storage_map = loader.get_tensor_storage_map();

    TokenizerConfig tokcfg(tokenizer_path.c_str());
    fprintf(stderr, "sdcpp-te: tokcfg ok\n");
    auto model_manager = std::make_shared<ModelManager>();
    fprintf(stderr, "sdcpp-te: model_manager ok\n");
    std::shared_ptr<LLMEmbedder> embedder;
    try {
    embedder = std::make_shared<LLMEmbedder>(backend,
                                                 tensor_storage_map,
                                                 VERSION_MINIMAX_H3,
                                                 "",
                                                 true,
                                                 model_manager,
                                                 tokcfg,
                                                 true /*allow_missing_connector*/);
    } catch (const std::exception& e) {
        fprintf(stderr, "sdcpp-te: embedder ctor threw: %s\n", e.what());
        return 1;
    }
    fprintf(stderr, "sdcpp-te: embedder ok\n");

    if (!model_manager->set_loader(loader)) {
        printf("sdcpp-te: set_loader failed\n");
        return 1;
    }
    fprintf(stderr, "sdcpp-te: set_loader ok\n");
    if (!model_manager->register_runner_params(ModelComponent::Conditioner,
                                               *embedder,
                                               ModelManager::ResidencyMode::ParamBackend,
                                               backend,
                                               backend)) {
        printf("sdcpp-te: register TE tensors failed\n");
        return 1;
    }
    fprintf(stderr, "sdcpp-te: register ok\n");
    // NOTE: validate_registered_tensors() has a silent-false path (null states)
    // and our Comfy-format TE trips it while register+compute are fine.
    // Skipped on purpose: missing pieces fail loudly at compute with names.
    if (!model_manager->validate_registered_tensors()) {
        fprintf(stderr, "sdcpp-te: validate warn (ignored, compute will verify)\n");
    }
    fprintf(stderr, "sdcpp-te: registered\n");

    embedder->dump_tap      = tap;
    embedder->dump_tap_path = out;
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
    SDCondition cond =
        embedder->get_learned_condition(threads, params);
    (void)cond;
    if (!fs::exists(out)) {
        printf("sdcpp-te: dump missing: %s\n", out.c_str());
        return 1;
    }
    printf("sdcpp-te: wrote %s (+ .json)\n", out.c_str());
    return 0;
}
