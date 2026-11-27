// sdcpp-te: dump raw tap hidden of a Qwen3-VL TE for external projection.
//
// Usage:
//   sdcpp-te --model <te.safetensors|te.gguf> [--tokenizer tok.json]
//            --tap 24 --prompt "..." --out hidden.bin [--threads N]
//
// Output: hidden.bin (fp32 LE [n_token, hidden]) + hidden.bin.json sidecar.
// The hidden tensor is the raw tap output (no final norm); Python applies
// the celeb-mlp projection (see te_sdcpp.apply_celeb_projection).
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include "ggml.h"
#include "ggml-cuda.h"

#include "conditioning/conditioner.hpp"
#include "model/te/llm.hpp"
#include "model_loader.h"
#include "model_manager.h"
#include "tokenizers/tokenizer_config.h"

namespace fs = std::filesystem;

static void usage() {
    printf("usage: sdcpp-te --model FILE [--tokenizer FILE] --tap N --prompt TEXT --out FILE [--threads N]\n");
}

int main(int argc, char** argv) {
    std::string model, tokenizer_path, prompt, out;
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
    if (!backend) {
        printf("sdcpp-te: CUDA backend unavailable, using CPU\n");
        backend = sd_backend_cpu_init();
    }
    if (!backend) {
        printf("sdcpp-te: no backend available\n");
        return 1;
    }

    ModelLoader loader;
    if (!loader.init_from_file_and_convert_name(model, "text_encoders.llm.")) {
        printf("sdcpp-te: load failed: %s\n", model.c_str());
        return 1;
    }
    auto& tensor_storage_map = loader.get_tensor_storage_map();

    TokenizerConfig tokcfg(tokenizer_path.c_str());
    auto model_manager = std::make_shared<ModelManager>();
    auto embedder      = std::make_shared<LLMEmbedder>(backend,
                                                 tensor_storage_map,
                                                 VERSION_MINIMAX_H3,
                                                 "",
                                                 true,
                                                 model_manager,
                                                 tokcfg,
                                                 true /*allow_missing_connector*/);

    if (!model_manager->set_loader(loader) ||
        !model_manager->register_runner_params(ModelComponent::Conditioner,
                                               *embedder,
                                               ModelManager::ResidencyMode::ParamBackend,
                                               backend,
                                               backend) ||
        !model_manager->validate_registered_tensors()) {
        printf("sdcpp-te: register TE tensors failed\n");
        return 1;
    }

    embedder->dump_tap      = tap;
    embedder->dump_tap_path = out;
    ConditionerParams params;
    params.text = prompt;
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
