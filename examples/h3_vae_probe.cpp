// Standalone SM75 probe for the native H3 video VAE; no DiT or TE is loaded.
// Usage: h3-light-vae-probe WEIGHTS (smoke|portrait) OUTPUT.rgb
// H3_VAE_PROBE_GRAPH enables operator counts, but changes scheduler synchronization.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

#include "ggml-cuda.h"
#include "core/ggml_extensions.h"
#include "model/vae/minimax_h3_vae.hpp"
#include "pipeline/diffusion_engine.h"

struct GraphCounts {
    size_t flash = 0;
    size_t convrot_linear = 0;
    size_t convrot_activate = 0;
};

static bool count_node(ggml_tensor* t, bool ask, void* data) {
    if (!ask) return true;
    auto& count = *static_cast<GraphCounts*>(data);
    if (t->op == GGML_OP_FLASH_ATTN_EXT) ++count.flash;
    SDI8Operation operation{};
    if (sd_ggml_i8_describe(t, &operation) && operation.group_size > 0) ++count.convrot_linear;
    int group;
    if (sd_ggml_convrot_describe(t, &group)) ++count.convrot_activate;
    return false;
}

static bool decode(StableDiffusionGGML& sd, const char* label, int width, int height,
                   int latent_frames, int expected_frames, bool flash, const char* rgb_path = nullptr) {
    auto& runner = *sd.first_stage_model;
    runner.set_flash_attention_enabled(flash);
    sd::Tensor<float> latent({width, height, latent_frames, 24, 1});
    std::mt19937 rng(0x4A565145);
    std::normal_distribution<float> normal;
    for (int c = 0; c < 24; ++c) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float motion = normal(rng);
                for (int t = 0; t < latent_frames; ++t) {
                    motion = 0.85f * motion + 0.52678f * normal(rng);
                    latent.index(x, y, t, c, 0) = 0.65f * motion;
                }
            }
        }
    }
    GraphCounts graph;
    const bool trace_graph = std::getenv("H3_VAE_PROBE_GRAPH") != nullptr;
    if (trace_graph) sd_set_backend_eval_callback(count_node, &graph);
    const auto start = ggml_time_ms();
    auto result = sd.decode_first_stage(latent, true);
    const auto elapsed = ggml_time_ms() - start;
    if (trace_graph) sd_set_backend_eval_callback(nullptr, nullptr);
    if (result.empty() || result.shape() != std::vector<int64_t>{width * 16, height * 16, expected_frames, 3, 1}) {
        fprintf(stderr, "CASE %s bad shape (status=%d):", label, int(runner.last_compute_status()));
        for (auto d : result.shape()) fprintf(stderr, " %lld", static_cast<long long>(d));
        fputc('\n', stderr);
        return false;
    }
    double sum = 0, sum2 = 0;
    float low = std::numeric_limits<float>::infinity(), high = -low;
    for (float p : result.values()) {
        if (!std::isfinite(p)) return false;
        low = std::min(low, p);
        high = std::max(high, p);
        sum += p;
        sum2 += static_cast<double>(p) * p;
    }
    const double mean = sum / result.numel();
    const double deviation = std::sqrt(std::max(0., sum2 / result.numel() - mean * mean));
    std::vector<uint64_t> hashes;
    std::ofstream rgb;
    if (rgb_path) rgb.open(rgb_path, std::ios::binary);
    for (int t = 0; t < expected_frames; ++t) {
        auto image = tensor_to_sd_image(result, t);
        std::unique_ptr<uint8_t, decltype(&std::free)> data(image.data, std::free);
        if (!data || image.width != width * 16 || image.height != height * 16 || image.channel != 3) return false;
        auto count = static_cast<size_t>(image.width) * image.height * image.channel;
        if (rgb_path) rgb.write(reinterpret_cast<const char*>(data.get()), count);
        uint64_t hash = 14695981039346656037ULL;
        for (size_t i = 0; i < count; ++i) hash = (hash ^ data.get()[i]) * 1099511628211ULL;
        hashes.push_back(hash);
    }
    if (rgb_path) {
        rgb.close();
        if (!rgb) return false;
    }
    std::sort(hashes.begin(), hashes.end());
    const auto distinct = std::unique(hashes.begin(), hashes.end()) - hashes.begin();
    printf("CASE %s flash_requested=%d rgb=%dx%dx%d elapsed_ms=%lld range=[%.6f,%.6f] mean=%.6f std=%.6f distinct=%td graph_flash=%zu graph_convrot_linear=%zu graph_convrot_activate=%zu\n",
           label, flash, width * 16, height * 16, expected_frames, static_cast<long long>(elapsed), low, high, mean, deviation,
           distinct, graph.flash, graph.convrot_linear, graph.convrot_activate);
    return deviation > 0.001 && distinct == expected_frames;
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    sd_set_log_callback([](sd_log_level_t, const char* text, void*) { fputs(text, stderr); }, nullptr);
    ggml_log_set(sd_ggml_log_callback, nullptr);
    try {
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cuda(ggml_backend_cuda_init(0), ggml_backend_free);
        if (!cuda) throw std::runtime_error("CUDA backend unavailable");
        StableDiffusionGGML engine;
        engine.version = VERSION_MINIMAX_H3;
        engine.n_threads = 4;
        // Release registered parameters before destroying their descriptors.
        auto manager = std::make_shared<ModelManager>();
        manager->set_n_threads(4);
        ModelLoader loader;
        if (!loader.init_from_file_and_convert_name(argv[1], "vae.", engine.version)) return 3;
        const auto& tensors = loader.get_tensor_storage_map();
        auto vae = std::make_shared<MiniMaxH3VAE::MiniMaxH3VideoVAERunner>(cuda.get(), tensors, "first_stage_model", manager);
        engine.first_stage_model = vae;
        std::map<std::string, ggml_tensor*> params;
        vae->get_param_tensors(params);
        size_t catalog_convrot = 0;
        for (const auto& item : tensors) if (item.second.int8_convrot) ++catalog_convrot;
        printf("MODEL backend=%s layers=%d temporal_patch=%d hidden=%d catalog=%zu registered=%zu convrot=%zu\n", ggml_backend_name(cuda.get()),
               vae->config.num_layers, vae->config.patch_size_t, vae->config.hidden_size, tensors.size(), params.size(), catalog_convrot);
        if (vae->config.num_layers != 26 || vae->config.patch_size_t != 4 || catalog_convrot == 0) return 3;
        if (!manager->set_loader(std::move(loader)) ||
            !manager->register_param_tensors(ModelComponent::VAE, std::move(params), ModelManager::ResidencyMode::ParamBackend,
                                            cuda.get(), cuda.get()) ||
            !manager->validate_registered_tensors()) return 4;
        const std::string mode = argv[2];
        if (mode == "smoke") {
            if (!decode(engine, "single", 6, 5, 1, 1, true)) return 5;
            if (!decode(engine, "overlap-fallback", 20, 18, 12, 39, false)) return 5;
            if (!decode(engine, "overlap-flash", 20, 18, 12, 39, true, argv[3])) return 5;
        } else if (mode == "portrait") {
            if (!decode(engine, "portrait-flash", 40, 60, 7, 22, true, argv[3])) return 5;
        } else {
            return 2;
        }
        vae->runner_end();
    } catch (const std::exception& ex) {
        fprintf(stderr, "probe failed: %s\n", ex.what());
        return 6;
    }
    return 0;
}
