#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

struct Options {
    std::string model_path;
    std::string prompt;
    fs::path batch_input;
    fs::path output_prefix;
    std::vector<uint32_t> requested_layers;
    bool prompt_provided = false;
    bool sae_module_outputs = false;
    int32_t gpu_layers = 0;
    int32_t threads = std::max(1u, std::thread::hardware_concurrency());
};

struct PromptSpec {
    std::string id;
    std::string prompt;
    std::vector<llama_token> tokens;
};

struct LayerSpec {
    uint32_t requested_layer;
    uint32_t llama_layer_input;
    fs::path output_path;
    fs::path temporary_path;
    std::vector<float> batch_means;
};

[[noreturn]] static void fail(const std::string & message) {
    throw std::runtime_error(message);
}

static void print_usage(const char * program) {
    std::cerr
        << "Usage:\n  " << program
        << " --model MODEL.gguf (--prompt TEXT | --batch-input PROMPTS.json) --output-prefix PATH\n"
        << "    (--layer-inputs N[,N...] | --sae-module-output-layers N[,N...])\n"
        << "    [--threads N] [--gpu-layers N]\n\n"
        << "Batch input is a JSON array of objects with string id and prompt fields.\n"
        << "Batch arrays contain one row per prompt: the float32 mean over token rows 1..N-1.\n\n"
        << "Layer semantics:\n"
        << "  --layer-inputs N captures the residual entering zero-based llama block N.\n"
        << "  --sae-module-output-layers N captures the residual leaving zero-based module N\n"
        << "  by reading llama layer input N+1. For the layer-21 SAE, this reads input 22.\n";
}

static int32_t parse_i32(const std::string & value, const std::string & option) {
    size_t parsed = 0;
    long long result;
    try {
        result = std::stoll(value, &parsed);
    } catch (...) {
        fail("invalid integer for " + option + ": " + value);
    }
    if (parsed != value.size() || result < std::numeric_limits<int32_t>::min() ||
        result > std::numeric_limits<int32_t>::max()) {
        fail("invalid integer for " + option + ": " + value);
    }
    return static_cast<int32_t>(result);
}

static std::vector<uint32_t> parse_layers(const std::string & value) {
    std::vector<uint32_t> layers;
    std::istringstream input(value);
    std::string item;
    while (std::getline(input, item, ',')) {
        if (item.empty()) {
            fail("layer list contains an empty item: " + value);
        }
        const int32_t layer = parse_i32(item, "layer list");
        if (layer < 0) {
            fail("layers must be non-negative: " + item);
        }
        layers.push_back(static_cast<uint32_t>(layer));
    }
    if (layers.empty()) {
        fail("at least one layer is required");
    }
    std::sort(layers.begin(), layers.end());
    if (std::adjacent_find(layers.begin(), layers.end()) != layers.end()) {
        fail("layer list contains duplicates");
    }
    return layers;
}

static Options parse_options(int argc, char ** argv) {
    Options options;
    bool have_layer_mode = false;

    auto next_value = [&](int & i, const std::string & option) -> std::string {
        if (++i >= argc) {
            fail("missing value for " + option);
        }
        return argv[i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--help" || option == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (option == "--model" || option == "-m") {
            options.model_path = next_value(i, option);
        } else if (option == "--prompt" || option == "-p") {
            if (options.prompt_provided) {
                fail("--prompt may only be specified once");
            }
            options.prompt = next_value(i, option);
            options.prompt_provided = true;
        } else if (option == "--batch-input") {
            if (!options.batch_input.empty()) {
                fail("--batch-input may only be specified once");
            }
            options.batch_input = next_value(i, option);
        } else if (option == "--output-prefix" || option == "-o") {
            options.output_prefix = next_value(i, option);
        } else if (option == "--layer-inputs" || option == "--sae-module-output-layers") {
            if (have_layer_mode) {
                fail("specify exactly one layer mode");
            }
            options.sae_module_outputs = option == "--sae-module-output-layers";
            options.requested_layers = parse_layers(next_value(i, option));
            have_layer_mode = true;
        } else if (option == "--threads") {
            options.threads = parse_i32(next_value(i, option), option);
            if (options.threads <= 0) {
                fail("--threads must be positive");
            }
        } else if (option == "--gpu-layers" || option == "-ngl") {
            options.gpu_layers = parse_i32(next_value(i, option), option);
            if (options.gpu_layers < 0) {
                fail("--gpu-layers must be non-negative");
            }
        } else {
            fail("unknown option: " + option);
        }
    }

    if (options.model_path.empty() || options.output_prefix.empty() || !have_layer_mode) {
        fail("--model, --output-prefix, and exactly one layer mode are required");
    }
    if (options.prompt_provided == !options.batch_input.empty()) {
        fail("specify exactly one of --prompt and --batch-input");
    }
    return options;
}

static std::string json_escape(const std::string & value) {
    std::ostringstream output;
    for (const unsigned char c : value) {
        switch (c) {
            case '"': output << "\\\""; break;
            case '\\': output << "\\\\"; break;
            case '\b': output << "\\b"; break;
            case '\f': output << "\\f"; break;
            case '\n': output << "\\n"; break;
            case '\r': output << "\\r"; break;
            case '\t': output << "\\t"; break;
            default:
                if (c < 0x20) {
                    const char hex[] = "0123456789abcdef";
                    output << "\\u00" << hex[c >> 4] << hex[c & 0x0f];
                } else {
                    output << static_cast<char>(c);
                }
        }
    }
    return output.str();
}

static bool host_is_little_endian() {
    const uint16_t value = 1;
    return *reinterpret_cast<const uint8_t *>(&value) == 1;
}

static void write_npy(const fs::path & path, const float * data, size_t rows, size_t columns) {
    std::ostringstream dict;
    dict << "{'descr': '<f4', 'fortran_order': False, 'shape': (" << rows << ", " << columns << "), }";
    std::string header = dict.str();
    const size_t preamble_size = 10;
    const size_t padding = (16 - ((preamble_size + header.size() + 1) % 16)) % 16;
    header.append(padding, ' ');
    header.push_back('\n');
    if (header.size() > std::numeric_limits<uint16_t>::max()) {
        fail("NumPy header is too large");
    }

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        fail("cannot create " + path.string());
    }
    const char magic[] = {static_cast<char>(0x93), 'N', 'U', 'M', 'P', 'Y'};
    const char version[] = {1, 0};
    const uint16_t header_size = static_cast<uint16_t>(header.size());
    const char header_size_le[] = {
        static_cast<char>(header_size & 0xff),
        static_cast<char>((header_size >> 8) & 0xff),
    };
    output.write(magic, sizeof(magic));
    output.write(version, sizeof(version));
    output.write(header_size_le, sizeof(header_size_le));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));

    const size_t count = rows * columns;
    if (host_is_little_endian()) {
        output.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(float)));
    } else {
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits;
            std::memcpy(&bits, data + i, sizeof(bits));
            const char bytes[] = {
                static_cast<char>(bits & 0xff),
                static_cast<char>((bits >> 8) & 0xff),
                static_cast<char>((bits >> 16) & 0xff),
                static_cast<char>((bits >> 24) & 0xff),
            };
            output.write(bytes, sizeof(bytes));
        }
    }
    output.close();
    if (!output) {
        fail("failed while writing " + path.string());
    }
}

static void ensure_output_is_available(const fs::path & path) {
    if (fs::exists(path) || fs::exists(path.string() + ".tmp")) {
        fail("refusing to overwrite existing output: " + path.string());
    }
}

static std::vector<PromptSpec> load_prompts(const Options & options) {
    if (options.batch_input.empty()) {
        return {{"", options.prompt, {}}};
    }

    std::ifstream input(options.batch_input);
    if (!input) {
        fail("cannot open batch input: " + options.batch_input.string());
    }

    json document;
    try {
        input >> document;
    } catch (const json::exception & error) {
        fail("invalid batch JSON in " + options.batch_input.string() + ": " + error.what());
    }
    if (!document.is_array() || document.empty()) {
        fail("batch input must be a non-empty JSON array");
    }

    std::vector<PromptSpec> prompts;
    std::set<std::string> ids;
    prompts.reserve(document.size());
    for (size_t i = 0; i < document.size(); ++i) {
        const json & item = document[i];
        if (!item.is_object() || !item.contains("id") || !item["id"].is_string() ||
            !item.contains("prompt") || !item["prompt"].is_string()) {
            fail("batch item " + std::to_string(i) + " must be an object with string id and prompt fields");
        }
        const std::string id = item["id"].get<std::string>();
        const std::string prompt = item["prompt"].get<std::string>();
        if (id.empty()) {
            fail("batch item " + std::to_string(i) + " has an empty id");
        }
        if (!ids.insert(id).second) {
            fail("batch input contains duplicate id: " + id);
        }
        if (prompt.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            fail("prompt " + id + " is too large");
        }
        prompts.push_back({id, prompt, {}});
    }
    return prompts;
}

static void tokenize_prompt(const llama_vocab * vocab, PromptSpec & prompt) {
    const int32_t token_query = llama_tokenize(vocab, prompt.prompt.data(),
        static_cast<int32_t>(prompt.prompt.size()), nullptr, 0, true, true);
    if (token_query == std::numeric_limits<int32_t>::min()) {
        fail("token count overflow" + (prompt.id.empty() ? std::string() : " for prompt " + prompt.id));
    }
    const int32_t token_capacity = token_query < 0 ? -token_query : token_query;
    if (token_capacity <= 0) {
        fail("prompt produced no tokens" + (prompt.id.empty() ? std::string() : ": " + prompt.id));
    }
    prompt.tokens.resize(static_cast<size_t>(token_capacity));
    const int32_t n_tokens = llama_tokenize(vocab, prompt.prompt.data(),
        static_cast<int32_t>(prompt.prompt.size()), prompt.tokens.data(), token_capacity, true, true);
    if (n_tokens <= 0) {
        fail("failed to tokenize prompt" + (prompt.id.empty() ? std::string() : ": " + prompt.id));
    }
    prompt.tokens.resize(static_cast<size_t>(n_tokens));
}

static void fill_batch(llama_batch_ext * batch, const std::vector<llama_token> & tokens) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < static_cast<int32_t>(tokens.size()); ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(i)]);
        if (index < 0) {
            fail("failed to add token " + std::to_string(i) + " to batch");
        }
        const llama_pos position = i;
        if (!llama_batch_ext_set_pos(batch, index, &position)) {
            fail("failed to set token position " + std::to_string(i));
        }
    }
    if (!llama_batch_ext_set_output_logits(batch, static_cast<int32_t>(tokens.size()) - 1, true)) {
        fail("failed to request final-token logits");
    }
}

static void write_single_metadata(
    const fs::path & path,
    const Options & options,
    const PromptSpec & prompt,
    const std::vector<LayerSpec> & layers,
    llama_context * context,
    int32_t n_embd,
    int32_t n_layers) {
    std::ofstream metadata(path, std::ios::trunc);
    if (!metadata) {
        fail("cannot create " + path.string());
    }
    metadata << "{\n"
             << "  \"format_version\": 1,\n"
             << "  \"llama_version\": \"" << json_escape(llama_version()) << "\",\n"
             << "  \"model_path\": \"" << json_escape(options.model_path) << "\",\n"
             << "  \"model_file_size\": " << fs::file_size(options.model_path) << ",\n"
             << "  \"prompt\": \"" << json_escape(prompt.prompt) << "\",\n"
             << "  \"tokenization\": {\"add_special\": true, \"parse_special\": true},\n"
             << "  \"token_ids\": [";
    for (size_t i = 0; i < prompt.tokens.size(); ++i) {
        if (i != 0) metadata << ", ";
        metadata << prompt.tokens[i];
    }
    metadata << "],\n"
             << "  \"n_tokens\": " << prompt.tokens.size() << ",\n"
             << "  \"n_embd\": " << n_embd << ",\n"
             << "  \"model_n_layers\": " << n_layers << ",\n"
             << "  \"threads\": " << llama_n_threads_batch(context) << ",\n"
             << "  \"gpu_layers_requested\": " << options.gpu_layers << ",\n"
             << "  \"request_mode\": \""
             << (options.sae_module_outputs ? "sae_module_output" : "llama_layer_input") << "\",\n"
             << "  \"layer_semantics\": \"llama layer-input N is the residual entering zero-based block N; "
                "SAE module-output N is captured at llama layer-input N+1\",\n"
             << "  \"layers\": [\n";
    for (size_t i = 0; i < layers.size(); ++i) {
        const LayerSpec & layer = layers[i];
        metadata << "    {\"requested_layer\": " << layer.requested_layer
                 << ", \"llama_layer_input\": " << layer.llama_layer_input
                 << ", \"file\": \"" << json_escape(layer.output_path.filename().string())
                 << "\", \"dtype\": \"<f4\", \"shape\": [" << prompt.tokens.size() << ", " << n_embd
                 << "], \"order\": \"C\"}" << (i + 1 == layers.size() ? "\n" : ",\n");
    }
    metadata << "  ]\n}\n";
    metadata.close();
    if (!metadata) {
        fail("failed while writing " + path.string());
    }
}

static void write_batch_metadata(
    const fs::path & path,
    const Options & options,
    const std::vector<PromptSpec> & prompts,
    const std::vector<LayerSpec> & layers,
    llama_context * context,
    int32_t n_embd,
    int32_t n_layers) {
    std::ofstream metadata(path, std::ios::trunc);
    if (!metadata) {
        fail("cannot create " + path.string());
    }
    metadata << "{\n"
             << "  \"format_version\": 2,\n"
             << "  \"mode\": \"batch_mean\",\n"
             << "  \"llama_version\": \"" << json_escape(llama_version()) << "\",\n"
             << "  \"model_path\": \"" << json_escape(options.model_path) << "\",\n"
             << "  \"model_file_size\": " << fs::file_size(options.model_path) << ",\n"
             << "  \"batch_input\": \"" << json_escape(options.batch_input.string()) << "\",\n"
             << "  \"tokenization\": {\"add_special\": true, \"parse_special\": true},\n"
             << "  \"reduction\": {\"dtype\": \"float32\", \"skip_first_token\": true, "
                "\"operation\": \"mean over remaining token rows independently per prompt\"},\n"
             << "  \"n_prompts\": " << prompts.size() << ",\n"
             << "  \"n_embd\": " << n_embd << ",\n"
             << "  \"model_n_layers\": " << n_layers << ",\n"
             << "  \"threads\": " << llama_n_threads_batch(context) << ",\n"
             << "  \"gpu_layers_requested\": " << options.gpu_layers << ",\n"
             << "  \"request_mode\": \""
             << (options.sae_module_outputs ? "sae_module_output" : "llama_layer_input") << "\",\n"
             << "  \"layer_semantics\": \"llama layer-input N is the residual entering zero-based block N; "
                "SAE module-output N is captured at llama layer-input N+1\",\n"
             << "  \"prompts\": [\n";
    for (size_t i = 0; i < prompts.size(); ++i) {
        const PromptSpec & prompt = prompts[i];
        metadata << "    {\"id\": \"" << json_escape(prompt.id)
                 << "\", \"prompt\": \"" << json_escape(prompt.prompt)
                 << "\", \"n_tokens\": " << prompt.tokens.size()
                 << ", \"n_mean_tokens\": " << (prompt.tokens.size() - 1)
                 << ", \"token_ids\": [";
        for (size_t j = 0; j < prompt.tokens.size(); ++j) {
            if (j != 0) metadata << ", ";
            metadata << prompt.tokens[j];
        }
        metadata << "]}" << (i + 1 == prompts.size() ? "\n" : ",\n");
    }
    metadata << "  ],\n  \"layers\": [\n";
    for (size_t i = 0; i < layers.size(); ++i) {
        const LayerSpec & layer = layers[i];
        metadata << "    {\"requested_layer\": " << layer.requested_layer
                 << ", \"llama_layer_input\": " << layer.llama_layer_input
                 << ", \"file\": \"" << json_escape(layer.output_path.filename().string())
                 << "\", \"dtype\": \"<f4\", \"shape\": [" << prompts.size() << ", " << n_embd
                 << "], \"order\": \"C\", \"row_order\": \"prompts array order\"}"
                 << (i + 1 == layers.size() ? "\n" : ",\n");
    }
    metadata << "  ]\n}\n";
    metadata.close();
    if (!metadata) {
        fail("failed while writing " + path.string());
    }
}

int main(int argc, char ** argv) {
    std::vector<fs::path> temporary_paths;
    bool backend_initialized = false;

    try {
        const Options options = parse_options(argc, argv);
        std::vector<PromptSpec> prompts = load_prompts(options);
        const bool batch_mode = !options.batch_input.empty();
        if (!batch_mode && options.prompt.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            fail("prompt is too large");
        }

        llama_backend_init();
        backend_initialized = true;

        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = options.gpu_layers;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(options.model_path.c_str(), model_params), llama_model_free);
        if (!model) {
            fail("failed to load model: " + options.model_path);
        }

        const int32_t n_layers = llama_model_n_layer(model.get());
        const int32_t n_embd = llama_model_n_embd(model.get());
        if (n_layers <= 0 || n_embd <= 0) {
            fail("model reports invalid layer or embedding dimensions");
        }

        std::vector<LayerSpec> layers;
        for (const uint32_t requested : options.requested_layers) {
            const uint64_t mapped = static_cast<uint64_t>(requested) + (options.sae_module_outputs ? 1u : 0u);
            // Gemma4 assigns t_layer_inp only for actual transformer blocks. Avoid the generic n_layer head-input slot.
            if (mapped >= static_cast<uint64_t>(n_layers)) {
                fail("requested layer maps outside supported llama block inputs [0, " +
                     std::to_string(n_layers - 1) + "]");
            }
            const std::string suffix = options.sae_module_outputs
                ? ".sae-output-layer-" + std::to_string(requested) + ".llama-input-" + std::to_string(mapped) + ".npy"
                : ".llama-input-" + std::to_string(mapped) + ".npy";
            const fs::path output_path = options.output_prefix.string() + suffix;
            layers.push_back({requested, static_cast<uint32_t>(mapped), output_path, output_path.string() + ".tmp", {}});
        }

        const fs::path metadata_path = options.output_prefix.string() + ".json";
        const fs::path metadata_temporary_path = metadata_path.string() + ".tmp";
        ensure_output_is_available(metadata_path);
        for (const LayerSpec & layer : layers) {
            ensure_output_is_available(layer.output_path);
        }
        if (!options.output_prefix.parent_path().empty()) {
            fs::create_directories(options.output_prefix.parent_path());
        }

        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        size_t max_tokens = 0;
        for (PromptSpec & prompt : prompts) {
            tokenize_prompt(vocab, prompt);
            if (batch_mode && prompt.tokens.size() < 2) {
                fail("batch prompt has no content tokens after skipping its first token: " + prompt.id);
            }
            max_tokens = std::max(max_tokens, prompt.tokens.size());
        }
        if (max_tokens > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            fail("token count exceeds context capacity type");
        }

        llama_context_params context_params = llama_context_default_params();
        context_params.n_ctx = static_cast<uint32_t>(max_tokens);
        context_params.n_batch = static_cast<uint32_t>(max_tokens);
        context_params.n_ubatch = static_cast<uint32_t>(max_tokens);
        context_params.n_threads = options.threads;
        context_params.n_threads_batch = options.threads;
        context_params.no_perf = true;
        std::unique_ptr<llama_context, decltype(&llama_free)> context(
            llama_init_from_model(model.get(), context_params), llama_free);
        if (!context) {
            fail("failed to create llama context");
        }
        if (llama_n_batch(context.get()) < max_tokens || llama_n_ubatch(context.get()) < max_tokens) {
            fail("context cannot process the longest prompt in one batch");
        }

        for (LayerSpec & layer : layers) {
            llama_set_embeddings_layer_inp(context.get(), layer.llama_layer_input, true);
            if (batch_mode) {
                layer.batch_means.assign(prompts.size() * static_cast<size_t>(n_embd), 0.0f);
            }
        }

        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(context.get()), llama_batch_ext_free);
        if (!batch) {
            fail("failed to allocate input batch");
        }

        for (size_t prompt_index = 0; prompt_index < prompts.size(); ++prompt_index) {
            const PromptSpec & prompt = prompts[prompt_index];
            if (batch_mode) {
                llama_memory_clear(llama_get_memory(context.get()), true);
            }
            fill_batch(batch.get(), prompt.tokens);
            const int32_t process_result = llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (process_result != 0) {
                fail("llama_process failed with code " + std::to_string(process_result) +
                     (prompt.id.empty() ? std::string() : " for prompt " + prompt.id));
            }

            for (LayerSpec & layer : layers) {
                float * values = llama_get_embeddings_layer_inp(context.get(), layer.llama_layer_input);
                if (values == nullptr) {
                    fail("llama returned no data for layer input " + std::to_string(layer.llama_layer_input));
                }
                if (batch_mode) {
                    float * mean = layer.batch_means.data() + prompt_index * static_cast<size_t>(n_embd);
                    for (size_t token_index = 1; token_index < prompt.tokens.size(); ++token_index) {
                        const float * row = values + token_index * static_cast<size_t>(n_embd);
                        for (int32_t column = 0; column < n_embd; ++column) {
                            mean[column] += row[column];
                        }
                    }
                    const float divisor = static_cast<float>(prompt.tokens.size() - 1);
                    for (int32_t column = 0; column < n_embd; ++column) {
                        mean[column] /= divisor;
                    }
                } else {
                    temporary_paths.push_back(layer.temporary_path);
                    write_npy(layer.temporary_path, values, prompt.tokens.size(), static_cast<size_t>(n_embd));
                }
            }
        }

        if (batch_mode) {
            for (const LayerSpec & layer : layers) {
                temporary_paths.push_back(layer.temporary_path);
                write_npy(layer.temporary_path, layer.batch_means.data(), prompts.size(), static_cast<size_t>(n_embd));
            }
        }

        temporary_paths.push_back(metadata_temporary_path);
        if (batch_mode) {
            write_batch_metadata(metadata_temporary_path, options, prompts, layers, context.get(), n_embd, n_layers);
        } else {
            write_single_metadata(metadata_temporary_path, options, prompts.front(), layers, context.get(), n_embd, n_layers);
        }

        for (const LayerSpec & layer : layers) {
            fs::rename(layer.temporary_path, layer.output_path);
        }
        fs::rename(metadata_temporary_path, metadata_path);
        temporary_paths.clear();

        std::cout << "wrote " << metadata_path << " and " << layers.size() << " NumPy array(s):\n";
        for (const LayerSpec & layer : layers) {
            std::cout << "  " << layer.output_path << " ["
                      << (batch_mode ? prompts.size() : prompts.front().tokens.size())
                      << ", " << n_embd << "]\n";
        }

        context.reset();
        model.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        for (const fs::path & path : temporary_paths) {
            std::error_code ignored;
            fs::remove(path, ignored);
        }
        if (backend_initialized) {
            llama_backend_free();
        }
        std::cerr << "error: " << error.what() << "\n";
        if (argc <= 1) {
            print_usage(argv[0]);
        }
        return 1;
    }
}
