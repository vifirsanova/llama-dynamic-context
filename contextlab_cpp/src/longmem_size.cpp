#include "contextlab/longmem.hpp"
#include "longmem_internal.hpp"
namespace ctxlab {
namespace {
// Vocabulary/chat-template inspection ONLY. Deliberately never creates a llama_context,
// calls llama_decode/embed, or instantiates Runtime; CPU tokenization is allowed.
struct Vocabulary {
    llama_model* model = nullptr;
    const llama_vocab* vocab = nullptr;
    explicit Vocabulary(const fs::path& path) {
        llama_log_set(
            [](ggml_log_level level, const char* text, void*) {
                if (level >= GGML_LOG_LEVEL_WARN)
                    std::cerr << text;
            },
            nullptr);
        llama_backend_init();
        auto params = llama_model_default_params();
        params.vocab_only = true;
        params.n_gpu_layers = 0;
        model = llama_model_load_from_file(path.c_str(), params);
        if (!model)
            throw ConfigError("Cannot load pinned vocabulary");
        vocab = llama_model_get_vocab(model);
    }
    ~Vocabulary() {
        if (model)
            llama_model_free(model);
    }
    size_t count(const std::vector<Message>& messages) {
        if (stop_requested.load())
            throw Stop("Signal during vocabulary-only sizing");
        std::vector<llama_chat_message> chat;
        size_t size = 256;
        for (const auto& m : messages) {
            chat.push_back({m.role.c_str(), m.content.c_str()});
            size += m.content.size() * 2 + 100;
        }
        auto tpl = llama_model_chat_template(model, nullptr);
        if (!tpl)
            throw ConfigError("Missing Qwen chat template");
        std::vector<char> text(size);
        int n = llama_chat_apply_template(tpl, chat.data(), chat.size(), true, text.data(),
                                          int(text.size()));
        if (n < 0)
            throw ConfigError("Unsupported template");
        if (n > int(text.size())) {
            text.resize(n);
            n = llama_chat_apply_template(tpl, chat.data(), chat.size(), true, text.data(),
                                          int(text.size()));
        }
        if (n < 0 || n > int(text.size()))
            throw ConfigError("Template overflow");
        int need = llama_tokenize(vocab, text.data(), n, nullptr, 0, true, true);
        if (need > 0)
            throw ConfigError("Unexpected tokenize sizing result");
        return size_t(-need);
    }
};
json distribution(std::vector<size_t> x) {
    if (x.empty())
        return nullptr;
    std::sort(x.begin(), x.end());
    return {{"n", x.size()},
            {"min", x.front()},
            {"p50", x[(x.size() - 1) / 2]},
            {"p90", x[(x.size() - 1) * 9 / 10]},
            {"max", x.back()},
            {"sum", std::accumulate(x.begin(), x.end(), uint64_t(0))}};
}
} // namespace
void longmem_measure(const json& c, const fs::path& directory) {
    using namespace longmem_detail;
    check_longmem_config(c);
    auto out = fs::absolute(directory);
    FileLock lock(out / ".sizing.lock");
    auto fp = sha256(json::array({LONGMEM_RECIPE, "VOCABULARY_ONLY_SIZING_V1", c,
                                  file_sha256(fs::path(CTXLAB_SOURCE_DIR) / "src/longmem_data.cpp"),
                                  file_sha256(fs::path(CTXLAB_SOURCE_DIR) / "src/longmem_core.cpp"),
                                  file_sha256(fs::path(CTXLAB_SOURCE_DIR) / "src/longmem_size.cpp"),
                                  file_sha256(fs::path(CTXLAB_SOURCE_DIR) / "src/longmem.cpp")})
                         .dump());
    if (fs::exists(out / "manifest.json"))
        throw ConfigError("Sizing refuses a scientific inference output directory");
    if (fs::exists(out / "sizing_identity.json") &&
        read_json(out / "sizing_identity.json").at("fingerprint") != fp)
        throw ConfigError("Sizing config changed; use a fresh sizing directory");
    atomic_json(out / "sizing_identity.json",
                {{"recipe", LONGMEM_RECIPE},
                 {"fingerprint", fp},
                 {"config", c},
                 {"neural_inference", false},
                 {"CPU_scope", "vocabulary/template/tokenization + deterministic accounting"}});
    longmem_prepare(c, out, fp);
    download_verified(c.at("model").at("url"), expand_path(c.at("model").at("path")),
                      c.at("model").at("sha256"));
    Vocabulary vocab(expand_path(c.at("model").at("path")));
    auto frozen = suite(out, fp);
    std::map<std::string, size_t> unique;
    std::set<std::string> short_keys;
    std::map<std::string, std::vector<std::pair<std::string, size_t>>> source_cache;
    uint64_t occurrences = 0, short_occurrences = 0, source_turns = 0, short_turns = 0,
             source_bytes = 0;
    size_t fit = 0, test_fit = 0, index = 0;
    std::vector<size_t> full, oracle;
    json per_case = json::array();
    for (const auto& meta : frozen.at("cases")) {
        auto q = item(out, fp, meta);
        std::set<std::string> short_ids;
        for (const auto& s : q.at("oracle_source_ids"))
            short_ids.insert(s.get<std::string>());
        source_turns += q.at("sources").size();
        short_turns += short_ids.size();
        source_bytes += q.at("source_bytes").get<uint64_t>();
        for (const auto& s : q.at("sources")) {
            bool isshort = short_ids.count(s.at("id"));
            auto text_key = sha256(json::array({s.at("role"), s.at("content")}).dump());
            auto it = source_cache.find(text_key);
            if (it == source_cache.end()) {
                std::vector<std::pair<std::string, size_t>> parts;
                for (const auto& part :
                     longmem_token_chunks(s, c, [&](const auto& m) { return vocab.count(m); })) {
                    auto key = raw_key(c, s.at("role"), part.at("text"));
                    size_t n = part.at("prompt_tokens");
                    unique[key] = n;
                    parts.emplace_back(key, n);
                }
                it = source_cache.emplace(text_key, std::move(parts)).first;
            }
            occurrences += it->second.size();
            if (isshort) {
                short_occurrences += it->second.size();
                for (const auto& [key, _] : it->second)
                    short_keys.insert(key);
            }
        }
        auto a = vocab.count(answer_messages(q, sources_for(q, "long").get<std::vector<json>>(), {}));
        auto b = vocab.count(
            answer_messages(q, sources_for(q, "oracle_short").get<std::vector<json>>(), {}));
        full.push_back(a);
        oracle.push_back(b);
        bool ok = b <= c.at("evaluation").at("prompt_budget").get<size_t>();
        fit += ok;
        test_fit += ok && meta.at("split") == "test";
        per_case.push_back({{"id", q.at("id")},
                            {"type", q.at("type")},
                            {"group", meta.at("group")},
                            {"split", meta.at("split")},
                            {"long_prompt_tokens", a},
                            {"oracle_short_prompt_tokens", b},
                            {"oracle_short_fits", ok}});
        ++index;
        if (index % 10 == 0 || index == frozen.at("selected_cases"))
            std::cout << "Vocabulary-only sizing: " << index << '/' << frozen.at("selected_cases")
                      << " cases, " << unique.size() << " unique extractor inputs\n"
                      << std::flush;
    }
    uint64_t unique_prompt = 0, short_prompt = 0;
    for (const auto& [_, n] : unique)
        unique_prompt += n;
    for (const auto& k : short_keys)
        short_prompt += unique.at(k);
    json report = {
        {"recipe", LONGMEM_RECIPE},
        {"fingerprint", fp},
        {"neural_inference", false},
        {"training", false},
        {"hardware_speed_estimate", nullptr},
        {"Qwen_tokenizer_model_sha256", c.at("model").at("sha256")},
        {"llama_commit", LLAMA_COMMIT},
        {"dataset", c.at("dataset")},
        {"selected_cases", frozen.at("selected_cases")},
        {"groups", frozen.at("groups")},
        {"dev_cases", frozen.at("dev_cases")},
        {"test_cases", frozen.at("test_cases")},
        {"answer_rows", 4 * frozen.at("selected_cases").get<size_t>()},
        {"source_turn_occurrences", source_turns},
        {"oracle_turn_occurrences", short_turns},
        {"source_bytes", source_bytes},
        {"unique_role_text_turns", source_cache.size()},
        {"chunk_occurrences", occurrences},
        {"oracle_chunk_occurrences", short_occurrences},
        {"unique_extractor_generations", unique.size()},
        {"unique_oracle_extractor_inputs", short_keys.size()},
        {"unique_extraction_prompt_tokens", unique_prompt},
        {"unique_oracle_extraction_prompt_tokens", short_prompt},
        {"max_possible_extraction_output_tokens",
         uint64_t(unique.size()) * c.at("extraction").at("max_new_tokens").get<uint64_t>()},
        {"full_S_Qwen_prompt_tokens", distribution(full)},
        {"oracle_Qwen_prompt_tokens", distribution(oracle)},
        {"oracle_short_fit_cases", fit},
        {"oracle_short_fit_test_cases", test_fit},
        {"prompt_ceiling", c.at("evaluation").at("prompt_budget")},
        {"per_case", per_case},
        {"note", "Counts use the exact runtime source chunker, extractor prompts and Qwen tokenizer. "
                 "No model forward pass. Generation limit is a bound, not expected output length. "
                 "Measure a CUDA pilot before extrapolating wall time; eight hours is per-invocation "
                 "compute budget, NOT a completion guarantee."}};
    atomic_json(out / "workload.json", report);
    std::ostringstream md;
    md << "# LongMemEval — размер работы, без нейронного инференса\n\n"
       << frozen.at("selected_cases") << " QA, " << frozen.at("groups") << " evidence-session groups; "
       << 4 * frozen.at("selected_cases").get<size_t>()
       << " answer rows.\n\n- Source turns: " << source_turns << "; oracle turns: " << short_turns
       << ".\n- Unique extractor generations after exact role/text/chunk deduplication: **"
       << unique.size() << "**.\n- Unique extractor prompt tokens: **" << unique_prompt
       << "**.\n- Output upper bound: "
       << uint64_t(unique.size()) * c.at("extraction").at("max_new_tokens").get<uint64_t>()
       << " tokens (not an expectation).\n- Oracle-short fits shared ceiling: " << fit << " / "
       << frozen.at("selected_cases") << "; held-out test fit: " << test_fit
       << ".\n\nNo GPU/CPU model forward or training; CPU tokenization only. Native 32768-token Qwen "
          "cannot consume typical full S histories; baseline truncation is explicit. Run a CUDA pilot, "
          "then decide how many eight-hour resumed windows to allocate. `workload.json` holds "
          "per-question counts and token distributions.\n";
    atomic_text(out / "WORKLOAD_RU.md", md.str());
    std::cout << md.str();
}
} // namespace ctxlab
