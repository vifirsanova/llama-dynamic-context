#pragma once
#include "contextlab/common.hpp"
namespace ctxlab {
inline constexpr const char* LONGMEM_RECIPE = "longmemeval-general-evidence-v1";
void check_longmem_config(const json&);
json longmem_plan(const json&);
json longmem_parse(const std::string&);
std::vector<Message> longmem_extractor_messages(const std::string& role, const std::string& chunk);
std::string longmem_normalize(const std::string&);
json longmem_score(const json& item, const std::string& answer);
// General copied evidence, not a semantic truth/entailment verifier. Historical versions retained.
struct LongMemory {
    json records = json::array();
    size_t rejected = 0, evicted = 0, capacity = 4096;
    std::set<std::string> seen, processed_sources;
    json retractions = json::array();
    explicit LongMemory(size_t cap = 4096) : capacity(cap) {}
    json ingest(const json& source, const json& proposals, size_t begin = 0,
                size_t end = std::string::npos);
    json save() const;
    static LongMemory load(const json&);
};
std::vector<json> longmem_chunks(const json& source, size_t bytes);
std::vector<json>
longmem_token_chunks(const json& source, const json& config,
                     const std::function<size_t(const std::vector<Message>&)>& prompt_tokens);
void longmem_measure(const json&, const fs::path& sizing_output);
json longmem_cluster_splits(json metadata, size_t dev_target);
void longmem_prepare(const json&, const fs::path&, const std::string& fingerprint);
int run_longmem(const json&, const fs::path&, bool resume, const std::string& stage = "all",
                size_t stop_after_items = 0);
void write_longmem_report(const fs::path&);
void write_results_bundle(const fs::path&);
void unpack_results_bundle(const fs::path& bundle, const fs::path& empty_output);
int serve_longmem(const fs::path& config, const fs::path& out, const std::string& host, int port,
                  const fs::path& executable);
} // namespace ctxlab
