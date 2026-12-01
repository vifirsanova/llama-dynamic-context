#pragma once
#include "contextlab/memory.hpp"
namespace ctxlab {
struct Case {
    std::string id, group, category, query, counterfactual_group, language = "en";
    std::vector<Message> history;
    std::vector<std::string> required_any, forbidden, oracle_keys;
    std::vector<json> gold_facts;
    json save() const;
    static Case load(const json&);
};
std::vector<Case> load_cases(const fs::path&);
json score_case(const Case&, const std::string& answer);
std::optional<Pair> parse_hh_pair(const json&, const std::string& source_id);
void prepare_data(Runtime&, const json& config, const fs::path& out, const std::string& fingerprint,
                  EventLog&);
void download_assets(const json& config, bool all_models, EventLog* log = nullptr);
std::vector<Pair> load_pairs(const fs::path&);
json load_config(const fs::path&);
std::string config_fingerprint(const json&, const fs::path& source_root);
std::vector<Mode> expand_modes(const json&);
void check_config(const json&);
} // namespace ctxlab
