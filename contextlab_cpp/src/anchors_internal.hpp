#pragma once
#include "contextlab/anchors.hpp"
namespace ctxlab::anchor_detail {
std::vector<json> conditions(const json&);
std::vector<std::string> user_messages(const std::vector<Case>&);
std::string raw_key(const std::string& model, uint64_t seed, const std::string& text);
std::string store_key(const std::string& model, uint64_t seed, const Case&);
std::string answer_key(const json& condition, uint64_t seed, const Case&);
fs::path raw_path(const fs::path& out, const std::string& model, const std::string& key);
fs::path store_path(const fs::path& out, const std::string& model, const std::string& key);
fs::path answer_path(const fs::path& out, const std::string& key);
void put_artifact(const fs::path&, const json& payload);
json get_artifact(const fs::path&, const std::string& fingerprint, const std::string& kind);
bool valid_audit(const json&, const std::string& build);
json read_source(const fs::path& out, const std::string& fingerprint, const std::string& model,
                 uint64_t seed, const std::string& text, const std::string& build);
json make_snapshot(const json& config, const Case&, const std::string& model, uint64_t seed,
                   const fs::path& out, const std::string& fingerprint, const std::string& build);
std::vector<Case> frozen_cases(const fs::path& out, const std::string& fingerprint);
} // namespace ctxlab::anchor_detail
