#pragma once
#include "contextlab/longmem.hpp"
#include "contextlab/runtime.hpp"
namespace ctxlab::longmem_detail {
void put(const fs::path&, const json&);
json get(const fs::path&, const std::string& fingerprint, const std::string& kind);
bool audit_ok(const json&, const std::string& build);
json audit_delta(const json&, const json&);
std::string raw_key(const json& config, const std::string& role, const std::string& content);
json raw_read(const json& config, const fs::path&, const std::string& fp, const std::string& key);
json replay_store(const json& config, const fs::path&, const std::string& fp, const json& item,
                  const std::string& variant, const json& source_chunks);
json sources_for(const json& item, const std::string& variant);
json suite(const fs::path&, const std::string& fp);
json item(const fs::path&, const std::string& fp, const json& meta);
fs::path answer_path(const fs::path&, const std::string& id, const std::string& variant,
                     const std::string& method);
fs::path store_path(const fs::path&, const std::string& id, const std::string& variant);
std::vector<std::string> words(const std::string&);
json statistic(const std::vector<double>&);
std::vector<Message> answer_messages(const json& item, const std::vector<json>& recent,
                                     const std::vector<json>& facts);
} // namespace ctxlab::longmem_detail
