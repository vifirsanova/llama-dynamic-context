#pragma once
#include "contextlab/data.hpp"
namespace ctxlab {
inline constexpr const char* ANCHOR_RECIPE = "anchors-llm-extraction-only-v1";
// This series has its own schema, output namespace, report and strict-CUDA runner.
void check_anchor_config(const json&);
std::vector<Case> load_anchor_cases(const json&);
std::vector<Message> anchor_extractor_messages(const Message&);
json parse_anchor_output(const std::string&);
json anchor_plan(const json&, const std::vector<Case>&);
json summarize_anchor_rows(const std::vector<json>&);
void write_anchor_report(const fs::path&);
int run_anchor_series(const json&, const fs::path&, bool resume, const std::string& stage = "all",
                      size_t stop_after_items = 0);
int serve_anchors(const fs::path& config, const fs::path& out, const std::string& host, int port,
                  const fs::path& executable);
} // namespace ctxlab
