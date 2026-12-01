#pragma once
#include "contextlab/data.hpp"
namespace ctxlab {
struct FeaturePair {
    std::string id;
    std::vector<float> chosen, rejected;
};
struct Artifacts {
    RewardHead reward;
    std::map<std::string, GateNet> gates;
    json diagnostics;
};
std::vector<llama_token> pair_prompt(Runtime&, const Pair&);
RewardHead train_reward(Runtime&, const json&, const fs::path&, const std::string& fp, EventLog&);
std::map<std::string, GateNet> train_gates(Runtime&, const RewardHead&, const json&, const fs::path&,
                                           const std::string& fp, EventLog&);
std::map<std::string, GateNet> load_gates(const json&, const fs::path&, const std::string& fp);
std::string gate_key(const Mode&);
Generation run_case(Runtime&, const Case&, const Mode&, const GateNet*, const json&,
                    const fs::path& cache, const std::string& model_hash, uint64_t seed, json& extra);
void evaluate(Runtime&, const RewardHead&, const std::map<std::string, GateNet>&, const json&,
              const fs::path&, const std::string& fp, const std::string& model_hash, EventLog&);
int run_experiments(json config, const fs::path& out, bool resume, const std::string& stage = "all");
json scheduler_rejection_test(); // actual CPU graph must be refused before its output changes
json cuda_math_tests(const fs::path& output);
json cuda_runtime_preflight(Runtime&, const fs::path& output);
json integration_tests(const fs::path& model, const json& runtime, const fs::path& out,
                       const json& resources = json::object());
void write_report(const fs::path& out);
int serve(const fs::path& config, const fs::path& out, const std::string& host, int port,
          const fs::path& executable);
} // namespace ctxlab
