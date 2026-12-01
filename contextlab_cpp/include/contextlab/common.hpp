#pragma once
#include "json.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ctxlab {
using json = nlohmann::ordered_json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
inline constexpr const char* VERSION = "0.2.0-strict-cuda";
inline constexpr const char* LLAMA_COMMIT = "63412d8737b3efa30748dd79ceb2c93487e19f2b";
inline constexpr const char* RECIPE = "native-bt-head-score-function-v1";
extern std::atomic<bool> stop_requested;
extern std::atomic<int> gate_updates_remaining;
struct Stop : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct ConfigError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
std::string read_text(const fs::path&);
void atomic_text(const fs::path&, const std::string&, bool rotate = false);
void atomic_json(const fs::path&, const json&, bool rotate = false);
json read_json(const fs::path&);
void append_jsonl(const fs::path&, const json&);
std::vector<json> read_jsonl(const fs::path&, bool repair_tail = false);
std::string sha256(const std::string&);
std::string file_sha256(const fs::path&);
std::string stable_id(const std::string&);
uint64_t mix64(uint64_t);
uint64_t hash64(const std::string&);
double uniform01(uint64_t);
std::string lower(std::string);
std::string sanitize_utf8(const std::string&);
std::string trim(std::string);
std::string csv_cell(const std::string&);
std::string html_escape(const std::string&);
std::string utc_now();
std::string expand_path(std::string);
int run_process(const std::vector<std::string>&, const fs::path& log = {}, bool wait = true);
void download_verified(const std::string&, const fs::path&, const std::string&);
std::pair<double, double> bootstrap_ci(const std::vector<double>&, uint64_t seed = 42, int draws = 500);
json aggregate(const std::vector<double>&);
void install_signals();
class FileLock {
    int fd_ = -1;

  public:
    explicit FileLock(const fs::path&);
    ~FileLock();
    FileLock(const FileLock&) = delete;
};
struct Resources {
    double rss_mb = 0, peak_rss_mb = 0, available_mb = 0, gpu_used_mb = -1, gpu_total_mb = -1,
           gpu_temp_c = -1, cpu_temp_c = -1;
    json to_json() const;
};
class Guard {
    Clock::time_point deadline_;
    double max_rss_mb_, min_available_mb_, max_temp_, resume_temp_, cooldown_limit_, max_cpu_temp_,
        resume_cpu_temp_, max_gpu_used_mb_, min_gpu_free_mb_;
    void* nvml_ = nullptr;
    void* device_ = nullptr;
    double cooldown_seconds_ = 0;
    double peak_rss_ = 0;
    double peak_gpu_ = -1;
    bool require_gpu_monitor_ = false;

  public:
    explicit Guard(const json&, double max_hours = 8);
    ~Guard();
    Resources sample();
    void check();
    bool abort_fast() const;
    double cooldown_seconds() const {
        return cooldown_seconds_;
    }
    double peak_rss() const {
        return peak_rss_;
    }
    double peak_gpu() const {
        return peak_gpu_;
    }
};
class EventLog {
    fs::path path_;
    std::mutex m_;

  public:
    explicit EventLog(fs::path p) : path_(std::move(p)) {}
    void emit(const std::string&, json payload = json::object());
};
struct Message {
    std::string role, content;
};
inline void to_json(json& j, const Message& m) {
    j = {{"role", m.role}, {"content", m.content}};
}
inline void from_json(const json& j, Message& m) {
    m.role = j.at("role");
    m.content = j.at("content");
}
struct Pair {
    std::string id, chosen, rejected;
    std::vector<Message> messages;
};
inline void to_json(json& j, const Pair& p) {
    j = {{"id", p.id}, {"messages", p.messages}, {"chosen", p.chosen}, {"rejected", p.rejected}};
}
inline void from_json(const json& j, Pair& p) {
    p.id = j.at("id");
    p.messages = j.at("messages").get<std::vector<Message>>();
    p.chosen = j.at("chosen");
    p.rejected = j.at("rejected");
}
inline double sigmoid(double x) {
    return x >= 0 ? 1 / (1 + std::exp(-x)) : std::exp(x) / (1 + std::exp(x));
}
inline double softplus(double x) {
    return std::max(x, 0.) + std::log1p(std::exp(-std::abs(x)));
}
struct Args {
    std::string command = "help";
    std::map<std::string, std::string> opts;
    std::vector<std::string> rest;
    Args(int argc, char** argv);
    std::string get(const std::string& k, const std::string& d = "") const;
    bool has(const std::string& k) const;
};
} // namespace ctxlab
