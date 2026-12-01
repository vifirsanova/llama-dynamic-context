#include "contextlab/cuda.hpp"
#include "contextlab/common.hpp"
#include <array>
#include <cstring>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <dlfcn.h>

namespace ctxlab {
std::atomic<bool> stop_requested{false};
std::atomic<int> gate_updates_remaining{-1};
namespace {
// SHA-256, FIPS 180-4. Streaming implementation; all arithmetic is unsigned.
class Sha256 {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<unsigned char, 64> b{};
    size_t used = 0;
    uint64_t bytes = 0;
    static uint32_t rotr(uint32_t x, int n) {
        return (x >> n) | (x << (32 - n));
    }
    void block(const unsigned char* p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
                   (uint32_t(p[4 * i + 2]) << 8) | p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3),
                     s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], q = h[7], bb = h[1];
        for (int i = 0; i < 64; i++) {
            uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25), ch = (e & f) ^ ((~e) & g),
                     t1 = q + s1 + ch + k[i] + w[i], s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22),
                     maj = (a & bb) ^ (a & c) ^ (bb & c), t2 = s0 + maj;
            q = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = bb;
            bb = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += bb;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += q;
    }

  public:
    void update(const char* p, size_t n) {
        bytes += n;
        while (n) {
            size_t t = std::min(n, 64 - used);
            std::memcpy(b.data() + used, p, t);
            used += t;
            p += t;
            n -= t;
            if (used == 64) {
                block(b.data());
                used = 0;
            }
        }
    }
    std::string finish() {
        uint64_t bits = bytes * 8;
        b[used++] = 0x80;
        if (used > 56) {
            while (used < 64)
                b[used++] = 0;
            block(b.data());
            used = 0;
        }
        while (used < 56)
            b[used++] = 0;
        for (int i = 7; i >= 0; i--)
            b[used++] = static_cast<unsigned char>(bits >> (i * 8));
        block(b.data());
        std::ostringstream o;
        for (auto x : h)
            o << std::hex << std::setfill('0') << std::setw(8) << x;
        return o.str();
    }
};
void signal_handler(int) {
    stop_requested.store(true, std::memory_order_relaxed);
}
double read_number(const fs::path& p) {
    std::ifstream f(p);
    double x = -1;
    if (f)
        f >> x;
    return x;
}
} // namespace
std::string sha256(const std::string& s) {
    Sha256 h;
    h.update(s.data(), s.size());
    return h.finish();
}
std::string file_sha256(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot hash " + p.string());
    Sha256 h;
    std::array<char, 1 << 16> b;
    while (f) {
        f.read(b.data(), b.size());
        h.update(b.data(), size_t(f.gcount()));
    }
    return h.finish();
}
std::string read_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot read " + p.string());
    return {std::istreambuf_iterator<char>(f), {}};
}
void atomic_text(const fs::path& p, const std::string& s, bool rotate) {
    if (!p.parent_path().empty())
        fs::create_directories(p.parent_path());
    auto tmp = p.string() + ".tmp." + std::to_string(getpid());
    int fd = open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0)
        throw std::runtime_error("Cannot create " + tmp);
    size_t off = 0;
    while (off < s.size()) {
        ssize_t n = write(fd, s.data() + off, s.size() - off);
        if (n <= 0) {
            close(fd);
            throw std::runtime_error("Write failed " + tmp);
        }
        off += size_t(n);
    }
    if (fsync(fd)) {
        close(fd);
        throw std::runtime_error("fsync failed");
    }
    close(fd);
    if (rotate && fs::exists(p)) {
        std::error_code ec;
        fs::copy_file(p, p.string() + ".previous", fs::copy_options::overwrite_existing, ec);
        if (ec)
            throw std::runtime_error("Checkpoint rotation: " + ec.message());
    }
    fs::rename(tmp, p);
    int d = open((p.parent_path().empty() ? fs::path(".") : p.parent_path()).c_str(),
                 O_RDONLY | O_DIRECTORY);
    if (d >= 0) {
        fsync(d);
        close(d);
    }
}
void atomic_json(const fs::path& p, const json& j, bool rotate) {
    atomic_text(p, j.dump(2, ' ', false, json::error_handler_t::replace) + "\n", rotate);
}
json read_json(const fs::path& p) {
    return json::parse(read_text(p));
}
void append_jsonl(const fs::path& p, const json& j) {
    if (!p.parent_path().empty())
        fs::create_directories(p.parent_path());
    std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n";
    int fd = open(p.c_str(), O_CREAT | O_WRONLY | O_APPEND, 0600);
    if (fd < 0)
        throw std::runtime_error("Cannot append " + p.string());
    size_t off = 0;
    while (off < s.size()) {
        ssize_t n = write(fd, s.data() + off, s.size() - off);
        if (n <= 0) {
            close(fd);
            throw std::runtime_error("JSONL write failed");
        }
        off += size_t(n);
    }
    fsync(fd);
    close(fd);
}
std::vector<json> read_jsonl(const fs::path& p, bool repair) {
    std::vector<json> r;
    if (!fs::exists(p))
        return r;
    std::ifstream f(p, std::ios::binary);
    std::string s;
    uintmax_t valid = 0;
    while (std::getline(f, s)) {
        auto end = f.tellg();
        bool newline = end != -1;
        if (s.empty()) {
            if (newline)
                valid = uintmax_t(end);
            continue;
        }
        try {
            auto j = json::parse(s);
            if (!newline) {
                if (repair) {
                    f.close();
                    fs::resize_file(p, valid);
                    break;
                }
                throw std::runtime_error("Incomplete JSONL tail in " + p.string());
            }
            r.push_back(std::move(j));
            valid = uintmax_t(end);
        } catch (const json::exception&) {
            if (repair && f.eof()) {
                f.close();
                fs::resize_file(p, valid);
                break;
            }
            throw std::runtime_error("Corrupt interior JSONL in " + p.string());
        }
    }
    return r;
}
std::string stable_id(const std::string& s) {
    return sha256(s).substr(0, 20);
}
uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
uint64_t hash64(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return mix64(h);
}
double uniform01(uint64_t h) {
    return (double((mix64(h) >> 11)) + 0.5) / 9007199254740992.;
}
std::string sanitize_utf8(const std::string& s) {
    return json::parse(json(s).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
}
std::string lower(std::string s) {
    for (char& c : s)
        if (static_cast<unsigned char>(c) < 128)
            c = char(std::tolower(static_cast<unsigned char>(c)));
    for (size_t i = 0; i + 1 < s.size(); i++) {
        auto a = (unsigned char)s[i], b = (unsigned char)s[i + 1];
        if (a == 0xd0 && b >= 0x90 && b <= 0x9f)
            s[i + 1] = char(b + 0x20);
        else if (a == 0xd0 && b >= 0xa0 && b <= 0xaf) {
            s[i] = char(0xd1);
            s[i + 1] = char(b - 0x20);
        } else if (a == 0xd0 && b == 0x81) {
            s[i] = char(0xd1);
            s[i + 1] = char(0x91);
        }
    }
    return s;
}
std::string trim(std::string s) {
    auto p = s.find_first_not_of(" \t\r\n");
    if (p == std::string::npos)
        return {};
    auto q = s.find_last_not_of(" \t\r\n");
    return s.substr(p, q - p + 1);
}
std::string csv_cell(const std::string& s) {
    std::string r = "\"";
    for (char c : s) {
        if (c == '\"')
            r += '\"';
        r += c;
    }
    return r + '\"';
}
std::string html_escape(const std::string& s) {
    std::string r;
    for (char c : s) {
        if (c == '&')
            r += "&amp;";
        else if (c == '<')
            r += "&lt;";
        else if (c == '>')
            r += "&gt;";
        else if (c == '\"')
            r += "&quot;";
        else
            r += c;
    }
    return r;
}
std::string utc_now() {
    auto tt = std::time(nullptr);
    std::tm t{};
    gmtime_r(&tt, &t);
    char b[40];
    std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &t);
    return b;
}
std::string expand_path(std::string s) {
    std::map<std::string, std::string> env;
    const char* h = std::getenv("HOME");
    env["HOME"] = h ? h : ".";
    for (auto k : {"CTX_CACHE_DIR", "CTX_MODEL_DIR", "CTX_DATA_DIR"}) {
        auto v = std::getenv(k);
        env[k] = v ? v : "";
    }
    if (env["CTX_CACHE_DIR"].empty())
        env["CTX_CACHE_DIR"] = env["HOME"] + "/.cache/contextlab";
    if (env["CTX_MODEL_DIR"].empty())
        env["CTX_MODEL_DIR"] = env["CTX_CACHE_DIR"] + "/models";
    if (env["CTX_DATA_DIR"].empty())
        env["CTX_DATA_DIR"] = env["CTX_CACHE_DIR"] + "/data";
    for (auto& [k, v] : env) {
        std::string a = "${" + k + "}";
        size_t p;
        while ((p = s.find(a)) != std::string::npos)
            s.replace(p, a.size(), v);
    }
    if (s.rfind("~/", 0) == 0)
        s = env["HOME"] + s.substr(1);
    if (s.find("${") != std::string::npos)
        throw ConfigError("Unknown environment variable in path: " + s);
    return s;
}
int run_process(const std::vector<std::string>& args, const fs::path& log, bool wait) {
    if (args.empty())
        throw std::runtime_error("empty process");
    pid_t p = fork();
    if (p < 0)
        throw std::runtime_error("fork failed");
    if (!p) {
        if (!log.empty()) {
            int fd = open(log.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
            if (fd < 0)
                _exit(126);
            dup2(fd, STDOUT_FILENO);
            dup2(fd, STDERR_FILENO);
            close(fd);
        }
        std::vector<char*> v;
        for (auto& s : args)
            v.push_back(const_cast<char*>(s.c_str()));
        v.push_back(nullptr);
        execvp(v[0], v.data());
        _exit(127);
    }
    if (!wait)
        return int(p);
    int status = 0;
    while (waitpid(p, &status, 0) < 0) {
        if (errno != EINTR)
            throw std::runtime_error("waitpid failed");
        if (stop_requested.load())
            kill(p, SIGTERM);
    }
    if (stop_requested.load())
        throw Stop("Signal while waiting for child process; durable state retained");
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
void download_verified(const std::string& url, const fs::path& p, const std::string& hash) {
    if (hash.size() != 64)
        throw ConfigError("Pinned SHA-256 is required");
    if (fs::exists(p) && file_sha256(p) == hash)
        return;
    if (const char* o = std::getenv("CTX_OFFLINE"); o && std::string(o) == "1")
        throw ConfigError("Offline: missing or invalid pinned asset " + p.string());
    if (url.rfind("https://", 0) != 0)
        throw ConfigError("HTTPS is required for downloads");
    fs::create_directories(p.parent_path());
    fs::path part = p.string() + ".part";
    int rc = run_process({"curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "25",
                          "--max-time", "1800", "--continue-at", "-", "--output", part.string(), url});
    if (rc)
        throw std::runtime_error("Download failed (curl " + std::to_string(rc) + "): " + url);
    if (file_sha256(part) != hash) {
        fs::remove(part);
        throw std::runtime_error("SHA-256 mismatch: " + p.string());
    }
    fs::rename(part, p);
}
std::pair<double, double> bootstrap_ci(const std::vector<double>& v, uint64_t seed, int draws) {
    if (v.empty())
        return {NAN, NAN};
    std::mt19937_64 rng(seed);
    std::vector<double> b;
    for (int d = 0; d < draws; d++) {
        double s = 0;
        for (size_t i = 0; i < v.size(); i++)
            s += v[rng() % v.size()];
        b.push_back(s / v.size());
    }
    std::sort(b.begin(), b.end());
    return {b[size_t(.025 * draws)], b[std::min(b.size() - 1, size_t(.975 * draws))]};
}
json aggregate(const std::vector<double>& v) {
    if (v.empty())
        return {{"n", 0}, {"mean", nullptr}, {"ci_low", nullptr}, {"ci_high", nullptr}};
    auto ci = bootstrap_ci(v);
    return {{"n", v.size()},
            {"mean", std::accumulate(v.begin(), v.end(), 0.) / v.size()},
            {"ci_low", ci.first},
            {"ci_high", ci.second}};
}
void install_signals() {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    std::signal(SIGPIPE, SIG_IGN);
}
FileLock::FileLock(const fs::path& p) {
    if (!p.parent_path().empty())
        fs::create_directories(p.parent_path());
    fd_ = open(p.c_str(), O_CREAT | O_RDWR, 0600);
    if (fd_ < 0 || flock(fd_, LOCK_EX | LOCK_NB) != 0) {
        if (fd_ >= 0)
            close(fd_);
        fd_ = -1;
        throw std::runtime_error("Output directory is locked: " + p.string());
    }
    std::string pid = std::to_string(getpid());
    ftruncate(fd_, 0);
    write(fd_, pid.data(), pid.size());
}
FileLock::~FileLock() {
    if (fd_ >= 0) {
        flock(fd_, LOCK_UN);
        close(fd_);
    }
}
json Resources::to_json() const {
    return {{"rss_mb", rss_mb},
            {"peak_rss_mb", peak_rss_mb},
            {"available_mb", available_mb},
            {"gpu_used_mb", gpu_used_mb < 0 ? json(nullptr) : json(gpu_used_mb)},
            {"gpu_total_mb", gpu_total_mb < 0 ? json(nullptr) : json(gpu_total_mb)},
            {"gpu_temp_c", gpu_temp_c < 0 ? json(nullptr) : json(gpu_temp_c)},
            {"cpu_temp_c", cpu_temp_c < 0 ? json(nullptr) : json(cpu_temp_c)}};
}
Guard::Guard(const json& j, double hours)
    : deadline_(Clock::now() + std::chrono::milliseconds(int64_t(hours * 3600000))),
      max_rss_mb_(j.value("max_rss_mb", 0.)), min_available_mb_(j.value("min_available_mb", 192.)),
      max_temp_(j.value("max_gpu_temp_c", 82.)), resume_temp_(j.value("resume_gpu_temp_c", 72.)),
      cooldown_limit_(j.value("cooldown_timeout_seconds", 900.)),
      max_cpu_temp_(j.value("max_cpu_temp_c", 95.)),
      resume_cpu_temp_(j.value("resume_cpu_temp_c", 85.)),
      max_gpu_used_mb_(j.value("max_gpu_used_mb", 0.)),
      min_gpu_free_mb_(j.value("min_gpu_free_mb", 256.)),
      require_gpu_monitor_(j.value("require_gpu_monitor", false)) {
    std::string uuid;
    if (require_gpu_monitor_)
        uuid = cuda_require_device().uuid;
    nvml_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (nvml_) {
        auto init = reinterpret_cast<int (*)()>(dlsym(nvml_, "nvmlInit_v2"));
        auto dev =
            reinterpret_cast<int (*)(unsigned, void**)>(dlsym(nvml_, "nvmlDeviceGetHandleByIndex_v2"));
        auto by_uuid =
            reinterpret_cast<int (*)(const char*, void**)>(dlsym(nvml_, "nvmlDeviceGetHandleByUUID"));
        bool initialized = init && init() == 0;
        bool selected =
            initialized && (!uuid.empty() ? (by_uuid && by_uuid(uuid.c_str(), &device_) == 0)
                                          : (dev && dev(0, &device_) == 0));
        if (!selected) {
            if (initialized) {
                auto shutdown = reinterpret_cast<int (*)()>(dlsym(nvml_, "nvmlShutdown"));
                if (shutdown)
                    shutdown();
            }
            dlclose(nvml_);
            nvml_ = nullptr;
            device_ = nullptr;
        }
    }
}
Guard::~Guard() {
    if (nvml_) {
        auto f = reinterpret_cast<int (*)()>(dlsym(nvml_, "nvmlShutdown"));
        if (f)
            f();
        dlclose(nvml_);
    }
}
bool Guard::abort_fast() const {
    return stop_requested.load(std::memory_order_relaxed) || Clock::now() >= deadline_;
}
Resources Guard::sample() {
    Resources r;
    std::ifstream f("/proc/self/statm");
    double pages = 0, resident = 0;
    if (f) {
        f >> pages >> resident;
        r.rss_mb = resident * sysconf(_SC_PAGESIZE) / 1048576.;
    }
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    r.peak_rss_mb = double(ru.ru_maxrss) / 1048576.;
#else
    r.peak_rss_mb = double(ru.ru_maxrss) / 1024.;
#endif
    std::ifstream mi("/proc/meminfo");
    std::string key, unit;
    double val;
    while (mi >> key >> val >> unit)
        if (key == "MemAvailable:")
            r.available_mb = val / 1024.;
    for (auto prefix : {fs::path("/sys/fs/cgroup"), fs::path("/sys/fs/cgroup/memory")}) {
        auto lim = read_number(prefix / "memory.max"), cur = read_number(prefix / "memory.current");
        if (lim <= 0) {
            lim = read_number(prefix / "memory.limit_in_bytes");
            cur = read_number(prefix / "memory.usage_in_bytes");
        }
        if (lim > 0 && cur >= 0 && lim < 1e16) {
            double av = (lim - cur) / 1048576.;
            r.available_mb = r.available_mb > 0 ? std::min(r.available_mb, av) : av;
        }
    }
    if (nvml_ && device_) {
        struct M {
            unsigned long long total, free, used;
        } m{};
        auto mem = reinterpret_cast<int (*)(void*, M*)>(dlsym(nvml_, "nvmlDeviceGetMemoryInfo"));
        auto temp = reinterpret_cast<int (*)(void*, unsigned, unsigned*)>(
            dlsym(nvml_, "nvmlDeviceGetTemperature"));
        unsigned t = 0;
        if (mem && mem(device_, &m) == 0) {
            r.gpu_used_mb = m.used / 1048576.;
            r.gpu_total_mb = m.total / 1048576.;
        }
        if (temp && temp(device_, 0, &t) == 0)
            r.gpu_temp_c = t;
    }
    std::error_code ec;
    for (auto& p : fs::directory_iterator("/sys/class/thermal", ec)) {
        double t = read_number(p.path() / "temp");
        if (t > 1000 && t < 150000)
            r.cpu_temp_c = std::max(r.cpu_temp_c, t / 1000.);
    }
    peak_rss_ = std::max(peak_rss_, std::max(r.rss_mb, r.peak_rss_mb));
    peak_gpu_ = std::max(peak_gpu_, r.gpu_used_mb);
    return r;
}
void Guard::check() {
    if (abort_fast())
        throw Stop(stop_requested.load() ? "Signal: checkpoint and exit 2"
                                         : "Time budget exhausted: checkpoint and exit 2");
    auto r = sample();
    if (require_gpu_monitor_ && (r.gpu_temp_c < 0 || r.gpu_used_mb < 0 || r.gpu_total_mb <= 0))
        throw ConfigError("STRICT CUDA: NVML GPU temperature/VRAM monitoring is unavailable for the "
                          "selected UUID. Refusing unmonitored run.");
    if (max_rss_mb_ > 0 && r.rss_mb > max_rss_mb_)
        throw Stop("RSS budget exceeded");
    if (r.available_mb > 0 && r.available_mb < min_available_mb_)
        throw Stop("Available RAM below guard threshold");
    if (max_gpu_used_mb_ > 0 && r.gpu_used_mb > max_gpu_used_mb_)
        throw Stop("GPU memory budget exceeded");
    if (r.gpu_used_mb >= 0 && r.gpu_total_mb - r.gpu_used_mb < min_gpu_free_mb_)
        throw Stop("Free GPU memory below guard threshold");
    if (r.gpu_temp_c >= max_temp_ || r.cpu_temp_c >= max_cpu_temp_) {
        auto start = Clock::now();
        do {
            if (abort_fast())
                throw Stop("Stopped during thermal cooldown");
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            r = sample();
            if (require_gpu_monitor_ && (r.gpu_temp_c < 0 || r.gpu_used_mb < 0))
                throw Stop("NVML monitoring lost during cooldown");
            if (std::chrono::duration<double>(Clock::now() - start).count() > cooldown_limit_)
                throw Stop("Thermal cooldown timed out");
        } while (r.gpu_temp_c > resume_temp_ || r.cpu_temp_c > resume_cpu_temp_);
        cooldown_seconds_ += std::chrono::duration<double>(Clock::now() - start).count();
    }
}
void EventLog::emit(const std::string& type, json p) {
    std::lock_guard<std::mutex> l(m_);
    p["time"] = utc_now();
    p["type"] = type;
    append_jsonl(path_, p);
    std::cout << p.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
}
Args::Args(int argc, char** argv) {
    if (argc > 1)
        command = argv[1];
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--", 0) == 0) {
            a = a.substr(2);
            auto p = a.find('=');
            if (p != std::string::npos)
                opts[a.substr(0, p)] = a.substr(p + 1);
            else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
                opts[a] = argv[++i];
            else
                opts[a] = "true";
        } else
            rest.push_back(a);
    }
}
std::string Args::get(const std::string& k, const std::string& d) const {
    auto i = opts.find(k);
    return i == opts.end() ? d : i->second;
}
bool Args::has(const std::string& k) const {
    return opts.count(k);
}
} // namespace ctxlab
