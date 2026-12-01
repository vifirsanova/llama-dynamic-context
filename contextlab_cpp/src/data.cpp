#include "contextlab/data.hpp"
#include <zlib.h>
namespace ctxlab {
json Case::save() const {
    return {{"id", id},
            {"group", group},
            {"category", category},
            {"language", language},
            {"history", history},
            {"query", query},
            {"required_any", required_any},
            {"forbidden", forbidden},
            {"oracle_keys", oracle_keys},
            {"gold_facts", gold_facts},
            {"counterfactual_group", counterfactual_group}};
}
Case Case::load(const json& j) {
    Case c;
    c.id = j.at("id");
    c.group = j.value("group", c.id);
    c.category = j.at("category");
    c.query = j.at("query");
    c.language = j.value("language", "en");
    c.history = j.at("history").get<std::vector<Message>>();
    c.required_any = j.value("required_any", std::vector<std::string>{});
    c.forbidden = j.value("forbidden", std::vector<std::string>{});
    c.oracle_keys = j.value("oracle_keys", std::vector<std::string>{});
    c.gold_facts = j.value("gold_facts", std::vector<json>{});
    c.counterfactual_group = j.value("counterfactual_group", "");
    if (c.id.empty() || c.query.empty())
        throw ConfigError("Empty case ID/query");
    for (auto& g : c.gold_facts) {
        size_t t = g.at("turn");
        if (t >= c.history.size() || c.history[t].role != "user")
            throw ConfigError("Gold anchor must cite a user turn");
        if (lower(c.history[t].content).find(lower(g.at("value").get<std::string>())) ==
            std::string::npos)
            throw ConfigError("Gold value is not in its quoted user source");
    }
    return c;
}
std::vector<Case> load_cases(const fs::path& p) {
    std::vector<Case> v;
    std::set<std::string> ids;
    for (auto& j : read_jsonl(p)) {
        auto c = Case::load(j);
        if (!ids.insert(c.id).second)
            throw ConfigError("Duplicate case ID");
        v.push_back(std::move(c));
    }
    if (v.empty())
        throw ConfigError("Empty case suite");
    return v;
}
namespace {
bool wordish(unsigned char c) {
    return c >= 128 || std::isalnum(c) || c == '_';
}
bool match_term(const std::string& s, const std::string& t) {
    size_t off = 0;
    while ((off = s.find(t, off)) != std::string::npos) {
        bool left = off == 0 || !wordish(static_cast<unsigned char>(s[off - 1])) ||
                    !wordish(static_cast<unsigned char>(t[0]));
        size_t e = off + t.size();
        bool right = e == s.size() || !wordish(static_cast<unsigned char>(s[e])) ||
                     !wordish(static_cast<unsigned char>(t.back()));
        if (left && right)
            return true;
        off++;
    }
    return false;
}
std::optional<std::pair<std::vector<Message>, std::string>> parse_dialogue(const std::string& s) {
    std::vector<Message> m;
    size_t p = 0;
    while (p < s.size()) {
        size_t h = s.find("\n\nHuman:", p), a = s.find("\n\nAssistant:", p), next = std::min(h, a);
        if (next == std::string::npos)
            break;
        bool human = h == next;
        size_t start = next + (human ? 8 : 12);
        size_t nh = s.find("\n\nHuman:", start), na = s.find("\n\nAssistant:", start),
               end = std::min(nh, na);
        if (end == std::string::npos)
            end = s.size();
        std::string text = trim(s.substr(start, end - start));
        m.push_back({human ? "user" : "assistant", text});
        p = end;
    }
    if (m.size() < 2 || m.back().role != "assistant")
        return {};
    auto answer = m.back().content;
    m.pop_back();
    if (m.empty() || m.back().role != "user" || answer.empty())
        return {};
    for (size_t i = 0; i < m.size(); i++)
        if (m[i].role != (i % 2 == 0 ? "user" : "assistant"))
            return {};
    return std::make_pair(m, answer);
}
class GzLines {
    gzFile f_ = nullptr;

  public:
    explicit GzLines(const fs::path& p) {
        f_ = gzopen(p.c_str(), "rb");
        if (!f_)
            throw std::runtime_error("Cannot open gzip " + p.string());
    }
    ~GzLines() {
        if (f_)
            gzclose(f_);
    }
    bool next(std::string& line) {
        line.clear();
        char b[16384];
        while (gzgets(f_, b, sizeof b)) {
            line += b;
            if (!line.empty() && line.back() == '\n') {
                line.pop_back();
                return true;
            }
            if (line.size() > 4 * 1024 * 1024)
                throw ConfigError("HH row exceeds 4 MiB");
        }
        int err = 0;
        const char* msg = gzerror(f_, &err);
        if (err != Z_OK && err != Z_STREAM_END)
            throw std::runtime_error(std::string("gzip: ") + msg);
        return !line.empty();
    }
};
std::string pairs_text(const std::vector<Pair>& v) {
    std::string s;
    for (auto& p : v)
        s += json(p).dump() + "\n";
    return s;
}
std::vector<Message> with_system(const std::vector<Message>& m) {
    std::vector<Message> v = {{"system", runtime_system_prompt()}};
    v.insert(v.end(), m.begin(), m.end());
    return v;
}
} // namespace
json score_case(const Case& c, const std::string& answer) {
    std::string s = lower(answer);
    bool required = c.required_any.empty();
    json found = json::array(), forbidden = json::array();
    for (auto& x : c.required_any)
        if (match_term(s, lower(x))) {
            required = true;
            found.push_back(x);
        }
    for (auto& x : c.forbidden)
        if (match_term(s, lower(x)))
            forbidden.push_back(x);
    bool nonempty = !trim(answer).empty();
    return {{"rubric", "case-insensitive-boundary-substring-v1; lexical diagnostic, not human utility"},
            {"required_found", found},
            {"forbidden_found", forbidden},
            {"required_pass", required},
            {"false_personalization", c.category == "irrelevant" && !forbidden.empty()},
            {"update_correct",
             c.category == "update" ? json(nonempty && required && forbidden.empty()) : json(nullptr)},
            {"abstention_correct", c.category == "abstention"
                                       ? json(nonempty && required && forbidden.empty())
                                       : json(nullptr)},
            {"lexical_success", nonempty && required && forbidden.empty()},
            {"empty", !nonempty}};
}
std::optional<Pair> parse_hh_pair(const json& j, const std::string& source) {
    auto a = parse_dialogue(j.at("chosen")), b = parse_dialogue(j.at("rejected"));
    if (!a || !b || json(a->first) != json(b->first) || a->second == b->second)
        return {};
    Pair p;
    p.messages = a->first;
    p.chosen = a->second;
    p.rejected = b->second;
    p.id = source + "/" + stable_id(json(p.messages).dump());
    return p;
}
std::vector<Pair> load_pairs(const fs::path& p) {
    std::vector<Pair> v;
    for (auto& j : read_jsonl(p))
        v.push_back(j.get<Pair>());
    return v;
}
void download_assets(const json& config, bool all, EventLog* log) {
    int i = 0;
    for (auto& m : config.at("models")) {
        if (!all && i++ > 0)
            break;
        auto p = fs::path(expand_path(m.at("path")));
        auto h = m.value("sha256", "");
        if (h.empty()) {
            if (!fs::exists(p))
                throw ConfigError("Local model not found " + p.string());
            if (log)
                log->emit("local_model", {{"path", p.string()}, {"sha256", file_sha256(p)}});
        } else {
            if (log)
                log->emit("asset", {{"model", m.at("id")}, {"path", p.string()}});
            download_verified(m.at("url"), p, h);
        }
    }
    for (auto& d : config.at("data").at("hh_files")) {
        auto p = fs::path(expand_path(d.at("path")));
        download_verified(d.at("url"), p, d.at("sha256"));
    }
}
void prepare_data(Runtime& rt, const json& config, const fs::path& out, const std::string& fp,
                  EventLog& log) {
    auto dir = out / "prepared";
    fs::create_directories(dir);
    auto done = dir / "manifest.json";
    if (fs::exists(done)) {
        auto j = read_json(done);
        if (j.at("fingerprint") != fp)
            throw ConfigError("Prepared-data fingerprint mismatch");
        for (auto& f : j.at("files"))
            if (file_sha256(dir / f.at("name").get<std::string>()) != f.at("sha256"))
                throw ConfigError("Prepared file checksum mismatch");
        log.emit("prepare_resume", {{"manifest", done.string()}});
        return;
    }
    auto d = config.at("data");
    int nt = d.at("reward_train_pairs"), nv = d.at("reward_validation_pairs"),
        ng = d.at("gate_train_prompts"), ne = d.at("eval_pairs");
    int pmax = d.value("prompt_tokens", 256), amax = d.value("answer_tokens", 64),
        rmax = d.value("reference_tokens", 512);
    std::vector<Pair> train, val, gate, eval;
    std::unordered_set<std::string> seen;
    size_t rows = 0, rejected = 0;
    for (auto& file : d.at("hh_files")) {
        bool test = file.at("split") == "test";
        GzLines input(expand_path(file.at("path")));
        std::string line;
        while (input.next(line)) {
            if (++rows % 128 == 0)
                rt.check();
            auto p = parse_hh_pair(json::parse(line), test ? "hh-helpful-test" : "hh-helpful-train");
            if (!p) {
                rejected++;
                continue;
            }
            std::string promptid = sha256(json(p->messages).dump());
            if (seen.count(promptid)) {
                rejected++;
                continue;
            }
            auto pre = rt.tokenize(rt.format(with_system(p->messages)));
            auto ca = rt.tokenize(p->chosen, false), ra = rt.tokenize(p->rejected, false);
            if (pre.size() > size_t(pmax) || ca.size() > size_t(amax) || ra.size() > size_t(amax) ||
                pre.size() + std::max(ca.size(), ra.size()) > size_t(rmax) || ca.empty() ||
                ra.empty()) {
                rejected++;
                continue;
            }
            int bucket = int(hash64(promptid) % 10);
            bool used = false;
            if (test) {
                if (int(eval.size()) < ne) {
                    eval.push_back(*p);
                    used = true;
                }
            } else if (bucket < 2 && int(val.size()) < nv) {
                val.push_back(*p);
                used = true;
            } else if (bucket >= 2 && bucket < 4 && int(gate.size()) < ng) {
                gate.push_back(*p);
                used = true;
            } else if (bucket >= 4 && int(train.size()) < nt) {
                train.push_back(*p);
                used = true;
            }
            if (used)
                seen.insert(promptid);
            bool finished =
                test ? int(eval.size()) >= ne
                     : int(train.size()) >= nt && int(val.size()) >= nv && int(gate.size()) >= ng;
            if (finished)
                break;
        }
    }
    if (int(train.size()) != nt || int(val.size()) != nv || int(gate.size()) != ng ||
        int(eval.size()) != ne)
        throw ConfigError("Not enough HH pairs after length/prompt-disjoint filtering; reduce counts "
                          "or raise limits");
    std::map<std::string, std::vector<Pair>> splits = {{"reward_train.jsonl", train},
                                                       {"reward_validation.jsonl", val},
                                                       {"gate_train.jsonl", gate},
                                                       {"eval.jsonl", eval}};
    json files = json::array();
    for (auto& [name, v] : splits) {
        atomic_text(dir / name, pairs_text(v));
        files.push_back({{"name", name}, {"pairs", v.size()}, {"sha256", file_sha256(dir / name)}});
    }
    json manifest = {{"schema", 1},
                     {"fingerprint", fp},
                     {"dataset", "Anthropic/hh-rlhf"},
                     {"revision", "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"},
                     {"source", "public human preference labels; not personal-memory evaluation"},
                     {"selection", "deterministic streaming, normalized prompt SHA-256 disjoint across "
                                   "all splits; train hash buckets 0-1 validation/2-3 gate/4-9 reward"},
                     {"length_filter", {{"prompt", pmax}, {"answer", amax}, {"reference", rmax}}},
                     {"examined_rows", rows},
                     {"rejected_or_duplicate", rejected},
                     {"files", files}};
    atomic_json(done, manifest);
    log.emit("prepared", manifest);
}
json load_config(const fs::path& p) {
    auto j = read_json(p);
    check_config(j);
    return j;
}
void check_config(const json& j) {
    if (j.at("schema") != 1 || j.value("recipe", "") != RECIPE)
        throw ConfigError("Unsupported config schema or training recipe; exact Transformers ST/LoRA is "
                          "not implemented in this GGUF backend");
    if (j.at("models").empty())
        throw ConfigError("No models");
    std::set<std::string> ids;
    for (auto& m : j.at("models")) {
        std::string id = m.at("id");
        if (id.empty() ||
            id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.") !=
                std::string::npos ||
            !ids.insert(id).second)
            throw ConfigError("Unsafe/duplicate model id");
        if (m.value("sha256", "").empty() && !m.value("local", false))
            throw ConfigError("Unpinned model requires local:true");
    }
    if (j.at("reward").at("epochs").get<int>() < 1 ||
        j.at("reward").at("learning_rate").get<double>() <= 0)
        throw ConfigError("Reward training needs positive epochs and learning rate");
    std::set<uint64_t> seeds;
    for (auto& s : j.at("evaluation").at("seeds"))
        if (!seeds.insert(s.get<uint64_t>()).second)
            throw ConfigError("Evaluation seeds must be unique");
    if (seeds.empty() || j.at("evaluation").at("case_limit").get<int>() < 1)
        throw ConfigError("Evaluation needs seeds and cases");
    auto r = j.at("runtime");
    int ctx = r.at("context"), batch = r.at("batch");
    if (ctx < 128 || ctx > 32768 || batch < 1 || batch > ctx || r.at("threads").get<int>() < 1)
        throw ConfigError("Invalid runtime limits");
    auto device = r.value("device", "");
    if (device != "cuda_strict" && device != "cpu_reference")
        throw ConfigError("runtime.device must explicitly be cuda_strict (production) or cpu_reference "
                          "(diagnostic only)");
    if (device == "cuda_strict" && r.value("gpu_layers", 0) != -1)
        throw ConfigError(
            "STRICT CUDA requires gpu_layers=-1; partial offload / CPU fallback is forbidden");
    if (device == "cpu_reference" && r.value("gpu_layers", -1) != 0)
        throw ConfigError("CPU reference requires gpu_layers=0");
    if (device == "cuda_strict" && !j.at("resources").value("require_gpu_monitor", false))
        throw ConfigError("STRICT CUDA requires NVML monitoring (resources.require_gpu_monitor=true)");
    auto d = j.at("data");
    for (auto k : {"reward_train_pairs", "reward_validation_pairs", "gate_train_prompts", "eval_pairs"})
        if (d.at(k).get<int>() < 1)
            throw ConfigError("Dataset counts must be positive");
    if (d.at("prompt_tokens").get<int>() + d.at("answer_tokens").get<int>() >= ctx)
        throw ConfigError("HH lengths must leave context space");
    auto t = j.at("training");
    if (t.value("lambda_kl", 0.) != 0)
        throw ConfigError(
            "Native recipe currently supports lambda_kl=0 only (no silent ignored objective)");
    if (t.value("pooling", "mean") != "mean")
        throw ConfigError("Only causal mean pooling is implemented");
    if (t.value("estimator", "") != "bernoulli-score-function")
        throw ConfigError("Native training requires explicitly selected bernoulli-score-function "
                          "estimator, not ST or GRPO");
    if (t.at("rollouts").get<int>() < 2 || t.at("max_steps").get<int>() < 1 ||
        t.at("tau_start").get<double>() <= 0 || t.at("tau_end").get<double>() <= 0)
        throw ConfigError("Invalid native training configuration");
    if (j.at("evaluation").at("prompt_budget").get<int>() +
            j.at("evaluation").at("max_new_tokens").get<int>() >=
        ctx)
        throw ConfigError("Evaluation budget exceeds context");
    if (j.at("evaluation").at("full_history_budget").get<int>() +
            j.at("evaluation").at("max_new_tokens").get<int>() >=
        ctx)
        throw ConfigError("Full-history diagnostic exceeds context");
    auto hidden = t.value("hidden", 64);
    if (hidden < 1 || hidden > (device == "cuda_strict" ? 128 : 512) || t.value("block", 16) < 1 ||
        t.value("every_n", 2) < 1)
        throw ConfigError("Unsupported gate hidden/block/every_n dimensions");
    if (j.at("reward").value("checkpoint_every", 16) < 1)
        throw ConfigError("Reward checkpoint interval must be positive");
    for (const auto& mode : expand_modes(j))
        Mode::load(mode.save());
}
std::vector<Mode> expand_modes(const json& j) {
    std::vector<Mode> m;
    std::set<std::string> ids;
    for (auto& x : j.at("modes")) {
        auto q = Mode::load(x);
        if (!ids.insert(q.id).second)
            throw ConfigError("Duplicate mode ID");
        m.push_back(q);
    }
    auto t = j.at("training");
    for (auto& a : t.at("alphas")) {
        double alpha = a;
        for (auto algorithm : {"proposed", "selfdistill"}) {
            std::ostringstream id;
            id << "gate_" << algorithm << "_a" << std::fixed << std::setprecision(2) << alpha;
            Mode q;
            q.id = id.str();
            q.family = "gate";
            q.alpha = alpha;
            q.block = t.value("block", 16);
            q.every_n = t.value("every_n", 2);
            q.mask_kind = "multiply";
            if (alpha <= 0 || alpha >= 1 || !ids.insert(q.id).second)
                throw ConfigError("Invalid/duplicate gate alpha");
            m.push_back(q);
        }
    }
    if (t.value("mask_ablations", true)) {
        for (auto kind : {"hard_additive", "soft_multiply"}) {
            Mode q;
            q.id = std::string("gate_proposed_a0.50_") + kind;
            q.family = "gate";
            q.alpha = .5;
            q.mask_kind = kind;
            q.block = t.value("block", 16);
            q.every_n = t.value("every_n", 2);
            m.push_back(q);
        }
    }
    return m;
}
std::string config_fingerprint(const json& j, const fs::path& root) {
    std::map<std::string, std::string> source; // Canonical path order across extraction/filesystems.
    for (auto folder : {"src", "include/contextlab", "patches", "tests"})
        for (auto& p : fs::directory_iterator(root / folder)) {
            if (p.is_regular_file())
                source[fs::relative(p.path(), root).string()] = file_sha256(p.path());
        }
    source["third_party_LOCK"] = file_sha256(root / "third_party/LOCK.json");
    source["CMakeLists.txt"] = file_sha256(root / "CMakeLists.txt");
    source["run.sh"] = fs::exists(root / "run.sh") ? file_sha256(root / "run.sh") : "development";
    auto suite = expand_path(j.at("evaluation").at("cases"));
    source["case_suite"] = file_sha256(suite);
    return sha256(json({{"config", j},
                        {"source", source},
                        {"runtime_commit", LLAMA_COMMIT},
                        {"build", CTXLAB_BUILD_ID}})
                      .dump());
}
} // namespace ctxlab
