#include "contextlab/longmem.hpp"
#include "longmem_internal.hpp"
#include <cctype>
namespace ctxlab {
namespace {
bool integer(const json& j, int lo, int hi) {
    if (!j.is_number_integer())
        return false;
    auto n = j.get<int64_t>();
    return n >= lo && n <= hi;
}
void stream_array(const fs::path& path, const std::function<void(const json&)>& consume) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw ConfigError("Missing LongMemEval JSON");
    char c = 0;
    auto next = [&] {
        while (f.get(c))
            if (!std::isspace((unsigned char)c))
                return true;
        return false;
    };
    if (!next() || c != '[')
        throw ConfigError("Expected dataset JSON array");
    bool need_item = true;
    while (next()) {
        if (c == ']') {
            if (need_item)
                throw ConfigError("Empty/trailing-comma dataset array");
            if (next())
                throw ConfigError("Trailing data after dataset");
            return;
        }
        if (!need_item || c != '{')
            throw ConfigError("Invalid dataset array delimiter");
        std::string text(1, c);
        int depth = 1;
        bool quoted = false, escape = false;
        while (depth && f.get(c)) {
            text += c;
            if (text.size() > 16 * 1024 * 1024)
                throw ConfigError("Dataset case exceeds 16 MiB bound");
            if (quoted) {
                if (escape)
                    escape = false;
                else if (c == '\\')
                    escape = true;
                else if (c == '\"')
                    quoted = false;
            } else if (c == '\"')
                quoted = true;
            else if (c == '{' || c == '[')
                ++depth;
            else if (c == '}' || c == ']')
                --depth;
        }
        if (depth || quoted)
            throw ConfigError("Truncated dataset array");
        consume(json::parse(text));
        need_item = false;
        if (!next())
            throw ConfigError("Missing dataset closing bracket");
        if (c == ']') {
            if (next())
                throw ConfigError("Trailing dataset data");
            return;
        }
        if (c != ',')
            throw ConfigError("Missing dataset comma");
        need_item = true;
    }
    throw ConfigError("Truncated dataset");
}
json convert(const json& x) {
    std::string qid = x.at("question_id"), type = x.at("question_type");
    if (qid.empty() || !x.at("question").is_string() || x.at("answer").is_null())
        throw ConfigError("Invalid QA fields");
    const auto& sessions = x.at("haystack_sessions");
    const auto& ids = x.at("haystack_session_ids");
    const auto& dates = x.at("haystack_dates");
    if (!sessions.is_array() || sessions.size() != ids.size() || sessions.size() != dates.size())
        throw ConfigError("Session/date alignment mismatch");
    std::set<std::string> evidence_sessions;
    for (const auto& id : x.at("answer_session_ids"))
        evidence_sessions.insert(id.get<std::string>());
    std::set<std::string> present;
    std::map<std::string, std::string> session_contents;
    size_t repeated_sessions = 0;
    json sources = json::array(), oracle = json::array(), evidence = json::array();
    size_t turn = 0, chars = 0, oracle_chars = 0;
    for (size_t s = 0; s < sessions.size(); ++s) {
        std::string sid = ids[s], date = dates[s];
        auto digest = sha256(sessions[s].dump());
        if (!present.insert(sid).second) {
            if (session_contents.at(sid) != digest)
                throw ConfigError("Same session ID with inconsistent content");
            ++repeated_sessions;
        } else
            session_contents[sid] = digest;
        for (const auto& m : sessions[s]) {
            std::string role = m.at("role"), content = m.at("content");
            if (role != "user" && role != "assistant")
                throw ConfigError("Unexpected source role");
            std::string id = std::to_string(s) + ":" + std::to_string(turn);
            bool has = m.value("has_answer", false);
            sources.push_back({{"id", id},
                               {"session_id", sid},
                               {"date", date},
                               {"role", role},
                               {"turn", turn++},
                               {"content", content},
                               {"has_answer", has}});
            chars += content.size();
            if (evidence_sessions.count(sid)) {
                oracle.push_back(id);
                oracle_chars += content.size();
            }
            if (has)
                evidence.push_back(id);
        }
    }
    for (const auto& sid : evidence_sessions)
        if (!present.count(sid))
            throw ConfigError("Evidence session absent from cleaned corpus");
    return {{"id", qid},
            {"type", type},
            {"question", x.at("question")},
            {"answer", x.at("answer")},
            {"question_date", x.at("question_date")},
            {"repeated_session_ids", repeated_sessions},
            {"unanswerable", qid.size() >= 4 && qid.substr(qid.size() - 4) == "_abs"},
            {"sources", sources},
            {"oracle_source_ids", oracle},
            {"evidence_source_ids", evidence},
            {"answer_session_ids", x.at("answer_session_ids")},
            {"source_bytes", chars},
            {"oracle_source_bytes", oracle_chars}};
}
} // namespace
void check_longmem_config(const json& c) {
    if (c.at("schema") != 1 || c.at("recipe") != LONGMEM_RECIPE)
        throw ConfigError("Not a LongMemEval-general config");
    for (auto k : {"training", "reward", "modes", "pairs"})
        if (c.contains(k))
            throw ConfigError("No training/other series in LongMemEval config");
    const auto& m = c.at("model");
    if (m.at("id") != "qwen25-05b-q4" ||
        m.at("sha256") != "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db" ||
        m.at("path").get<std::string>().empty())
        throw ConfigError("This protocol pins Qwen2.5-0.5B Q4 for both roles");
    const auto& d = c.at("dataset");
    if (d.at("revision") != "98d7416c24c778c2fee6e6f3006e7a073259d48f" ||
        d.at("sha256") != "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442" ||
        d.at("expected_cases") != 500)
        throw ConfigError("Unpinned/foreign LongMemEval release");
    if (d.at("url") != "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
                       "98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json")
        throw ConfigError("Dataset URL/revision mismatch");
    const auto& r = c.at("runtime");
    int ctx = r.at("context");
    if (!integer(r.at("context"), 4096, 32768) || !integer(r.at("batch"), 1, ctx) ||
        !integer(r.at("threads"), 1, 256) || r.at("device") != "cuda_strict" ||
        r.at("gpu_layers") != -1 || !c.at("resources").value("require_gpu_monitor", false))
        throw ConfigError("Strict CUDA/full offload/NVML required");
    double hours = c.at("max_hours");
    if (!std::isfinite(hours) || hours <= 0 || hours > 168)
        throw ConfigError("Invalid invocation time budget");
    for (auto name : {"extraction", "evaluation"}) {
        const auto& q = c.at(name);
        if (q.at("temperature") != 0.0 || !integer(q.at("top_k"), 1, 1024) ||
            !integer(q.at("max_new_tokens"), 1, 512))
            throw ConfigError("One fixed greedy decoding policy required");
    }
    const auto& x = c.at("extraction");
    const auto& e = c.at("evaluation");
    if (!integer(c.at("seed"), 0, 2147483647) || !integer(x.at("max_prompt_tokens"), 256, ctx - 513) ||
        !integer(x.at("chunk_bytes"), 128, 4096) ||
        x.at("max_prompt_tokens").get<int>() + x.at("max_new_tokens").get<int>() >= ctx)
        throw ConfigError("Invalid extraction bounds");
    int budget = e.at("prompt_budget");
    if (!integer(e.at("prompt_budget"), 1024, ctx - 513) ||
        budget + e.at("max_new_tokens").get<int>() >= ctx ||
        !integer(e.at("recent_tokens"), 128, budget - 512) ||
        !integer(e.at("memory_tokens"), 128, budget / 2) ||
        e.at("recent_tokens").get<int>() + e.at("memory_tokens").get<int>() + 256 > budget)
        throw ConfigError("Invalid shared prompt ceiling/memory packing limits");
    if (!integer(e.at("capacity"), 16, 8192) || !integer(e.at("shortlist"), 1, 128) ||
        !integer(e.at("top_n"), 1, e.at("shortlist")) || !integer(e.at("embedding_tokens"), 16, 512) ||
        !integer(e.at("case_limit"), 0, 500) || !integer(e.at("dev_target"), 1, 100))
        throw ConfigError("Invalid evaluation bounds");
    std::string split = e.at("split");
    if (split != "all" && split != "dev" && split != "test")
        throw ConfigError("Unknown split");
}
json longmem_plan(const json& c) {
    check_longmem_config(c);
    size_t limit = c.at("evaluation").at("case_limit");
    return {
        {"recipe", LONGMEM_RECIPE},
        {"model", c.at("model").at("id")},
        {"dataset", c.at("dataset")},
        {"source_cases", 500},
        {"selected_cases_upper_bound", limit ? limit : 500},
        {"answer_rows_upper_bound", 4 * (limit ? limit : 500)},
        {"matrix", json::array({"oracle_short/baseline", "oracle_short/anchors", "long/baseline",
                                "long/anchors"})},
        {"primary", "held-out test; paired complete four-cell cases whose oracle-short baseline fits "
                    "the shared prompt ceiling"},
        {"short_caveat", "evidence-session-only oracle, not natural short chats; labels used only to "
                         "construct this explicit diagnostic variant"},
        {"long_baseline", "bounded rolling transcript window, not full 115k input"},
        {"prompt_ceiling", c.at("evaluation").at("prompt_budget")},
        {"scorer", "local normalized EM/token-F1 + lexical refusal + evidence-source recall; NOT "
                   "official LLM-judged score"},
        {"max_hours_per_invocation", c.at("max_hours")},
        {"training", false},
        {"cuda_strict", true},
        {"one_resident_model", true},
        {"auto_bundle", "RESULTS_FOR_ASSISTANT.md (lossless gzip/base64 payloads + readable summary)"}};
}
json longmem_cluster_splits(json metadata, size_t dev_target) {
    size_t n = metadata.size();
    std::vector<size_t> p(n);
    std::iota(p.begin(), p.end(), 0);
    std::function<size_t(size_t)> root = [&](size_t i) { return p[i] == i ? i : p[i] = root(p[i]); };
    std::map<std::string, size_t> owner;
    for (size_t i = 0; i < n; ++i)
        for (const auto& s : metadata[i].at("answer_session_ids")) {
            std::string sid = s;
            auto it = owner.find(sid);
            if (it == owner.end())
                owner[sid] = i;
            else
                p[root(i)] = root(it->second);
        }
    std::map<size_t, std::vector<size_t>> groups;
    for (size_t i = 0; i < n; ++i)
        groups[root(i)].push_back(i);
    std::vector<std::pair<std::string, std::vector<size_t>>> ordered;
    for (auto& [_, g] : groups) {
        std::vector<std::string> ids;
        for (auto i : g)
            ids.push_back(metadata[i].at("id"));
        std::sort(ids.begin(), ids.end());
        ordered.push_back({sha256(json(ids).dump()), g});
    }
    std::sort(ordered.begin(), ordered.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t dev = 0;
    for (const auto& [key, g] : ordered) {
        bool isdev = dev < dev_target && dev + g.size() <= dev_target;
        if (isdev)
            dev += g.size();
        for (auto i : g) {
            metadata[i]["group"] = key.substr(0, 20);
            metadata[i]["split"] = isdev ? "dev" : "test";
        }
    }
    return metadata;
}
void longmem_prepare(const json& c, const fs::path& out, const std::string& fp) {
    using namespace longmem_detail;
    if (fs::exists(out / "suite.json")) {
        auto s = suite(out, fp);
        for (const auto& m : s.at("cases"))
            item(out, fp, m);
        return;
    }
    const auto& d = c.at("dataset");
    fs::path source = expand_path(d.at("path"));
    download_verified(d.at("url"), source, d.at("sha256"));
    if (fs::file_size(source) != 277383467)
        throw ConfigError("Dataset byte count mismatch");
    json metas = json::array();
    std::set<std::string> ids;
    stream_array(source, [&](const json& raw) {
        auto q = convert(raw);
        std::string id = q.at("id");
        if (!ids.insert(id).second)
            throw ConfigError("Duplicate question ID");
        metas.push_back({{"id", id},
                         {"type", q.at("type")},
                         {"answer_session_ids", q.at("answer_session_ids")},
                         {"repeated_session_ids", q.at("repeated_session_ids")},
                         {"source_turns", q.at("sources").size()},
                         {"source_bytes", q.at("source_bytes")},
                         {"oracle_source_bytes", q.at("oracle_source_bytes")},
                         {"unanswerable", q.at("unanswerable")}});
    });
    if (metas.size() != 500)
        throw ConfigError("Expected all 500 source QA records");
    metas = longmem_cluster_splits(metas, c.at("evaluation").at("dev_target"));
    std::map<std::string, json> wanted;
    json selected = json::array();
    std::string split = c.at("evaluation").at("split");
    size_t limit = c.at("evaluation").at("case_limit");
    for (auto m : metas) {
        if (split != "all" && m.at("split") != split)
            continue;
        if (limit && selected.size() >= limit)
            break;
        std::string file = "cases/" + stable_id(m.at("id")) + ".json";
        m["path"] = file;
        wanted[m.at("id")] = m;
        selected.push_back(m);
    }
    if (selected.empty())
        throw ConfigError("No selected cases");
    stream_array(source, [&](const json& raw) {
        std::string id = raw.at("question_id");
        if (!wanted.count(id))
            return;
        auto q = convert(raw);
        q["kind"] = "longmem_case";
        q["fingerprint"] = fp;
        put(out / wanted.at(id).at("path").get<std::string>(), q);
    });
    for (auto& m : selected) {
        auto q = get(out / m.at("path").get<std::string>(), fp, "longmem_case");
        m["payload_sha256"] = sha256(q.dump());
    }
    std::set<std::string> groups;
    size_t dev = 0;
    for (const auto& m : selected) {
        groups.insert(m.at("group"));
        dev += m.at("split") == "dev";
    }
    put(out / "suite.json", {{"kind", "longmem_suite"},
                             {"fingerprint", fp},
                             {"dataset", d},
                             {"source_cases", 500},
                             {"selected_cases", selected.size()},
                             {"groups", groups.size()},
                             {"dev_cases", dev},
                             {"test_cases", selected.size() - dev},
                             {"grouping", "connected components of shared evidence session IDs; shared "
                                          "filler is not treated as independent evidence"},
                             {"cases", selected}});
}
namespace longmem_detail {
void put(const fs::path& p, const json& payload) {
    atomic_json(p, {{"payload_sha256", sha256(payload.dump())}, {"payload", payload}});
}
json get(const fs::path& p, const std::string& fp, const std::string& kind) {
    auto e = read_json(p);
    if (e.size() != 2 || e.at("payload_sha256") != sha256(e.at("payload").dump()))
        throw ConfigError("LongMem artifact integrity mismatch: " + p.string());
    auto q = e.at("payload");
    if (q.at("fingerprint") != fp || q.at("kind") != kind)
        throw ConfigError("Foreign LongMem artifact: " + p.string());
    return q;
}
json suite(const fs::path& p, const std::string& fp) {
    return get(p / "suite.json", fp, "longmem_suite");
}
json item(const fs::path& p, const std::string& fp, const json& m) {
    auto q = get(p / m.at("path").get<std::string>(), fp, "longmem_case");
    if (q.at("id") != m.at("id") || sha256(q.dump()) != m.at("payload_sha256"))
        throw ConfigError("Case/suite reference mismatch");
    return q;
}
json sources_for(const json& q, const std::string& variant) {
    if (variant == "long")
        return q.at("sources");
    if (variant != "oracle_short")
        throw ConfigError("Unknown history variant");
    std::set<std::string> ids;
    for (const auto& id : q.at("oracle_source_ids"))
        ids.insert(id.get<std::string>());
    json out = json::array();
    for (const auto& s : q.at("sources"))
        if (ids.count(s.at("id")))
            out.push_back(s);
    return out;
}
fs::path answer_path(const fs::path& p, const std::string& id, const std::string& v,
                     const std::string& m) {
    return p / "answers" / (stable_id(id + "/" + v + "/" + m) + ".json");
}
fs::path store_path(const fs::path& p, const std::string& id, const std::string& v) {
    return p / "stores" / (stable_id(id + "/" + v) + ".json");
}
} // namespace longmem_detail
} // namespace ctxlab
