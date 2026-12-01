// Offline verification of a received CSV against included curated golds.
// This is not an LLM runtime, an official semantic judge or a new GPU audit.
#include <json.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;
using Row = std::map<std::string, std::string>;
using Key = std::tuple<std::string, std::string, std::string>;
using Cells = std::map<std::string, const Row*>;

json load_json(const fs::path& p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("Cannot read " + p.string());
    json v;
    f >> v;
    return v;
}

std::vector<Row> load_csv(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot read " + p.string());
    std::vector<std::vector<std::string>> records;
    std::vector<std::string> record;
    std::string field;
    bool quoted = false;
    for (int n; (n = f.get()) != EOF;) {
        char c = static_cast<char>(n);
        if (quoted) {
            if (c == '"') {
                if (f.peek() == '"') { f.get(); field += '"'; }
                else quoted = false;
            } else field += c;
        } else if (c == '"' && field.empty()) quoted = true;
        else if (c == ',') { record.push_back(field); field.clear(); }
        else if (c == '\n' || c == '\r') {
            if (c == '\r' && f.peek() == '\n') f.get();
            record.push_back(field); field.clear();
            if (record.size() > 1 || !record[0].empty()) records.push_back(record);
            record.clear();
        } else field += c;
    }
    if (quoted) throw std::runtime_error("Unterminated CSV quote");
    if (!record.empty() || !field.empty()) {
        record.push_back(field);
        records.push_back(record);
    }
    if (records.empty()) throw std::runtime_error("Empty CSV");
    auto header = records.front();
    if (header[0].compare(0, 3, "\xEF\xBB\xBF") == 0) header[0].erase(0, 3);
    if (std::set<std::string>(header.begin(), header.end()).size() != header.size())
        throw std::runtime_error("Duplicate CSV header");
    std::vector<Row> out;
    for (std::size_t i = 1; i < records.size(); ++i) {
        if (records[i].size() != header.size()) throw std::runtime_error("CSV field count mismatch");
        Row row;
        for (std::size_t j = 0; j < header.size(); ++j) row[header[j]] = records[i][j];
        out.push_back(std::move(row));
    }
    return out;
}

std::string trim(const std::string& s) {
    auto first = s.find_first_not_of(" \t\r\n\v\f");
    if (first == std::string::npos) return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n\v\f") - first + 1);
}

// Mirrors the native ASCII/C-locale, UTF-8-byte-preserving lexical normalizer.
std::vector<std::string> words(const std::string& text) {
    std::vector<std::string> out;
    std::string word;
    auto flush = [&]() {
        if (!word.empty() && word != "a" && word != "an" && word != "the") out.push_back(word);
        word.clear();
    };
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c >= 128 || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z')) word += char(c);
        else flush();
    }
    flush();
    return out;
}

std::pair<bool, double> score(const std::string& answer, const std::string& gold) {
    auto a = words(answer), b = words(gold);
    std::map<std::string, int> counts;
    for (const auto& w : b) ++counts[w];
    int matched = 0;
    for (const auto& w : a) if (counts[w] > 0) { ++matched; --counts[w]; }
    bool nonempty = !trim(answer).empty();
    double f1 = !a.empty() && !b.empty() ? 2.0 * matched / double(a.size() + b.size())
                                      : double(a.empty() && b.empty() && nonempty);
    return {nonempty && a == b, f1};
}

std::string text_gold(const json& v) { return v.is_string() ? v.get<std::string>() : v.dump(); }
std::string cell(const Row& r) { return r.at("variant") + "/" + r.at("method"); }
double number(const Row& r, const std::string& k) { return std::stod(r.at(k)); }
bool is_abs(const std::string& id) { return id.size() >= 4 && id.substr(id.size() - 4) == "_abs"; }
double mean(const std::vector<double>& v) {
    if (v.empty()) throw std::runtime_error("Empty mean");
    return std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
}
bool near(double a, double b, double eps = 1e-10) { return std::abs(a - b) <= eps; }

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Usage: verify_longmem_observed REPO_ROOT");
        fs::path base = fs::path(argv[1]) / "observed_results/longmem-b26536e3d9dd";
        auto rows = load_csv(base / "received/answers.csv");
        auto run = load_json(base / "received/summary-2.json");
        auto deep = load_json(base / "derived/deep_analysis.json");
        auto reviews = load_json(base / "derived/case_reviews.json");
        auto witnesses = load_json(base / "derived/source_witnesses.json");
        json checks = json::array();
        auto check = [&](const std::string& name, bool ok, json details = nullptr) {
            checks.push_back({{"name", name}, {"pass", ok}, {"details", details}});
        };
        std::map<std::string, Cells> by;
        std::map<Key, const Row*> keyed;
        std::set<std::string> distinct;
        bool unique = true, all_type = true;
        int nondefault = 0, empty_answers = 0;
        for (const auto& r : rows) {
            auto k = Key{r.at("question_id"), r.at("variant"), r.at("method")};
            unique &= keyed.emplace(k, &r).second;
            by[r.at("question_id")][cell(r)] = &r;
            distinct.insert(r.at("answer_text"));
            auto s = trim(r.at("answer_text"));
            nondefault += s != "I do not know." && s != "I do not know";
            empty_answers += s.empty();
            all_type &= r.at("type") == "single-session-user";
        }
        std::map<std::string, json> cases;
        for (const auto& c : deep.at("cases")) cases[c.at("question_id").get<std::string>()] = c;
        bool quartets = true;
        const std::set<std::string> expected_cells = {"oracle_short/baseline", "oracle_short/anchors", "long/baseline", "long/anchors"};
        int tests = 0, devs = 0, abs_all = 0, abs_test = 0;
        for (const auto& [id, z] : by) {
            std::set<std::string> present;
            for (const auto& [k, r] : z) { (void)r; present.insert(k); }
            quartets &= present == expected_cells;
            const auto& r = *z.at("long/baseline");
            tests += r.at("split") == "test";
            devs += r.at("split") == "dev";
            abs_all += is_abs(id);
            abs_test += is_abs(id) && r.at("split") == "test";
        }
        check("Paused partial run and expected completion counts",
              run.at("fingerprint") == "b26536e3d9ddf22d56a7f32fcf041223e46fcbc7a988a539de3823d25e6c1d5f" &&
              run.at("run_status") == "paused" && run.at("all_expected_outputs_present") == false &&
              run.at("completed").at("answers") == 276 && run.at("completed").at("stores") == 138);
        check("276 unique rows form 69 exact four-cell QA", rows.size() == 276 && keyed.size() == 276 && by.size() == 69 && unique && quartets);
        check("63 test plus 6 dev; all single-session-user", tests == 63 && devs == 6 && all_type);
        check("64 answerable plus 5 abstention; test has 60 plus 3", abs_all == 5 && abs_test == 3 && tests - abs_test == 60);
        check("69 curated question/gold records cover the CSV", cases.size() == by.size() && std::all_of(by.begin(), by.end(), [&](const auto& x) { return cases.count(x.first) == 1; }));
        bool scores_ok = true, all_em_zero = true, fits = true, cached_ok = true, positions_ok = true;
        json score_bad = json::array();
        for (const auto& r : rows) {
            auto [em, f1] = score(r.at("answer_text"), text_gold(cases.at(r.at("question_id")).at("gold")));
            bool ok = em == (r.at("em") == "true") && near(f1, number(r, "f1"), 1e-14);
            scores_ok &= ok;
            if (!ok) score_bad.push_back(r.at("question_id") + "/" + cell(r));
            all_em_zero &= !em;
        }
        for (const auto& [id, z] : by) {
            const auto& s = *z.at("oracle_short/baseline");
            fits &= s.at("oracle_or_long_full_fits") == "true" && s.at("full_prompt_tokens") == s.at("actual_prompt_tokens");
            const auto& c = cases.at(id);
            cached_ok &= c.at("long_baseline_tokens") == std::stoll(z.at("long/baseline")->at("actual_prompt_tokens")) &&
                         c.at("long_anchors_tokens") == std::stoll(z.at("long/anchors")->at("actual_prompt_tokens")) &&
                         c.at("short_baseline_tokens") == std::stoll(z.at("oracle_short/baseline")->at("actual_prompt_tokens")) &&
                         c.at("short_anchors_tokens") == std::stoll(z.at("oracle_short/anchors")->at("actual_prompt_tokens"));
            for (const auto& e : c.at("evidence")) positions_ok &= e.at("turns_after").get<int>() == c.at("full_turns").get<int>() - 1 - e.at("turn_index").get<int>();
        }
        check("All 276 EM/F1 recompute from actual text and included curated golds", scores_ok, score_bad);
        check("No empty answers; all EM remain zero", empty_answers == 0 && all_em_zero);
        check("All 69 oracle-short baseline inputs fit in full", fits);
        check("Cached per-question prompt counts agree with the received CSV", cached_ok);
        check("Cached evidence positions are arithmetically consistent", positions_ok);
        std::vector<double> lb, la, sb, sa, ds, dl;
        std::vector<int> gained_distance, lost_distance;
        int bh = 0, ah = 0, short_bh = 0, short_ah = 0, gained = 0, lost = 0, both = 0, neither = 0, shorter = 0;
        bool gains_shorter = true, cached_coverage = true;
        for (const auto& [id, z] : by) {
            if (z.at("long/baseline")->at("split") != "test") continue;
            ds.push_back(number(*z.at("oracle_short/anchors"), "f1") - number(*z.at("oracle_short/baseline"), "f1"));
            dl.push_back(number(*z.at("long/anchors"), "f1") - number(*z.at("long/baseline"), "f1"));
            if (is_abs(id)) continue;
            bool b = number(*z.at("long/baseline"), "evidence_source_recall") == 1;
            bool a = number(*z.at("long/anchors"), "evidence_source_recall") == 1;
            bh += b; ah += a; gained += !b && a; lost += b && !a; both += b && a; neither += !b && !a;
            short_bh += number(*z.at("oracle_short/baseline"), "evidence_source_recall") == 1;
            short_ah += number(*z.at("oracle_short/anchors"), "evidence_source_recall") == 1;
            lb.push_back(number(*z.at("long/baseline"), "actual_prompt_tokens"));
            la.push_back(number(*z.at("long/anchors"), "actual_prompt_tokens"));
            sb.push_back(number(*z.at("oracle_short/baseline"), "actual_prompt_tokens"));
            sa.push_back(number(*z.at("oracle_short/anchors"), "actual_prompt_tokens"));
            shorter += la.back() < lb.back();
            if (!b && a) gains_shorter &= la.back() < lb.back();
            const auto& c = cases.at(id);
            cached_coverage &= c.at("baseline_source_recall") == number(*z.at("long/baseline"), "evidence_source_recall") &&
                               c.at("anchors_source_recall") == number(*z.at("long/anchors"), "evidence_source_recall");
            for (const auto& e : c.at("evidence")) {
                if (!b && a) gained_distance.push_back(e.at("turns_after").get<int>());
                if (b && !a) lost_distance.push_back(e.at("turns_after").get<int>());
            }
        }
        std::sort(gained_distance.begin(), gained_distance.end());
        std::sort(lost_distance.begin(), lost_distance.end());
        check("60-case long coverage is 8 to 23, with 17 gains and 2 losses", lb.size() == 60 && bh == 8 && ah == 23 && gained == 17 && lost == 2 && both == 6 && neither == 35 && cached_coverage);
        check("Paired long prompt means match at full precision", near(mean(lb), 15956.483333333334, 1e-7) && near(mean(la), 13027.666666666666, 1e-7));
        check("59/60 prompts are shorter and all 17 gains are shorter", shorter == 59 && gains_shorter);
        check("Gains recover 17/52 baseline-missed cases", 60 - bh == 52 && near(100.0 * gained / (60 - bh), 32.69230769230769));
        check("Cached new source distances are 79 to 447, median 290", gained_distance.size() == 17 && gained_distance.front() == 79 && gained_distance.back() == 447 && gained_distance[8] == 290);
        check("Two cached lost-source distances are 47 and 51", lost_distance == std::vector<int>{47, 51});
        check("Short coverage is saturated and prompt overhead is 13.79 percent", short_bh == 60 && short_ah == 60 && near(mean(sb), 3643.1666666666665, 1e-7) && near(mean(sa), 4145.4, 1e-7));
        bool aggregates = true;
        int aggregates_n = 0;
        for (const auto& c : run.at("quality").at("cells")) {
            std::map<std::string, std::vector<double>> gf, ge;
            int count = 0;
            for (const auto& r : rows) {
                if (c.at("split") != "all" && c.at("split") != r.at("split")) continue;
                if (c.at("variant") != r.at("variant") || c.at("method") != r.at("method")) continue;
                gf[r.at("group")].push_back(number(r, "f1"));
                ge[r.at("group")].push_back(r.at("em") == "true");
                ++count;
            }
            std::vector<double> f, e;
            for (const auto& [g, v] : gf) { f.push_back(mean(v)); e.push_back(mean(ge.at(g))); }
            aggregates &= c.at("rows") == count && c.at("groups") == gf.size() &&
                          near(c.at("token_f1_group_macro").at("mean").get<double>(), mean(f), 1e-14) &&
                          near(c.at("EM_group_macro").at("mean").get<double>(), mean(e), 1e-14);
            ++aggregates_n;
        }
        check("All 24 received aggregate row/group counts and lexical scores match", aggregates && aggregates_n == 24);
        bool contrasts = near(mean(ds), 0, 1e-15) && near(mean(dl), -0.001546346373932581, 1e-15);
        for (const auto& c : run.at("quality").at("primary_test_F1_contrasts")) {
            std::string name = c.at("contrast");
            double point = name == "short" ? mean(ds) : name == "long" ? mean(dl) : mean(dl) - mean(ds);
            contrasts &= near(point, c.at("paired_group_delta").at("mean").get<double>(), 1e-14);
        }
        check("Test point contrasts recompute; no bootstrap or p-values rerun", ds.size() == 63 && dl.size() == 63 && contrasts);
        bool reviews_ok = true;
        std::set<Key> reviewed;
        for (const auto& r : reviews) {
            Key k{r.at("question_id"), r.at("variant"), r.at("method")};
            const auto& row = *keyed.at(k);
            reviews_ok &= reviewed.insert(k).second && r.at("answer") == row.at("answer_text") &&
                          r.at("question") == cases.at(row.at("question_id")).at("question") &&
                          r.at("gold") == cases.at(row.at("question_id")).at("gold") &&
                          near(r.at("f1").get<double>(), number(row, "f1"), 1e-14);
        }
        check("All 14 non-default rows are individually reviewed in full", nondefault == 14 && reviews.size() == 14 && reviewed.size() == 14 && reviews_ok && distinct.size() == 16);
        bool echoes = true;
        int gold_session = 0;
        for (const auto& e : witnesses.at("echoes")) {
            Key k{e.at("question_id"), e.at("variant"), e.at("method")};
            echoes &= e.at("role") == "user" && e.at("content") == keyed.at(k)->at("answer_text") && reviewed.count(k) == 1;
            gold_session += e.at("in_gold_session").get<bool>();
        }
        check("Four complete archival user echoes match included witnesses", witnesses.at("echoes").size() == 4 && echoes && gold_session == 2);
        const std::string S_SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442";
        check("Recorded pinned-S identities agree across cached evidence", run.at("dataset").at("sha256") == S_SHA && deep.at("provenance").at("S").at("sha256") == S_SHA && witnesses.at("dataset_sha256") == S_SHA);
        int passed = 0;
        for (const auto& c : checks) passed += c.at("pass").get<bool>();
        json report = {
            {"checks_passed", passed}, {"checks_total", checks.size()}, {"all_passed", passed == int(checks.size())},
            {"tool", "C++17 offline received-CSV / curated-gold verifier"},
            {"scope", "Included curated golds and source witnesses only; no independent full-S download/hash, raw/store/packing audit, runtime certification or official semantic judge."},
            {"neural_inference", false}, {"training", false}, {"network", false}, {"bootstrap_or_MC_rerun", false},
            {"metrics", {{"answer_rows", rows.size()}, {"complete_qa", by.size()}, {"test_qa", tests}, {"answerable_test_qa", lb.size()},
                {"source_hit_baseline", bh}, {"source_hit_anchors", ah}, {"coverage_gain_percentage_points", 100.0 * (ah - bh) / double(lb.size())},
                {"gains", gained}, {"losses", lost}, {"both", both}, {"neither", neither},
                {"long_mean_prompt_baseline", mean(lb)}, {"long_mean_prompt_anchors", mean(la)},
                {"long_prompt_reduction_percent", 100.0 * (1.0 - mean(la) / mean(lb))},
                {"short_mean_prompt_baseline", mean(sb)}, {"short_mean_prompt_anchors", mean(sa)},
                {"short_prompt_increase_percent", 100.0 * (mean(sa) / mean(sb) - 1.0)},
                {"non_default_reviews", reviews.size()}, {"exact_archival_echoes", witnesses.at("echoes").size()}}},
            {"checks", checks}
        };
        std::cout << report.dump(2) << '\n';
        return passed == int(checks.size()) ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "Observed LongMemEval verification failed: " << e.what() << '\n';
        return 1;
    }
}
