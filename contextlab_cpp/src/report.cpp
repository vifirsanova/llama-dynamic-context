#include "contextlab/experiment.hpp"
namespace ctxlab {
namespace {
struct Bucket {
    std::map<std::string, std::vector<double>> success, proxy, nll, mask, wall, update, irrelevant,
        abstention;
    size_t rows = 0;
};
std::vector<double> collapse(const std::map<std::string, std::vector<double>>& m) {
    std::vector<double> v;
    for (auto& [g, a] : m)
        if (!a.empty())
            v.push_back(std::accumulate(a.begin(), a.end(), 0.) / a.size());
    return v;
}
std::string num(const json& j, const std::string& key, int prec = 3) {
    if (!j.contains(key) || j[key].is_null())
        return "—";
    std::ostringstream o;
    o << std::fixed << std::setprecision(prec) << j[key].get<double>();
    return o.str();
}
} // namespace
void write_report(const fs::path& out) {
    if (!fs::exists(out / "manifest.json"))
        return;
    auto manifest = read_json(out / "manifest.json");
    fs::create_directories(out / "reports");
    json summary = {
        {"schema", 1},
        {"run_status", manifest.value("status", "unknown")},
        {"created_utc", manifest.value("created_utc", "")},
        {"updated_utc", utc_now()},
        {"recipe", RECIPE},
        {"execution", manifest.value("execution", json({{"policy", "legacy-unrecorded"}}))},
        {"statistical_unit", "mean over seeds within query, then mean within counterfactual group; "
                             "bootstrap over independent query groups, 500 resamples"},
        {"limitations",
         json::array(
             {"Native frozen-representation BT reward head and Bernoulli score-function training "
              "differ from Transformers LoRA/ST.",
              "No external H2O, SnapKV, SeerAttention or SteeM reproduction is claimed.",
              "Dense attention does not become sparse computation by zeroing scores. Occupancy is not "
              "allocated VRAM or secure erasure.",
              "Memory suite is a small hand-authored diagnostic with lexical scoring, not an "
              "independent quality benchmark. HH is not a personal-memory dataset.",
              "Reward scores are a frozen proxy, not human usefulness. Training and evaluating the "
              "same proxy is not independent evidence.",
              "Full-history diagnostic and persistent KV eviction have different effective context "
              "budgets. Only recent/anchors/oracle/gate bounded prompts are equal-budget controls.",
              "Same alpha is not the same realized mask. Proposed and selfdistill training are not "
              "matched compute. CPU/smoke acceptance does not certify GPU or overnight duration."})},
        {"models", json::array()}};
    std::string csv =
        "model,mode,memory_groups,independent_groups,lexical_success,ci_low,ci_high,update_success,"
        "false_personalization,abstention_success,proxy_reward,reference_nll,mean_mask,wall_seconds\n";
    std::string table, diagnostics;
    std::vector<json> blind_keys;
    json blind = json::array();
    std::map<std::string, Case> suite;
    try {
        for (auto& x : load_cases(expand_path(manifest.at("config").at("evaluation").at("cases"))))
            suite[x.id] = x;
    } catch (...) {
    }
    for (auto& model : manifest.at("config").at("models")) {
        std::string id = model.at("id");
        auto dir = out / id;
        if (!fs::exists(dir / "model.json"))
            continue;
        json mj = {{"id", id}, {"metadata", read_json(dir / "model.json")}, {"modes", json::array()}};
        if (fs::exists(dir / "reward.metrics.json"))
            mj["reward_diagnostics"] = read_json(dir / "reward.metrics.json");
        auto rows = read_jsonl(dir / "results.jsonl", true);
        if (fs::exists(dir / "cuda-preflight.json"))
            mj["cuda_preflight"] = read_json(dir / "cuda-preflight.json");
        size_t audited_cuda_rows = 0;
        std::map<std::string, Bucket> buckets;
        std::map<std::string, std::map<std::string, json>> byquery;
        std::set<std::string> completed;
        for (auto& r : rows) {
            if (!completed.insert(r.at("key")).second)
                continue;
            if (r.at("trace").contains("post_state") &&
                r.at("trace").at("post_state").contains("execution")) {
                auto ex = r.at("trace").at("post_state").at("execution");
                audited_cuda_rows += ex.value("policy", "") == "cuda_strict" &&
                                     ex.value("audited_compute_nodes", 0ULL) > 0 &&
                                     ex.value("rejected_non_cuda_nodes", 1ULL) == 0;
            }
            std::string mode = r.at("mode").at("id"), group = r.at("group"), query = r.at("case_id");
            auto& b = buckets[mode];
            b.rows++;
            double wall = r.at("trace").value("wall_seconds", 0.);
            b.wall[group].push_back(wall);
            auto hs = r.at("generation").at("hook");
            if (hs.value("causal_edges_patched_layers", 0ULL) > 0)
                b.mask[group].push_back(hs.at("mean_mask_all"));
            if (r.at("kind") == "memory") {
                auto m = r.at("metrics");
                b.success[group].push_back(m.at("lexical_success").get<bool>() ? 1 : 0);
                if (!m.at("update_correct").is_null())
                    b.update[group].push_back(m.at("update_correct").get<bool>() ? 1 : 0);
                if (r.at("category") == "irrelevant")
                    b.irrelevant[group].push_back(m.at("false_personalization").get<bool>() ? 1 : 0);
                if (!m.at("abstention_correct").is_null())
                    b.abstention[group].push_back(m.at("abstention_correct").get<bool>() ? 1 : 0);
                byquery[query + "/" + std::to_string(r.at("seed").get<uint64_t>())][mode] = r;
            } else {
                b.proxy[group].push_back(r.at("reward_proxy"));
                b.nll[group].push_back(r.at("chosen_reference_nll"));
            }
        }
        mj["execution_audit"] = {{"completed_unique_rows", completed.size()},
                                 {"rows_with_cuda_only_graph_audit", audited_cuda_rows},
                                 {"all_completed_rows_have_cuda_audit",
                                  !completed.empty() && audited_cuda_rows == completed.size()}};
        for (auto& m : expand_modes(manifest.at("config"))) {
            auto it = buckets.find(m.id);
            if (it == buckets.end())
                continue;
            auto& b = it->second;
            json row = {{"mode", m.save()},
                        {"rows", b.rows},
                        {"lexical_success", aggregate(collapse(b.success))},
                        {"update_success", aggregate(collapse(b.update))},
                        {"false_personalization", aggregate(collapse(b.irrelevant))},
                        {"abstention_success", aggregate(collapse(b.abstention))},
                        {"reward_proxy", aggregate(collapse(b.proxy))},
                        {"reference_nll", aggregate(collapse(b.nll))},
                        {"realized_mask", aggregate(collapse(b.mask))},
                        {"wall_seconds", aggregate(collapse(b.wall))}};
            mj["modes"].push_back(row);
            auto& ls = row["lexical_success"];
            csv += csv_cell(id) + "," + csv_cell(m.id) + "," +
                   std::to_string(collapse(b.success).size()) + "," +
                   std::to_string(ls.at("n").get<int>()) + ",";
            for (auto v :
                 {num(ls, "mean", 6), num(ls, "ci_low", 6), num(ls, "ci_high", 6),
                  num(row["update_success"], "mean", 6), num(row["false_personalization"], "mean", 6),
                  num(row["abstention_success"], "mean", 6), num(row["reward_proxy"], "mean", 6),
                  num(row["reference_nll"], "mean", 6), num(row["realized_mask"], "mean", 6),
                  num(row["wall_seconds"], "mean", 6)})
                csv += v + ",";
            csv.pop_back();
            csv += '\n';
            table += "<tr><td>" + html_escape(id) + "</td><td><code>" + html_escape(m.id) +
                     "</code></td><td>" + std::to_string(ls.at("n").get<int>()) + "</td><td>" +
                     num(ls, "mean") + " <small>[" + num(ls, "ci_low") + ", " + num(ls, "ci_high") +
                     "]</small></td><td>" + num(row["realized_mask"], "mean") + "</td><td>" +
                     num(row["reward_proxy"], "mean") + "</td><td>" +
                     num(row["wall_seconds"], "mean", 2) + "</td></tr>";
        }
        // Paired differences use shared query GROUPS, not unpaired seed counts.
        mj["paired_comparisons"] = json::array();
        for (auto methods : {std::pair<std::string, std::string>{"semantic_anchors", "recent_window"},
                             {"oracle_anchors", "recent_window"},
                             {"gate_proposed_a0.50", "gate_selfdistill_a0.50"}}) {
            std::map<std::string, std::vector<double>> diffs;
            for (auto& [q, methods_rows] : byquery)
                if (methods_rows.count(methods.first) && methods_rows.count(methods.second)) {
                    auto& a = methods_rows.at(methods.first);
                    auto& b = methods_rows.at(methods.second);
                    double x = a.at("metrics").at("lexical_success").get<bool>() ? 1 : 0,
                           y = b.at("metrics").at("lexical_success").get<bool>() ? 1 : 0;
                    diffs[a.at("group")].push_back(x - y);
                    std::string comparison =
                        stable_id(id + "/" + q + "/" + methods.first + methods.second);
                    bool flip = hash64(comparison) % 2;
                    auto& A = flip ? b : a;
                    auto& B = flip ? a : b;
                    std::string caseid = a.at("case_id");
                    blind.push_back(
                        {{"comparison_id", comparison},
                         {"model", id},
                         {"question", suite.count(caseid) ? suite.at(caseid).query : caseid},
                         {"source_history",
                          suite.count(caseid) ? json(suite.at(caseid).history) : json::array()},
                         {"answer_A", A.at("generation").at("text")},
                         {"answer_B", B.at("generation").at("text")},
                         {"choice", ""},
                         {"choices", {"A", "B", "tie", "invalid"}},
                         {"judge_id", ""}});
                    blind_keys.push_back({{"comparison_id", comparison},
                                          {"model", id},
                                          {"case_id", caseid},
                                          {"group", a.at("group")},
                                          {"method_A", A.at("mode").at("id")},
                                          {"method_B", B.at("mode").at("id")}});
                }
            mj["paired_comparisons"].push_back({{"method_a", methods.first},
                                                {"method_b", methods.second},
                                                {"metric", "lexical_success difference a-b"},
                                                {"difference", aggregate(collapse(diffs))}});
        }
        if (fs::exists(dir / "evaluation.complete.json"))
            mj["evaluation"] = read_json(dir / "evaluation.complete.json");
        else
            mj["evaluation"] = {{"complete", false}};
        summary["models"].push_back(mj);
    }
    atomic_json(out / "reports/summary.json", summary);
    atomic_text(out / "reports/summary.csv", csv);
    bool filled = false;
    if (fs::exists(out / "reports/blind_ratings.json")) {
        for (auto& r : read_json(out / "reports/blind_ratings.json"))
            filled |= !r.value("choice", "").empty();
    }
    if (!filled)
        atomic_json(out / "reports/blind_ratings.json", blind);
    else
        atomic_json(out / "reports/blind_ratings_pending.json", blind);
    atomic_json(out / "reports/blind_private_key.json", blind_keys);
    std::string warnings;
    for (auto& w : summary["limitations"])
        warnings += "<li>" + html_escape(w) + "</li>";
    std::string html =
        "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' "
        "content='width=device-width,initial-scale=1'><title>ContextLab · experiment "
        "report</"
        "title><style>*{box-sizing:border-box}body{margin:0;background:#f2f3f0;color:#182720;font:15px/"
        "1.55 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:48px "
        "4vw}header{border-top:5px solid "
        "#1d523e;padding-top:24px;display:flex;align-items:start;justify-content:space-between}h1{font-"
        "size:42px;letter-spacing:-2px;margin:0}h2{font-size:23px}.eyebrow{letter-spacing:2px;font-"
        "size:11px;color:#4d675b;text-transform:uppercase}.status{padding:7px "
        "14px;border-radius:30px;background:#dbe9de;color:#214b36}section{background:white;border:1px "
        "solid "
        "#dce1d9;border-radius:12px;padding:25px;margin-top:28px;overflow:auto}table{border-collapse:"
        "collapse;width:100%;font-size:13px;white-space:nowrap}th{text-align:left;font-size:10px;"
        "letter-spacing:1px;text-transform:uppercase;color:#637669}td,th{padding:13px;border-bottom:"
        "1px solid "
        "#edf0eb}small{color:#74877a}code{font-size:12px}.note{max-width:950px;color:#53645a}.warn{"
        "background:#fcf8e9;border-color:#e8dcb2}footer{margin-top:28px;color:#728074;font-size:12px}</"
        "style><main><header><div><div class='eyebrow'>ContextLab / reproducible native "
        "experiments</div><h1>Context, under control.</h1><p class='note'>Frozen quantized language "
        "models · real pre-softmax interventions · source-grounded anchors</p></div><span "
        "class='status'>" +
        html_escape(manifest.value("status", "unknown")) +
        "</span></header><section><div class='eyebrow'>Measured, not inferred</div><h2>Evaluation "
        "matrix</h2><p class='note'>Success uses a small lexical diagnostic. Intervals are "
        "bootstrapped over query groups after collapsing seeds; they do not establish general model "
        "quality. Mask means include protected current-block edges in patched "
        "layers.</p><table><thead><tr><th>Model</th><th>Mode</th><th>Groups</th><th>Lexical success / "
        "95% CI</th><th>Actual mask</th><th>Reward proxy</th><th>Wall sec / "
        "query</th></tr></thead><tbody>" +
        table +
        "</tbody></table></section><section class='warn'><div class='eyebrow'>Read before "
        "interpreting</div><h2>Boundaries of the evidence</h2><ul>" +
        warnings + "</ul></section><section><h2>Reproducibility</h2><p>Run fingerprint <code>" +
        html_escape(manifest.at("fingerprint")) + "</code></p><p>llama.cpp <code>" +
        std::string(LLAMA_COMMIT) +
        "</code></p><p>Execution identity:</p><pre "
        "style='white-space:pre-wrap;word-break:break-word'>" +
        html_escape(summary.at("execution").dump(2)) +
        "</pre><p>Machine-readable companions: summary.json, summary.csv, per-model "
        "results.jsonl, checkpoints and event log. Blind rating sheets contain no filled human "
        "judgments.</p></section><footer>Updated " +
        utc_now() + " · " + std::string(RECIPE) +
        " · This file is self-contained and has no external resources.</footer></main></html>";
    atomic_text(out / "reports/index.html", html);
}
} // namespace ctxlab
