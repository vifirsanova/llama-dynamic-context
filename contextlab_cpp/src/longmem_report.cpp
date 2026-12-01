#include "contextlab/longmem.hpp"
#include "longmem_internal.hpp"
namespace ctxlab {
namespace longmem_detail {
json statistic(const std::vector<double>& x) {
    if (x.empty())
        return {{"n", 0}, {"mean", nullptr}, {"ci_low", nullptr}, {"ci_high", nullptr}};
    auto ci = bootstrap_ci(x, 42, 2000);
    return {{"n", x.size()},
            {"mean", std::accumulate(x.begin(), x.end(), 0.) / x.size()},
            {"ci_low", ci.first},
            {"ci_high", ci.second}};
}
} // namespace longmem_detail
namespace {
double sign_p(const std::vector<double>& x) {
    if (x.empty())
        return NAN;
    double observed = std::abs(std::accumulate(x.begin(), x.end(), 0.));
    std::mt19937_64 rng(42);
    size_t extreme = 0;
    for (size_t d = 0; d < 10000; ++d) {
        double sum = 0;
        for (double a : x)
            sum += (rng() & 1) ? a : -a;
        extreme += std::abs(sum) >= observed - 1e-12;
    }
    return double(extreme + 1) / 10001;
}
std::string number(const json& n, int digits = 4) {
    if (n.is_null())
        return "n/a";
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << n.get<double>();
    return s.str();
}
std::vector<double> group_values(const std::vector<json>& rows, const std::string& field) {
    std::map<std::string, std::vector<double>> g;
    for (const auto& r : rows)
        g[r.at("group")].push_back(r.at("metrics").at(field).is_boolean()
                                       ? double(r.at("metrics").at(field).get<bool>())
                                       : r.at("metrics").at(field).get<double>());
    std::vector<double> x;
    for (const auto& [_, v] : g)
        x.push_back(std::accumulate(v.begin(), v.end(), 0.) / v.size());
    return x;
}
} // namespace
void write_longmem_report(const fs::path& directory) {
    using namespace longmem_detail;
    auto out = fs::absolute(directory);
    auto manifest = read_json(out / "manifest.json");
    if (manifest.value("recipe", "") != LONGMEM_RECIPE)
        throw ConfigError("Not LongMem output");
    auto c = manifest.at("config");
    check_longmem_config(c);
    std::string fp = manifest.at("fingerprint"), build = manifest.at("build");
    c["_expected_build"] = build;
    json selected = json::array();
    if (fs::exists(out / "suite.json"))
        selected = suite(out, fp).at("cases");
    size_t raw_n = 0, format_errors = 0, syntax_errors = 0, limits = 0, prompt_tokens = 0,
           generated_tokens = 0, stores = 0, records = 0, rejected = 0, evictions = 0, raw_audits = 0,
           answer_audits = 0;
    double raw_seconds = 0;
    std::set<std::string> raw_keys, referenced, allowed_answers, allowed_stores, allowed_chunks;
    std::map<std::string, size_t> rejects;
    if (fs::exists(out / "raw"))
        for (const auto& p : fs::directory_iterator(out / "raw")) {
            if (!p.is_regular_file() || p.path().extension() != ".json")
                throw ConfigError("Unexpected raw output");
            auto r = raw_read(c, out, fp, p.path().stem().string());
            raw_keys.insert(r.at("key"));
            ++raw_n;
            ++raw_audits;
            format_errors += !r.at("parse").at("schema_valid").get<bool>();
            syntax_errors += !r.at("parse").at("json_valid").get<bool>();
            limits += r.at("hit_generation_limit").get<bool>();
            raw_seconds += r.at("wall_seconds").get<double>();
            prompt_tokens += r.at("generation").at("prompt_tokens").get<size_t>();
            generated_tokens += r.at("generation").at("generated_tokens").get<size_t>();
        }
    std::vector<json> rows;
    std::map<std::string, json> lookup;
    std::map<std::string, json> meta_by_id;
    std::map<std::string, json> case_by_id;
    std::ostringstream csv;
    csv << "question_id,group,split,type,variant,method,em,f1,refusal,oracle_or_long_full_fits,full_"
           "prompt_tokens,actual_prompt_tokens,evidence_source_recall,answer_seconds,logical_"
           "extraction_seconds,answer_text\n";
    for (const auto& meta : selected) {
        auto q = item(out, fp, meta);
        std::string id = q.at("id");
        meta_by_id[id] = meta;
        case_by_id[id] = {{"type", q.at("type")}, {"unanswerable", q.at("unanswerable")}};
        auto cp = out / "chunks" / (stable_id(id) + ".json");
        allowed_chunks.insert(cp.filename().string());
        json plans;
        if (fs::exists(cp)) {
            auto p = get(cp, fp, "longmem_chunks");
            if (p.at("case_id") != id)
                throw ConfigError("Chunk case mismatch");
            plans = p.at("sources");
            for (const auto& s : plans)
                for (const auto& part : s.at("chunks"))
                    referenced.insert(part.at("key"));
        }
        std::map<std::string, json> snapshots;
        for (const auto* variant : {"oracle_short", "long"}) {
            auto sp = store_path(out, id, variant);
            allowed_stores.insert(sp.filename().string());
            if (fs::exists(sp)) {
                if (plans.is_null())
                    throw ConfigError("Store missing source chunk plan");
                auto p = get(sp, fp, "longmem_store");
                if (p != replay_store(c, out, fp, q, variant, plans))
                    throw ConfigError("General evidence store/source replay mismatch");
                snapshots[variant] = p;
                ++stores;
                if (std::string(variant) == "long") {
                    records += p.at("store").at("records").size();
                    rejected += p.at("store").at("rejected").get<size_t>();
                    evictions += p.at("store").at("evicted").get<size_t>();
                    for (const auto& s : p.at("sources"))
                        for (const auto& x : s.at("validation").at("rejected"))
                            ++rejects[x.at("reason")];
                }
            }
            for (const auto* method : {"baseline", "anchors"}) {
                auto ap = answer_path(out, id, variant, method);
                allowed_answers.insert(ap.filename().string());
                if (!fs::exists(ap))
                    continue;
                auto r = get(ap, fp, "longmem_answer");
                if (r.at("case_id") != id || r.at("question_type") != q.at("type") ||
                    r.at("unanswerable") != q.at("unanswerable") || r.at("variant") != variant ||
                    r.at("method") != method || r.at("group") != meta.at("group") ||
                    r.at("split") != meta.at("split") ||
                    r.at("case_payload_sha256") != sha256(q.dump()) ||
                    r.at("model_sha256") != c.at("model").at("sha256") ||
                    !audit_ok(r.at("audit"), build) ||
                    r.at("metrics") != longmem_score(q, r.at("generation").at("text")))
                    throw ConfigError("Answer case/score/model/CUDA mismatch");
                auto recent = r.at("context").at("recent_sources").get<std::vector<json>>();
                auto facts = r.at("context").at("selected_facts").get<std::vector<json>>();
                auto permitted = sources_for(q, variant);
                size_t previous = 0;
                bool first = true;
                std::set<std::string> actual_source_ids;
                for (const auto& turn : recent) {
                    bool found = false;
                    for (const auto& orig : permitted)
                        if (turn.at("id") == orig.at("id")) {
                            auto copy = turn;
                            bool partial = copy.value("partial_source", false);
                            copy.erase("partial_source");
                            if (partial) {
                                std::string full = orig.at("content"), tail = copy.at("content");
                                if (tail.empty() || tail.size() >= full.size() ||
                                    full.compare(full.size() - tail.size(), tail.size(), tail) != 0)
                                    throw ConfigError("Partial source is not an exact suffix");
                                copy["content"] = orig.at("content");
                            }
                            if (copy != orig)
                                throw ConfigError("Recent prompt source differs from case");
                            size_t t = orig.at("turn");
                            if (!first && t <= previous)
                                throw ConfigError("Recent source chronology changed");
                            previous = t;
                            first = false;
                            if (!partial)
                                actual_source_ids.insert(turn.at("id"));
                            found = true;
                            break;
                        }
                    if (!found)
                        throw ConfigError("Prompt includes a source outside this history variant");
                }
                for (const auto& fact : facts)
                    actual_source_ids.insert(fact.at("source_id"));
                if (r.at("messages") != json(answer_messages(q, recent, facts)) ||
                    r.at("context").at("source_ids_in_prompt") != json(actual_source_ids))
                    throw ConfigError("Prompt differs from deterministic data-only assembly");
                size_t covered = 0;
                for (const auto& evidence : q.at("evidence_source_ids"))
                    covered += actual_source_ids.count(evidence.get<std::string>());
                json recall = q.at("evidence_source_ids").empty()
                                  ? json(nullptr)
                                  : json(double(covered) / q.at("evidence_source_ids").size());
                if (r.at("context").at("evidence_turns_covered") != covered ||
                    r.at("context").at("evidence_turn_source_recall") != recall)
                    throw ConfigError("Recorded source retention metric mismatch");
                if (r.at("generation").at("generated_tokens") !=
                        r.at("generation").at("token_ids").size() ||
                    r.at("generation").at("generated_tokens").get<size_t>() >
                        c.at("evaluation").at("max_new_tokens").get<size_t>())
                    throw ConfigError("Generated answer token bound mismatch");
                if (r.at("generation").at("prompt_tokens") !=
                        r.at("context").at("actual_prompt_tokens") ||
                    r.at("generation").at("prompt_tokens").get<int>() >
                        c.at("evaluation").at("prompt_budget").get<int>())
                    throw ConfigError("Answer prompt ceiling violated");
                if (std::string(method) == "anchors") {
                    if (!snapshots.count(variant))
                        throw ConfigError("Answer store absent");
                    const auto& store = snapshots.at(variant);
                    const auto& ref = r.at("store_ref");
                    if (ref.at("path") != fs::relative(sp, out).generic_string() ||
                        ref.at("payload_sha256") != sha256(store.dump()) ||
                        r.at("logical_extraction_seconds") !=
                            store.at("logical_extraction").at("seconds"))
                        throw ConfigError("Answer store reference/cost mismatch");
                    for (const auto& f : r.at("context").at("selected_facts"))
                        if (std::find(store.at("store").at("records").begin(),
                                      store.at("store").at("records").end(),
                                      f) == store.at("store").at("records").end())
                            throw ConfigError("Selected fact not in recorded store");
                } else if (!r.at("store_ref").is_null() ||
                           !r.at("context").at("selected_facts").empty() ||
                           r.at("logical_extraction_seconds") != 0.0)
                    throw ConfigError("Baseline used hidden memory");
                ++answer_audits;
                lookup[id + "/" + variant + "/" + method] = r;
                rows.push_back(r);
                csv << csv_cell(id) << ',' << csv_cell(r.at("group")) << ',' << csv_cell(r.at("split"))
                    << ',' << csv_cell(r.at("question_type")) << ',' << variant << ',' << method << ','
                    << r.at("metrics").at("exact_match") << ',' << r.at("metrics").at("token_f1") << ','
                    << r.at("metrics").at("lexical_refusal") << ','
                    << r.at("context").at("baseline_full_variant_fits") << ','
                    << r.at("context").at("full_variant_prompt_tokens") << ','
                    << r.at("context").at("actual_prompt_tokens") << ','
                    << r.at("context").at("evidence_turn_source_recall") << ','
                    << r.at("answer_stage_seconds") << ',' << r.at("logical_extraction_seconds") << ','
                    << csv_cell(r.at("generation").at("text")) << '\n';
            }
        }
    }
    auto exact_set = [&](const std::string& dir, const std::set<std::string>& allowed) {
        if (fs::exists(out / dir))
            for (const auto& p : fs::directory_iterator(out / dir))
                if (!p.is_regular_file() || !allowed.count(p.path().filename().string()))
                    throw ConfigError("Unexpected " + dir + " artifact");
    };
    exact_set("answers", allowed_answers);
    exact_set("stores", allowed_stores);
    exact_set("chunks", allowed_chunks);
    for (const auto& k : referenced)
        if (!raw_keys.count(k))
            throw ConfigError("Chunk plan refers to absent raw output");
    bool complete =
        selected.size() > 0 && rows.size() == selected.size() * 4 && stores == selected.size() * 2;
    if (manifest.at("status") == "complete" && !complete)
        throw ConfigError("Complete status but missing expected outputs");
    if (complete && referenced != raw_keys)
        throw ConfigError("Complete run has extra or unreferenced raw artifacts");
    json cells = json::array();
    std::map<std::string, size_t> short_fit;
    std::set<std::string> paired_ids;
    for (const auto& meta : selected) {
        std::string id = meta.at("id");
        bool all = true;
        for (auto v : {"oracle_short", "long"})
            for (auto m : {"baseline", "anchors"})
                all &= lookup.count(id + "/" + v + "/" + m) > 0;
        if (!all)
            continue;
        paired_ids.insert(id);
        if (lookup.at(id + "/oracle_short/baseline").at("context").at("baseline_full_variant_fits"))
            short_fit[id] = 1;
    }
    for (const auto* split : {"all", "dev", "test"})
        for (const auto* cohort : {"all_available", "paired_short_fits"})
            for (const auto* variant : {"oracle_short", "long"})
                for (const auto* method : {"baseline", "anchors"}) {
                    std::vector<json> cell;
                    for (const auto& r : rows) {
                        std::string id = r.at("case_id");
                        if (r.at("variant") != variant || r.at("method") != method ||
                            (std::string(split) != "all" && r.at("split") != split) ||
                            (std::string(cohort) == "paired_short_fits" && !short_fit.count(id)))
                            continue;
                        cell.push_back(r);
                    }
                    if (cell.empty())
                        continue;
                    std::vector<double> f = group_values(cell, "token_f1"),
                                        em = group_values(cell, "exact_match");
                    double answer = 0, logical = 0, context_tokens = 0, recall = 0;
                    size_t rn = 0, unans = 0, ans = 0, refusal = 0, false_refusal = 0;
                    for (const auto& r : cell) {
                        bool unanswerable = r.at("unanswerable"),
                             refused = r.at("metrics").at("lexical_refusal");
                        if (unanswerable) {
                            ++unans;
                            refusal += refused;
                        } else {
                            ++ans;
                            false_refusal += refused;
                        }
                        answer += r.at("answer_stage_seconds").get<double>();
                        logical += r.at("logical_extraction_seconds").get<double>();
                        context_tokens += r.at("generation").at("prompt_tokens").get<double>();
                        auto ev = r.at("context").at("evidence_turn_source_recall");
                        if (!ev.is_null()) {
                            recall += ev.get<double>();
                            ++rn;
                        }
                    }
                    cells.push_back(
                        {{"split", split},
                         {"cohort", cohort},
                         {"variant", variant},
                         {"method", method},
                         {"rows", cell.size()},
                         {"groups", f.size()},
                         {"unanswerable_cases", unans},
                         {"answerable_cases", ans},
                         {"lexical_refusal_rate_unanswerable",
                          unans ? json(double(refusal) / unans) : json(nullptr)},
                         {"lexical_false_refusal_rate_answerable",
                          ans ? json(double(false_refusal) / ans) : json(nullptr)},
                         {"token_f1_group_macro", statistic(f)},
                         {"EM_group_macro", statistic(em)},
                         {"mean_answer_stage_seconds", answer / cell.size()},
                         {"mean_logical_extraction_seconds", logical / cell.size()},
                         {"mean_logical_end_to_end_seconds", (answer + logical) / cell.size()},
                         {"mean_prompt_tokens", context_tokens / cell.size()},
                         {"mean_evidence_turn_source_recall", rn ? json(recall / rn) : json(nullptr)}});
                }
    json contrasts = json::array();
    std::vector<std::vector<double>> contrast_values;
    for (const auto* which : {"short", "long", "length_interaction"}) {
        std::map<std::string, std::vector<double>> groups;
        size_t cases_n = 0;
        for (const auto& id : paired_ids) {
            if (!short_fit.count(id) || meta_by_id.at(id).at("split") != "test")
                continue;
            auto delta = [&](const std::string& v) {
                return lookup.at(id + "/" + v + "/anchors").at("metrics").at("token_f1").get<double>() -
                       lookup.at(id + "/" + v + "/baseline").at("metrics").at("token_f1").get<double>();
            };
            double a = std::string(which) == "short"  ? delta("oracle_short")
                       : std::string(which) == "long" ? delta("long")
                                                      : delta("long") - delta("oracle_short");
            groups[meta_by_id.at(id).at("group")].push_back(a);
            ++cases_n;
        }
        std::vector<double> x;
        for (const auto& [_, g] : groups)
            x.push_back(std::accumulate(g.begin(), g.end(), 0.) / g.size());
        double p = sign_p(x);
        contrasts.push_back({{"contrast", which},
                             {"metric", "token_F1"},
                             {"split", "test"},
                             {"cohort", "paired_short_fits"},
                             {"matched_cases", cases_n},
                             {"paired_group_delta", statistic(x)},
                             {"two_sided_signflip_MC_p", std::isfinite(p) ? json(p) : json(nullptr)},
                             {"Holm_adjusted_p", nullptr}});
        contrast_values.push_back(x);
    }
    std::vector<size_t> order = {0, 1, 2};
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto& x = contrasts[a].at("two_sided_signflip_MC_p");
        const auto& y = contrasts[b].at("two_sided_signflip_MC_p");
        return (x.is_null() ? 2 : x.get<double>()) < (y.is_null() ? 2 : y.get<double>());
    });
    double last = 0;
    for (size_t rank = 0; rank < order.size(); ++rank) {
        auto& r = contrasts[order[rank]];
        if (r.at("two_sided_signflip_MC_p").is_null())
            continue;
        last = std::max(last, std::min(1., (3 - rank) * r.at("two_sided_signflip_MC_p").get<double>()));
        r["Holm_adjusted_p"] = last;
    }
    json by_type = json::array();
    std::set<std::string> types;
    for (const auto& r : rows)
        types.insert(r.at("question_type"));
    for (const auto& type : types)
        for (const auto* variant : {"oracle_short", "long"})
            for (const auto* method : {"baseline", "anchors"}) {
                std::vector<json> cell;
                for (const auto& row : rows)
                    if (row.at("split") == "test" &&
                        short_fit.count(row.at("case_id").get<std::string>()) &&
                        row.at("question_type") == type && row.at("variant") == variant &&
                        row.at("method") == method)
                        cell.push_back(row);
                if (!cell.empty())
                    by_type.push_back(
                        {{"question_type", type},
                         {"split", "test"},
                         {"cohort", "paired_short_fits"},
                         {"variant", variant},
                         {"method", method},
                         {"cases", cell.size()},
                         {"token_f1_group_macro", statistic(group_values(cell, "token_f1"))},
                         {"EM_group_macro", statistic(group_values(cell, "exact_match"))}});
            }
    size_t embedding_count = 0;
    std::ostringstream inventory;
    std::map<std::string, json> inventory_entries;
    if (fs::exists(out / "reports/embedding_cache_inventory.jsonl"))
        for (const auto& entry : read_jsonl(out / "reports/embedding_cache_inventory.jsonl")) {
            if (entry.at("fingerprint") != fp ||
                entry.at("model_sha256") != c.at("model").at("sha256") ||
                !audit_ok(entry.at("audit"), build))
                throw ConfigError("Imported embedding audit inventory mismatch");
            std::string key = entry.at("key"), digest = entry.at("payload_sha256");
            if (key.size() != 64 || key.find_first_not_of("0123456789abcdef") != std::string::npos ||
                digest.size() != 64 || !inventory_entries.emplace(key, entry).second)
                throw ConfigError("Invalid/duplicate embedding inventory entry");
        }
    if (fs::exists(out / "embedding_cache"))
        for (const auto& file : fs::directory_iterator(out / "embedding_cache")) {
            auto entry = get(file.path(), fp, "longmem_embedding");
            if (entry.at("model_sha256") != c.at("model").at("sha256") ||
                !audit_ok(entry.at("audit"), build))
                throw ConfigError("Embedding cache recorded audit mismatch");
            json record = {{"fingerprint", fp},
                           {"key", entry.at("key")},
                           {"text_sha256", entry.at("text_sha256")},
                           {"payload_sha256", sha256(entry.dump())},
                           {"model_sha256", entry.at("model_sha256")},
                           {"audit", entry.at("audit")},
                           {"vectors_excluded_from_bundle_as_regenerable", true}};
            std::string key = entry.at("key");
            if (inventory_entries.count(key) && inventory_entries.at(key) != record)
                throw ConfigError("Concrete embedding cache differs from prior audit inventory");
            inventory_entries[key] = record;
        }
    for (const auto& [_, entry] : inventory_entries) {
        inventory << entry.dump() << '\n';
        ++embedding_count;
    }
    json limitations = json::array(
        {"Preliminary local diagnostics, not official LongMemEval GPT-4o-judged accuracy or human "
         "usefulness.",
         "Oracle-short uses gold evidence-session IDs to construct the variant, never to select memory "
         "or to prompt the extractor. Not a natural short-chat sample.",
         "Long baseline is a rolling transcript window with the same prompt ceiling, not an "
         "unsupported full 115k-token Qwen prefill. Actual retained tokens are reported.",
         "General keys are LLM-proposed; exact copied spans establish provenance, not entailment. Only "
         "exact normalized role/slot versioning; historical versions retained. Only a conservative "
         "explicit English forget-command + exact copied value rule; no general free-form retraction "
         "or secure unlearning.",
         "Primary test contrasts require all four outputs and oracle-short fitting the baseline "
         "ceiling. Coverage/overflow exclusions are outcome-independent and reported.",
         "Groups connect shared evidence-session IDs; shared filler and public benchmark construction "
         "still limit population inference.",
         "2000-draw percentile group bootstrap and 10000-draw paired sign flips; Holm for three "
         "planned F1 contrasts. Descriptive, not a guarantee of statistical significance or causal "
         "generality.",
         "Shared warm caches and unequal actual prompt lengths prevent controlled speed/VRAM advantage "
         "claims. Logical extraction cost is not additional actual generations.",
         "Recorded CUDA placement audits are not independent GPU/hardware/binary certification. No "
         "neural training, external API judge or proprietary-agent comparison."});
    json summary = {
        {"schema", 1},
        {"recipe", LONGMEM_RECIPE},
        {"fingerprint", fp},
        {"run_status", manifest.at("status")},
        {"all_expected_outputs_present", complete},
        {"dataset", c.at("dataset")},
        {"execution", manifest.at("execution")},
        {"expected_answers", selected.size() * 4},
        {"expected_stores", selected.size() * 2},
        {"completed",
         {{"unique_raw_generations", raw_n},
          {"stores", stores},
          {"answers", rows.size()},
          {"paired_four_cell_cases", paired_ids.size()},
          {"paired_oracle_short_fits", short_fit.size()}}},
        {"recorded_positive_CUDA_audits",
         {{"raw", raw_audits},
          {"answers", answer_audits},
          {"all_completed_model_outputs_positive",
           raw_audits + answer_audits > 0 ? json(raw_audits == raw_n && answer_audits == rows.size())
                                          : json(nullptr)}}},
        {"extraction",
         {{"schema_errors", format_errors},
          {"JSON_syntax_errors", syntax_errors},
          {"generation_limit_hits", limits},
          {"actual_unique_wall_seconds", raw_seconds},
          {"prompt_tokens", prompt_tokens},
          {"generated_tokens", generated_tokens},
          {"long_store_records", records},
          {"logical_long_store_rejections", rejected},
          {"rejection_reasons", rejects},
          {"long_store_evictions", evictions},
          {"semantic_precision_recall", nullptr},
          {"semantic_PR_note", "No per-fact semantic gold for these free-form LLM proposals; do not "
                               "reuse the 16-case 84.21% metric"}}},
        {"quality",
         {{"cells", cells},
          {"primary_test_F1_contrasts", contrasts},
          {"by_question_type", by_type},
          {"statistical_unit",
           "case means inside connected evidence-session groups; equal-weight groups"}}},
        {"embedding_cache_entries", embedding_count},
        {"invocations", manifest.at("invocations")},
        {"limitations", limitations}};
    fs::create_directories(out / "reports");
    atomic_json(out / "reports/summary.json", summary);
    atomic_text(out / "reports/answers.csv", csv.str());
    atomic_text(out / "reports/embedding_cache_inventory.jsonl", inventory.str());
    std::ostringstream md;
    md << "# LongMemEval: предварительные локальные результаты\n\nСтатус: **"
       << manifest.at("status").get<std::string>() << "**. Полный набор: **"
       << (complete ? "да" : "нет") << "**.\n\nFingerprint: `" << fp
       << "`\n\nQwen2.5-0.5B-Instruct Q4 → тот же Qwen; одна резидентная модель, без обучения. Новая "
          "general-evidence схема, не прежняя 8-key серия.\n\n";
    md << "## Покрытие\n\n- Raw generations: " << raw_n << "; format errors: " << format_errors
       << "; limit hits: " << limits << ".\n- Stores: " << stores << " / " << selected.size() * 2
       << ". Ответы: " << rows.size() << " / " << selected.size() * 4
       << ".\n- Полные четырёхклеточные пары: " << paired_ids.size()
       << "; из них oracle-short помещается в baseline ceiling: " << short_fit.size()
       << ".\n- Подтверждены записанные positive CUDA audits: " << raw_audits << " raw + "
       << answer_audits << " answers. Это не независимое профилирование.\n\n";
    md << "## Основной held-out test: парные случаи с помещающимся oracle-short\n\n| История | Метод | "
          "Cases / groups | Token F1 macro | EM macro | Mean prompt tokens | Answer stage, s | Logical "
          "E2E, s |\n|---|---|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& x : cells)
        if (x.at("split") == "test" && x.at("cohort") == "paired_short_fits")
            md << '|' << x.at("variant").get<std::string>() << '|' << x.at("method").get<std::string>()
               << '|' << x.at("rows") << " / " << x.at("groups") << '|'
               << number(x.at("token_f1_group_macro").at("mean")) << '|'
               << number(x.at("EM_group_macro").at("mean")) << '|'
               << number(x.at("mean_prompt_tokens"), 1) << '|'
               << number(x.at("mean_answer_stage_seconds")) << '|'
               << number(x.at("mean_logical_end_to_end_seconds")) << "|\n";
    md << "\n## Заранее заданные F1-контрасты\n\n| Контраст | Cases | Δ [95% CI] | Holm p "
          "|\n|---|---:|---:|---:|\n";
    for (const auto& x : contrasts) {
        const auto& s = x.at("paired_group_delta");
        md << '|' << x.at("contrast").get<std::string>() << '|' << x.at("matched_cases") << '|'
           << number(s.at("mean")) << " [" << number(s.at("ci_low")) << "; " << number(s.at("ci_high"))
           << "]|" << number(x.at("Holm_adjusted_p")) << "|\n";
    }
    md << "\nInteraction = (anchors − baseline)long − (anchors − baseline)oracle-short. "
          "Пустые/частичные данные не подтверждают гипотезу. Даже положительный F1-контраст не равен "
          "официальной semantic QA accuracy. Размер выборки не гарантирует значимость.\n\n## "
          "Ограничения\n\n";
    for (const auto& l : limitations)
        md << "- " << l.get<std::string>() << '\n';
    md << "\n## Артефакты\n\n`manifest.json`, `suite.json`, `cases/`, `chunks/`, `raw/`, `stores/`, "
          "`answers/`, `preflight/`, `events.jsonl`, `reports/summary.json`, `reports/answers.csv`. "
          "Автоматический `RESULTS_FOR_ASSISTANT.md` содержит читаемый итог и lossless compressed "
          "payloads. Embedding vectors/веса/исходный downloaded corpus не вкладываются; версии и SHA "
          "фиксируются, выбранные frozen histories включены.\n\nSources: Di Wu et al., *LongMemEval: "
          "Benchmarking Chat Assistants on Long-Term Interactive Memory*, ICLR 2025, "
          "https://arxiv.org/abs/2410.10813 ; "
          "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned .\n";
    atomic_text(out / "reports/RESULTS_RU.md", md.str());
    std::ostringstream html;
    html << "<!doctype html><meta charset='utf-8'><meta name='viewport' "
            "content='width=device-width,initial-scale=1'><title>LongMemEval "
            "report</title><style>body{font:16px "
            "system-ui;background:#0c1222;color:#e2e8f0;padding:24px}pre{white-space:pre-wrap;max-"
            "width:1100px;margin:auto}</style><pre>"
         << html_escape(md.str()) << "</pre>";
    atomic_text(out / "reports/index.html", html.str());
}
} // namespace ctxlab
