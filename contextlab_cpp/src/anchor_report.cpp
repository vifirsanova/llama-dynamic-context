#include "anchors_internal.hpp"
namespace ctxlab {
namespace {
double mean(const std::vector<double>& x) {
    return x.empty() ? 0 : std::accumulate(x.begin(), x.end(), 0.) / x.size();
}
json group_metric(const std::vector<const json*>& rows, const std::string& name) {
    std::map<std::string, std::vector<double>> groups;
    for (const auto* r : rows)
        if ((name != "false_personalization" || r->at("category") == "irrelevant") &&
            r->at("metrics").contains(name) && !r->at("metrics").at(name).is_null()) {
            const auto& value = r->at("metrics").at(name);
            groups[r->at("group").get<std::string>()].push_back(
                value.is_boolean() ? double(value.get<bool>()) : value.get<double>());
        }
    std::vector<double> values;
    for (const auto& [g, x] : groups)
        values.push_back(mean(x));
    return aggregate(values);
}
std::string number(const json& j, int digits = 3) {
    if (j.is_null())
        return "—";
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << j.get<double>();
    return s.str();
}
std::string interval(const json& j) {
    if (j.at("mean").is_null())
        return "—";
    return number(j.at("mean")) + " [" + number(j.at("ci_low")) + "; " + number(j.at("ci_high")) + "]";
}
void exact_artifact_set(const fs::path& dir, const std::set<fs::path>& expected) {
    if (!fs::exists(dir))
        return;
    for (const auto& p : fs::recursive_directory_iterator(dir))
        if (p.is_regular_file() && p.path().extension() == ".json" && !expected.count(p.path()))
            throw ConfigError("Unexpected artifact in anchor namespace: " + p.path().string());
}
} // namespace
json summarize_anchor_rows(const std::vector<json>& rows) {
    std::map<std::string, std::vector<const json*>> by_condition;
    std::set<std::string> seen;
    for (const auto& r : rows) {
        const auto& q = r.at("condition");
        std::string condition =
            q.at("answerer").get<std::string>() + "/" + q.at("id").get<std::string>();
        std::string key = json::array({condition, r.at("case_id"), r.at("seed")}).dump();
        if (!seen.insert(key).second)
            throw ConfigError("Duplicate case/seed/condition in anchor report");
        by_condition[condition].push_back(&r);
    }
    json summary = {
        {"conditions", json::array()},
        {"paired_comparisons", json::array()},
        {"statistical_unit", "average cases and stochastic seeds within each named operational group; "
                             "percentile paired bootstrap over groups, 500 draws, seed 42"},
        {"limitations", "manual 16-case/14-group suite, not a random population sample; grouped CIs "
                        "are descriptive, not proof of generality; no multiple-testing correction; "
                        "lexical rubric is not human usefulness"}};
    for (const auto& [key, rr] : by_condition) {
        std::set<std::string> cases, groups;
        std::vector<double> success, answer_seconds, extraction_seconds, end_seconds;
        size_t embedding_hits = 0;
        for (const auto* r : rr) {
            cases.insert(r->at("case_id"));
            groups.insert(r->at("group"));
            success.push_back(r->at("metrics").at("lexical_success").get<bool>());
            answer_seconds.push_back(r->at("trace").at("answer_stage_seconds"));
            extraction_seconds.push_back(r->at("trace").at("logical_llm_extraction_seconds"));
            end_seconds.push_back(r->at("trace").at("logical_end_to_end_seconds"));
            embedding_hits += r->at("trace").value("embedding_cache_hits", size_t(0));
        }
        summary["conditions"].push_back(
            {{"condition", rr.front()->at("condition")},
             {"rows", rr.size()},
             {"cases", cases.size()},
             {"groups", groups.size()},
             {"lexical_success_group_macro", group_metric(rr, "lexical_success")},
             {"lexical_success_row_micro", mean(success)},
             {"update_correct", group_metric(rr, "update_correct")},
             {"abstention_correct", group_metric(rr, "abstention_correct")},
             {"false_personalization", group_metric(rr, "false_personalization")},
             {"cost",
              {{"mean_answer_stage_seconds", mean(answer_seconds)},
               {"mean_logical_llm_extraction_seconds", mean(extraction_seconds)},
               {"mean_logical_end_to_end_seconds", mean(end_seconds)},
               {"embedding_cache_hits", embedding_hits},
               {"note", "answer-stage wall includes retrieval/assembly/generation; logical extraction "
                        "is added once per history for end-to-end accounting; shared warm caches and "
                        "unequal tokenizers prevent controlled speed claims"}}}});
    }
    for (auto a = by_condition.begin(); a != by_condition.end(); ++a)
        for (auto b = std::next(a); b != by_condition.end(); ++b) {
            const auto& qa = a->second.front()->at("condition");
            const auto& qb = b->second.front()->at("condition");
            if (qa.at("answerer") != qb.at("answerer"))
                continue; // Never pool or pair answers from different answering models.
            std::map<std::string, const json*> right;
            for (const auto* r : b->second)
                right[json::array({r->at("case_id"), r->at("seed")}).dump()] = r;
            std::map<std::string, std::vector<double>> groups;
            size_t matches = 0;
            for (const auto* left : a->second) {
                auto k = json::array({left->at("case_id"), left->at("seed")}).dump();
                if (!right.count(k))
                    continue;
                const auto& r = *right.at(k);
                if (left->at("group") != r.at("group"))
                    throw ConfigError("Paired case changes group");
                double delta = double(left->at("metrics").at("lexical_success").get<bool>()) -
                               double(r.at("metrics").at("lexical_success").get<bool>());
                groups[left->at("group").get<std::string>()].push_back(delta);
                matches++;
            }
            std::vector<double> delta;
            for (const auto& [g, x] : groups)
                delta.push_back(mean(x));
            summary["paired_comparisons"].push_back(
                {{"answerer", qa.at("answerer")},
                 {"left", qa.at("id")},
                 {"right", qb.at("id")},
                 {"difference", "left minus right"},
                 {"matched_rows", matches},
                 {"all_available_rows_matched",
                  matches == a->second.size() && matches == b->second.size()},
                 {"paired_group_macro_delta", aggregate(delta)}});
        }
    return summary;
}
void write_anchor_report(const fs::path& out) {
    using namespace anchor_detail;
    auto manifest = read_json(out / "manifest.json");
    if (manifest.value("recipe", "") != ANCHOR_RECIPE)
        throw ConfigError("Not an anchors-only output; use its original report command");
    const auto& config = manifest.at("config");
    check_anchor_config(config);
    std::string fp = manifest.at("fingerprint"), build = manifest.at("execution").at("build");
    auto cases = frozen_cases(out, fp);
    auto plan = anchor_plan(config, cases);
    if (plan != manifest.at("plan"))
        throw ConfigError("Frozen plan/manifest mismatch");
    if (manifest.at("execution").value("policy", "") != "cuda_strict" ||
        !manifest.at("execution").value("cuda_compiled", false))
        throw ConfigError("Anchor output does not have a strict-CUDA execution identity");
    json extractors = json::array();
    size_t raw_total = 0, stores_total = 0;
    std::set<fs::path> expected_raw_and_stores;
    for (const auto& model : config.at("models")) {
        std::string id = model.at("id");
        size_t raw_count = 0, errors = 0, truncated = 0, snapshots = 0;
        size_t prompt_tokens = 0, generated_tokens = 0, proposed = 0, rejected = 0;
        size_t matched = 0, extracted = 0, gold = 0;
        double raw_seconds = 0;
        for (const auto& s : config.at("evaluation").at("seeds")) {
            uint64_t seed = s;
            for (const auto& text : user_messages(cases)) {
                auto path = raw_path(out, id, raw_key(id, seed, text));
                expected_raw_and_stores.insert(path);
                if (!fs::exists(path))
                    continue;
                auto raw = read_source(out, fp, id, seed, text, build);
                if (raw.at("model_sha256") != model.at("sha256"))
                    throw ConfigError("Extractor artifact has a different GGUF checksum");
                raw_count++;
                errors += !raw.at("parse").at("schema_valid").get<bool>();
                truncated += raw.at("hit_generation_limit").get<bool>();
                prompt_tokens += raw.at("generation").at("prompt_tokens").get<size_t>();
                generated_tokens += raw.at("generation").at("generated_tokens").get<size_t>();
                raw_seconds += raw.at("wall_seconds").get<double>();
            }
            for (const auto& item : cases) {
                auto path = store_path(out, id, store_key(id, seed, item));
                expected_raw_and_stores.insert(path);
                if (!fs::exists(path))
                    continue;
                auto snapshot = get_artifact(path, fp, "anchor_store");
                // Revalidate against original user bytes, raw outputs and deterministic replay.
                if (snapshot != make_snapshot(config, item, id, seed, out, fp, build))
                    throw ConfigError("Store/source replay mismatch in report");
                snapshots++;
                for (const auto& source : snapshot.at("sources")) {
                    proposed += source.at("validation").at("added").size() +
                                source.at("validation").at("rejected").size();
                    rejected += source.at("validation").at("rejected").size();
                }
                const auto& m = snapshot.at("metrics");
                matched += m.at("matched").get<size_t>();
                extracted += m.at("extracted_active_facts").get<size_t>();
                gold += m.at("gold_active_facts").get<size_t>();
            }
        }
        raw_total += raw_count;
        stores_total += snapshots;
        extractors.push_back(
            {{"model", id},
             {"unique_generations", raw_count},
             {"format_error_generations", errors},
             {"format_error_rate", raw_count ? json(double(errors) / raw_count) : json(nullptr)},
             {"generation_limit_hits", truncated},
             {"completed_store_snapshots", snapshots},
             {"actual_unique_extraction_cost",
              {{"wall_seconds", raw_seconds},
               {"prompt_tokens", prompt_tokens},
               {"generated_tokens", generated_tokens}}},
             {"logical_per_history_validation",
              {{"proposals", proposed},
               {"rejected_proposals", rejected},
               {"note",
                "counts source occurrences in completed case histories, not independent generations"}}},
             {"active_key_value_metrics",
              {{"matched", matched},
               {"extracted", extracted},
               {"gold", gold},
               {"micro_precision", extracted ? json(double(matched) / extracted) : json(nullptr)},
               {"micro_recall", gold ? json(double(matched) / gold) : json(nullptr)},
               {"note", "exact key and case-insensitive value; gold used ONLY after extraction, never "
                        "in prompts; copied spans do not establish semantic truth"}}}});
    }
    exact_artifact_set(out / "extraction", expected_raw_and_stores);
    std::vector<json> rows;
    std::set<fs::path> expected_answers;
    auto cond = conditions(config);
    for (const auto& q : cond)
        for (const auto& s : config.at("evaluation").at("seeds")) {
            uint64_t seed = s;
            for (const auto& item : cases) {
                auto key = answer_key(q, seed, item);
                auto path = answer_path(out, key);
                expected_answers.insert(path);
                if (!fs::exists(path))
                    continue;
                auto r = get_artifact(path, fp, "anchor_answer");
                if (r.at("key") != key || r.at("condition") != q || r.at("seed") != seed ||
                    r.at("case_id") != item.id || r.at("group") != item.group ||
                    r.at("category") != item.category ||
                    r.at("case_sha256") != sha256(item.save().dump()) ||
                    r.at("metrics") != score_case(item, r.at("generation").at("text")) ||
                    !valid_audit(r.at("audit"), build))
                    throw ConfigError("Answer identity/rubric/CUDA audit mismatch");
                if (q.at("kind") == "llm_anchors") {
                    auto sp =
                        store_path(out, q.at("extractor"), store_key(q.at("extractor"), seed, item));
                    auto snapshot = get_artifact(sp, fp, "anchor_store");
                    if (r.at("store_ref").at("payload_sha256") != sha256(snapshot.dump()) ||
                        r.at("store_ref").at("path") != fs::relative(sp, out).generic_string())
                        throw ConfigError("Answer points to a different extraction snapshot");
                } else if (!r.at("store_ref").is_null())
                    throw ConfigError("A control row must not cite an LLM extraction store");
                rows.push_back(std::move(r));
            }
        }
    exact_artifact_set(out / "answers", expected_answers);
    auto quality = summarize_anchor_rows(rows);
    json summary = {
        {"schema", 1},
        {"recipe", ANCHOR_RECIPE},
        {"fingerprint", fp},
        {"run_status", manifest.at("status")},
        {"execution", manifest.at("execution")},
        {"plan", plan},
        {"completed",
         {{"unique_extractor_generations", raw_total},
          {"store_snapshots", stores_total},
          {"answer_rows", rows.size()}}},
        {"all_expected_outputs_present",
         raw_total == plan.at("expected_unique_extractor_generations").get<size_t>() &&
             stores_total == plan.at("expected_store_snapshots").get<size_t>() &&
             rows.size() == plan.at("expected_answer_rows").get<size_t>()},
        {"evidence", manifest.value("diagnostic_fixture", false)
                         ? "synthetic_unit_fixture_NOT_GPU_evidence"
                         : (raw_total + rows.size()
                                ? "recorded_CUDA_execution_artifacts_not_independent_certification"
                                : "no_completed_model_outputs")},
        {"all_completed_model_outputs_have_positive_cuda_audit",
         manifest.value("diagnostic_fixture", false)
             ? json(false)
             : (raw_total + rows.size() ? json(true) : json(nullptr))},
        {"audit_scope",
         "per generation/answer, fail-closed llama compute placement; native embedding "
         "normalize/dot/sample use the existing CUDA backend; not a new GPU hardware certification"},
        {"extractors", extractors},
        {"quality", quality},
        {"invocations", manifest.at("invocations")},
        {"limitations",
         json::array({"Preliminary diagnostic evidence only; frozen models, no reward/gate/HH training "
                      "or evaluation.",
                      "Two 16-case conditions may have the same cached extractor outputs; caches are "
                      "reused deliberately, not counted as independent runs.",
                      "Source-copy validation is structural provenance, NOT an entailment or truth "
                      "verifier; hypothetical/negation mistakes remain measurable extractor errors.",
                      "Original deterministic forget grammar covers favorite color and dog/cat names "
                      "only; logical retraction is not secure erasure or unlearning.",
                      "Retraction removes stored records from retrieval; recent dialogue may still "
                      "contain original text, as in the old assembler.",
                      "Retrieval uses the ANSWERING model's frozen last-token embeddings plus the same "
                      "lexical/intent shortlist for rules and LLM anchors; no agent retrieval.",
                      "Costs include measured raw extraction and answer-stage walls separately. "
                      "Logical end-to-end adds each history's extraction once; actual shared-cache "
                      "cost is reported separately.",
                      "Order/warm-cache/tokenizer effects and no matched standalone baseline prevent "
                      "speed/VRAM advantage claims. Sampled device VRAM is device-wide, not exact "
                      "process-only peak.",
                      "No human ratings or universal semantic-memory benchmark; false personalization "
                      "is only the fixed forbidden-term rubric on irrelevant cases."})}};
    auto reports = out / "reports";
    atomic_json(reports / "summary.json", summary);
    std::ostringstream csv;
    csv << "answerer,condition,rows,groups,lexical_group_macro,ci_low,ci_high,answer_stage_s,logical_"
           "extraction_s,logical_end_to_end_s\n";
    for (const auto& x : quality.at("conditions")) {
        const auto& m = x.at("lexical_success_group_macro");
        const auto& cost = x.at("cost");
        csv << csv_cell(x.at("condition").at("answerer")) << ',' << csv_cell(x.at("condition").at("id"))
            << ',' << x.at("rows") << ',' << x.at("groups") << ',' << number(m.at("mean"), 6) << ','
            << number(m.at("ci_low"), 6) << ',' << number(m.at("ci_high"), 6) << ','
            << number(cost.at("mean_answer_stage_seconds"), 6) << ','
            << number(cost.at("mean_logical_llm_extraction_seconds"), 6) << ','
            << number(cost.at("mean_logical_end_to_end_seconds"), 6) << '\n';
    }
    atomic_text(reports / "conditions.csv", csv.str());
    std::ostringstream html;
    html << "<!doctype html><html lang='ru'><meta charset='utf-8'><meta name='viewport' "
            "content='width=device-width,initial-scale=1'>"
            "<title>ContextLab · Anchors only</title><style>body{font:16px "
            "system-ui;margin:0;background:#0c1222;color:#e2e8f0}"
            "main{max-width:1180px;margin:auto;padding:32px 22px}h1{font-size:32px}h2{margin-top:36px}"
            ".note{border-left:3px solid #5eead4;padding:14px 18px;background:#142033;line-height:1.55}"
            "table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:left;padding:"
            "12px;border-bottom:1px solid #334155}"
            ".scroll{overflow:auto}code,pre{font-size:12px;overflow:auto}summary{cursor:pointer;color:#"
            "5eead4}small{color:#94a3b8}"
            "@media(max-width:650px){main{padding:18px "
            "12px}h1{font-size:25px}td,th{padding:9px}}</style><main>"
            "<small>CONTEXTLAB / C++ / STRICT CUDA / EXTRACTION ONLY</small><h1>Якоря: четыре пары "
            "моделей</h1>"
            "<p>Статус: <b>"
         << html_escape(manifest.at("status")) << "</b> · Ответов " << rows.size() << " / "
         << plan.at("expected_answer_rows") << " · Уникальных вызовов извлечения " << raw_total << " / "
         << plan.at("expected_unique_extractor_generations")
         << "</p><div class='note'>"
            "<b>Предварительные результаты.</b> LLM извлекает факты, но не управляет памятью. "
            "Обновления, отзыв, retrieval и сборка контекста детерминированы. "
            "Нет обучения reward/gate. Невалидный ответ извлекателя не заменяется правилами. "
            "Совпадение цитаты подтверждает источник, но не истинность факта.</div>"
            "<h2>Извлечение и формат</h2><div "
            "class='scroll'><table><tr><th>Извлекатель</th><th>Вызовы</th><th>Ошибки формата</th>"
            "<th>P / R активных key-value</th><th>Фактическое извлечение, с</th><th>Токены prompt / "
            "output</th></tr>";
    for (const auto& x : extractors)
        html << "<tr><td>" << html_escape(x.at("model")) << "</td><td>" << x.at("unique_generations")
             << "</td><td>" << x.at("format_error_generations") << "</td><td>"
             << number(x.at("active_key_value_metrics").at("micro_precision")) << " / "
             << number(x.at("active_key_value_metrics").at("micro_recall")) << "</td><td>"
             << number(x.at("actual_unique_extraction_cost").at("wall_seconds")) << "</td><td>"
             << x.at("actual_unique_extraction_cost").at("prompt_tokens") << " / "
             << x.at("actual_unique_extraction_cost").at("generated_tokens") << "</td></tr>";
    html << "</table></div><h2>Качество ответов</h2><p>Лексическая рубрика; сначала среднее внутри "
            "операционной группы. "
            "Интервалы — описательный bootstrap по группам, не независимые повторы и не человеческая "
            "оценка.</p><div class='scroll'><table>"
            "<tr><th>Отвечающая модель</th><th>Условие</th><th>Строки / группы</th><th>Успех [95% "
            "CI]</th>"
            "<th>Ответный этап, с</th><th>Логический E2E, с</th></tr>";
    for (const auto& x : quality.at("conditions"))
        html << "<tr><td>" << html_escape(x.at("condition").at("answerer")) << "</td><td>"
             << html_escape(x.at("condition").at("id")) << "</td><td>" << x.at("rows") << " / "
             << x.at("groups") << "</td><td>" << interval(x.at("lexical_success_group_macro"))
             << "</td><td>" << number(x.at("cost").at("mean_answer_stage_seconds")) << "</td><td>"
             << number(x.at("cost").at("mean_logical_end_to_end_seconds")) << "</td></tr>";
    html << "</table></div><h2>Парные различия</h2><p>Только одна и та же отвечающая модель, case_id и "
            "seed. "
            "Показано левое условие минус правое; при частичном запуске доступны только "
            "пересечения.</p><div class='scroll'><table>"
            "<tr><th>Модель</th><th>Левое − правое</th><th>Пар</th><th>Δ [95% CI]</th></tr>";
    for (const auto& x : quality.at("paired_comparisons"))
        html << "<tr><td>" << html_escape(x.at("answerer")) << "</td><td>" << html_escape(x.at("left"))
             << " − " << html_escape(x.at("right")) << "</td><td>" << x.at("matched_rows")
             << "</td><td>" << interval(x.at("paired_group_macro_delta")) << "</td></tr>";
    html << "</table></div><h2>Ограничения</h2><ul>";
    for (const auto& l : summary.at("limitations"))
        html << "<li>" << html_escape(l) << "</li>";
    html << "</ul><h2>Детальные ответы и источники</h2>";
    for (const auto& r : rows)
        html << "<details><summary>" << html_escape(r.at("condition").at("answerer")) << " / "
             << html_escape(r.at("condition").at("id")) << " / " << html_escape(r.at("case_id"))
             << " · lexical=" << r.at("metrics").at("lexical_success") << "</summary><pre>"
             << html_escape(r.dump(2)) << "</pre></details>";
    html << "<h2>Provenance</h2><pre>" << html_escape(fp) << "\n"
         << html_escape(manifest.at("execution").dump(2))
         << "</pre><p><small>Полные raw-выходы: extraction/&lt;model&gt;/raw; проверенные "
            "store-снимки: extraction/&lt;model&gt;/stores. "
            "Отчёт не перезапускает модели и не добавляет оценки.</small></p></main></html>";
    atomic_text(reports / "index.html", html.str());
}
} // namespace ctxlab
