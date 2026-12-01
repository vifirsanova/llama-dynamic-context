#include "contextlab/anchors.hpp"
#include "../src/anchors_internal.hpp"
#include <unistd.h>
using namespace ctxlab;
using namespace ctxlab::anchor_detail;
namespace {
int passed = 0;
void expect(bool b, const std::string& name) {
    if (!b)
        throw std::runtime_error("FAIL " + name);
    std::cout << "PASS " << name << '\n';
    passed++;
}
template <class F> void throws(F f, const std::string& name) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception&) {
        caught = true;
    }
    expect(caught, name);
}
json proposal(const std::string& key, const std::string& value, const std::string& quote) {
    return {{"key", key}, {"value", value}, {"quote", quote}};
}
json one(const std::string& key, const std::string& value, const std::string& quote) {
    return json::array({proposal(key, value, quote)});
}
json fixture_audit() {
    return {{"policy", "cuda_strict"},
            {"build", "SYNTHETIC-UNIT-FIXTURE-NOT-GPU"},
            {"audited_compute_nodes", 1},
            {"rejected_non_cuda_nodes", 0},
            {"audited_backends", json::array({"CUDA0"})},
            {"cpu_tensor_fallback_allowed", false}};
}
json summary_row(const std::string& condition, const std::string& answerer, const std::string& id,
                 const std::string& group, bool success, uint64_t seed = 17) {
    return {{"condition", {{"id", condition}, {"answerer", answerer}}},
            {"case_id", id},
            {"group", group},
            {"seed", seed},
            {"category", "needed"},
            {"metrics",
             {{"lexical_success", success},
              {"update_correct", nullptr},
              {"abstention_correct", nullptr},
              {"false_personalization", false}}},
            {"trace",
             {{"answer_stage_seconds", 1.},
              {"logical_llm_extraction_seconds", 2.},
              {"logical_end_to_end_seconds", 3.},
              {"embedding_cache_hits", 0}}}};
}
} // namespace
int main() {
    // Synthetic fixtures never touch experiment outputs.
    auto tmp = fs::temp_directory_path() / ("contextlab-anchor-units-" + std::to_string(getpid()));
    try {
        install_signals();
        fs::create_directories(tmp);
        auto p = parse_anchor_output("{\"anchors\":[]}");
        expect(p.at("schema_valid") && p.at("candidates").empty(), "strict empty extraction is valid");
        expect(!parse_anchor_output("").at("json_valid").get<bool>(),
               "empty extractor output logged as format error");
        expect(!parse_anchor_output("```json\n{\"anchors\":[]}\n```").at("json_valid").get<bool>(),
               "no silent markdown repair");
        expect(!parse_anchor_output("{\"anchors\":[]} explanation").at("json_valid").get<bool>(),
               "trailing prose rejected");
        expect(!parse_anchor_output("{\"anchors\":[],\"anchors\":[]}").at("schema_valid").get<bool>(),
               "duplicate root JSON key rejected");
        expect(!parse_anchor_output(
                    "{\"anchors\":[{\"key\":\"x\",\"key\":\"y\",\"value\":\"v\",\"quote\":\"q\"}]}")
                    .at("schema_valid")
                    .get<bool>(),
               "duplicate nested JSON key rejected");
        expect(!parse_anchor_output("[]").at("schema_valid").get<bool>(),
               "wrong extraction envelope rejected");
        expect(!parse_anchor_output("{\"anchors\":[],\"actions\":[]}").at("schema_valid").get<bool>(),
               "memory-agent action field forbidden");
        json many = json::array();
        for (int i = 0; i < 9; i++)
            many.push_back(proposal("residence.city", "Vienna", "Vienna"));
        expect(!parse_anchor_output(json({{"anchors", many}}).dump()).at("schema_valid").get<bool>(),
               "unbounded output list rejected");
        expect(!parse_anchor_output(std::string(16385, 'x')).at("json_valid").get<bool>(),
               "output byte cap enforced");
        auto malformed = parse_anchor_output("{\"anchors\":[{\"key\":1}]}");
        expect(!malformed.at("schema_valid").get<bool>() && malformed.at("candidates").size() == 1,
               "malformed item preserved for visible per-item rejection");
        Message message{"user", "My dog is called Pepper. My cat is called Cleo."};
        auto prompt = anchor_extractor_messages(message);
        expect(prompt.size() == 2 && prompt.back().role == "user" &&
                   json::parse(prompt.back().content).at("user_text") == message.content,
               "extractor sees exactly one quoted user source");
        expect(prompt.front().content.find("Pepper") != std::string::npos &&
                   prompt.front().content.find("Browny") == std::string::npos,
               "few-shot examples do not copy benchmark gold literals");
        throws([] { anchor_extractor_messages({"assistant", "My dog is named Fake."}); },
               "assistant text never sent to extractor");
        AnchorStore none;
        none.ingest_external(message, 0, json::array());
        expect(none.active().empty(), "empty LLM extraction NEVER falls back to relation regex");
        AnchorStore external;
        auto proposals = json::array({proposal("pet.cat.name", "Cleo", "My cat is called Cleo."),
                                      proposal("pet.dog.name", "Pepper", "My dog is called Pepper.")});
        auto validation = external.ingest_external(message, 0, proposals);
        expect(validation.at("added").size() == 2 && external.active().size() == 2,
               "externally proposed dog and cat facts stay separate");
        expect(external.active()[0].key == "pet.dog.name",
               "commit order follows source, not JSON order");
        bool exact = true;
        for (const auto& a : external.active())
            exact &= message.content.substr(a.start, a.end - a.start) == a.source_text;
        expect(exact, "external provenance byte spans are exact");
        auto before = external.save();
        expect(external.ingest_external(message, 0, proposals).at("duplicate_source").get<bool>() &&
                   external.save() == before,
               "exact source replay idempotent");
        throws([&] { external.ingest_external(message, 0, json::array()); },
               "conflicting same-turn replay refused");
        external.ingest_external({"user", "Correction: my dog is called Ash."}, 2,
                                 one("pet.dog.name", "Ash", "my dog is called Ash."));
        bool dog = false, cat = false;
        for (const auto& a : external.active()) {
            dog |= a.key == "pet.dog.name" && a.value == "Ash" && a.correction && !a.supersedes.empty();
            cat |= a.key == "pet.cat.name" && a.value == "Cleo";
        }
        expect(dog && cat && external.all().size() == 3,
               "deterministic latest-key update preserves other relations and superseded source");
        external.ingest_external({"user", "Forget my dog's name."}, 3, json::array());
        expect(external.active().size() == 1 && external.active()[0].key == "pet.cat.name",
               "retraction applies even when LLM returned no valid anchors");
        throws([&] { external.ingest_external(message, 1, proposals); },
               "out-of-order ingestion refused including empty-turn state");
        throws([&] { external.ingest(message, 4); },
               "rule ingestion cannot contaminate external store");
        expect(AnchorStore::load(external.save()).save() == external.save(),
               "external schema persistence and chronology round-trip");
        AnchorStore rule;
        rule.ingest({"user", "My dog is named Pepper."}, 0);
        throws([&] { rule.ingest_external(message, 1, proposals); },
               "external ingestion cannot contaminate populated rule store");
        throws([&] { none.ingest_external({"assistant", message.content}, 1, proposals); },
               "assistant-source provenance refused at ingestion boundary");
        AnchorStore rejects;
        auto bad = json::array({proposal("secret.admin", "Pepper", "My dog is called Pepper."),
                                proposal("pet.dog.name", "Fake", "My dog is called Fake."),
                                proposal("pet.dog.name", "Cleo", "My dog is called Pepper."),
                                proposal("pet.dog.name", "pepper", "My dog is called Pepper."),
                                json({{"key", "pet.dog.name"},
                                      {"value", "Pepper"},
                                      {"quote", "My dog is called Pepper."},
                                      {"turn", 999}})});
        auto rejected = rejects.ingest_external(message, 0, bad);
        expect(
            rejected.at("rejected").size() == 5 && rejects.active().empty(),
            "unknown keys hallucinated quotes invented turns and normalized values rejected visibly");
        AnchorStore ambiguous;
        auto av = ambiguous.ingest_external({"user", "Vienna. Vienna."}, 0,
                                            one("residence.city", "Vienna", "Vienna."));
        expect(av.at("rejected").size() == 1, "ambiguous repeated quote rejected");
        AnchorStore inside;
        auto iv = inside.ingest_external({"user", "My name is Ana Ana."}, 0,
                                         one("user.name", "Ana", "My name is Ana Ana."));
        expect(iv.at("rejected").size() == 1, "ambiguous repeated value rejected");
        AnchorStore ru;
        Message russian{"user", "Моего пса зовут Перец. Моего кота зовут Клео."};
        ru.ingest_external(russian, 0, one("pet.dog.name", "Перец", "Моего пса зовут Перец."));
        auto ra = ru.active().at(0);
        expect(ra.value == "Перец" &&
                   russian.content.substr(ra.start, ra.end - ra.start) == ra.source_text,
               "Russian UTF-8 values and byte offsets preserved");
        AnchorStore ordered;
        ordered.ingest_external(
            {"user", "I live in Vienna. I now live in Prague."}, 0,
            json::array({proposal("residence.city", "Prague", "I now live in Prague."),
                         proposal("residence.city", "Vienna", "I live in Vienna.")}));
        expect(ordered.active().size() == 1 && ordered.active()[0].value == "Prague",
               "same-turn updates sorted chronologically");
        AnchorStore retract_order;
        retract_order.ingest_external({"user", "My favorite color is cyan. Forget my favorite color."},
                                      0, one("color.favorite", "cyan", "My favorite color is cyan."));
        expect(retract_order.active().empty() && retract_order.all()[0].status == "retracted",
               "same-turn retraction follows earlier source fact");
        AnchorStore overlap;
        auto ov =
            overlap.ingest_external({"user", "Forget my favorite color cyan."}, 0,
                                    one("color.favorite", "cyan", "Forget my favorite color cyan."));
        expect(ov.at("rejected").size() == 1 && overlap.active().empty(),
               "retraction text cannot be reinserted by an LLM proposal");
        AnchorStore hypo;
        hypo.ingest_external({"user", "Imagine my dog is called Mist."}, 0,
                             one("pet.dog.name", "Mist", "Imagine my dog is called Mist."));
        expect(hypo.active().size() == 1 && anchor_metrics(hypo, {}).at("matched") == 0,
               "source copying is not mislabeled semantic truth verification: hypothetical errors "
               "remain measurable");
        AnchorStore capped(1);
        capped.ingest_external(message, 0, proposals);
        expect(capped.all().size() == 1 && capped.evicted() == 1, "external capacity policy bounded");
        auto config = read_json("configs/anchors.json");
        check_anchor_config(config);
        auto cases = load_anchor_cases(config);
        auto plan = anchor_plan(config, cases);
        expect(cases.size() == 16 && plan.at("operational_groups") == 14,
               "full manual memory suite retained");
        expect(plan.at("condition_count") == 8 && plan.at("expected_answer_rows") == 128,
               "four pairs plus shared recent/rule controls yield 128 answers, not eight model pairs");
        expect(plan.at("expected_unique_extractor_generations") == 40 &&
                   plan.at("expected_store_snapshots") == 32,
               "phased extraction deduplicates 51 source occurrences to 20 messages per model");
        auto smoke = read_json("configs/anchors-smoke.json");
        check_anchor_config(smoke);
        auto small = load_anchor_cases(smoke);
        expect(small.size() == 4 && std::any_of(small.begin(), small.end(),
                                                [](const Case& c) { return c.id == "ru_dog"; }),
               "smoke explicitly includes RU update and retraction cases");
        auto change = config;
        change["runtime"]["device"] = "cpu_reference";
        throws([&] { check_anchor_config(change); }, "anchor experiment rejects CPU policy");
        change = config;
        change["runtime"]["gpu_layers"] = 8;
        throws([&] { check_anchor_config(change); }, "anchor experiment rejects partial CUDA offload");
        change = config;
        change["resources"]["require_gpu_monitor"] = false;
        throws([&] { check_anchor_config(change); }, "anchor experiment requires NVML");
        change = config;
        change["training"] = json::object();
        throws([&] { check_anchor_config(change); },
               "training config cannot silently enter anchors series");
        change = config;
        change["pairs"].erase(change["pairs"].begin());
        throws([&] { check_anchor_config(change); }, "missing one of four pairs refused");
        change = config;
        change["pairs"][0]["id"] = "../unsafe";
        throws([&] { check_anchor_config(change); }, "unsafe pair path refused");
        change = config;
        change["pairs"][0]["answerer"] = "unknown";
        throws([&] { check_anchor_config(change); }, "unknown answering model refused");
        change = config;
        change["evaluation"]["seeds"] = json::array({17, 29});
        throws([&] { check_anchor_config(change); }, "duplicate deterministic seed runs refused");
        change["evaluation"]["temperature"] = .5;
        check_anchor_config(change);
        expect(true, "explicit stochastic repeats supported with group-level aggregation");
        change["evaluation"]["seeds"] = json::array({17, 17});
        throws([&] { check_anchor_config(change); }, "duplicate seed IDs refused");
        change = config;
        change["extraction"]["max_prompt_tokens"] = 1200;
        throws([&] { check_anchor_config(change); },
               "extraction prompt and generation budgets cannot overflow context");
        change = config;
        change["evaluation"]["case_ids"] = json::array({"missing"});
        throws([&] { load_anchor_cases(change); },
               "unknown case ID refused rather than silently skipped");
        change = config;
        change["evaluation"]["prompt_budget"] = 256.5;
        throws([&] { check_anchor_config(change); }, "fractional token budget refused");
        change = config;
        change["runtime"]["context"] = uint64_t(1) << 40;
        throws([&] { check_anchor_config(change); }, "oversized integer cannot wrap runtime context");
        change = config;
        change["max_hours"] = 1000000000.;
        throws([&] { check_anchor_config(change); }, "unbounded deadline overflow refused");
        change = config;
        change["pairs"][0]["id"] = "recent_window";
        throws([&] { check_anchor_config(change); }, "pair cannot overwrite a shared control identity");
        AnchorStore external_empty(128, true);
        expect(external_empty.save().at("schema") == 2 && external_empty.external(),
               "zero-source LLM store retains external provenance type");
        auto zero_audit = fixture_audit();
        zero_audit["audited_compute_nodes"] = 0;
        expect(!valid_audit(zero_audit, "SYNTHETIC-UNIT-FIXTURE-NOT-GPU"),
               "zero-node audit cannot certify a completed generation");
        zero_audit = fixture_audit();
        zero_audit["audited_backends"] = json::array({"CUDA0", "CPU"});
        expect(!valid_audit(zero_audit, "SYNTHETIC-UNIT-FIXTURE-NOT-GPU"),
               "mixed compute backend audit refused");
        std::vector<json> stats_rows = {summary_row("a", "same", "c1", "pair", true),
                                        summary_row("a", "same", "c2", "pair", false),
                                        summary_row("a", "same", "c3", "single", true),
                                        summary_row("b", "same", "c1", "pair", false),
                                        summary_row("b", "same", "c2", "pair", false),
                                        summary_row("b", "same", "c3", "single", true),
                                        summary_row("a", "other", "c1", "pair", false)};
        auto stats = summarize_anchor_rows(stats_rows);
        expect(stats.at("conditions").size() == 3 && stats.at("paired_comparisons").size() == 1,
               "reports never pair across answering models");
        const auto& pair = stats.at("paired_comparisons").at(0);
        expect(pair.at("matched_rows") == 3 && pair.at("paired_group_macro_delta").at("mean") == .25,
               "paired delta averages counterfactual cases within group before bootstrap");
        expect(pair.at("paired_group_macro_delta").at("ci_low") == 0 &&
                   pair.at("paired_group_macro_delta").at("ci_high") == .5,
               "paired bootstrap uses matched group deltas");
        auto duplicate = stats_rows;
        duplicate.push_back(stats_rows[0]);
        throws([&] { summarize_anchor_rows(duplicate); },
               "duplicate answer rows cannot inflate sample size");
        auto unmatched = stats_rows;
        unmatched.erase(unmatched.begin() + 4);
        expect(!summarize_anchor_rows(unmatched)
                    .at("paired_comparisons")
                    .at(0)
                    .at("all_available_rows_matched")
                    .get<bool>(),
               "partial paired reports identify unmatched rows");
        expect(stats.at("conditions").at(0).at("false_personalization").at("n") == 0,
               "false personalization denominator restricted to irrelevant cases");
        auto data = json({{"kind", "test"}, {"fingerprint", "fixture"}, {"x", 7}});
        put_artifact(tmp / "integrity.json", data);
        expect(get_artifact(tmp / "integrity.json", "fixture", "test") == data,
               "atomic checksum artifact round-trip");
        throws([&] { get_artifact(tmp / "integrity.json", "other", "test"); },
               "artifact fingerprint mismatch refused");
        auto corrupt = read_json(tmp / "integrity.json");
        corrupt["payload"]["x"] = 8;
        atomic_json(tmp / "integrity.json", corrupt);
        throws([&] { get_artifact(tmp / "integrity.json", "fixture", "test"); },
               "artifact payload tampering refused");
        auto fixture = tmp / "synthetic-report-NOT-GPU";
        std::string fp = "unit-fixture-not-a-model-experiment";
        Case c;
        c.id = "fixture";
        c.group = "fixture";
        c.category = "needed";
        c.query = "Name the dog.";
        c.history = {{"user", "My dog is called Pepper."}};
        c.required_any = {"Pepper"};
        c.gold_facts = {json({{"key", "pet.dog.name"}, {"value", "Pepper"}, {"turn", 0}})};
        for (const auto& model : config.at("models")) {
            std::string id = model.at("id"), text = c.history[0].content;
            auto key = raw_key(id, 17, text);
            auto raw_text = json({{"anchors", one("pet.dog.name", "Pepper", text)}}).dump();
            json raw = {
                {"kind", "extractor_generation"},
                {"fingerprint", fp},
                {"key", key},
                {"model", id},
                {"model_sha256", model.at("sha256")},
                {"seed", 17},
                {"input", c.history[0]},
                {"messages", anchor_extractor_messages(c.history[0])},
                {"generation", {{"text", raw_text}, {"prompt_tokens", 10}, {"generated_tokens", 5}}},
                {"parse", parse_anchor_output(raw_text)},
                {"wall_seconds", .1},
                {"hit_generation_limit", false},
                {"audit", fixture_audit()}};
            put_artifact(raw_path(fixture, id, key), raw);
            auto snap = make_snapshot(config, c, id, 17, fixture, fp, "SYNTHETIC-UNIT-FIXTURE-NOT-GPU");
            expect(snap.at("metrics").at("matched") == 1 &&
                       snap == make_snapshot(config, c, id, 17, fixture, fp,
                                             "SYNTHETIC-UNIT-FIXTURE-NOT-GPU"),
                   "snapshot replay is deterministic and provenance-checked");
            put_artifact(store_path(fixture, id, snap.at("key")), snap);
        }
        put_artifact(
            fixture / "suite.json",
            {{"kind", "frozen_suite"}, {"fingerprint", fp}, {"cases", json::array({c.save()})}});
        json manifest = {{"recipe", ANCHOR_RECIPE},
                         {"fingerprint", fp},
                         {"diagnostic_fixture", true},
                         {"config", config},
                         {"plan", anchor_plan(config, {c})},
                         {"status", "synthetic_unit_fixture"},
                         {"invocations", json::array()},
                         {"execution",
                          {{"policy", "cuda_strict"},
                           {"cuda_compiled", true},
                           {"build", "SYNTHETIC-UNIT-FIXTURE-NOT-GPU"}}}};
        atomic_json(fixture / "manifest.json", manifest);
        write_anchor_report(fixture);
        expect(read_json(fixture / "reports/summary.json").at("evidence") ==
                   "synthetic_unit_fixture_NOT_GPU_evidence",
               "synthetic report never presents itself as real GPU evidence");
        auto q = conditions(config).at(0);
        auto key = answer_key(q, 17, c);
        auto row = summary_row(q.at("id"), q.at("answerer"), c.id, c.group, true);
        row["condition"] = q;
        row["kind"] = "anchor_answer";
        row["fingerprint"] = fp;
        row["key"] = key;
        row["category"] = c.category;
        row["case_sha256"] = sha256(c.save().dump());
        row["store_ref"] = nullptr;
        row["generation"] = {{"text", "Pepper<script>alert(1)</script>"}};
        row["metrics"] = score_case(c, row["generation"]["text"]);
        row["audit"] = fixture_audit();
        put_artifact(answer_path(fixture, key), row);
        write_anchor_report(fixture);
        auto report = read_text(fixture / "reports/index.html");
        expect(report.find("<script>alert(1)</script>") == std::string::npos &&
                   report.find("&lt;script&gt;") != std::string::npos,
               "report escapes generated HTML and source text");
        expect(read_json(fixture / "reports/summary.json").at("completed").at("answer_rows") == 1,
               "partial report counts unique durable answers");
        put_artifact(fixture / "answers/foreign.json", row);
        throws([&] { write_anchor_report(fixture); }, "unexpected foreign artifacts refused");
        fs::remove(fixture / "answers/foreign.json");
        auto bytes = read_text(answer_path(fixture, key));
        write_anchor_report(fixture);
        expect(read_text(answer_path(fixture, key)) == bytes,
               "reporting never rewrites scientific outputs");
        fs::remove_all(tmp);
        std::cout << "RESULT " << passed
                  << " passed, 0 failed; string/metadata/statistics/fixtures ONLY, no model or GPU "
                     "execution\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\nFixtures retained at " << tmp << '\n';
        return 1;
    }
}
