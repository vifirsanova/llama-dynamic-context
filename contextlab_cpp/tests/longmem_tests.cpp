#include "contextlab/longmem.hpp"
#include "../src/longmem_internal.hpp"
#include <unistd.h>
using namespace ctxlab;
using namespace ctxlab::longmem_detail;
namespace {
int passed = 0;
void expect(bool pass, const std::string& name) {
    if (!pass)
        throw std::runtime_error("FAIL " + name);
    ++passed;
    std::cout << "PASS " << name << '\n';
}
template <class F> void throws(F action, const std::string& name) {
    bool caught = false;
    try {
        action();
    } catch (const std::exception&) {
        caught = true;
    }
    expect(caught, name);
}
json source(const std::string& id, const std::string& text, const std::string& role = "user",
            size_t turn = 0) {
    return {{"id", id},
            {"session_id", "synthetic-session"},
            {"date", "2024/01/01"},
            {"role", role},
            {"turn", turn},
            {"content", text}};
}
json one(const std::string& key, const std::string& value, const std::string& quote) {
    return json::array({{{"key", key}, {"value", value}, {"quote", quote}}});
}
json audit() {
    return {{"policy", "cuda_strict"},
            {"build", "SYNTHETIC-UNIT-NOT-GPU"},
            {"audited_compute_nodes", 1},
            {"rejected_non_cuda_nodes", 0},
            {"audited_backends", json::array({"CUDA0"})},
            {"cpu_tensor_fallback_allowed", false},
            {"gate_or_reward_training_used", false}};
}
} // namespace
int main() {
    auto tmp = fs::temp_directory_path() / ("contextlab-longmem-units-" + std::to_string(getpid()));
    try {
        fs::create_directories(tmp);
        auto c = read_json("configs/longmem.json");
        check_longmem_config(c);
        expect(longmem_plan(c).at("matrix").size() == 4, "four paired conditions and pinned config");
        expect(c.at("evaluation").at("case_limit") == 0 && c.at("evaluation").at("split") == "all",
               "all 500 QA main config, no hidden first-N shrink");
        for (const auto* change :
             {"cpu", "offload", "judge", "seed", "temperature", "revision", "capacity", "overflow"}) {
            auto bad = c;
            std::string t = change;
            if (t == "cpu")
                bad["runtime"]["device"] = "cpu_reference";
            if (t == "offload")
                bad["runtime"]["gpu_layers"] = 0;
            if (t == "judge")
                bad["model"]["id"] = "other";
            if (t == "seed")
                bad["seed"] = -1;
            if (t == "temperature")
                bad["extraction"]["temperature"] = .1;
            if (t == "revision")
                bad["dataset"]["revision"] = "main";
            if (t == "capacity")
                bad["evaluation"]["capacity"] = 100000;
            if (t == "overflow")
                bad["evaluation"]["prompt_budget"] = 32768;
            throws([&] { check_longmem_config(bad); }, "reject invalid protocol: " + t);
        }
        expect(longmem_parse("{\"anchors\":[]}").at("schema_valid"), "valid empty memory output");
        for (const auto& text : {"", "```json\n{\"anchors\":[]}\n```", "{\"anchors\":[]} trailing",
                                 "{\"anchors\":[],\"anchors\":[]}", "{\"actions\":[]}", "[]",
                                 "{\"anchors\":[{\"key\":1}]}"})
            expect(!longmem_parse(text).at("schema_valid").get<bool>(),
                   "strict parser: " + std::string(text).substr(0, 45));
        auto prompt = longmem_extractor_messages("assistant", "A flight leaves at 7.");
        auto data = json::parse(prompt.back().content);
        expect(data.size() == 2 && data.at("source_role") == "assistant" &&
                   data.at("text") == "A flight leaves at 7.",
               "extractor sees source only, including assistant attribution");
        throws([&] { longmem_extractor_messages("system", "x"); },
               "system turns not extractor sources");
        expect(raw_key(c, "user", "x") != raw_key(c, "assistant", "x"), "raw cache is role-aware");
        LongMemory m(16);
        auto s = source("0", "The flight leaves at 7. I live in Paris.");
        auto p = one("user.flight.departure", "7", "The flight leaves at 7.");
        auto v = m.ingest(s, p);
        expect(v.at("added").size() == 1 && m.records[0].at("key") == "user.flight.departure",
               "arbitrary fact types beyond old eight-key schema");
        expect(m.records[0].at("start_byte") == 0 && m.records[0].at("end_byte") == 23,
               "exact source offsets retained");
        expect(m.ingest(s, p).at("duplicates") == 1, "overlap duplicate not another fact");
        expect(m.ingest(s, one("k", "London", "I live in London.")).at("rejected").size() == 1,
               "hallucinated source rejected");
        expect(m.ingest(s, p, 24, 39).at("rejected")[0].at("reason") == "not-inside-extractor-chunk",
               "cannot borrow evidence from elsewhere in same turn");
        m.ingest(s, one("user.residence.city", "Paris", "I live in Paris."));
        auto later = source("1", "I now live in Berlin.", "user", 1);
        m.ingest(later, one("user.residence.city", "Berlin", "I now live in Berlin."));
        expect(m.records[1].at("status") == "superseded" && m.records[2].at("status") == "latest",
               "exact role/slot update is chronological, old evidence retained");
        m.ingest(source("2", "I live in Rome.", "assistant", 2),
                 one("user.residence.city", "Rome", "I live in Rome."));
        expect(m.records[2].at("status") == "latest" && m.records[3].at("role") == "assistant",
               "assistant claim does not overwrite user attribution");
        m.ingest(source("3", "Please forget Berlin.", "user", 3), json::array());
        expect(m.records[2].at("status") == "retracted" && m.retractions.size() == 1,
               "deterministic explicit-value forget with provenance");
        expect(LongMemory::load(m.save()).save() == m.save(), "memory checkpoint exact roundtrip");
        expect(m.ingest(source("4", "Blue Blue"), one("k", "Blue", "Blue"))
                       .at("rejected")[0]
                       .at("reason") == "ambiguous-source-span",
               "ambiguous repeated quotes rejected");
        auto malformed = one("k", "7", "The flight leaves at 7.");
        malformed[0]["action"] = "delete-all";
        expect(m.ingest(s, malformed).at("rejected").size() == 1, "LLM cannot send memory actions");
        LongMemory small(2);
        for (size_t i = 0; i < 3; ++i) {
            auto text = "value " + std::to_string(i);
            small.ingest(source(std::to_string(i), text, "user", i),
                         one("slot", std::to_string(i), text));
        }
        expect(small.records.size() == 2 && small.evicted == 1,
               "bounded memory evicts historical records first");
        std::string multi;
        for (size_t i = 0; i < 1000; ++i)
            multi += "Привет 🌍 日本語! ";
        auto src = source("unicode", multi);
        auto parts = longmem_chunks(src, 256);
        size_t covered = 0;
        for (const auto& part : parts) {
            size_t a = part.at("begin"), b = part.at("end");
            expect(a <= covered && part.at("text") == multi.substr(a, b - a) &&
                       json::parse(json(part.at("text")).dump()) == part.at("text"),
                   "UTF8 source-preserving chunk");
            covered = b;
        }
        expect(covered == multi.size(), "chunking drops no input bytes");
        auto cc = c;
        cc["extraction"]["chunk_bytes"] = 256;
        cc["extraction"]["max_prompt_tokens"] = 180;
        auto adaptive =
            longmem_token_chunks(source("dense", std::string(1000, 'x')), cc, [](const auto& messages) {
                return json::parse(messages.back().content)
                    .at("text")
                    .template get<std::string>()
                    .size();
            });
        expect(adaptive.size() > 4 &&
                   std::all_of(adaptive.begin(), adaptive.end(),
                               [](const auto& a) {
                                   return a.at("prompt_tokens").template get<size_t>() <= 180;
                               }),
               "token-aware splitting, not source truncation");
        auto meta = json::array({{{"id", "a"}, {"answer_session_ids", json::array({"A"})}},
                                 {{"id", "b"}, {"answer_session_ids", json::array({"A", "B"})}},
                                 {{"id", "c"}, {"answer_session_ids", json::array({"B"})}},
                                 {{"id", "d"}, {"answer_session_ids", json::array({"D"})}}});
        auto split = longmem_cluster_splits(meta, 1);
        expect(split[0].at("group") == split[2].at("group") &&
                   split[0].at("split") == split[2].at("split"),
               "transitive shared evidence sessions cannot cross dev/test");
        expect(longmem_cluster_splits(meta, 1) == split, "split deterministic without model outcomes");
        json qa = {{"answer", "The Red Book"}, {"unanswerable", false}};
        expect(longmem_score(qa, "red book.").at("exact_match"),
               "local English article/punctuation normalization");
        expect(std::abs(longmem_score(qa, "red").at("token_f1").get<double>() - 2. / 3) < 1e-8,
               "multiset token F1");
        expect(!longmem_score(qa, "").at("exact_match").get<bool>() &&
                   longmem_score(qa, "").at("token_f1") == 0.0,
               "empty answer never credited as success");
        qa["unanswerable"] = true;
        expect(longmem_score(qa, "I do not know.").at("refusal_on_unanswerable"),
               "explicit lexical abstention metric, not semantic judge");
        auto au = audit();
        expect(audit_ok(au, "SYNTHETIC-UNIT-NOT-GPU"), "synthetic fixture audit shape only");
        au["audited_compute_nodes"] = 0;
        expect(!audit_ok(au, "SYNTHETIC-UNIT-NOT-GPU"), "zero-node recorded audit rejected");
        au = audit();
        au["audited_backends"].push_back("CPU");
        expect(!audit_ok(au, "SYNTHETIC-UNIT-NOT-GPU"), "mixed CPU backend audit rejected");
        json payload = {{"fingerprint", "fp"}, {"kind", "test"}, {"value", "данные"}};
        put(tmp / "envelope.json", payload);
        expect(get(tmp / "envelope.json", "fp", "test") == payload, "SHA envelope roundtrip");
        throws([&] { get(tmp / "envelope.json", "foreign", "test"); }, "foreign fingerprint rejected");
        auto bad = read_json(tmp / "envelope.json");
        bad["payload"]["value"] = "tamper";
        atomic_json(tmp / "envelope.json", bad);
        throws([&] { get(tmp / "envelope.json", "fp", "test"); }, "payload tampering detected");
        auto native = tmp / "bundle-native";
        fs::create_directories(native);
        atomic_json(native / "manifest.json", {{"recipe", LONGMEM_RECIPE},
                                               {"fingerprint", "SYNTHETIC-BUNDLE-NOT-INFERENCE"},
                                               {"status", "paused"}});
        std::string repeated;
        for (size_t i = 0; i < 1000; ++i)
            repeated += "Long source 日本語 and русский.\n";
        atomic_json(native / "data.json",
                    {{"long", repeated}, {"order", json::array({1, true, nullptr, "x"})}});
        atomic_text(native / "readme.txt", "Text with CRLF\r\nand NUL " + std::string(1, '\0') + "!\n");
        atomic_text(native / "events.jsonl",
                    json({{"value", repeated}}).dump() + "\n" + json({{"next", 1}}).dump() + "\n");
        atomic_text(native / "reports/empty.jsonl", "");
        std::map<std::string, std::string> hashes;
        for (const auto& f : fs::recursive_directory_iterator(native))
            if (f.is_regular_file())
                hashes[fs::relative(f.path(), native).generic_string()] = file_sha256(f.path());
        write_results_bundle(native);
        auto bundle = native / "RESULTS_FOR_ASSISTANT.md";
        unpack_results_bundle(bundle, tmp / "restored");
        bool same = true;
        for (const auto& [path, hash] : hashes)
            same &= file_sha256(tmp / "restored" / path) == hash;
        expect(same, "one-Markdown gzip/base64 typed dictionary restores EVERY original native byte");
        expect(fs::file_size(bundle) < repeated.size(), "bundle deduplicates repeated source strings");
        throws([&] { unpack_results_bundle(bundle, tmp / "restored"); },
               "cannot overwrite nonempty restore directory");
        auto corrupt = read_text(bundle);
        auto at = corrupt.find("Gzip SHA256: `") + 14;
        corrupt[at] = corrupt[at] == 'a' ? 'b' : 'a';
        atomic_text(tmp / "corrupt.md", corrupt);
        throws([&] { unpack_results_bundle(tmp / "corrupt.md", tmp / "bad-restore"); },
               "corrupt compressed bundle rejected");
        // Synthetic metadata-only four-cell fixture. NEVER presented as a hardware or QA run.
        auto run = tmp / "synthetic-report";
        const std::string fp = "UNIT-ONLY-NOT-INFERENCE", build = "SYNTHETIC-UNIT-NOT-GPU";
        auto rc = c;
        rc["_expected_build"] = build;
        auto raw_source = source("0:0", "I live in Paris.");
        raw_source["has_answer"] = true;
        json q = {{"kind", "longmem_case"},
                  {"fingerprint", fp},
                  {"id", "fixture"},
                  {"type", "single-session-user"},
                  {"question", "Where do I live?"},
                  {"question_date", "2024/01/02"},
                  {"answer", "Paris"},
                  {"unanswerable", false},
                  {"sources", json::array({raw_source})},
                  {"oracle_source_ids", json::array({"0:0"})},
                  {"evidence_source_ids", json::array({"0:0"})}};
        json cm = {{"id", "fixture"},
                   {"path", "cases/fixture.json"},
                   {"payload_sha256", sha256(q.dump())},
                   {"group", "fixture-group"},
                   {"split", "test"}};
        put(run / "cases/fixture.json", q);
        put(run / "suite.json",
            {{"kind", "longmem_suite"}, {"fingerprint", fp}, {"cases", json::array({cm})}});
        atomic_json(run / "manifest.json", {{"recipe", LONGMEM_RECIPE},
                                            {"fingerprint", fp},
                                            {"config", c},
                                            {"build", build},
                                            {"execution", {{"synthetic_unit_fixture_NOT_GPU", true}}},
                                            {"status", "complete"},
                                            {"invocations", json::array()}});
        auto rawtext =
            json({{"anchors", one("user.residence.city", "Paris", "I live in Paris.")}}).dump();
        auto key = raw_key(rc, "user", raw_source.at("content"));
        json generation = {{"text", rawtext},
                           {"prompt_tokens", 100},
                           {"generated_tokens", 0},
                           {"token_ids", json::array()}};
        json raw = {{"kind", "longmem_raw"},
                    {"fingerprint", fp},
                    {"key", key},
                    {"seed", c.at("seed")},
                    {"input", {{"role", "user"}, {"content", raw_source.at("content")}}},
                    {"messages", longmem_extractor_messages("user", raw_source.at("content"))},
                    {"parse", longmem_parse(rawtext)},
                    {"generation", generation},
                    {"model_sha256", c.at("model").at("sha256")},
                    {"audit", audit()},
                    {"wall_seconds", 1.},
                    {"hit_generation_limit", false}};
        put(run / "raw" / (key + ".json"), raw);
        json plans =
            json::array({{{"source_id", "0:0"},
                          {"chunks", json::array({{{"begin", 0}, {"end", 16}, {"key", key}}})}}});
        put(run / "chunks" / (stable_id("fixture") + ".json"), {{"kind", "longmem_chunks"},
                                                                {"fingerprint", fp},
                                                                {"case_id", "fixture"},
                                                                {"sources", plans}});
        for (const auto* variant : {"oracle_short", "long"}) {
            auto snapshot = replay_store(rc, run, fp, q, variant, plans);
            auto sp = store_path(run, "fixture", variant);
            put(sp, snapshot);
            for (const auto* method : {"baseline", "anchors"}) {
                bool memory = std::string(method) == "anchors";
                auto facts = memory ? snapshot.at("store").at("records") : json::array();
                auto recent = json::array({raw_source});
                auto g = generation;
                g["text"] = memory ? "Paris" : "I do not know.";
                json trace = {{"actual_prompt_tokens", 100},
                              {"full_variant_prompt_tokens", 200},
                              {"baseline_full_variant_fits", true},
                              {"recent_sources", recent},
                              {"source_ids_in_prompt", json::array({"0:0"})},
                              {"selected_facts", facts},
                              {"evidence_turns_covered", 1},
                              {"evidence_turn_source_recall", 1.0}};
                json row = {{"kind", "longmem_answer"},
                            {"fingerprint", fp},
                            {"case_id", "fixture"},
                            {"question_type", q.at("type")},
                            {"unanswerable", false},
                            {"variant", variant},
                            {"method", method},
                            {"group", "fixture-group"},
                            {"split", "test"},
                            {"case_payload_sha256", sha256(q.dump())},
                            {"model_sha256", c.at("model").at("sha256")},
                            {"audit", audit()},
                            {"metrics", longmem_score(q, g.at("text"))},
                            {"generation", g},
                            {"context", trace},
                            {"messages", answer_messages(q, recent.get<std::vector<json>>(),
                                                         facts.get<std::vector<json>>())},
                            {"store_ref", memory
                                              ? json({{"path", fs::relative(sp, run).generic_string()},
                                                      {"payload_sha256", sha256(snapshot.dump())}})
                                              : json(nullptr)},
                            {"logical_extraction_seconds", memory ? 1. : 0.},
                            {"answer_stage_seconds", 1.}};
                put(answer_path(run, "fixture", variant, method), row);
            }
        }
        auto embedding_key = sha256("synthetic-embedding-key");
        put(run / "embedding_cache" / (embedding_key + ".json"),
            {{"kind", "longmem_embedding"},
             {"fingerprint", fp},
             {"key", embedding_key},
             {"text_sha256", sha256("synthetic text")},
             {"model_sha256", c.at("model").at("sha256")},
             {"vector", json::array({1., 0., 0.})},
             {"audit", audit()}});
        write_longmem_report(run);
        auto summary = read_json(run / "reports/summary.json");
        expect(summary.at("all_expected_outputs_present") && summary.at("completed").at("answers") == 4,
               "synthetic four-cell report validates raw→store→answer dependencies");
        expect(summary.at("quality")
                           .at("primary_test_F1_contrasts")[0]
                           .at("paired_group_delta")
                           .at("mean") == 1.0 &&
                   summary.at("quality")
                           .at("primary_test_F1_contrasts")[2]
                           .at("paired_group_delta")
                           .at("mean") == 0.0,
               "paired F1 contrasts and length interaction computed from matched cases");
        auto ap = answer_path(run, "fixture", "long", "anchors");
        auto row = get(ap, fp, "longmem_answer"), tampered = row;
        tampered["metrics"]["token_f1"] = 0.;
        put(ap, tampered);
        throws([&] { write_longmem_report(run); },
               "report recomputes scores instead of trusting summary flags");
        put(ap, row);
        tampered = row;
        tampered["messages"][1]["content"] = "Secret gold: Paris";
        put(ap, tampered);
        throws([&] { write_longmem_report(run); },
               "prompt must exactly match annotation-free deterministic assembly");
        put(ap, row);
        auto sp = store_path(run, "fixture", "long");
        auto saved = get(sp, fp, "longmem_store"), changed = saved;
        changed["store"]["records"][0]["value"] = "London";
        put(sp, changed);
        throws([&] { write_longmem_report(run); },
               "rehashed but false store rejected by raw/source replay");
        put(sp, saved);
        fs::remove(ap);
        throws([&] { write_longmem_report(run); }, "complete status cannot hide missing answer");
        put(ap, row);
        write_longmem_report(run);
        write_results_bundle(run);
        unpack_results_bundle(run / "RESULTS_FOR_ASSISTANT.md", tmp / "report-restored");
        write_longmem_report(tmp / "report-restored");
        expect(read_json(tmp / "report-restored/reports/summary.json").at("completed") ==
                   summary.at("completed"),
               "report regenerates after one-file export/import without model forward");
        expect(read_json(tmp / "report-restored/reports/summary.json").at("embedding_cache_entries") ==
                       1 &&
                   !fs::exists(tmp / "report-restored/embedding_cache"),
               "recorded embedding audit inventory retained without excluded regenerable vectors");
        fs::remove_all(tmp);
        std::cout << "LongMem checks passed: " << passed
                  << " (NO GPU forward; synthetic unit fixtures only)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        fs::remove_all(tmp);
        return 1;
    }
}
