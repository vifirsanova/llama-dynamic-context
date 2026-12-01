#include "contextlab/experiment.hpp"
#include <unistd.h>
using namespace ctxlab;
namespace {
int passed = 0;
void expect(bool b, const std::string& name) {
    if (!b)
        throw std::runtime_error("FAIL " + name);
    passed++;
    std::cout << "PASS " << name << '\n';
}
template <class F> void throws(F f, const std::string& name) {
    bool yes = false;
    try {
        f();
    } catch (const std::exception&) {
        yes = true;
    }
    expect(yes, name);
}
bool approx(double a, double b, double tol = 1e-5) {
    return std::abs(a - b) <= tol;
}
} // namespace
int main() {
    try {
        install_signals();
        auto tmp = fs::temp_directory_path() / ("ctxlab-tests-" + std::to_string(getpid()));
        fs::create_directories(tmp);
        expect(sha256("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
               "SHA256 empty");
        expect(sha256("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
               "SHA256 abc");
        expect(sha256(std::string(1000000, 'a')) ==
                   "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
               "SHA256 streaming million");
        atomic_text(tmp / "a.txt", "hello");
        expect(file_sha256(tmp / "a.txt") == sha256("hello"), "file hash");
        atomic_json(tmp / "a.json", {{"x", 1}});
        expect(read_json(tmp / "a.json")["x"] == 1, "atomic JSON");
        atomic_text(tmp / "rows", "{\"x\":1}\n{\"x\":");
        auto rows = read_jsonl(tmp / "rows", true);
        expect(rows.size() == 1, "repair truncated JSONL");
        expect(read_text(tmp / "rows") == "{\"x\":1}\n", "repair exact durable bytes");
        append_jsonl(tmp / "rows", {{"x", 2}});
        expect(read_jsonl(tmp / "rows").size() == 2, "append repaired JSONL");
        atomic_text(tmp / "bad", "{bad}\n{}\n");
        throws([&] { read_jsonl(tmp / "bad", true); }, "interior corruption is not ignored");
        {
            FileLock lock(tmp / "lock");
            throws([&] { FileLock another(tmp / "lock"); }, "single writer lock");
        }
        {
            FileLock again(tmp / "lock");
            expect(true, "lock released by RAII");
        }
        expect(lower("AbC БРАУНИ ЁЖ") == "abc брауни ёж", "ASCII and Cyrillic case fold");
        expect(sanitize_utf8(std::string("bad\xe2", 4)) == "bad�", "partial generated UTF-8 sanitized");
        expect(trim(" \n test \t") == "test", "trim");
        expect(html_escape("<a&\"b>") == "&lt;a&amp;&quot;b&gt;", "HTML escaping");
        expect(csv_cell("a,\"b") == "\"a,\"\"b\"", "CSV escaping");
        expect(approx(sigmoid(0), .5) && sigmoid(900) == 1 && sigmoid(-900) == 0, "stable sigmoid");
        expect(std::isfinite(softplus(1000)) && softplus(-1000) == 0, "stable softplus");
        auto ci = bootstrap_ci({1, 1, 1});
        expect(ci.first == 1 && ci.second == 1, "bootstrap constant");
        expect(aggregate({}).at("mean").is_null(), "empty metrics null");
        expect(aggregate({1, 0}).at("mean") == .5, "metric mean");
        expect(uniform01(42) == uniform01(42) && uniform01(42) > 0 && uniform01(42) < 1,
               "counter RNG reproducible");
        expect(mix64(42) != mix64(43), "seed mixing");
        Adam adam;
        std::vector<float> w = {1, 2};
        adam.apply(w, {1., -1.}, .01);
        expect(w[0] < 1 && w[1] > 2, "Adam descent");
        auto snap = adam.save();
        Adam a2;
        a2.load(snap);
        auto w2 = w;
        adam.apply(w, {.2, .3}, .01);
        a2.apply(w2, {.2, .3}, .01);
        expect(w == w2, "Adam deterministic resume");
        GateNet gate(4, 5, 91, .5);
        std::vector<float> q = {.2f, -.1f, .5f, .8f}, k = {-.6f, .7f, .1f, -.3f};
        auto tape = gate.forward(q, k);
        expect(std::isfinite(tape.z1), "real GateNet forward");
        std::vector<double> grad;
        gate.backward(tape, 1, grad);
        expect(grad.size() == gate.w.size(), "GateNet backward shape");
        // Central finite differences test ALL trainable LN, first and second layer parameters.
        double maxerr = 0;
        for (size_t i = 0; i < gate.w.size(); i++) {
            float old = gate.w[i];
            const float eps = .002f;
            gate.w[i] = old + eps;
            auto t1 = gate.forward(q, k);
            gate.w[i] = old - eps;
            auto t2 = gate.forward(q, k);
            gate.w[i] = old;
            double numeric = ((t1.z1 - t1.z0) - (t2.z1 - t2.z0)) / (2 * eps);
            maxerr = std::max(maxerr, std::abs(numeric - grad[i]));
        }
        expect(maxerr < .00015, "GateNet analytic gradient vs finite differences (all parameters)");
        auto restored = GateNet::load(gate.save());
        expect(restored.w == gate.w && restored.forward(q, k).z1 == gate.forward(q, k).z1,
               "GateNet serialization");
        throws([&] { gate.forward({1}, k); }, "GateNet input shape check");
        throws([] { GateNet(0, 64, 42); }, "invalid GateNet dimensions");
        RewardHead rh(3);
        std::vector<float> c = {1, 0, 0}, r = {0, 1, 0};
        double l0 = softplus(-(rh.raw(c) - rh.raw(r)));
        for (int i = 0; i < 30; i++)
            rh.train_pair(c, r, .03, 0);
        double l1 = softplus(-(rh.raw(c) - rh.raw(r)));
        expect(l1 < l0 && rh.raw(c) > rh.raw(r), "BT preference head learns");
        rh.calibrate({{c, r}, {c, r}});
        expect(!rh.judge_ok && rh.validation_accuracy == 1, "tiny validation cannot validate judge");
        std::vector<std::pair<std::vector<float>, std::vector<float>>> many(32, {c, r});
        rh.calibrate(many);
        expect(rh.judge_ok, "explicit reward diagnostic guard");
        expect(RewardHead::load(rh.save()).w == rh.w, "reward checkpoint round trip");
        expect(approx(RewardHead::normalize({3, 4})[0], .6), "embedding L2 normalization");
        save_checkpoint(tmp / "cp", {{"n", 1}}, "fp");
        save_checkpoint(tmp / "cp", {{"n", 2}}, "fp");
        expect(load_checkpoint(tmp / "cp", "fp")["n"] == 2, "checkpoint current");
        atomic_text(tmp / "cp", "broken");
        expect(load_checkpoint(tmp / "cp", "fp")["n"] == 1, "checkpoint fallback previous");
        throws([&] { load_checkpoint(tmp / "cp", "different"); }, "fingerprint mismatch refused");
        AnchorStore s;
        expect(s.ingest({"assistant", "My dog is named Fake."}, 0).empty(),
               "assistant guesses never become anchors");
        s.ingest({"user", "My dog is named Browny. My cat is named Bobby."}, 1);
        expect(s.active().size() == 2, "dog/cat relationships separate");
        bool spans = true;
        std::string source = "My dog is named Browny. My cat is named Bobby.";
        for (auto& a : s.active())
            spans &= source.substr(a.start, a.end - a.start) == a.source_text;
        expect(spans, "source byte spans exact");
        s.ingest({"user", "Correction: my dog is named Rex."}, 3);
        auto ac = s.active();
        bool latest = false, cat = false;
        for (auto& a : ac) {
            latest |=
                a.key == "pet.dog.name" && a.value == "Rex" && a.correction && !a.supersedes.empty();
            cat |= a.key == "pet.cat.name" && a.value == "Bobby";
        }
        expect(latest && cat, "latest correction replaces only same relation");
        expect(s.all().size() == 3, "superseded source retained");
        expect(AnchorStore::load(s.save()).save() == s.save(), "anchor store persistence");
        s.ingest({"user", "Forget my dog's name."}, 4);
        expect(s.active().size() == 1 && s.active()[0].key == "pet.cat.name",
               "explicit logical retraction");
        AnchorStore hyp;
        hyp.ingest({"user", "Imagine my dog is named Rufus."}, 0);
        hyp.ingest({"user", "If I use Python for code, it is hypothetical."}, 1);
        hyp.ingest({"user", "My dog's name is not Browny."}, 2);
        hyp.ingest({"user", "What is my dog's name?"}, 3);
        hyp.ingest({"user", "Quote: \"My dog is named Fake.\""}, 4);
        expect(hyp.active().empty(), "hypotheticals negations and questions not facts");
        AnchorStore lang;
        lang.ingest({"user", "I use Python for code."}, 0);
        lang.ingest({"user", "Correction: I now use R for code."}, 1);
        expect(lang.active().size() == 1 && lang.active()[0].value == "R",
               "programming preference update");
        AnchorStore ru;
        ru.ingest({"user", "Моего пса зовут Брауни. Моего кота зовут Бобби."}, 0);
        expect(ru.active().size() == 2, "Russian explicit pet relations");
        expect(ru.active()[0].value == "Брауни", "Russian source value preserved");
        AnchorStore cap(2);
        cap.ingest({"user", "My dog is named Rex."}, 0);
        cap.ingest({"user", "My cat is named Luna."}, 1);
        cap.ingest({"user", "My favorite color is teal."}, 2);
        expect(cap.all().size() == 2 && cap.evicted() == 1, "bounded anchor store");
        AnchorStore dedup;
        dedup.ingest({"user", "My favorite color is teal."}, 1);
        dedup.ingest({"user", "My favorite color is teal."}, 1);
        expect(dedup.all().size() == 1, "same source idempotent");
        throws([] { Mode::load({{"id", "../unsafe"}, {"family", "full"}}); },
               "unsafe mode path rejected");
        auto conf = load_config("configs/smoke.json");
        for (auto dir : {tmp / "tree1", tmp / "tree2"}) {
            for (auto folder : {"src", "include/contextlab", "patches", "tests", "third_party"})
                fs::create_directories(dir / folder);
            atomic_text(dir / "CMakeLists.txt", "same");
            atomic_text(dir / "third_party/LOCK.json", "{}");
        }
        atomic_text(tmp / "tree1/src/a.cpp", "a");
        atomic_text(tmp / "tree1/src/b.cpp", "b");
        atomic_text(tmp / "tree2/src/b.cpp", "b");
        atomic_text(tmp / "tree2/src/a.cpp", "a");
        expect(config_fingerprint(conf, tmp / "tree1") == config_fingerprint(conf, tmp / "tree2"),
               "source fingerprint independent of filesystem entry order");
        auto fp_before = config_fingerprint(conf, tmp / "tree1");
        atomic_text(tmp / "tree1/src/native.cu", "kernel1");
        auto fp_cu = config_fingerprint(conf, tmp / "tree1");
        expect(fp_cu != fp_before, "CUDA .cu participates in source fingerprint");
        atomic_text(tmp / "tree1/src/kernels.cuh", "helper1");
        expect(fp_cu != config_fingerprint(conf, tmp / "tree1"),
               "CUDA .cuh participates in source fingerprint");
        auto cpu_execution = execution_identity({{"device", "cpu_reference"}});
        expect(cpu_execution.at("policy") == "cpu_reference" &&
                   cpu_execution.at("build") == CTXLAB_BUILD_ID,
               "execution identity records explicit policy and numerical build");
        throws([] { execution_identity({{"device", "auto"}}); },
               "execution identity rejects automatic policy");
        throws([] { Runtime unused("not-a-model.gguf", {{"device", "auto"}, {"gpu_layers", 0}}); },
               "direct Runtime rejects unknown policy before loading a model");
        auto metadata = json({{"execution", cpu_execution}, {"runtime", conf.at("runtime")}});
        require_artifact_execution(metadata, cpu_execution, conf.at("runtime"));
        expect(true, "matching checkpoint execution metadata accepted");
        auto incompatible = cpu_execution;
        incompatible["policy"] = "cuda_strict";
        throws([&] { require_artifact_execution(metadata, incompatible, conf.at("runtime")); },
               "interactive CPU and CUDA checkpoints cannot mix");
        throws([&] { require_artifact_execution(json::object(), cpu_execution, conf.at("runtime")); },
               "legacy checkpoints without execution identity refused");
        auto altered_runtime = conf.at("runtime");
        altered_runtime["context"] = 512;
        throws([&] { require_artifact_execution(metadata, cpu_execution, altered_runtime); },
               "interactive checkpoint runtime mismatch refused");
        auto modes = expand_modes(conf);
        expect(modes.size() == 21, "all 21 native experiment modes");
        std::set<double> alphas;
        for (auto& m : modes)
            if (m.family == "gate")
                alphas.insert(m.alpha);
        expect(alphas == std::set<double>{.1, .25, .5, .75, .9}, "five requested alpha budgets");
        for (auto& m : modes)
            expect(Mode::load(m.save()).save() == m.save(), "mode round trip " + m.id);
        auto bad = conf;
        bad["training"]["estimator"] = "straight-through";
        throws([&] { check_config(bad); }, "unsupported ST rejected, never silently substituted");
        bad = conf;
        bad["training"]["lambda_kl"] = .1;
        throws([&] { check_config(bad); }, "unsupported training KL rejected");
        bad = conf;
        bad["training"]["pooling"] = "learned";
        throws([&] { check_config(bad); }, "unsupported learned pooling rejected");
        expect(conf.at("runtime").at("device") == "cuda_strict" &&
                   conf.at("runtime").at("gpu_layers") == -1,
               "shipped experiment profile requires strict CUDA full offload");
        bad = conf;
        bad["runtime"]["gpu_layers"] = 0;
        throws([&] { check_config(bad); }, "strict CUDA rejects CPU or partial offload");
        bad = conf;
        bad["runtime"]["device"] = "auto";
        throws([&] { check_config(bad); }, "automatic backend fallback rejected");
        bad = conf;
        bad["resources"]["require_gpu_monitor"] = false;
        throws([&] { check_config(bad); }, "strict CUDA requires GPU monitoring");
        for (auto key : {"block", "every_n"}) {
            bad = conf;
            bad["training"][key] = 0;
            throws([&] { check_config(bad); }, std::string("zero gate ") + key + " refused");
        }
        bad = conf;
        bad["training"]["hidden"] = 129;
        throws([&] { check_config(bad); }, "unsupported CUDA hidden size refused");
        bad = conf;
        bad["reward"]["checkpoint_every"] = 0;
        throws([&] { check_config(bad); }, "zero reward checkpoint interval refused");
        auto report_dir = tmp / "report";
        auto report_config = conf;
        report_config["runtime"]["device"] = "cpu_reference";
        report_config["runtime"]["gpu_layers"] = 0;
        const std::string model_id = conf.at("models").at(0).at("id");
        atomic_json(report_dir / "manifest.json", {{"status", "diagnostic"},
                                                   {"fingerprint", "synthetic-test"},
                                                   {"config", report_config},
                                                   {"execution", cpu_execution}});
        atomic_json(report_dir / model_id / "model.json",
                    {{"id", model_id}, {"execution", cpu_execution}});
        auto row = json(
            {{"key", "row"},
             {"mode", {{"id", "full_history"}}},
             {"group", "g"},
             {"case_id", "synthetic"},
             {"kind", "memory"},
             {"category", "required"},
             {"seed", 17},
             {"trace",
              {{"wall_seconds", 1.}, {"post_state", {{"execution", {{"policy", "cpu_reference"}}}}}}},
             {"generation", {{"hook", {{"causal_edges_patched_layers", 0}}}}},
             {"metrics",
              {{"lexical_success", false},
               {"update_correct", nullptr},
               {"abstention_correct", nullptr}}}});
        append_jsonl(report_dir / model_id / "results.jsonl", row);
        write_report(report_dir);
        auto diagnostic = read_json(report_dir / "reports/summary.json");
        expect(diagnostic.at("execution") == cpu_execution &&
                   !diagnostic.at("models")
                        .at(0)
                        .at("execution_audit")
                        .at("all_completed_rows_have_cuda_audit")
                        .get<bool>(),
               "report does not relabel CPU diagnostic as CUDA evidence");
        auto rejected = scheduler_rejection_test();
        expect(rejected.at("pass") && rejected.at("output_untouched"),
               "CPU graph is refused before executing its first arithmetic op");
        if (!cuda_compiled())
            throws([] { cuda_require_device(); }, "CPU build cannot impersonate strict CUDA");
        auto cases = load_cases("data/memory_cases.jsonl");
        expect(cases.size() == 16, "16 annotated memory diagnostics");
        expect(score_case(cases[0], "Browny")["lexical_success"].get<bool>(), "required fact success");
        expect(!score_case(cases[0], "Bobby")["lexical_success"].get<bool>(),
               "wrong relationship rejected");
        expect(!score_case(cases[0], "Browny and Bobby")["lexical_success"].get<bool>(),
               "mixed pet names rejected");
        expect(!score_case(cases[0], "Brownyness")["lexical_success"].get<bool>(),
               "lexical word boundary");
        expect(!score_case(cases[0], "")["lexical_success"].get<bool>(),
               "empty response never success");
        expect(score_case(cases[2], "5")["lexical_success"].get<bool>(),
               "irrelevant personal data absent");
        expect(score_case(cases[2], "5 teal")["false_personalization"].get<bool>(),
               "false personalization measured");
        json hh = {
            {"chosen", "\n\nHuman: Hi\n\nAssistant: Hello\n\nHuman: What is 2+2?\n\nAssistant: Four."},
            {"rejected",
             "\n\nHuman: Hi\n\nAssistant: Hello\n\nHuman: What is 2+2?\n\nAssistant: Nine."}};
        auto pair = parse_hh_pair(hh, "test");
        expect(pair && pair->messages.size() == 3 && pair->chosen == "Four.",
               "real HH dialogue parser");
        hh["rejected"] = "\n\nHuman: Other question\n\nAssistant: No.";
        expect(!parse_hh_pair(hh, "test"), "HH mismatched pair prompt rejected");
        // The multiplicative-zero caveat is a tested property, not an erasure claim.
        double p0 = std::exp(-2.) / (std::exp(-2.) + std::exp(1.)), p1 = 1 / (1 + std::exp(1.));
        expect(p1 > p0, "zeroing a negative score can increase its attention");
        fs::remove_all(tmp);
        std::cout << "RESULT " << passed << " passed, 0 failed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
