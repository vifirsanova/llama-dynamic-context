#include "contextlab/experiment.hpp"
#include "contextlab/anchors.hpp"
#include "contextlab/longmem.hpp"
#include <unistd.h>
namespace ctxlab {
namespace {
void help() {
    std::cout
        << "ContextLab " << VERSION
        << " — native C++17 / frozen GGUF experiments\n"
           "Commands: plan, download, prepare, reward, train, eval, run, integrate, chat, serve, "
           "report, human-import, doctor, cuda-check\n"
           "LongMemEval: longmem, longmem-plan, longmem-size, longmem-report, longmem-bundle,\n"
           "  longmem-unpack, longmem-serve, longmem-download, longmem-doctor\n"
           "  --config configs/longmem.json --out results/cuda-longmem --stage "
           "all|prepare|extract|answer\n"
           "  [--resume] [--stop-after-items N]; short = oracle evidence sessions, not natural short "
           "chat\n"
           "Anchors-only: anchors, anchors-plan, anchors-report, anchors-serve\n"
           "  --config configs/anchors.json --out results/cuda-anchors [--stage all|extract|answer] "
           "[--resume]\n"
           "Common: --config configs/night.json --out results/cuda-night --resume\n"
           "chat: --model-id smollm2-135m-q4 --mode semantic_anchors --query TEXT [--history "
           "messages.json]\n"
           "serve: --host 0.0.0.0 --port 8080\n"
           "human-import: --ratings completed.json --out results/cuda-night (never invents ratings)\n"
           "Training recipe: frozen-representation BT reward head + Bernoulli score-function gate.\n"
           "This is NOT the exact Transformers LoRA/ST algorithm and NOT an external-paper "
           "reproduction.\n";
}
int import_human(const Args& a) {
    fs::path out = a.get("out", "results/cuda-night");
    auto ratings = read_json(a.get("ratings"));
    auto keys = read_json(out / "reports/blind_private_key.json");
    std::map<std::string, json> lookup;
    for (auto& k : keys)
        lookup[k.at("comparison_id")] = k;
    std::set<std::string> seen;
    std::map<std::string, std::map<std::string, std::vector<double>>> values;
    size_t used = 0, invalid = 0;
    for (auto& r : ratings) {
        std::string id = r.at("comparison_id"), judge = trim(r.value("judge_id", "")),
                    choice = r.value("choice", "");
        if (choice.empty())
            continue;
        if (!lookup.count(id))
            throw ConfigError("Unknown human comparison ID");
        if (judge.empty())
            throw ConfigError("judge_id required for every filled rating");
        if (!seen.insert(id + "/" + judge).second)
            throw ConfigError("Duplicate rating by the same judge");
        if (choice == "invalid") {
            invalid++;
            continue;
        }
        if (choice != "A" && choice != "B" && choice != "tie")
            throw ConfigError("Choice must be A/B/tie/invalid");
        auto& k = lookup.at(id);
        std::string ma = k.at("method_A"), mb = k.at("method_B"), group = k.at("group"),
                    model = k.at("model");
        std::string left = std::min(ma, mb), right = std::max(ma, mb);
        double win = choice == "tie" ? .5 : (choice == "A" ? double(ma == left) : double(mb == left));
        values[model + "/" + left + " vs " + right][group].push_back(win);
        used++;
    }
    json summary = {
        {"source", "user-supplied blind human ratings"},
        {"n_ratings", used},
        {"n_invalid", invalid},
        {"unit", "average over ratings/seeds within independent query group; bootstrap groups"},
        {"comparisons", json::array()}};
    for (auto& [pair, groups] : values) {
        std::vector<double> x;
        for (auto& [g, v] : groups)
            x.push_back(std::accumulate(v.begin(), v.end(), 0.) / v.size());
        summary["comparisons"].push_back({{"pair", pair}, {"left_win_tie_half", aggregate(x)}});
    }
    atomic_json(out / "reports/human_summary.json", summary);
    std::cout << summary.dump(2) << '\n';
    return 0;
}
} // namespace
} // namespace ctxlab
int main(int argc, char** argv) {
    using namespace ctxlab;
    install_signals();
    try {
        Args a(argc, argv);
        if (a.has("stop-after-gate-updates")) {
            int n = std::stoi(a.get("stop-after-gate-updates"));
            if (n < 1)
                throw ConfigError("Gate update stop budget must be positive");
            gate_updates_remaining = n;
        }
        if (a.command == "help" || a.has("help")) {
            help();
            return 0;
        }
        if (a.command == "longmem-unpack") {
            if (!a.has("bundle") || !a.has("out"))
                throw ConfigError("longmem-unpack needs --bundle FILE --out EMPTY_DIR");
            unpack_results_bundle(a.get("bundle"), a.get("out"));
            return 0;
        }
        if (a.command == "longmem-report" || a.command == "longmem-bundle") {
            fs::path out = a.get("out", "results/cuda-longmem");
            FileLock lock(out / ".run.lock");
            write_longmem_report(out);
            if (a.command == "longmem-bundle")
                write_results_bundle(out);
            return 0;
        }
        if (a.command == "longmem" || a.command == "longmem-plan" || a.command == "longmem-size" ||
            a.command == "longmem-serve" || a.command == "longmem-download" ||
            a.command == "longmem-doctor") {
            if (a.has("threads") || a.has("gpu-layers"))
                throw ConfigError("LongMem runtime must be configured in JSON before freezing a run; "
                                  "no silent CLI overrides");
            fs::path config = a.get("config", "configs/longmem.json");
            auto c = read_json(config);
            check_longmem_config(c);
            if (a.command == "longmem-plan") {
                std::cout << longmem_plan(c).dump(2) << '\n';
                return 0;
            }
            if (a.command == "longmem-size") {
                longmem_measure(c, a.get("out", "results/longmem-sizing"));
                return 0;
            }
            if (a.command == "longmem-download") {
                for (const auto* field : {"model", "dataset"}) {
                    const auto& x = c.at(field);
                    download_verified(x.at("url"), expand_path(x.at("path")), x.at("sha256"));
                }
                return 0;
            }
            if (a.command == "longmem-doctor") {
                auto device = execution_identity(c.at("runtime"));
                Guard guard(c.at("resources"), .1);
                guard.check();
                std::cout << json({{"execution", device},
                                   {"resources", guard.sample().to_json()},
                                   {"scope", "discovery/monitor only, not actual forward acceptance"}})
                                 .dump(2)
                          << '\n';
                return 0;
            }
            fs::path out = a.get("out", "results/cuda-longmem");
            if (a.command == "longmem-serve")
                return serve_longmem(config, out, a.get("host", "0.0.0.0"),
                                     std::stoi(a.get("port", "8082")), fs::canonical(argv[0]));
            size_t stop_after = 0;
            if (a.has("stop-after-items")) {
                auto value = a.get("stop-after-items");
                if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
                    (stop_after = std::stoull(value)) == 0)
                    throw ConfigError("stop-after-items must be a positive integer");
            }
            return run_longmem(c, out, a.has("resume"), a.get("stage", "all"), stop_after);
        }
        if (a.command == "anchors-report") {
            write_anchor_report(a.get("out", "results/cuda-anchors"));
            return 0;
        }
        if (a.command == "anchors" || a.command == "anchors-plan" || a.command == "anchors-serve") {
            fs::path config = a.get("config", "configs/anchors.json"),
                     out = a.get("out", "results/cuda-anchors");
            auto c = read_json(config);
            if (a.has("threads"))
                c["runtime"]["threads"] = std::stoi(a.get("threads"));
            if (a.has("gpu-layers"))
                c["runtime"]["gpu_layers"] = std::stoi(a.get("gpu-layers"));
            check_anchor_config(c);
            if (a.command == "anchors-plan") {
                std::cout << anchor_plan(c, load_anchor_cases(c)).dump(2) << '\n';
                return 0;
            }
            if (a.command == "anchors-serve") {
                if (a.has("threads") || a.has("gpu-layers"))
                    throw ConfigError("Configure the anchors UI runtime in JSON, not CLI overrides");
                return serve_anchors(config, out, a.get("host", "0.0.0.0"),
                                     std::stoi(a.get("port", "8081")), fs::canonical(argv[0]));
            }
            size_t stop_after = 0;
            if (a.has("stop-after-items")) {
                auto value = a.get("stop-after-items");
                if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
                    (stop_after = std::stoull(value)) == 0)
                    throw ConfigError("stop-after-items must be a positive integer");
            }
            return run_anchor_series(c, out, a.has("resume"), a.get("stage", "all"), stop_after);
        }
        if (a.command == "report") {
            write_report(a.get("out", "results/cuda-night"));
            return 0;
        }
        if (a.command == "human-import")
            return import_human(a);
        if (a.command == "cuda-check") {
            Guard monitor({{"require_gpu_monitor", true}}, .5);
            monitor.check();
            auto report = cuda_math_tests(a.get("out", "results/cuda-check.json"));
            std::cout << report.dump(2) << '\n';
            return 0;
        }
        fs::path config = a.get("config", "configs/night.json"),
                 out = a.get("out", "results/cuda-night");
        auto c = load_config(config);
        if (a.has("threads"))
            c["runtime"]["threads"] = std::stoi(a.get("threads"));
        if (a.has("gpu-layers"))
            c["runtime"]["gpu_layers"] = std::stoi(a.get("gpu-layers"));
        check_config(c);
        if (a.command == "plan") {
            json modes = json::array();
            for (auto& m : expand_modes(c))
                modes.push_back(m.save());
            size_t memory = std::min(size_t(c.at("evaluation").at("case_limit").get<int>()),
                                     load_cases(expand_path(c.at("evaluation").at("cases"))).size());
            std::cout << json({{"config", config.string()},
                               {"recipe", RECIPE},
                               {"runtime", c.at("runtime")},
                               {"build", CTXLAB_BUILD_ID},
                               {"cpu_tensor_fallback_allowed", false},
                               {"models", c.at("models")},
                               {"modes", modes},
                               {"mode_count", modes.size()},
                               {"nominal_eval_rows",
                                modes.size() * c.at("evaluation").at("seeds").size() *
                                    (memory + c.at("evaluation").at("hh_limit").get<int>()) *
                                    c.at("models").size()},
                               {"max_hours_per_invocation", c.at("max_hours")},
                               {"night_duration_guaranteed", false},
                               {"exact_transformers_st", false},
                               {"external_methods_reproduced", false},
                               {"resources", c.at("resources")}})
                             .dump(2)
                      << '\n';
            return 0;
        }
        if (a.command == "doctor") {
            auto execution = execution_identity(c.at("runtime"));
            Guard g(c.at("resources"), .1);
            g.check();
            std::cout << json({{"version", VERSION},
                               {"llama_commit", LLAMA_COMMIT},
                               {"resources", g.sample().to_json()},
                               {"execution", execution},
                               {"hardware_acceptance", "Run cuda-check, preflight and smoke on this "
                                                       "GPU; device discovery is not acceptance"},
                               {"runtime", c.at("runtime")}})
                             .dump(2)
                      << '\n';
            return 0;
        }
        if (a.command == "download") {
            download_assets(c, !a.has("first-model"));
            return 0;
        }
        if (a.command == "serve") {
            execution_identity(c.at("runtime"));
            {
                Guard monitor(c.at("resources"), .1);
                monitor.check();
            }
            return serve(config, out, a.get("host", "0.0.0.0"), std::stoi(a.get("port", "8080")),
                         fs::canonical(argv[0]));
        }
        if (a.command == "integrate") {
            auto execution = execution_identity(c.at("runtime"));
            Guard preflight_guard(c.at("resources"), .5);
            preflight_guard.check();
            FileLock preflight_lock(out / ".run.lock");
            if (c.at("runtime").value("device", "") == "cuda_strict")
                cuda_math_tests(out / "cuda-math.json");
            json reports = json::array();
            for (auto& m : c.at("models")) {
                fs::path model = expand_path(m.at("path"));
                if (!m.value("sha256", "").empty())
                    download_verified(m.at("url"), model, m.at("sha256"));
                else if (!fs::exists(model))
                    throw ConfigError("Local GGUF missing: " + model.string());
                auto r = integration_tests(model, c.at("runtime"), out / m.at("id").get<std::string>(),
                                           c.at("resources"));
                reports.push_back(
                    {{"model", m.at("id")}, {"pass", r.at("pass")}, {"checks", r.at("tests").size()}});
                if (!a.has("all-models") || a.has("first-model"))
                    break;
            }
            json summary = {{"pass", true}, {"execution", execution}, {"models", reports}};
            atomic_json(out / "acceptance.json", summary);
            std::cout << summary.dump(2) << '\n';
            return 0;
        }
        if (a.command == "chat") {
            auto execution = execution_identity(c.at("runtime"));
            FileLock inference_lock(out / ".run.lock");
            std::string id = a.get("model-id", c.at("models").at(0).at("id"));
            json model;
            for (auto& m : c.at("models"))
                if (m.at("id") == id)
                    model = m;
            if (model.is_null())
                throw ConfigError("Unknown model-id");
            fs::path path = expand_path(model.at("path"));
            if (!fs::exists(path))
                throw ConfigError("Model missing. Run download first.");
            Guard guard(c.at("resources"), .5);
            guard.check();
            Runtime rt(path, c.at("runtime"), &guard);
            Mode mode;
            std::string modeid = a.get("mode", "semantic_anchors");
            bool found = false;
            for (auto& m : expand_modes(c))
                if (m.id == modeid) {
                    mode = m;
                    found = true;
                }
            if (!found)
                throw ConfigError("Unknown mode");
            if (mode.family == "oracle_anchors")
                throw ConfigError(
                    "Oracle needs annotated batch sources and is not an interactive mode");
            Case item;
            item.id = "interactive";
            item.query = a.get("query");
            if (item.query.empty()) {
                std::cerr << "Question: ";
                std::getline(std::cin, item.query);
            }
            if (a.has("history"))
                item.history = read_json(a.get("history")).get<std::vector<Message>>();
            std::optional<GateNet> gate;
            if (mode.family == "gate") {
                auto meta = read_json(out / id / "model.json");
                require_artifact_execution(meta, execution, c.at("runtime"));
                if (meta.at("sha256") != file_sha256(path))
                    throw ConfigError("Trained gate and GGUF checksum mismatch");
                auto s = load_checkpoint(out / id / (gate_key(mode) + ".checkpoint.json"),
                                         meta.at("fingerprint"));
                if (!s.value("complete", false))
                    throw ConfigError("Gate training incomplete");
                gate = GateNet::load(s.at("gate"));
            }
            json trace;
            auto g = run_case(rt, item, mode, gate ? &*gate : nullptr, c,
                              out / id / "interactive_embedding_cache", file_sha256(path), 42, trace);
            json result = {{"generation", g.save()}, {"trace", trace}};
            std::cout << result.dump(2, ' ', false, json::error_handler_t::replace) << '\n';
            if (a.has("save"))
                atomic_json(a.get("save"), result);
            return 0;
        }
        if (a.command == "run" || a.command == "prepare" || a.command == "reward" ||
            a.command == "train" || a.command == "eval")
            return run_experiments(c, out, a.has("resume"), a.command == "run" ? "all" : a.command);
        throw ConfigError("Unknown command: " + a.command);
    } catch (const Stop& e) {
        std::cerr << "Paused: " << e.what() << '\n';
        return 2;
    } catch (const std::bad_alloc&) {
        std::cerr << "Out of memory; prior durable checkpoints remain intact.\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "ContextLab error: " << e.what() << '\n';
        return 1;
    }
}
