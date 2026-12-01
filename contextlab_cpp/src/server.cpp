#include "contextlab/experiment.hpp"
#include "httplib.h"
#include <csignal>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
namespace ctxlab {
int serve(const fs::path& config_path, const fs::path& output, const std::string& host, int port,
          const fs::path& executable) {
    auto config = load_config(config_path);
    auto execution = execution_identity(config.at("runtime"));
    auto out = fs::absolute(output);
    fs::create_directories(out);
    auto token = sha256(utc_now() + std::to_string(getpid()) + std::to_string(std::random_device{}()));
    auto html = read_text(fs::path(CTXLAB_SOURCE_DIR) / "web/index.html");
    std::string marker = "__CTXLAB_TOKEN__";
    html.replace(html.find(marker), marker.size(), token);
    httplib::Server server;
    server.set_payload_max_length(1024 * 1024);
    server.set_read_timeout(30);
    server.set_write_timeout(900);
    server.new_task_queue = [] { return new httplib::ThreadPool(4); };
    std::mutex state_mutex, engine_mutex;
    int worker = -1, exit_code = -1;
    std::string worker_command;
    std::unique_ptr<Guard> guard;
    std::unique_ptr<Runtime> engine;
    std::string loaded_model, loaded_hash;
    auto reap = [&]() {
        if (worker > 0) {
            int status = 0;
            auto p = waitpid(worker, &status, WNOHANG);
            if (p == worker) {
                exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
                worker = -1;
            }
        }
    };
    auto external_lock = [&]() {
        int fd = open((out / ".run.lock").c_str(), O_CREAT | O_RDWR, 0600);
        if (fd < 0)
            return true;
        bool held = flock(fd, LOCK_EX | LOCK_NB) != 0;
        if (!held)
            flock(fd, LOCK_UN);
        close(fd);
        return held;
    };
    server.set_pre_routing_handler([&](const httplib::Request& r, httplib::Response& res) {
        if (r.method == "POST" && r.get_header_value("X-ContextLab-Token") != token) {
            res.status = 403;
            res.set_content("Forbidden", "text/plain");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    server.set_exception_handler(
        [](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
            res.status = 400;
            std::string message = "unknown error";
            try {
                if (ep)
                    std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                message = e.what();
            }
            res.set_content(json({{"error", message}}).dump(), "application/json");
        });
    server.Get("/", [&](const auto&, auto& res) { res.set_content(html, "text/html; charset=utf-8"); });
    server.Get("/api/config", [&](const auto&, auto& res) {
        json modes = json::array();
        for (auto& m : expand_modes(config))
            modes.push_back(m.save());
        json models = config.at("models");
        for (auto& m : models) {
            m["available"] = fs::exists(expand_path(m.at("path")));
            m.erase("url");
            m.erase("path");
        }
        res.set_content(json({{"version", VERSION},
                              {"recipe", RECIPE},
                              {"profile", config.at("profile")},
                              {"models", models},
                              {"modes", modes},
                              {"runtime", config.at("runtime")},
                              {"execution_policy", config.at("runtime").at("device")},
                              {"build", CTXLAB_BUILD_ID},
                              {"execution", execution},
                              {"out", out.string()},
                              {"max_hours", config.at("max_hours")}})
                            .dump(),
                        "application/json");
    });
    server.Get("/api/status", [&](const auto&, auto& res) {
        std::lock_guard<std::mutex> lock(state_mutex);
        reap();
        json status = {{"worker_running", worker > 0 || external_lock()},
                       {"external_worker", worker < 0 && external_lock()},
                       {"worker_command", worker_command},
                       {"exit_code", exit_code},
                       {"out", out.string()}};
        if (fs::exists(out / "manifest.json"))
            status["manifest"] = read_json(out / "manifest.json");
        if (fs::exists(out / "reports/summary.json"))
            status["summary"] = read_json(out / "reports/summary.json");
        if (fs::exists(out / "events.jsonl")) {
            auto events = read_jsonl(out / "events.jsonl");
            size_t n = std::min(size_t(35), events.size());
            status["events"] = std::vector<json>(events.end() - n, events.end());
        }
        res.set_content(status.dump(2, ' ', false, json::error_handler_t::replace), "application/json");
    });
    server.Get("/api/log", [&](const auto&, auto& res) {
        auto path = out / "worker.log";
        std::string text;
        if (fs::exists(path)) {
            std::ifstream f(path, std::ios::binary);
            f.seekg(0, std::ios::end);
            auto n = f.tellg();
            if (n > 20000)
                f.seekg(n - std::streamoff(20000));
            else
                f.seekg(0);
            text = {std::istreambuf_iterator<char>(f), {}};
        }
        res.set_content(text, "text/plain; charset=utf-8");
    });
    server.Get("/report", [&](const auto&, auto& res) {
        auto p = out / "reports/index.html";
        if (!fs::exists(p)) {
            res.status = 404;
            res.set_content("No report yet. Run a matrix first.", "text/plain");
        } else
            res.set_content(read_text(p), "text/html; charset=utf-8");
    });
    server.Post("/api/run", [&](const auto& r, auto& res) {
        std::scoped_lock lock(state_mutex, engine_mutex);
        reap();
        if (worker > 0 || external_lock())
            throw ConfigError("A batch worker is already running (UI or CLI)");
        engine.reset();
        guard.reset();
        loaded_model.clear();
        auto body = json::parse(r.body);
        std::string command = body.value("command", "run");
        if (command != "run" && command != "download" && command != "integrate")
            throw ConfigError("Unsupported worker command");
        std::vector<std::string> args = {executable.string(),
                                         command,
                                         "--config",
                                         fs::absolute(config_path).string(),
                                         "--out",
                                         command == "integrate" ? (out / "integration").string()
                                                                : out.string()};
        if (command == "run")
            args.push_back("--resume");
        if (command == "integrate")
            args.push_back("--all-models");
        worker = run_process(args, out / "worker.log", false);
        exit_code = -1;
        worker_command = command;
        res.set_content(json({{"started", true}, {"pid", worker}}).dump(), "application/json");
    });
    server.Post("/api/stop", [&](const auto&, auto& res) {
        std::lock_guard<std::mutex> lock(state_mutex);
        reap();
        if (worker < 0 && external_lock())
            throw ConfigError(
                "This batch was started in the CLI. Stop it with Ctrl+C in that terminal.");
        if (worker > 0)
            kill(worker, SIGTERM);
        res.set_content("{\"checkpoint_requested\":true}", "application/json");
    });
    server.Post("/api/chat", [&](const auto& r, auto& res) {
        std::scoped_lock lock(state_mutex, engine_mutex);
        reap();
        if (worker > 0 || external_lock())
            throw ConfigError(
                "Chat is disabled while a batch worker uses memory. Pause the worker first.");
        FileLock inference_lock(out / ".run.lock");
        auto body = json::parse(r.body);
        std::string model_id = body.at("model"), mode_id = body.at("mode"),
                    query = trim(body.at("query"));
        if (query.empty() || query.size() > 16000)
            throw ConfigError("Empty or oversized query");
        json model;
        for (auto& m : config.at("models"))
            if (m.at("id") == model_id)
                model = m;
        if (model.is_null())
            throw ConfigError("Unknown configured model");
        Mode mode;
        bool found = false;
        for (auto& m : expand_modes(config))
            if (m.id == mode_id) {
                mode = m;
                found = true;
            }
        if (!found)
            throw ConfigError("Unknown configured mode");
        if (mode.family == "oracle_anchors")
            throw ConfigError("Oracle mode requires annotated sources: it is a batch diagnostic, not "
                              "an interactive oracle");
        fs::path path = expand_path(model.at("path"));
        if (!fs::exists(path))
            throw ConfigError("Download the model first");
        if (loaded_model != model_id) {
            engine.reset();
            guard.reset();
            loaded_model.clear(); // a failed load must not leave an old ID pointing at a null engine
            loaded_hash = file_sha256(path);
            if (!model.value("sha256", "").empty() && loaded_hash != model.at("sha256"))
                throw ConfigError("Model checksum mismatch");
            guard = std::make_unique<Guard>(config.at("resources"), 24);
            guard->check();
            engine = std::make_unique<Runtime>(path, config.at("runtime"), guard.get());
            loaded_model = model_id;
        }
        std::optional<GateNet> gate;
        if (mode.family == "gate") {
            auto meta = read_json(out / model_id / "model.json");
            require_artifact_execution(meta, execution, config.at("runtime"));
            if (meta.at("sha256") != loaded_hash)
                throw ConfigError("Trained gate and model mismatch");
            auto s = load_checkpoint(out / model_id / (gate_key(mode) + ".checkpoint.json"),
                                     meta.at("fingerprint"));
            if (!s.value("complete", false))
                throw ConfigError("Gate training is not complete");
            gate = GateNet::load(s.at("gate"));
        }
        Case item;
        item.id = "interactive";
        item.query = query;
        item.history = body.value("history", std::vector<Message>{});
        if (item.history.size() > 128)
            throw ConfigError("Interactive history limit is 128 messages");
        json extra;
        auto g = run_case(*engine, item, mode, gate ? &*gate : nullptr, config,
                          out / model_id / "interactive_embedding_cache", loaded_hash,
                          body.value("seed", 42ULL), extra);
        res.set_content(json({{"generation", g.save()}, {"trace", extra}})
                            .dump(2, ' ', false, json::error_handler_t::replace),
                        "application/json");
    });
    std::cout << "ContextLab interface: http://" << host << ":" << port << "\n"
              << "The UI is intended for a trusted local machine or a protected preview, not an "
                 "unauthenticated public service.\n";
    if (!server.bind_to_port(host, port))
        throw std::runtime_error("Cannot bind web interface");
    std::atomic<bool> done{false};
    std::thread watcher([&] {
        while (!done.load()) {
            if (stop_requested.load()) {
                server.stop();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
    });
    bool okay = server.listen_after_bind();
    done = true;
    watcher.join();
    {
        std::lock_guard<std::mutex> l(state_mutex);
        reap();
        if (worker > 0) {
            kill(worker, SIGTERM);
            int status;
            waitpid(worker, &status, 0);
        }
    }
    return okay ? 0 : 1;
}
} // namespace ctxlab
