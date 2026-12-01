#include "contextlab/longmem.hpp"
#include "contextlab/runtime.hpp"
#include "httplib.h"
#include <csignal>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
namespace ctxlab {
int serve_longmem(const fs::path& config_path, const fs::path& directory, const std::string& host,
                  int port, const fs::path& executable) {
    auto config = read_json(config_path);
    check_longmem_config(config);
    auto plan = longmem_plan(config);
    auto config_hash = file_sha256(config_path);
    auto out = fs::absolute(directory);
    if (port < 1 || port > 65535)
        throw ConfigError("Invalid LongMem UI port");
    if (fs::exists(out / "manifest.json") &&
        read_json(out / "manifest.json").value("recipe", "") != LONGMEM_RECIPE)
        throw ConfigError("LongMem UI refuses other studies' output directories");
    fs::create_directories(out);
    auto log = out.parent_path() / (out.filename().string() + ".ui-worker.log");
    auto token = sha256(utc_now() + std::to_string(getpid()) + std::to_string(std::random_device{}()));
    auto html = read_text(fs::path(CTXLAB_SOURCE_DIR) / "web/longmem.html");
    std::string marker = "__CTXLAB_TOKEN__";
    auto pos = html.find(marker);
    if (pos == std::string::npos)
        throw ConfigError("LongMem UI token missing");
    html.replace(pos, marker.size(), token);
    // UI is CPU control/I/O only. Every inference worker independently performs strict GPU
    // discovery/monitoring before creating a run; missing CUDA NEVER selects a CPU answerer.
    json device;
    try {
        device = execution_identity(config.at("runtime"));
        device["available"] = true;
    } catch (const std::exception& e) {
        device = {{"available", false},
                  {"policy", "cuda_strict"},
                  {"error", e.what()},
                  {"CPU_inference_fallback", false}};
    }
    httplib::Server server;
    server.set_payload_max_length(8192);
    server.new_task_queue = [] { return new httplib::ThreadPool(4); };
    std::mutex mutex;
    int worker = -1, exit = -1;
    auto reap = [&] {
        if (worker > 0) {
            int status = 0;
            if (waitpid(worker, &status, WNOHANG) == worker) {
                exit = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
                worker = -1;
            }
        }
    };
    auto locked = [&] {
        int fd = open((out / ".run.lock").c_str(), O_CREAT | O_RDWR, 0600);
        if (fd < 0)
            return true;
        bool busy = flock(fd, LOCK_EX | LOCK_NB) != 0;
        if (!busy)
            flock(fd, LOCK_UN);
        close(fd);
        return busy;
    };
    server.set_pre_routing_handler([&](const auto& request, auto& response) {
        response.set_header("Cache-Control", "no-store");
        response.set_header("X-Content-Type-Options", "nosniff");
        if (request.method == "POST" && request.get_header_value("X-ContextLab-Token") != token) {
            response.status = 403;
            response.set_content("{\"error\":\"Forbidden\"}", "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    server.set_exception_handler([](const auto&, auto& response, std::exception_ptr exception) {
        std::string text = "Unknown error";
        try {
            if (exception)
                std::rethrow_exception(exception);
        } catch (const std::exception& e) {
            text = e.what();
        }
        response.status = 400;
        response.set_content(json({{"error", text}}).dump(), "application/json");
    });
    server.Get("/", [&](const auto&, auto& response) {
        response.set_content(html, "text/html; charset=utf-8");
    });
    server.Get("/api/status", [&](const auto&, auto& response) {
        std::lock_guard<std::mutex> lock(mutex);
        reap();
        json s = {{"plan", plan},
                  {"execution", device},
                  {"out", out.string()},
                  {"worker_running", worker > 0 || locked()},
                  {"owned_worker", worker > 0},
                  {"exit_code", exit}};
        if (fs::exists(out / "manifest.json"))
            s["manifest"] = read_json(out / "manifest.json");
        if (fs::exists(out / "reports/summary.json"))
            s["summary"] = read_json(out / "reports/summary.json");
        s["bundle_ready"] = fs::exists(out / "RESULTS_FOR_ASSISTANT.md");
        response.set_content(s.dump(), "application/json");
    });
    server.Get("/api/log", [&](const auto&, auto& response) {
        std::string text;
        if (fs::exists(log)) {
            std::ifstream f(log, std::ios::binary);
            f.seekg(0, std::ios::end);
            auto n = f.tellg();
            f.seekg(n > 24000 ? n - std::streamoff(24000) : std::streampos(0));
            text.assign(std::istreambuf_iterator<char>(f), {});
        }
        response.set_content(sanitize_utf8(text), "text/plain; charset=utf-8");
    });
    server.Get("/report", [&](const auto&, auto& response) {
        if (fs::exists(out / "reports/index.html"))
            response.set_content(read_text(out / "reports/index.html"), "text/html; charset=utf-8");
        else {
            response.status = 404;
            response.set_content("Report not generated yet.", "text/plain");
        }
    });
    server.Get("/download/results", [&](const auto&, auto& response) {
        std::lock_guard<std::mutex> lock(mutex);
        reap();
        if (worker > 0 || locked())
            throw ConfigError("Wait for the worker and automatic bundle finalization");
        auto p = out / "RESULTS_FOR_ASSISTANT.md";
        if (!fs::exists(p))
            throw ConfigError("No bundle yet");
        response.set_header("Content-Disposition", "attachment; filename=RESULTS_FOR_ASSISTANT.md");
        response.set_file_content(p.c_str(), "text/markdown; charset=utf-8");
    });
    server.Post("/api/start", [&](const auto& request, auto& response) {
        std::lock_guard<std::mutex> lock(mutex);
        reap();
        if (worker > 0 || locked())
            throw ConfigError("This output already has an active UI/CLI worker");
        if (file_sha256(config_path) != config_hash)
            throw ConfigError("Config changed; restart the UI");
        auto body = json::parse(request.body);
        std::string stage = body.value("stage", "all");
        if (stage != "all" && stage != "prepare" && stage != "extract" && stage != "answer" &&
            stage != "pilot" && stage != "bundle")
            throw ConfigError("Unknown stage");
        std::vector<std::string> argv = {executable.string(),
                                         stage == "bundle" ? "longmem-bundle" : "longmem",
                                         "--config",
                                         fs::absolute(config_path).string(),
                                         "--out",
                                         out.string()};
        if (stage != "bundle") {
            argv.insert(argv.end(), {"--stage", stage == "pilot" ? "all" : stage});
            if (stage == "pilot")
                argv.insert(argv.end(), {"--stop-after-items", "100"});
            if (body.value("resume", false))
                argv.push_back("--resume");
        }
        worker = run_process(argv, log, false);
        exit = -1;
        response.set_content(json({{"started", true}, {"stage", stage}}).dump(), "application/json");
    });
    server.Post("/api/stop", [&](const auto&, auto& response) {
        std::lock_guard<std::mutex> lock(mutex);
        reap();
        bool sent = worker > 0;
        if (sent)
            kill(worker, SIGTERM);
        response.set_content(json({{"signal_sent", sent},
                                   {"note", "Only this UI's own worker is signalled; prior atomic "
                                            "outputs retained; reporting/bundle may take time."}})
                                 .dump(),
                             "application/json");
    });
    std::thread shutdown([&] {
        while (!stop_requested.load())
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        server.stop();
    });
    std::cout << "LongMemEval UI: http://" << host << ':' << port
              << " ; inference remains STRICT CUDA; controls only\n"
              << std::flush;
    bool listening = server.listen(host, port);
    stop_requested = true;
    shutdown.join();
    if (worker > 0) {
        kill(worker, SIGTERM);
        int status;
        while (waitpid(worker, &status, 0) < 0 && errno == EINTR) {
        }
    }
    return listening ? 0 : 1;
}
} // namespace ctxlab
