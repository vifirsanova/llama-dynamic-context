#include "contextlab/anchors.hpp"
#include "httplib.h"
#include <csignal>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
namespace ctxlab {
int serve_anchors(const fs::path& config_path, const fs::path& output, const std::string& host,
                  int port, const fs::path& executable) {
    auto config = read_json(config_path);
    check_anchor_config(config);
    auto plan = anchor_plan(config, load_anchor_cases(config));
    auto config_hash = file_sha256(config_path);
    auto execution = execution_identity(config.at("runtime"));
    {
        Guard guard(config.at("resources"), .1);
        guard.check();
    }
    if (port < 1 || port > 65535)
        throw ConfigError("Invalid anchors UI port");
    auto out = fs::absolute(output);
    fs::create_directories(out);
    if (fs::exists(out / "manifest.json") &&
        read_json(out / "manifest.json").value("recipe", "") != ANCHOR_RECIPE)
        throw ConfigError("Anchors UI refuses a legacy/native training output directory");
    // Keep the worker's transient stdout OUTSIDE the scientific output namespace.
    auto worker_log = out.parent_path() / (out.filename().string() + ".ui-worker.log");
    auto token = sha256(utc_now() + std::to_string(getpid()) + std::to_string(std::random_device{}()));
    auto html = read_text(fs::path(CTXLAB_SOURCE_DIR) / "web/anchors.html");
    std::string marker = "__CTXLAB_TOKEN__";
    auto marker_at = html.find(marker);
    if (marker_at == std::string::npos)
        throw ConfigError("Anchors UI token marker missing");
    html.replace(marker_at, marker.size(), token);
    httplib::Server server;
    server.set_payload_max_length(8192);
    server.new_task_queue = [] { return new httplib::ThreadPool(4); };
    std::mutex mutex;
    int worker = -1, exit_code = -1;
    auto reap = [&] {
        if (worker > 0) {
            int status = 0;
            if (waitpid(worker, &status, WNOHANG) == worker) {
                exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
                worker = -1;
            }
        }
    };
    auto externally_locked = [&] {
        int fd = open((out / ".run.lock").c_str(), O_CREAT | O_RDWR, 0600);
        if (fd < 0)
            return true;
        bool locked = flock(fd, LOCK_EX | LOCK_NB) != 0;
        if (!locked)
            flock(fd, LOCK_UN);
        close(fd);
        return locked;
    };
    server.set_pre_routing_handler([&](const httplib::Request& request, httplib::Response& response) {
        response.set_header("Cache-Control", "no-store");
        if (request.method == "POST" && request.get_header_value("X-ContextLab-Token") != token) {
            response.status = 403;
            response.set_content("Forbidden", "text/plain");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    server.set_exception_handler([](const auto&, auto& response, std::exception_ptr ep) {
        std::string message = "unknown error";
        try {
            if (ep)
                std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            message = e.what();
        }
        response.status = 400;
        response.set_content(json({{"error", message}}).dump(), "application/json");
    });
    server.Get("/", [&](const auto&, auto& response) {
        response.set_content(html, "text/html; charset=utf-8");
    });
    server.Get("/api/status", [&](const auto&, auto& response) {
        std::lock_guard<std::mutex> lock(mutex);
        reap();
        json status = {{"plan", plan},
                       {"execution", execution},
                       {"out", out.string()},
                       {"worker_running", worker > 0 || externally_locked()},
                       {"owned_worker", worker > 0},
                       {"exit_code", exit_code}};
        if (fs::exists(out / "manifest.json"))
            status["manifest"] = read_json(out / "manifest.json");
        if (fs::exists(out / "reports/summary.json"))
            status["summary"] = read_json(out / "reports/summary.json");
        size_t answers = 0, raw = 0;
        if (fs::exists(out / "answers"))
            for (const auto& p : fs::directory_iterator(out / "answers"))
                answers += p.is_regular_file() && p.path().extension() == ".json";
        for (const auto& m : config.at("models")) {
            auto dir = out / "extraction" / m.at("id").get<std::string>() / "raw";
            if (fs::exists(dir))
                for (const auto& p : fs::directory_iterator(dir))
                    raw += p.is_regular_file() && p.path().extension() == ".json";
        }
        status["completed_raw"] = raw;
        status["completed_answers"] = answers;
        response.set_content(status.dump(), "application/json");
    });
    server.Get("/api/log", [&](const auto&, auto& response) {
        std::string text;
        if (fs::exists(worker_log)) {
            std::ifstream input(worker_log, std::ios::binary);
            input.seekg(0, std::ios::end);
            auto size = input.tellg();
            input.seekg(size > 18000 ? size - std::streamoff(18000) : std::streampos(0));
            text.assign(std::istreambuf_iterator<char>(input), {});
        }
        response.set_content(sanitize_utf8(text), "text/plain; charset=utf-8");
    });
    server.Get("/report", [&](const auto&, auto& response) {
        auto path = out / "reports/index.html";
        if (fs::exists(path))
            response.set_content(read_text(path), "text/html; charset=utf-8");
        else {
            response.status = 404;
            response.set_content("No report yet. Start extraction first.", "text/plain");
        }
    });
    server.Post("/api/start", [&](const auto& request, auto& response) {
        std::lock_guard<std::mutex> lock(mutex);
        reap();
        if (worker > 0 || externally_locked())
            throw ConfigError("A UI or CLI worker is already active for this output");
        if (file_sha256(config_path) != config_hash)
            throw ConfigError("Config changed; restart the UI before launching a worker");
        auto body = json::parse(request.body);
        std::string stage = body.value("stage", "all");
        if (stage != "all" && stage != "extract" && stage != "answer")
            throw ConfigError("Unknown anchors stage");
        std::vector<std::string> argv = {
            executable.string(), "anchors", "--config", fs::absolute(config_path).string(), "--out",
            out.string(),        "--stage", stage};
        if (body.value("resume", false))
            argv.push_back("--resume");
        worker = run_process(argv, worker_log, false);
        exit_code = -1;
        response.set_content(json({{"started", true}, {"stage", stage}}).dump(), "application/json");
    });
    server.Post("/api/stop", [&](const auto&, auto& response) {
        std::lock_guard<std::mutex> lock(mutex);
        reap();
        if (worker > 0)
            kill(worker, SIGTERM);
        response.set_content(
            json({{"signal_sent", worker > 0},
                  {"note",
                   "Only this UI's own worker is stopped; durable prior artifacts are retained."}})
                .dump(),
            "application/json");
    });
    std::thread shutdown([&] {
        while (!stop_requested.load())
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        server.stop();
    });
    std::cout << "Anchors-only UI: http://" << host << ':' << port
              << " ; one worker, strict CUDA, no training\n";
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
