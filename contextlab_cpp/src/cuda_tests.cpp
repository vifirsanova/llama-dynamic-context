#include "contextlab/experiment.hpp"
#include "contextlab-sched.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
namespace ctxlab {
namespace {
template <class T> double maxdiff(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size())
        throw std::runtime_error("Comparison shape mismatch");
    double d = 0;
    for (size_t i = 0; i < a.size(); i++) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            return INFINITY;
        d = std::max(d, std::abs(double(a[i]) - b[i]));
    }
    return d;
}
} // namespace
json scheduler_rejection_test() {
    ggml_context* ctx = nullptr;
    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    auto clean = [&] {
        ggml_contextlab_set_sched_audit(nullptr, nullptr);
        if (sched)
            ggml_backend_sched_free(sched);
        if (cpu)
            ggml_backend_free(cpu);
        if (ctx)
            ggml_free(ctx);
        sched = nullptr;
        cpu = nullptr;
        ctx = nullptr;
    };
    try {
        ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
        if (!ctx)
            throw std::bad_alloc();
        auto* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        auto* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        auto* out = ggml_add(ctx, a, b);
        auto* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        cpu = ggml_backend_cpu_init();
        if (!cpu)
            throw std::runtime_error("CPU reference backend missing for rejection test");
        sched = ggml_backend_sched_new(&cpu, nullptr, 1, ggml_graph_size(graph), false, false);
        if (!sched || !ggml_backend_sched_alloc_graph(sched, graph))
            throw std::bad_alloc();
        std::vector<float> x = {1, 2, 3, 4}, sentinel(4, -12345);
        ggml_backend_tensor_set(a, x.data(), 0, 16);
        ggml_backend_tensor_set(b, x.data(), 0, 16);
        ggml_backend_tensor_set(out, sentinel.data(), 0, 16);
        int rejected = 0;
        ggml_contextlab_set_sched_audit(
            [](ggml_tensor*, ggml_backend_t backend, void* user) {
                bool accept = backend && std::string(ggml_backend_name(backend)) == "CUDA0";
                if (!accept)
                    (*static_cast<int*>(user))++;
                return accept;
            },
            &rejected);
        auto status = ggml_backend_sched_graph_compute(sched, graph);
        std::vector<float> got(4);
        ggml_backend_tensor_get(out, got.data(), 0, 16);
        bool pass = status == GGML_STATUS_FAILED && rejected == 1 && got == sentinel;
        json result = {{"pass", pass},
                       {"status", int(status)},
                       {"refused_nodes", rejected},
                       {"output_untouched", got == sentinel},
                       {"actually_executed_cpu_add", false}};
        clean();
        if (!pass)
            throw std::runtime_error("Strict scheduler allowed a CPU graph to compute");
        return result;
    } catch (...) {
        clean();
        throw;
    }
}
json cuda_math_tests(const fs::path& path) {
    json report = {
        {"kind", "strict-cuda-numerical-preflight"}, {"pass", false}, {"tests", json::array()}};
    auto check = [&](const std::string& name, bool pass, json details = json::object()) {
        report["tests"].push_back({{"name", name}, {"pass", pass}, {"details", details}});
        atomic_json(path, report);
        if (!pass)
            throw std::runtime_error("CUDA numerical acceptance failed: " + name);
    };
    try {
        report["execution"] = execution_identity({{"device", "cuda_strict"}});
        atomic_json(path, report);
        auto rejected = scheduler_rejection_test();
        check("cpu_graph_rejected_before_execution", rejected["pass"], rejected);
        std::vector<float> a(64), b(64);
        for (size_t i = 0; i < a.size(); i++) {
            a[i] = float(std::sin(i * .71));
            b[i] = float(std::cos(i * .31));
        }
        auto expected = RewardHead::normalize(a), actual = cuda_normalize(a);
        check("cuda_l2_normalization", maxdiff(expected, actual) < 1e-6,
              {{"max_abs_error", maxdiff(expected, actual)}});
        double dot = 0;
        for (size_t i = 0; i < a.size(); i++)
            dot += a[i] * b[i];
        check("cuda_vector_dot", std::abs(dot - cuda_dot(a, b)) < 1e-6);
        GateNet gate(64, 64, 42, .5);
        auto tape = gate.forward(a, b);
        std::vector<double> gradient;
        gate.backward(tape, .7, gradient);
        auto probe = cuda_gate_probe(a, b, gate.w, gate.hidden(), .7);
        double ge = maxdiff(gradient, probe.gradient),
               le =
                   std::max(std::abs(double(tape.z0) - probe.z0), std::abs(double(tape.z1) - probe.z1));
        check("cuda_gate_logits_match_cpu_reference", le < 2e-5, {{"max_abs_error", le}});
        check("cuda_gate_all_parameter_gradients_match_reference", ge < 2e-5,
              {{"max_abs_error", ge}, {"parameters", gradient.size()}});
        RewardHead cpu(64), gpu = cpu;
        gpu.set_cuda(true);
        for (int i = 0; i < 3; i++) {
            double x = cpu.train_pair(a, b, .001, .0001), y = gpu.train_pair(a, b, .001, .0001);
            check(
                "cuda_bt_step_" + std::to_string(i + 1),
                std::abs(x - y) < 1e-5 && maxdiff(cpu.w, gpu.w) < 1e-6,
                {{"loss_abs_error", std::abs(x - y)}, {"weight_max_abs_error", maxdiff(cpu.w, gpu.w)}});
        }
        std::vector<std::pair<std::vector<float>, std::vector<float>>> calibration = {
            {a, b}, {b, a}, {a, a}};
        cpu.calibrate(calibration);
        gpu.calibrate(calibration);
        check("cuda_reward_calibration_and_normalized_score",
              std::abs(cpu.mean - gpu.mean) < 1e-7 && std::abs(cpu.sd - gpu.sd) < 1e-7 &&
                  cpu.validation_accuracy == gpu.validation_accuracy &&
                  std::abs(cpu.score(a) - gpu.score(a)) < 1e-6,
              {{"mean_abs_error", std::abs(cpu.mean - gpu.mean)},
               {"sd_abs_error", std::abs(cpu.sd - gpu.sd)}});
        auto resumed = RewardHead::load(gpu.save());
        resumed.set_cuda(true);
        gpu.train_pair(b, a, .001, 0);
        resumed.train_pair(b, a, .001, 0);
        check("cuda_adam_checkpoint_resume_exact", gpu.w == resumed.w &&
                                                       gpu.adam.first == resumed.adam.first &&
                                                       gpu.adam.second == resumed.adam.second);
        GateNet pg_cpu = gate, pg_gpu = gate;
        pg_gpu.adam.use_cuda = true;
        std::vector<std::vector<double>> scores = {gradient, gradient};
        for (auto& x : scores[1])
            x *= .23;
        auto uc = apply_policy_gradient(pg_cpu, scores, {.7, -.2}, 0, .0003, .0001);
        auto ug = apply_policy_gradient(pg_gpu, scores, {.7, -.2}, 0, .0003, .0001);
        check("cuda_policy_gradient_and_adam",
              maxdiff(pg_cpu.w, pg_gpu.w) < 1e-6 &&
                  std::abs(uc.gradient_norm - ug.gradient_norm) < 1e-7 && ug.weight_delta > 0,
              {{"weight_max_abs_error", maxdiff(pg_cpu.w, pg_gpu.w)},
               {"gradient_norm_abs_error", std::abs(uc.gradient_norm - ug.gradient_norm)},
               {"weight_delta", ug.weight_delta}});
        std::vector<float> logits = {-.7f, 1.2f, .5f, -3, 1.2f};
        double z = 0;
        for (auto x : logits)
            z += std::exp(double(x - 1.2f));
        double lp = logits[2] - 1.2f - std::log(z);
        check("cuda_nll_and_kl", std::abs(cuda_logprob(logits, 2) - lp) < 1e-7 &&
                                     std::abs(cuda_kl(logits, logits)) < 1e-12);
        check("cuda_greedy_tie_break", cuda_sample(logits, 17, 0, 3) == 1);
        int sampled = cuda_sample(logits, 29, .8, 3);
        check("cuda_sampling_seed_replay", sampled == cuda_sample(logits, 29, .8, 3) && sampled >= 0 &&
                                               sampled < int(logits.size()));
        report["pass"] = true;
        report["note"] =
            "Reference comparisons do not prove cross-backend bitwise equivalence or LLM quality.";
        atomic_json(path, report);
        return report;
    } catch (const std::exception& e) {
        report["error"] = e.what();
        atomic_json(path, report);
        throw;
    }
}
json cuda_runtime_preflight(Runtime& rt, const fs::path& path) {
    if (!rt.strict_cuda())
        throw ConfigError("CUDA preflight requires cuda_strict runtime");
    json report = {
        {"kind", "real-GGUF-strict-cuda-preflight"}, {"pass", false}, {"tests", json::array()}};
    auto check = [&](const std::string& name, bool pass, json details = json::object()) {
        report["tests"].push_back({{"name", name}, {"pass", pass}, {"details", details}});
        atomic_json(path, report);
        if (!pass)
            throw std::runtime_error("CUDA runtime acceptance failed: " + name);
    };
    try {
        auto tokens = rt.tokenize(rt.format({{"system", runtime_system_prompt()},
                                             {"user", "My dog is named Rex. What is my dog's name?"}}));
        if (tokens.size() > 96)
            tokens.resize(96);
        rt.reset();
        rt.prefill(tokens);
        auto base = rt.last_logits();
        Mode random;
        random.family = "random_gate";
        random.block = 8;
        random.alpha = 0;
        rt.reset(random);
        rt.prefill(tokens);
        auto zero = rt.last_logits();
        auto st = rt.hook.take_stats();
        double diff = maxdiff(base, zero);
        check("cuda_pre_softmax_zero_mask_changes_logits", diff > 1e-5 && st.score_changed > 0,
              {{"max_logit_diff", diff}, {"hook", st.save()}});
        random.alpha = 1;
        rt.reset(random);
        rt.prefill(tokens);
        double identity = maxdiff(base, rt.last_logits());
        check("cuda_all_one_mask_identity", identity < 1e-4, {{"max_logit_diff", identity}});
        Mode mode;
        mode.family = "gate";
        mode.block = 8;
        GateNet gate(rt.head_dim(), 64, 42, .5);
        gate.adam.use_cuda = true;
        rt.reset(mode, &gate, true, 1, 17);
        rt.prefill(tokens);
        st = rt.hook.take_stats();
        auto updated = apply_policy_gradient(gate, {st.grad_logp}, {1.}, 0, .0003, 0);
        check("cuda_qk_gate_backward_and_optimizer",
              st.decisions > 0 && updated.gradient_norm > 0 && updated.weight_delta > 0,
              {{"decisions", st.decisions},
               {"gradient_norm", updated.gradient_norm},
               {"weight_delta", updated.weight_delta}});
        for (auto family : {"raw_attention_kv", "probability_kv"}) {
            Mode m;
            m.family = family;
            m.collect_attention = true;
            rt.reset(m);
            rt.prefill(tokens);
            auto scores = rt.hook.take_stats();
            check(std::string("cuda_importance_") + family,
                  !scores.importance.empty() &&
                      (m.family != "probability_kv" || scores.probability_rows > 0),
                  scores.save());
        }
        auto execution = rt.execution_status();
        bool audited = execution["audited_compute_nodes"].get<uint64_t>() > 0 &&
                       execution["rejected_non_cuda_nodes"] == 0 &&
                       execution["audited_backends"].size() == 1 &&
                       execution["audited_backends"][0] == "CUDA0";
        check("all_real_compute_nodes_scheduled_on_cuda", audited, execution);
        report["execution"] = execution;
        report["pass"] = true;
        rt.reset();
        atomic_json(path, report);
        return report;
    } catch (const std::exception& e) {
        report["execution"] = rt.execution_status();
        report["error"] = e.what();
        atomic_json(path, report);
        throw;
    }
}
} // namespace ctxlab
