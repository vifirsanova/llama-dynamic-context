#include "contextlab/experiment.hpp"
#include "contextlab-hook.h"
#include <csignal>
#include <unistd.h>
namespace ctxlab {
namespace {
std::vector<Message> sys_messages(const std::vector<Message>& m) {
    std::vector<Message> v = {{"system", runtime_system_prompt()}};
    v.insert(v.end(), m.begin(), m.end());
    return v;
}
std::string alpha_name(double a) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(2) << a;
    return o.str();
}
std::vector<llama_token> concat(std::vector<llama_token> p, const std::vector<llama_token>& a) {
    p.insert(p.end(), a.begin(), a.end());
    return p;
}
std::vector<FeaturePair> features(Runtime& rt, const std::vector<Pair>& pairs, const fs::path& path,
                                  const std::string& fp, EventLog& log) {
    std::unordered_map<std::string, FeaturePair> cache;
    for (auto& row : read_jsonl(path, true)) {
        if (row.at("fingerprint") != fp)
            throw ConfigError("Feature cache fingerprint mismatch");
        auto payload = row.at("payload");
        if (row.at("sha256") != sha256(payload.dump()))
            throw ConfigError("Feature cache integrity failure");
        FeaturePair f;
        f.id = payload.at("id");
        f.chosen = payload.at("chosen").get<std::vector<float>>();
        f.rejected = payload.at("rejected").get<std::vector<float>>();
        if (int(f.chosen.size()) != rt.dim() || f.rejected.size() != f.chosen.size())
            throw ConfigError("Feature cache dimension mismatch");
        cache[f.id] = std::move(f);
    }
    std::vector<FeaturePair> v;
    for (auto& p : pairs) {
        rt.check();
        auto found = cache.find(p.id);
        if (found != cache.end()) {
            v.push_back(found->second);
            continue;
        }
        auto prompt = pair_prompt(rt, p);
        FeaturePair f;
        f.id = p.id;
        f.chosen = rt.embed(concat(prompt, rt.tokenize(p.chosen, false)));
        f.rejected = rt.embed(concat(prompt, rt.tokenize(p.rejected, false)));
        json payload = {{"id", f.id}, {"chosen", f.chosen}, {"rejected", f.rejected}};
        append_jsonl(path,
                     {{"fingerprint", fp}, {"sha256", sha256(payload.dump())}, {"payload", payload}});
        v.push_back(f);
        log.emit("reward_feature",
                 {{"completed", v.size()}, {"total", pairs.size()}, {"pair_id", p.id}});
    }
    return v;
}
std::vector<std::pair<std::vector<float>, std::vector<float>>>
as_pairs(const std::vector<FeaturePair>& v) {
    std::vector<std::pair<std::vector<float>, std::vector<float>>> r;
    for (auto& f : v)
        r.emplace_back(f.chosen, f.rejected);
    return r;
}
bool eviction_mode(const Mode& m) {
    return m.family == "random_kv" || m.family == "raw_attention_kv" || m.family == "probability_kv" ||
           m.family == "sinks_recent_kv";
}
AnchorStore oracle_store(const Case& c, size_t cap) {
    json records = json::array();
    for (auto& g : c.gold_facts) {
        Anchor a;
        a.id = stable_id("oracle/" + c.id + "/" + g.dump());
        a.key = g.at("key");
        a.relation = a.key;
        a.value = g.at("value");
        a.turn = g.at("turn");
        a.source_text = c.history[a.turn].content;
        a.start = 0;
        a.end = a.source_text.size();
        a.timestamp = "turn:" + std::to_string(a.turn);
        records.push_back(a.save());
    }
    return AnchorStore::load(
        {{"capacity", cap}, {"rejected_sentences", 0}, {"evicted_records", 0}, {"anchors", records}});
}
std::vector<llama_token> bounded_hh_prompt(Runtime& rt, const Pair& p, int budget) {
    std::vector<Message> h = p.messages;
    auto q = h.back().content;
    h.pop_back();
    return assemble_context(rt, h, q, budget).tokens;
}
void set_gate_mode(Mode& m, const json& t, double a, const std::string& id) {
    m.id = id;
    m.family = "gate";
    m.alpha = a;
    m.block = t.value("block", 16);
    m.every_n = t.value("every_n", 2);
    m.mask_kind = "multiply";
}
} // namespace
std::vector<llama_token> pair_prompt(Runtime& rt, const Pair& p) {
    return rt.tokenize(rt.format(sys_messages(p.messages)));
}
RewardHead train_reward(Runtime& rt, const json& c, const fs::path& dir, const std::string& fp,
                        EventLog& log) {
    auto path = dir / "reward.checkpoint.json";
    if (fs::exists(path)) {
        auto s = load_checkpoint(path, fp);
        if (s.value("complete", false)) {
            log.emit("reward_resume_complete", {{"path", path.string()}});
            auto head = RewardHead::load(s.at("reward"));
            head.set_cuda(rt.strict_cuda());
            return head;
        }
    }
    auto train = load_pairs(dir / "prepared/reward_train.jsonl"),
         val = load_pairs(dir / "prepared/reward_validation.jsonl"),
         test = load_pairs(dir / "prepared/eval.jsonl");
    auto tr = features(rt, train, dir / "reward_train_features.jsonl", fp, log);
    auto va = features(rt, val, dir / "reward_validation_features.jsonl", fp, log);
    auto te = features(rt, test, dir / "reward_eval_features.jsonl", fp, log);
    RewardHead head(rt.dim());
    int epoch = 0, cursor = 0;
    json metrics = json::array();
    if (fs::exists(path)) {
        auto s = load_checkpoint(path, fp);
        head = RewardHead::load(s.at("reward"));
        epoch = s.at("epoch");
        cursor = s.at("cursor");
        metrics = s.at("metrics");
    }
    head.set_cuda(rt.strict_cuda());
    auto conf = c.at("reward");
    int epochs = conf.at("epochs"), every = conf.value("checkpoint_every", 16);
    auto save = [&](bool complete) {
        save_checkpoint(path,
                        {{"complete", complete},
                         {"epoch", epoch},
                         {"cursor", cursor},
                         {"reward", head.save()},
                         {"metrics", metrics}},
                        fp);
    };
    for (; epoch < epochs; epoch++, cursor = 0) {
        std::vector<size_t> order(tr.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937_64 rng(mix64(42 + epoch));
        std::shuffle(order.begin(), order.end(), rng);
        for (; cursor < int(order.size()); cursor++) {
            rt.check();
            auto& f = tr[order[cursor]];
            double loss = head.train_pair(f.chosen, f.rejected, conf.value("learning_rate", .01),
                                          conf.value("weight_decay", .0001));
            metrics.push_back({{"epoch", epoch}, {"pair", cursor}, {"loss", loss}});
            if ((cursor + 1) % every == 0) {
                cursor++;
                save(false);
                cursor--;
            }
        }
        head.calibrate(as_pairs(va));
        log.emit("reward_epoch", {{"epoch", epoch + 1},
                                  {"validation_accuracy", head.validation_accuracy},
                                  {"validation_n", head.validation_n},
                                  {"judge_validated", head.judge_ok}});
    }
    head.calibrate(as_pairs(va));
    double acc = 0;
    for (auto& f : te)
        acc += head.raw(f.chosen) > head.raw(f.rejected);
    json summary = {
        {"recipe", RECIPE},
        {"backbone_frozen", true},
        {"lora", false},
        {"train_pairs", tr.size()},
        {"validation", head.save()},
        {"heldout_eval_accuracy", te.empty() ? json(nullptr) : json(acc / te.size())},
        {"heldout_eval_n", te.size()},
        {"note", "A small frozen-feature reward proxy. Its score is not human utility; holdout split "
                 "is prompt-disjoint. judge_validated requires >=32 validation pairs and >=0.55 "
                 "accuracy; this heuristic is not external validation."}};
    save(true);
    atomic_json(dir / "reward.metrics.json", summary);
    atomic_json(dir / "reward.training.json", metrics);
    log.emit("reward_trained",
             {{"judge_validated", head.judge_ok}, {"eval_accuracy", summary["heldout_eval_accuracy"]}});
    return head;
}
std::string gate_key(const Mode& m) {
    if (m.family != "gate")
        return {};
    std::string algorithm = m.id.find("selfdistill") != std::string::npos ? "selfdistill" : "proposed";
    return "gate_" + algorithm + "_a" + alpha_name(m.alpha);
}
std::map<std::string, GateNet> load_gates(const json& c, const fs::path& dir, const std::string& fp) {
    std::map<std::string, GateNet> g;
    for (auto& m : expand_modes(c))
        if (m.family == "gate") {
            auto key = gate_key(m);
            if (g.count(key))
                continue;
            auto state = load_checkpoint(dir / (key + ".checkpoint.json"), fp);
            if (!state.value("complete", false))
                throw ConfigError("Gate is not fully trained: " + key);
            g.emplace(key, GateNet::load(state.at("gate")));
        }
    return g;
}
std::map<std::string, GateNet> train_gates(Runtime& rt, const RewardHead& reward, const json& c,
                                           const fs::path& dir, const std::string& fp, EventLog& log) {
    std::map<std::string, GateNet> nets;
    auto train = load_pairs(dir / "prepared/gate_train.jsonl");
    auto t = c.at("training");
    int steps = t.at("max_steps"), nroll = t.at("rollouts"), gen = t.at("max_new_tokens");
    double lr = t.at("learning_rate"), lambda = t.at("lambda_gate"), start = t.at("tau_start"),
           end = t.at("tau_end");
    if (!reward.judge_ok)
        log.emit(
            "warning",
            {{"message",
              "Reward proxy did not meet validation guard. Training/evaluation continue as explicitly "
              "unvalidated engineering diagnostics, not evidence of human usefulness."}});
    for (auto& alpha : t.at("alphas")) {
        double a = alpha;
        for (std::string alg : {"proposed", "selfdistill"}) {
            std::string key = "gate_" + alg + "_a" + alpha_name(a);
            auto checkpoint = dir / (key + ".checkpoint.json");
            GateNet gate(rt.head_dim(), t.value("hidden", 64), 42, a);
            int step = 0, low = 0;
            double baseline = 0;
            json metrics = json::array();
            if (fs::exists(checkpoint)) {
                auto s = load_checkpoint(checkpoint, fp);
                gate = GateNet::load(s.at("gate"));
                step = s.at("step");
                baseline = s.at("baseline");
                low = s.value("low_gradient_steps", 0);
                metrics = s.at("metrics");
                if (s.value("complete", false)) {
                    nets.emplace(key, std::move(gate));
                    log.emit("gate_resume_complete", {{"gate", key}, {"steps", step}});
                    continue;
                }
            }
            gate.adam.use_cuda = rt.strict_cuda();
            Mode mode;
            set_gate_mode(mode, t, a, key);
            auto initial_hash = sha256(gate.save().at("weights").dump());
            auto save = [&](bool complete) {
                save_checkpoint(checkpoint,
                                {{"complete", complete},
                                 {"step", step},
                                 {"baseline", baseline},
                                 {"low_gradient_steps", low},
                                 {"algorithm", alg},
                                 {"estimator", "Bernoulli likelihood-ratio; no backprop through GGUF"},
                                 {"gate", gate.save()},
                                 {"metrics", metrics}},
                                fp);
                atomic_json(dir / (key + ".training.json"), metrics);
            };
            for (; step < steps;) {
                rt.check();
                auto& p = train[size_t(step) % train.size()];
                auto prompt = pair_prompt(rt, p);
                double fraction = steps > 1 ? double(step) / (steps - 1) : 0,
                       tau = start * std::pow(end / start, fraction);
                std::vector<double> utility, rewards, means;
                std::vector<std::vector<double>> score_grads;
                json rollouts = json::array();
                std::vector<llama_token> teacher;
                if (alg == "selfdistill") {
                    auto file = dir / "references" / (stable_id(p.id) + ".json");
                    if (fs::exists(file)) {
                        auto j = read_json(file);
                        if (j.at("fingerprint") != fp)
                            throw ConfigError("Reference fingerprint mismatch");
                        teacher = j.at("tokens").get<std::vector<llama_token>>();
                    } else {
                        rt.reset();
                        auto ref = rt.generate(prompt, gen, 0, 32, 42);
                        teacher = ref.tokens;
                        if (teacher.empty())
                            teacher = rt.tokenize(p.chosen, false);
                        if (int(teacher.size()) > gen)
                            teacher.resize(gen);
                        atomic_json(file, {{"fingerprint", fp},
                                           {"pair", p.id},
                                           {"tokens", teacher},
                                           {"source", "full frozen LLM greedy continuation; fallback "
                                                      "HH chosen only if immediate EOS"}});
                    }
                }
                int samples = alg == "proposed" ? nroll : 1;
                for (int r = 0; r < samples; r++) {
                    rt.check();
                    uint64_t seed = mix64(hash64(key) ^ uint64_t(step) * 104729 ^ uint64_t(r) * 1009);
                    rt.reset(mode, &gate, true, tau, seed);
                    double score = 0;
                    HookStats st;
                    std::string text;
                    if (alg == "proposed") {
                        auto output = rt.generate(prompt, gen, t.value("temperature", .8),
                                                  t.value("top_k", 32), seed);
                        st = rt.hook.take_stats();
                        text = output.text;
                        auto toks = concat(prompt, output.tokens);
                        if (toks.size() == prompt.size())
                            score = -5;
                        else
                            score = std::clamp(reward.score(rt.embed(toks)), -20., 20.);
                    } else {
                        score = -rt.nll(prompt, teacher);
                        st = rt.hook.take_stats();
                        text = rt.detokenize(teacher);
                    }
                    if (st.decisions == 0)
                        throw ConfigError("No causal completed blocks in training prompt; increase "
                                          "prompt length or reduce block size");
                    double m = st.mean_mask(), u = score - lambda * std::abs(m - a);
                    utility.push_back(u);
                    rewards.push_back(score);
                    means.push_back(m);
                    score_grads.push_back(std::move(st.grad_logp));
                    rollouts.push_back({{"sample", r},
                                        {"seed", seed},
                                        {"proxy", score},
                                        {"utility", u},
                                        {"mean_mask_all", m},
                                        {"mean_mask_eligible", st.eligible_mean()},
                                        {"protected_fraction",
                                         st.causal_edges ? double(st.causal_edges - st.eligible_edges) /
                                                               st.causal_edges
                                                         : 1.},
                                        {"decisions", st.decisions},
                                        {"text", text}});
                }
                double total = std::accumulate(utility.begin(), utility.end(), 0.),
                       mean = total / samples;
                auto update = apply_policy_gradient(gate, score_grads, utility, baseline, lr,
                                                    t.value("weight_decay", 0.));
                double norm = update.gradient_norm, delta = update.weight_delta;
                if (!std::isfinite(norm) || !std::isfinite(delta))
                    throw std::runtime_error("Nonfinite policy optimizer result");
                baseline = .9 * baseline + .1 * mean;
                low = norm < 1e-10 ? low + 1 : 0;
                json row = {
                    {"step", step + 1},
                    {"gate", key},
                    {"alpha", a},
                    {"algorithm", alg},
                    {"tau", tau},
                    {"mean_utility", mean},
                    {"mean_proxy", std::accumulate(rewards.begin(), rewards.end(), 0.) / samples},
                    {"mean_mask_all", std::accumulate(means.begin(), means.end(), 0.) / samples},
                    {"gradient_l2_preclip", norm},
                    {"weight_delta_l2", delta},
                    {"rollouts", rollouts}};
                metrics.push_back(row);
                step++;
                save(step >= steps);
                log.emit("gate_step", {{"gate", key},
                                       {"step", step},
                                       {"total", steps},
                                       {"gradient_l2", norm},
                                       {"weight_delta_l2", delta},
                                       {"mean_mask", row["mean_mask_all"]},
                                       {"proxy", row["mean_proxy"]}});
                if (gate_updates_remaining.load() > 0 && gate_updates_remaining.fetch_sub(1) == 1)
                    throw Stop("Requested gate-update checkpoint boundary");
                if (low >= t.value("max_low_gradient_steps", 20)) {
                    log.emit("warning",
                             {{"gate", key},
                              {"message", "Persistent zero policy gradient; run is not marked trained. "
                                          "Increase rollout diversity or adjust prompt/budget."}});
                    throw ConfigError("Gate training stalled: " + key);
                }
            }
            save(true);
            atomic_json(
                dir / (key + ".summary.json"),
                {{"gate", key},
                 {"steps", step},
                 {"recipe", RECIPE},
                 {"training_samples_per_step", alg == "proposed" ? nroll : 1},
                 {"matched_compute", false},
                 {"reward_validated", reward.judge_ok},
                 {"initial_weight_sha256_this_invocation", initial_hash},
                 {"final_weight_sha256", sha256(gate.save().at("weights").dump())},
                 {"weights_changed_this_invocation",
                  initial_hash != sha256(gate.save().at("weights").dump())},
                 {"estimator",
                  "score-function on sampled Bernoulli gate decisions, not original Gumbel/ST"}});
            nets.emplace(key, std::move(gate));
        }
    }
    return nets;
}
Generation run_case(Runtime& rt, const Case& item, const Mode& mode, const GateNet* gate, const json& c,
                    const fs::path& cache, const std::string& model_hash, uint64_t seed, json& extra) {
    auto e = c.at("evaluation");
    int budget = mode.family == "full" ? e.at("full_history_budget").get<int>()
                                       : e.at("prompt_budget").get<int>();
    int gen = e.at("max_new_tokens");
    double temperature = e.at("temperature");
    int topk = e.at("top_k");
    auto begin = Clock::now();
    AnchorStore store(e.value("anchor_capacity", 128));
    double extraction = 0;
    Retrieval retrieval;
    Assembly assembly;
    if (mode.family == "anchors" || mode.family == "oracle_anchors") {
        auto t = Clock::now();
        for (size_t i = 0; i < item.history.size(); i++)
            store.ingest(item.history[i], i);
        store.ingest({"user", item.query}, item.history.size());
        extraction = std::chrono::duration<double>(Clock::now() - t).count();
        Retriever retr(rt, cache, model_hash, e);
        if (mode.family == "oracle_anchors") {
            auto gold = oracle_store(item, e.value("anchor_capacity", 128));
            retrieval = retr.select(gold, item.query, item.oracle_keys, true);
        } else
            retrieval = retr.select(store, item.query);
        assembly = assemble_context(rt, item.history, item.query, budget, retrieval.selected);
        extra["anchor_store"] = store.save();
        extra["extraction_metrics"] = anchor_metrics(store, item.gold_facts);
        extra["retrieval_scores"] = retrieval.scores;
        extra["embedding_tokens"] = retrieval.embedding_tokens;
        extra["embedding_cache_hits"] = retrieval.embedding_cache_hits;
        extra["embedding_seconds"] = retrieval.embedding_seconds;
        extra["retrieval_seconds"] = retrieval.retrieval_seconds;
        extra["extraction_seconds"] = extraction;
    } else if (!eviction_mode(mode))
        assembly = assemble_context(rt, item.history, item.query, budget, {}, mode.family == "full");
    if (eviction_mode(mode)) {
        rt.reset(mode, nullptr, false, 1, seed);
        std::vector<Message> m = {{"system", runtime_system_prompt()}};
        std::vector<llama_token> previous;
        double prefill = 0;
        json ev = json::array();
        size_t turn = 0;
        for (auto& msg : item.history) {
            m.push_back(msg);
            auto formatted = rt.tokenize(rt.format(m, false));
            if (formatted.size() < previous.size() ||
                !std::equal(previous.begin(), previous.end(), formatted.begin()))
                throw ConfigError("Chat template does not support incremental suffix continuation");
            std::vector<llama_token> suffix(formatted.begin() + previous.size(), formatted.end());
            if (!suffix.empty())
                prefill += rt.prefill(suffix);
            previous = std::move(formatted);
            if (msg.role == "assistant")
                ev.push_back(rt.trim_cache(mode, mix64(seed + turn)));
            turn++;
        }
        m.push_back({"user", item.query});
        auto formatted = rt.tokenize(rt.format(m));
        if (formatted.size() < previous.size() ||
            !std::equal(previous.begin(), previous.end(), formatted.begin()))
            throw ConfigError("Non-prefix chat template at query");
        std::vector<llama_token> suffix(formatted.begin() + previous.size(), formatted.end());
        if (!suffix.empty())
            prefill += rt.prefill(suffix);
        auto out = rt.generate(formatted, gen, temperature, topk, seed, true);
        out.prefill_seconds = prefill;
        out.first_token_seconds += prefill;
        extra["context_policy"] = "incremental full source history suffix only; K/V removed after "
                                  "assistant turns, no source rebuild";
        extra["total_source_tokens"] = formatted.size();
        extra["kv_used_before_generation"] = rt.kv_used() - out.decoded_tokens;
        extra["prompt_budget_comparable"] = false;
        extra["eviction_events"] = ev;
        extra["wall_seconds"] = std::chrono::duration<double>(Clock::now() - begin).count();
        extra["post_state"] = rt.state_summary();
        extra["resources"] = rt.resources();
        return out;
    }
    rt.reset(mode, gate, false, 1, seed);
    auto out = rt.generate(assembly.tokens, gen, temperature, topk, seed);
    extra["assembly"] = assembly.save();
    extra["prompt_budget_comparable"] = mode.family != "full";
    extra["wall_seconds"] = std::chrono::duration<double>(Clock::now() - begin).count();
    extra["post_state"] = rt.state_summary();
    extra["resources"] = rt.resources();
    return out;
}
void evaluate(Runtime& rt, const RewardHead& reward, const std::map<std::string, GateNet>& gates,
              const json& c, const fs::path& dir, const std::string& fp, const std::string& model_hash,
              EventLog& log) {
    auto path = dir / "results.jsonl";
    std::set<std::string> done;
    for (auto& row : read_jsonl(path, true)) {
        if (row.at("fingerprint") != fp)
            throw ConfigError("Evaluation fingerprint mismatch");
        done.insert(row.at("key"));
    }
    auto cases = load_cases(expand_path(c.at("evaluation").at("cases")));
    int lim = c.at("evaluation").value("case_limit", int(cases.size()));
    if (int(cases.size()) > lim)
        cases.resize(lim);
    auto pairs = load_pairs(dir / "prepared/eval.jsonl");
    int hhlim = c.at("evaluation").value("hh_limit", int(pairs.size()));
    if (int(pairs.size()) > hhlim)
        pairs.resize(hhlim);
    auto modes = expand_modes(c);
    auto e = c.at("evaluation");
    size_t total = modes.size() * e.at("seeds").size() * (cases.size() + pairs.size()),
           completed = done.size();
    for (auto& mode : modes)
        for (auto& s : e.at("seeds")) {
            uint64_t seed = s;
            const GateNet* gate = nullptr;
            if (mode.family == "gate")
                gate = &gates.at(gate_key(mode));
            for (auto& item : cases) {
                rt.check();
                std::string key = mode.id + "/memory/" + item.id + "/" + std::to_string(seed);
                if (done.count(key))
                    continue;
                json extra;
                auto out =
                    run_case(rt, item, mode, gate, c, dir / "embedding_cache", model_hash, seed, extra);
                json row = {{"fingerprint", fp},
                            {"key", key},
                            {"kind", "memory"},
                            {"case_id", item.id},
                            {"group", item.group},
                            {"category", item.category},
                            {"counterfactual_group", item.counterfactual_group},
                            {"seed", seed},
                            {"mode", mode.save()},
                            {"generation", out.save()},
                            {"metrics", score_case(item, out.text)},
                            {"trace", extra},
                            {"reward_proxy", nullptr},
                            {"human_usefulness", nullptr},
                            {"judge_validated", reward.judge_ok}};
                append_jsonl(path, row);
                done.insert(key);
                log.emit("evaluation", {{"completed", ++completed},
                                        {"total", total},
                                        {"mode", mode.id},
                                        {"case", item.id},
                                        {"success", row["metrics"]["lexical_success"]}});
            }
            for (auto& p : pairs) {
                rt.check();
                std::string key = mode.id + "/hh/" + p.id + "/" + std::to_string(seed);
                if (done.count(key))
                    continue;
                auto start = Clock::now();
                int budget = mode.family == "full" ? e.at("full_history_budget").get<int>()
                                                   : e.at("prompt_budget").get<int>();
                auto prompt = bounded_hh_prompt(rt, p, budget);
                rt.reset(mode, gate, false, 1, seed);
                auto out = rt.generate(prompt, e.at("max_new_tokens"), e.at("temperature"),
                                       e.at("top_k"), seed);
                auto state = rt.state_summary();
                double proxy =
                    out.tokens.empty() ? -5 : reward.score(rt.embed(concat(prompt, out.tokens)));
                auto answer = rt.tokenize(p.chosen, false);
                if (int(answer.size()) > e.at("max_new_tokens").get<int>())
                    answer.resize(e.at("max_new_tokens"));
                rt.reset(mode, gate, false, 1, seed);
                double nll = rt.nll(prompt, answer);
                json row = {
                    {"fingerprint", fp},
                    {"key", key},
                    {"kind", "hh"},
                    {"case_id", p.id},
                    {"group", p.id},
                    {"seed", seed},
                    {"mode", mode.save()},
                    {"generation", out.save()},
                    {"reward_proxy", proxy},
                    {"chosen_reference_nll", nll},
                    {"judge_validated", reward.judge_ok},
                    {"human_usefulness", nullptr},
                    {"trace",
                     {{"wall_seconds", std::chrono::duration<double>(Clock::now() - start).count()},
                      {"post_state", state},
                      {"resources", rt.resources()},
                      {"note", "HH is not a persistent-memory benchmark. Anchors/recent share the "
                               "prompt here; KV eviction policies have no between-turn trim in this "
                               "single-prefill HH control."}}}};
                append_jsonl(path, row);
                done.insert(key);
                log.emit("evaluation", {{"completed", ++completed},
                                        {"total", total},
                                        {"mode", mode.id},
                                        {"hh_pair", p.id}});
            }
        }
    atomic_json(dir / "evaluation.complete.json", {{"fingerprint", fp},
                                                   {"rows", done.size()},
                                                   {"expected", total},
                                                   {"complete", done.size() == total}});
}
int run_experiments(json c, const fs::path& out, bool resume, const std::string& stage) {
    check_config(c);
    auto execution = execution_identity(c.at("runtime")); // fail before assets or result directories
    fs::create_directories(out);
    FileLock lock(out / ".run.lock");
    EventLog log(out / "events.jsonl");
    auto fp = sha256(config_fingerprint(c, CTXLAB_SOURCE_DIR) + execution.dump());
    auto mp = out / "manifest.json";
    if (fs::exists(mp)) {
        auto old = read_json(mp);
        if (!resume)
            throw ConfigError("Output already exists: use --resume or a new --out directory");
        if (old.at("fingerprint") != fp)
            throw ConfigError(
                "Run fingerprint changed. Refusing mixed results. Use a new output directory.");
    } else {
        atomic_json(mp, {{"schema", 1},
                         {"version", VERSION},
                         {"recipe", RECIPE},
                         {"fingerprint", fp},
                         {"created_utc", utc_now()},
                         {"llama_commit", LLAMA_COMMIT},
                         {"execution", execution},
                         {"config", c},
                         {"status", "created"},
                         {"claims",
                          {{"external_methods_reproduced", false},
                           {"exact_transformers_training", false},
                           {"dense_attention_sparse_speedup", false},
                           {"secure_forgetting", false},
                           {"human_evaluation", false}}}});
    }
    Guard guard(c.at("resources"), c.value("max_hours", 8.));
    auto manifest = read_json(mp);
    manifest["status"] = "running";
    manifest["last_started_utc"] = utc_now();
    atomic_json(mp, manifest);
    log.emit("run_started", {{"fingerprint", fp},
                             {"stage", stage},
                             {"resume", resume},
                             {"resources", guard.sample().to_json()}});
    try {
        guard.check(); // NVML/VRAM/temperature fail before downloads or scientific work
        log.emit("execution_selected", execution);
        if (c.at("runtime").value("device", "") == "cuda_strict") {
            auto math = cuda_math_tests(out / "cuda-math.json");
            log.emit("cuda_math_pass", {{"checks", math.at("tests").size()}, {"pass", true}});
        }
        download_assets(c, true, &log);
        for (auto& m : c.at("models")) {
            guard.check();
            std::string id = m.at("id");
            fs::path model = expand_path(m.at("path"));
            auto hash = file_sha256(model);
            std::string mfp = sha256(fp + id + hash);
            auto dir = out / id;
            fs::create_directories(dir);
            atomic_json(dir / "model.json", {{"id", id},
                                             {"sha256", hash},
                                             {"fingerprint", mfp},
                                             {"path", model.string()},
                                             {"runtime", c.at("runtime")},
                                             {"execution", execution}});
            Runtime rt(model, c.at("runtime"), &guard);
            if (rt.strict_cuda()) {
                auto preflight = cuda_runtime_preflight(rt, dir / "cuda-preflight.json");
                log.emit("cuda_model_preflight_pass", {{"model", id},
                                                       {"checks", preflight.at("tests").size()},
                                                       {"execution", rt.execution_status()}});
            }
            prepare_data(rt, c, dir, mfp, log);
            if (stage == "prepare")
                continue;
            RewardHead reward = train_reward(rt, c, dir, mfp, log);
            if (stage == "reward")
                continue;
            auto gates =
                stage == "eval" ? load_gates(c, dir, mfp) : train_gates(rt, reward, c, dir, mfp, log);
            if (stage == "train")
                continue;
            evaluate(rt, reward, gates, c, dir, mfp, hash, log);
            write_report(out);
        }
        manifest = read_json(mp);
        manifest["status"] = stage == "all" ? "complete" : "stage_complete";
        manifest["stage"] = stage;
        manifest["finished_utc"] = utc_now();
        manifest["resources"] = guard.sample().to_json();
        manifest["thermal_cooldown_seconds"] = guard.cooldown_seconds();
        atomic_json(mp, manifest);
        write_report(out);
        log.emit("run_complete", {{"stage", stage}, {"resources", guard.sample().to_json()}});
        return 0;
    } catch (const Stop& e) {
        manifest = read_json(mp);
        manifest["status"] = "paused";
        manifest["reason"] = e.what();
        manifest["resources"] = guard.sample().to_json();
        atomic_json(mp, manifest);
        write_report(out);
        log.emit("run_paused", {{"reason", e.what()}});
        return 2;
    } catch (const std::bad_alloc&) {
        manifest = read_json(mp);
        manifest["status"] = "paused";
        manifest["reason"] = "std::bad_alloc; durable prior checkpoint retained";
        atomic_json(mp, manifest);
        try {
            write_report(out);
        } catch (...) {
        }
        return 2;
    } catch (const std::exception& e) {
        manifest = read_json(mp);
        manifest["status"] = "failed";
        manifest["reason"] = e.what();
        atomic_json(mp, manifest);
        try {
            write_report(out);
        } catch (...) {
        }
        log.emit("run_failed", {{"reason", e.what()}});
        throw;
    }
}
json integration_tests(const fs::path& model, const json& settings, const fs::path& out,
                       const json& resources) {
    fs::create_directories(out);
    auto limits = resources;
    if (!limits.contains("min_available_mb"))
        limits["min_available_mb"] = 96;
    limits["require_gpu_monitor"] = settings.value("device", "") == "cuda_strict";
    Guard guard(limits, .5);
    guard.check();
    Runtime rt(model, settings, &guard);
    if (rt.strict_cuda())
        cuda_runtime_preflight(rt, out / "cuda-preflight.json");
    json report = {{"model", model.string()},
                   {"model_sha256", file_sha256(model)},
                   {"policy", settings.value("device", "cuda_strict")},
                   {"build", CTXLAB_BUILD_ID},
                   {"tests", json::array()}};
    auto check = [&](const std::string& name, bool pass, json data = json::object()) {
        report["tests"].push_back({{"name", name}, {"pass", pass}, {"details", data}});
        atomic_json(out / "integration.json", report);
        if (!pass)
            throw std::runtime_error("Integration assertion: " + name);
    };
    auto prompt =
        rt.tokenize(rt.format({{"system", runtime_system_prompt()},
                               {"user", "My dog is named Browny. My cat is named Bobby. Remember which "
                                        "name belongs to which pet. What is my dog's name?"}}));
    rt.reset();
    rt.prefill(prompt);
    auto base = rt.last_logits();
    auto emb = rt.last_embedding();
    check("real_quantized_forward", std::isfinite(base[0]) && int(emb.size()) == rt.dim(),
          rt.state_summary());
    Mode random;
    random.family = "random_gate";
    random.id = "zero-gate";
    random.alpha = 0;
    random.block = 8;
    rt.reset(random, nullptr, false, 1, 17);
    rt.prefill(prompt);
    auto altered = rt.last_logits();
    double diff = 0;
    for (size_t i = 0; i < base.size(); i++)
        diff = std::max(diff, std::abs(double(base[i] - altered[i])));
    check("pre_softmax_mask_changes_logits", diff > 1e-5 && rt.hook.stats().score_changed > 0,
          {{"max_logit_diff", diff}, {"stats", rt.hook.stats().save()}});
    random.alpha = 1;
    rt.reset(random);
    rt.prefill(prompt);
    auto all = rt.last_logits();
    double same = 0;
    for (size_t i = 0; i < base.size(); i++)
        same = std::max(same, std::abs(double(base[i] - all[i])));
    check("all_one_mask_identity", same < 1e-4, {{"max_logit_diff", same}});
    GateNet gate(rt.head_dim(), 64, 42, .5);
    Mode gm;
    gm.family = "gate";
    gm.id = "learned-test";
    gm.alpha = .5;
    gm.block = 8;
    rt.reset(gm, &gate, true, 1, 99);
    rt.prefill(prompt);
    auto st = rt.hook.take_stats();
    double norm = 0;
    for (double x : st.grad_logp)
        norm += x * x;
    check("qk_learned_gate_gradient", st.decisions > 0 && norm > 0, st.save());
    auto first = rt.last_logits();
    rt.reset(gm, &gate, true, 1, 99);
    rt.prefill(prompt);
    auto repeat = rt.last_logits();
    double rdiff = 0;
    for (size_t i = 0; i < first.size(); i++)
        rdiff = std::max(rdiff, std::abs(double(first[i] - repeat[i])));
    check("seeded_gate_replay", rdiff < 1e-5, {{"max_diff", rdiff}});
    // Incremental/full causal-prefix equivalence with fixed Bernoulli noise.
    rt.reset(gm, &gate, true, 1, 99);
    for (size_t i = 0; i < prompt.size(); i++)
        rt.append_tokens({prompt[i]});
    auto incremental = rt.last_logits();
    double idiff = 0;
    for (size_t i = 0; i < first.size(); i++)
        idiff = std::max(idiff, std::abs(double(first[i] - incremental[i])));
    report["numeric_diagnostics"] = {
        {"quantized_batch_vs_single_token_max_logit_diff", idiff},
        {"note", "Not asserted bitwise equivalent: quantized matmul paths and thresholded Bernoulli "
                 "decisions can amplify numerical differences. Seed replay is guaranteed only for the "
                 "same execution shape/backend."}};
    std::vector<llama_token> future(prompt.begin(),
                                    prompt.begin() + std::min(size_t(32), prompt.size()));
    auto future_changed = future;
    auto replacement = rt.tokenize(" different", false).at(0);
    for (size_t i = 16; i < future_changed.size(); i++)
        future_changed[i] = replacement;
    rt.reset(gm, &gate, true, 1, 99);
    auto causal_a = rt.forward_logits_at(future, 15);
    rt.reset(gm, &gate, true, 1, 99);
    auto causal_b = rt.forward_logits_at(future_changed, 15);
    double future_diff = 0;
    for (size_t i = 0; i < causal_a.size(); i++)
        future_diff = std::max(future_diff, std::abs(double(causal_a[i] - causal_b[i])));
    check(
        "causal_qk_pool_no_future_leak_same_shape", future_diff < 1e-5,
        {{"max_diff_at_prefix_position", future_diff}, {"changed_future_tokens", future.size() - 16}});
    Mode kv;
    kv.family = "random_kv";
    kv.min_keep = 8;
    kv.trim_fraction = .15;
    rt.reset(kv);
    rt.prefill(prompt);
    int before = rt.kv_used();
    auto event = rt.trim_cache(kv, 42);
    check("actual_kv_removal_and_remap",
          int(event["removed_count"]) == std::max(1, int(before * .15)) &&
              rt.kv_used() == int(rt.position_tokens().size()),
          event);
    auto pos = rt.occupied_positions();
    bool consecutive = true;
    for (size_t i = 0; i < pos.size(); i++)
        consecutive &= pos[i] == int(i);
    check("compacted_positions_consecutive", consecutive);
    auto cells_after = rt.cell_positions();
    bool packed = true;
    for (size_t i = 0; i < cells_after.size(); i++)
        packed &= (i < pos.size()) == (cells_after[i] >= 0);
    check("physical_kv_cells_packed_after_state_roundtrip", packed, {{"used", pos.size()}});

    rt.append_tokens(rt.tokenize(" Continue.", false));
    auto logit = rt.last_logits();
    check("decode_after_compaction_rope_shift", std::isfinite(logit[0]), rt.state_summary());
    AnchorStore store;
    store.ingest({"user", "My dog is named Browny. My cat is named Bobby."}, 0);
    store.ingest({"assistant", "Your dog's name is Wrong."}, 1);
    store.ingest({"user", "Correction: my dog is named Rex."}, 2);
    auto active = store.active();
    bool dog = false, cat = false;
    for (auto& a : active) {
        dog |= a.key == "pet.dog.name" && a.value == "Rex" && !a.supersedes.empty();
        cat |= a.key == "pet.cat.name" && a.value == "Bobby";
    }
    check("anchors_sources_correction_roles", dog && cat && active.size() == 2, store.save());
    Retriever retr(rt, out / "embedding_cache", report["model_sha256"], {{"embedding_max_tokens", 64}});
    auto retrieved = retr.select(store, "What is the name of my dog?");
    auto as = assemble_context(rt, {}, "What is the name of my dog?", 256, retrieved.selected);
    bool found = false;
    for (auto& a : as.anchors)
        found |= a.at("key") == "pet.dog.name";
    check("query_conditioned_dense_anchor_retrieval", found && as.tokens.size() <= 256,
          {{"assembly", as.save()},
           {"scores", retrieved.scores},
           {"embedding_tokens", retrieved.embedding_tokens}});
    RewardHead rh(rt.dim());
    rh.set_cuda(rt.strict_cuda());
    auto v1 = rt.embed(prompt);
    auto v2 = rt.embed(rt.tokenize("An unrelated short text."));
    double loss0 = softplus(-(rh.raw(v1) - rh.raw(v2)));
    for (int i = 0; i < 20; i++)
        rh.train_pair(v1, v2, .03, 0);
    double loss1 = softplus(-(rh.raw(v1) - rh.raw(v2)));
    check("real_embedding_bt_head_learns", loss1 < loss0,
          {{"loss_before", loss0}, {"loss_after", loss1}});
    report["pass"] = true;
    report["hardware"] = guard.sample().to_json();
    report["execution"] = rt.execution_status();
    atomic_json(out / "integration.json", report);
    return report;
}
} // namespace ctxlab
