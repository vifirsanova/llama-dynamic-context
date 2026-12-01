#pragma once
#include "contextlab/runtime.hpp"
namespace ctxlab {
struct Anchor {
    std::string id, key, relation, value, source_text, timestamp, status = "active", supersedes;
    size_t turn = 0, start = 0, end = 0;
    bool correction = false;
    json save() const;
    static Anchor load(const json&);
};
class AnchorStore {
    std::vector<Anchor> anchors_;
    size_t capacity_ = 256;
    size_t rejected_ = 0, evicted_ = 0;
    bool external_ = false;
    std::optional<size_t> last_external_turn_;
    std::string last_external_input_;

  public:
    explicit AnchorStore(size_t capacity = 256, bool external = false)
        : capacity_(capacity), external_(external) {}
    std::vector<Anchor> ingest(const Message&, size_t turn, const std::string& timestamp = "");
    // No rule-extraction fallback: proposals must copy key/value/quote from one user turn.
    // This validates provenance, NOT whether the quoted statement is semantically a fact.
    json ingest_external(const Message&, size_t turn, const json& proposals);
    bool external() const {
        return external_;
    }
    std::vector<Anchor> active() const;
    const std::vector<Anchor>& all() const {
        return anchors_;
    }
    json save() const;
    static AnchorStore load(const json&);
    size_t rejected() const {
        return rejected_;
    }
    size_t evicted() const {
        return evicted_;
    }
};
struct Retrieval {
    std::vector<Anchor> selected;
    json scores = json::array();
    double extraction_seconds = 0, retrieval_seconds = 0, embedding_seconds = 0;
    int embedding_tokens = 0;
    size_t embedding_cache_hits = 0;
};
class Retriever {
    Runtime& rt_;
    fs::path cache_;
    std::string model_hash_;
    int max_embed_tokens_, max_candidates_;
    std::vector<float> embedding(const std::string&, Retrieval&);

  public:
    Retriever(Runtime&, fs::path, const std::string& model_hash, const json& settings);
    Retrieval select(const AnchorStore&, const std::string& query,
                     const std::vector<std::string>& oracle_keys = {}, bool oracle = false);
};
struct Assembly {
    std::vector<Message> messages;
    std::vector<llama_token> tokens;
    json anchors = json::array(), dropped = json::array();
    int budget = 0;
    double seconds = 0;
    bool full_history = false;
    json save() const;
};
Assembly assemble_context(Runtime&, const std::vector<Message>& history, const std::string& query,
                          int budget, const std::vector<Anchor>& anchors = {},
                          bool full_history = false);
json anchor_metrics(const AnchorStore&, const std::vector<json>& gold);
std::vector<std::string> lexical_terms(const std::string&);
} // namespace ctxlab
