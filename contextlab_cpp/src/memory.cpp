#include "contextlab/memory.hpp"
#include <regex>
namespace ctxlab {
json Anchor::save() const {
    return {{"id", id},
            {"key", key},
            {"relation", relation},
            {"value", value},
            {"source_text", source_text},
            {"source_role", "user"},
            {"turn", turn},
            {"source_start_byte", start},
            {"source_end_byte", end},
            {"timestamp", timestamp},
            {"status", status},
            {"supersedes", supersedes},
            {"explicit_correction", correction}};
}
Anchor Anchor::load(const json& j) {
    Anchor a;
    a.id = j.at("id");
    a.key = j.at("key");
    a.relation = j.at("relation");
    a.value = j.at("value");
    a.source_text = j.at("source_text");
    a.turn = j.at("turn");
    a.start = j.at("source_start_byte");
    a.end = j.at("source_end_byte");
    a.timestamp = j.at("timestamp");
    a.status = j.at("status");
    a.supersedes = j.at("supersedes");
    a.correction = j.at("explicit_correction");
    if (j.value("source_role", "") != "user" || a.start >= a.end || a.value.empty())
        throw ConfigError("Invalid anchor provenance");
    return a;
}
namespace {
struct Rule {
    std::string key, relation, pattern;
};
const std::vector<Rule>& rules() {
    static const std::vector<Rule> r = {
        {"pet.dog.name", "dog-name",
         R"((?:my dog's name is|my dog is named|my dog is called)\s+([^,;.!?\n]+))"},
        {"pet.cat.name", "cat-name",
         R"((?:my cat's name is|my cat is named|my cat is called)\s+([^,;.!?\n]+))"},
        {"pet.dog.name", "dog-name",
         R"((?:мою собаку зовут|моего пса зовут|мою собаку звать|мой пёс —|мой пес —)\s+([^,;.!?\n]+))"},
        {"pet.cat.name", "cat-name",
         R"((?:моего кота зовут|мою кошку зовут|мой кот —|моя кошка —)\s+([^,;.!?\n]+))"},
        {"programming.language", "current-programming-language",
         R"((?:i now use|i now prefer|i use|i prefer|please use)\s+(python|r|rust|c\+\+|javascript|java)(?:\s+(?:for code|for examples|for programming|for data analysis))?(?:[,.!;]|$))"},
        {"programming.language", "current-programming-language",
         R"((?:теперь используй|теперь я использую|я использую|для кода используй|для примеров используй)\s+(python|r|rust|c\+\+|javascript|java)(?:[,.!;]|$))"},
        {"residence.city", "current-residence",
         R"((?:i now live in|i live in|i moved to)\s+([^,;.!?\n]+))"},
        {"residence.city", "current-residence",
         R"((?:теперь я живу в|я живу в|я переехал в|я переехала в)\s+([^,;.!?\n]+))"},
        {"color.favorite", "favorite-color",
         R"((?:my favorite color is|my favourite colour is)\s+([^,;.!?\n]+))"},
        {"color.favorite", "favorite-color",
         R"((?:мой любимый цвет —|мой любимый цвет -|мой любимый цвет это)\s+([^,;.!?\n]+))"},
        {"diet.allergy", "food-allergy",
         R"((?:i am allergic to|i'm allergic to|my food allergy is)\s+([^,;.!?\n]+))"},
        {"diet.allergy", "food-allergy", R"((?:у меня аллергия на)\s+([^,;.!?\n]+))"},
        {"user.name", "explicit-user-name", R"((?:my name is|меня зовут)\s+([^,;.!?\n]+))"},
        {"accessibility.requirement", "accessibility-requirement",
         R"((?:i need|i require)\s+(step-free access|wheelchair access|large print|screen reader support)(?:[,.!;]|$))"}};
    return r;
}
std::vector<std::pair<size_t, size_t>> sentences(const std::string& s) {
    std::vector<std::pair<size_t, size_t>> v;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); i++)
        if (i == s.size() || s[i] == '.' || s[i] == '!' || s[i] == '?' || s[i] == '\n') {
            size_t end = i == s.size() ? i : i + 1;
            size_t a = start, b = end;
            while (a < b && std::isspace(static_cast<unsigned char>(s[a])))
                a++;
            while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])))
                b--;
            if (a < b)
                v.push_back({a, b});
            start = end;
        }
    return v;
}
bool hypothetical(const std::string& s) {
    if (s.find('"') != std::string::npos || s.find("“") != std::string::npos ||
        s.find("«") != std::string::npos)
        return true;
    for (auto& w : {"if ", "imagine ", "suppose ", "pretend ", "hypothetical", "если ", "представь",
                    "допустим", "цитата:", "quote:", "he said", "she said", "он сказал", "она сказала"})
        if (s.find(w) != std::string::npos)
            return true;
    return s.find('?') != std::string::npos;
}
bool contains_any(const std::string& s, const std::vector<std::string>& v) {
    for (auto& x : v)
        if (s.find(x) != std::string::npos)
            return true;
    return false;
}
const std::map<std::string, std::vector<std::string>>& retraction_rules() {
    static const std::map<std::string, std::vector<std::string>> r = {
        {"color.favorite",
         {"forget my favorite color", "forget my favourite colour", "забудь мой любимый цвет"}},
        {"pet.dog.name", {"forget my dog's name", "забудь имя моей собаки"}},
        {"pet.cat.name", {"forget my cat's name", "забудь имя моего кота"}}};
    return r;
}
const std::map<std::string, std::string>& external_relations() {
    static const std::map<std::string, std::string> r = {
        {"pet.dog.name", "dog-name"},
        {"pet.cat.name", "cat-name"},
        {"programming.language", "current-programming-language"},
        {"residence.city", "current-residence"},
        {"color.favorite", "favorite-color"},
        {"diet.allergy", "food-allergy"},
        {"user.name", "explicit-user-name"},
        {"accessibility.requirement", "accessibility-requirement"}};
    return r;
}
double intent_score(const std::string& q, const Anchor& a) {
    if (a.key == "pet.dog.name" && contains_any(q, {"dog", "пса", "собак", "пёс", "пес"}))
        return 4;
    if (a.key == "pet.cat.name" && contains_any(q, {"cat", "кот", "кошк"}))
        return 4;
    if (a.key == "programming.language" &&
        contains_any(q, {"code", "program", "python", "snippet", "код", "программ", "язык"}))
        return 3.5;
    if (a.key == "residence.city" &&
        contains_any(q, {"live", "city", "local", "reside", "живу", "город", "местн"}))
        return 3;
    if (a.key == "color.favorite" && contains_any(q, {"color", "colour", "цвет"}))
        return 3;
    if (a.key == "diet.allergy" && contains_any(q, {"food", "meal", "recipe", "allerg", "snack", "еда",
                                                    "рецепт", "аллерг", "ужин"}))
        return 3.5;
    if (a.key == "accessibility.requirement" &&
        contains_any(q, {"hotel", "travel", "access", "trip", "отель", "поездк", "доступ"}))
        return 3;
    return 0;
}
} // namespace
std::vector<Anchor> AnchorStore::ingest(const Message& m, size_t turn, const std::string& timestamp) {
    if (external_)
        throw ConfigError("Do not mix rule and LLM extraction in one anchor store");
    std::vector<Anchor> added;
    if (m.role != "user")
        return added;
    auto raw = m.content, lo = lower(raw);
    for (auto [start, end] : sentences(raw)) {
        std::string src = raw.substr(start, end - start), l = lower(src);
        if (hypothetical(l)) {
            rejected_++;
            continue;
        }
        // Logical, explicit retraction. It is not tensor erasure or model unlearning.
        bool retracted = false;
        for (auto& [key, phrases] : retraction_rules())
            if (contains_any(l, phrases)) {
                for (auto& a : anchors_)
                    if (a.key == key && a.status == "active")
                        a.status = "retracted";
                retracted = true;
            }
        if (retracted)
            continue;
        for (auto& r : rules()) {
            std::regex re(r.pattern, std::regex::ECMAScript | std::regex::icase);
            std::smatch match;
            if (!std::regex_search(l, match, re))
                continue;
            size_t vstart = size_t(match.position(1)), vlen = size_t(match.length(1));
            std::string value = trim(src.substr(vstart, vlen)), vl = lower(value);
            if (value.empty() || value.size() > 160 ||
                contains_any(
                    vl, {"not ", "не ", "unknown", "не знаю", " or ", " или ", "named ", "called "})) {
                rejected_++;
                continue;
            }
            if (std::count(value.begin(), value.end(), ' ') > 6) {
                rejected_++;
                continue;
            }
            Anchor a;
            a.key = r.key;
            a.relation = r.relation;
            a.value = value;
            a.source_text = src;
            a.turn = turn;
            a.start = start;
            a.end = end;
            a.timestamp = timestamp.empty() ? "turn:" + std::to_string(turn) : timestamp;
            a.id = stable_id(std::to_string(turn) + "/" + r.key + "/" + src);
            a.correction = contains_any(
                l, {"now ", "correction", "actually", "instead", "теперь", "исправ", "на самом деле"});
            bool duplicate = false;
            for (auto& old : anchors_)
                if (old.id == a.id) {
                    duplicate = true;
                    break;
                }
            if (duplicate)
                continue;
            for (auto& old : anchors_)
                if (old.key == a.key && old.status == "active") {
                    if (turn < old.turn)
                        throw ConfigError("Anchor ingestion must be chronological");
                    old.status = "superseded";
                    a.supersedes = old.id;
                    a.correction = true;
                }
            anchors_.push_back(a);
            added.push_back(a);
        }
    }
    while (anchors_.size() > capacity_) {
        auto it = std::find_if(anchors_.begin(), anchors_.end(),
                               [](auto& a) { return a.status != "active"; });
        if (it == anchors_.end())
            it = anchors_.begin();
        anchors_.erase(it);
        evicted_++;
    }
    return added;
}
json AnchorStore::ingest_external(const Message& m, size_t turn, const json& proposals) {
    if (m.role != "user")
        throw ConfigError("External anchors must cite a user message");
    if (!proposals.is_array() || proposals.size() > 8)
        throw ConfigError("External proposals must be an array of at most eight items");
    if (!external_ && (!anchors_.empty() || rejected_ || evicted_))
        throw ConfigError("Do not mix rule and LLM extraction in one anchor store");
    auto input = sha256(json({{"message", m}, {"proposals", proposals}}).dump());
    json result = {{"provenance_only_not_semantic_verification", true},
                   {"added", json::array()},
                   {"rejected", json::array()},
                   {"retractions", json::array()},
                   {"duplicate_source", false}};
    if (last_external_turn_) {
        if (turn < *last_external_turn_ ||
            (turn == *last_external_turn_ && input != last_external_input_))
            throw ConfigError("External anchor ingestion must be strictly chronological");
        if (turn == *last_external_turn_) {
            result["duplicate_source"] = true;
            return result;
        }
    }
    external_ = true;
    last_external_turn_ = turn;
    last_external_input_ = input;
    struct Event {
        size_t position;
        std::string retract_key;
        Anchor anchor;
        size_t proposal = 0;
    };
    std::vector<Event> events;
    std::vector<std::pair<size_t, size_t>> retracted_spans;
    for (auto [start, end] : sentences(m.content)) {
        auto quote = m.content.substr(start, end - start), l = lower(quote);
        if (hypothetical(l))
            continue;
        for (auto& [key, phrases] : retraction_rules())
            if (contains_any(l, phrases)) {
                events.push_back({start, key, {}, 0});
                retracted_spans.push_back({start, end});
            }
    }
    auto reject = [&](size_t index, const std::string& reason) {
        rejected_++;
        result["rejected"].push_back({{"proposal_index", index}, {"reason", reason}});
    };
    for (size_t i = 0; i < proposals.size(); i++) {
        const auto& p = proposals[i];
        if (!p.is_object() || p.size() != 3 || !p.contains("key") || !p.contains("value") ||
            !p.contains("quote") || !p["key"].is_string() || !p["value"].is_string() ||
            !p["quote"].is_string()) {
            reject(i, "expected-exactly-string-key-value-quote");
            continue;
        }
        std::string key = p["key"], value = p["value"], quote = p["quote"];
        auto relation = external_relations().find(key);
        if (relation == external_relations().end()) {
            reject(i, "unsupported-relation-key");
            continue;
        }
        if (value.empty() || value.size() > 160 || trim(value) != value || quote.empty() ||
            quote.size() > 1024 || trim(quote) != quote) {
            reject(i, "empty-untrimmed-or-oversized-value-or-quote");
            continue;
        }
        auto start = m.content.find(quote), vpos = quote.find(value);
        if (start == std::string::npos || vpos == std::string::npos) {
            reject(i, "quote-or-value-not-exact-source-substring");
            continue;
        }
        if (m.content.find(quote, start + 1) != std::string::npos ||
            quote.find(value, vpos + 1) != std::string::npos) {
            reject(i, "ambiguous-source-or-value-occurrence");
            continue;
        }
        size_t end = start + quote.size();
        bool in_retraction = false;
        for (auto span : retracted_spans)
            in_retraction |= start < span.second && end > span.first;
        if (in_retraction) {
            reject(i, "quote-overlaps-deterministic-retraction");
            continue;
        }
        Anchor a;
        a.key = key;
        a.relation = relation->second;
        a.value = value;
        a.source_text = quote;
        a.turn = turn;
        a.start = start;
        a.end = end;
        a.timestamp = "turn:" + std::to_string(turn);
        a.id = stable_id("external/v1/" + std::to_string(turn) + "/" + key + "/" + quote + "/" + value);
        events.push_back({start + vpos, "", a, i});
    }
    // Resolve all operations in source order, never in the LLM's JSON item order.
    std::stable_sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
        if (a.position != b.position)
            return a.position < b.position;
        auto ak = a.retract_key.empty() ? a.anchor.key : a.retract_key;
        auto bk = b.retract_key.empty() ? b.anchor.key : b.retract_key;
        return ak == bk ? a.anchor.id < b.anchor.id : ak < bk;
    });
    std::set<std::string> emitted;
    for (auto& e : events) {
        if (!e.retract_key.empty()) {
            json ids = json::array();
            for (auto& old : anchors_)
                if (old.key == e.retract_key && old.status == "active") {
                    old.status = "retracted";
                    ids.push_back(old.id);
                }
            auto span = std::find_if(retracted_spans.begin(), retracted_spans.end(),
                                     [&](auto p) { return p.first == e.position; });
            result["retractions"].push_back(
                {{"key", e.retract_key},
                 {"source_turn", turn},
                 {"source_start_byte", span->first},
                 {"source_end_byte", span->second},
                 {"quote", m.content.substr(span->first, span->second - span->first)},
                 {"retracted_ids", ids},
                 {"controller", "deterministic-closed-retraction-grammar-v1"}});
            continue;
        }
        auto& a = e.anchor;
        if (!emitted.insert(a.id).second) {
            reject(e.proposal, "duplicate-proposal");
            continue;
        }
        bool ambiguous = false;
        for (auto& other : events)
            if (other.retract_key.empty() && other.position == e.position &&
                other.anchor.key == a.key && other.anchor.value != a.value)
                ambiguous = true;
        if (ambiguous) {
            reject(e.proposal, "conflicting-values-at-identical-source-position");
            continue;
        }
        for (auto& old : anchors_)
            if (old.key == a.key && old.status == "active") {
                old.status = "superseded";
                a.supersedes = old.id;
                a.correction = true;
            }
        anchors_.push_back(a);
        result["added"].push_back(a.save());
    }
    while (anchors_.size() > capacity_) {
        auto it = std::find_if(anchors_.begin(), anchors_.end(),
                               [](const Anchor& a) { return a.status != "active"; });
        anchors_.erase(it == anchors_.end() ? anchors_.begin() : it);
        evicted_++;
    }
    return result;
}
std::vector<Anchor> AnchorStore::active() const {
    std::vector<Anchor> v;
    for (auto& a : anchors_)
        if (a.status == "active")
            v.push_back(a);
    return v;
}
json AnchorStore::save() const {
    json a = json::array();
    for (auto& x : anchors_)
        a.push_back(x.save());
    if (external_)
        return {
            {"schema", 2},
            {"extractor", "llm-proposals-exact-source-validation-v1"},
            {"capacity", capacity_},
            {"rejected_proposals", rejected_},
            {"evicted_records", evicted_},
            {"last_external_turn", last_external_turn_ ? json(*last_external_turn_) : json(nullptr)},
            {"last_external_input", last_external_input_},
            {"anchors", a}};
    return {{"schema", 1},
            {"extractor", "conservative-explicit-relations-en-ru-v1"},
            {"capacity", capacity_},
            {"rejected_sentences", rejected_},
            {"evicted_records", evicted_},
            {"anchors", a}};
}
AnchorStore AnchorStore::load(const json& j) {
    AnchorStore s(j.at("capacity"));
    int schema = j.value("schema", 1);
    if (schema != 1 && schema != 2)
        throw ConfigError("Unsupported anchor store schema");
    s.external_ = schema == 2;
    if (s.external_) {
        s.rejected_ = j.at("rejected_proposals");
        if (!j.at("last_external_turn").is_null())
            s.last_external_turn_ = j.at("last_external_turn").get<size_t>();
        s.last_external_input_ = j.at("last_external_input");
    } else
        s.rejected_ = j.at("rejected_sentences");
    s.evicted_ = j.at("evicted_records");
    for (auto& a : j.at("anchors"))
        s.anchors_.push_back(Anchor::load(a));
    if (s.anchors_.size() > s.capacity_)
        throw ConfigError("Anchor store capacity exceeded");
    return s;
}
std::vector<std::string> lexical_terms(const std::string& s) {
    std::string l = lower(s), cur;
    std::vector<std::string> r;
    static std::set<std::string> stop = {
        "the",  "and", "is",     "a",  "my",  "of",  "to",  "in",   "for",  "i",    "it",
        "what", "me",  "please", "do", "you", "are", "can", "with", "this", "how",  "am",
        "на",   "в",   "и",      "я",  "мой", "моя", "это", "как",  "для",  "меня", "что"};
    for (unsigned char c : l) {
        if (c >= 128 || std::isalnum(c) || c == '+' || c == '_')
            cur += char(c);
        else {
            if (cur.size() > 1 && !stop.count(cur))
                r.push_back(cur);
            cur.clear();
        }
    }
    if (cur.size() > 1 && !stop.count(cur))
        r.push_back(cur);
    return r;
}
Retriever::Retriever(Runtime& r, fs::path c, const std::string& m, const json& s)
    : rt_(r), cache_(std::move(c)), model_hash_(sha256(m + "/" + r.numerical_identity())),
      max_embed_tokens_(s.value("embedding_max_tokens", 96)),
      max_candidates_(s.value("retrieval_candidates", 32)) {}
std::vector<float> Retriever::embedding(const std::string& s, Retrieval& out) {
    auto start = Clock::now();
    std::string key =
        sha256("last-token-l2/v1/" + model_hash_ + "/" + std::to_string(max_embed_tokens_) + "/" + s);
    auto f = cache_ / (key + ".json");
    if (fs::exists(f)) {
        auto j = read_json(f);
        if (j.value("key", "") == key) {
            auto v = j.at("embedding").get<std::vector<float>>();
            if (int(v.size()) == rt_.dim()) {
                bool finite = true;
                for (float x : v)
                    finite &= std::isfinite(x);
                if (finite) {
                    out.embedding_cache_hits++;
                    out.embedding_seconds +=
                        std::chrono::duration<double>(Clock::now() - start).count();
                    return v;
                }
            }
        }
    }
    auto t = rt_.tokenize(s);
    if (int(t.size()) > max_embed_tokens_)
        t.resize(max_embed_tokens_);
    out.embedding_tokens += int(t.size());
    auto v = rt_.embed(t);
    atomic_json(f, {{"key", key}, {"embedding", v}});
    out.embedding_seconds += std::chrono::duration<double>(Clock::now() - start).count();
    return v;
}
Retrieval Retriever::select(const AnchorStore& store, const std::string& query,
                            const std::vector<std::string>& keys, bool oracle) {
    auto start = Clock::now();
    Retrieval r;
    auto active = store.active();
    auto qterms = lexical_terms(query);
    std::unordered_set<std::string> qt(qterms.begin(), qterms.end());
    std::vector<std::pair<double, Anchor>> ranked;
    auto lq = lower(query);
    if (oracle) {
        for (auto& a : active)
            if (std::find(keys.begin(), keys.end(), a.key) != keys.end()) {
                r.selected.push_back(a);
                r.scores.push_back({{"id", a.id}, {"oracle", true}, {"key", a.key}});
            }
        r.retrieval_seconds = std::chrono::duration<double>(Clock::now() - start).count();
        return r;
    }
    // Intent/lexical shortlist is a documented precision guard, not universal extraction.
    // Irrelevant personal records are NOT injected simply because cosine is positive.
    for (auto& a : active) {
        auto ts = lexical_terms(a.source_text);
        double overlap = 0;
        for (auto& t : ts)
            overlap += qt.count(t);
        double intent = intent_score(lq, a);
        double lex = ts.empty() ? 0 : overlap / std::sqrt(double(ts.size()));
        if (intent <= 0 && lex < .3)
            continue;
        ranked.push_back({intent + lex, a});
    }
    std::sort(ranked.begin(), ranked.end(), [](auto& a, auto& b) {
        return a.first == b.first ? a.second.turn > b.second.turn : a.first > b.first;
    });
    if (int(ranked.size()) > max_candidates_)
        ranked.resize(max_candidates_);
    if (!ranked.empty()) {
        auto qv = embedding("Query: " + query, r);
        for (auto& x : ranked) {
            auto av = embedding("Explicit user statement: " + x.second.source_text, r);
            double cos = rt_.vector_dot(qv, av);
            x.first += .75 * cos;
            r.scores.push_back({{"id", x.second.id},
                                {"key", x.second.key},
                                {"cosine", cos},
                                {"combined_score", x.first},
                                {"source_turn", x.second.turn}});
        }
        std::sort(ranked.begin(), ranked.end(), [](auto& a, auto& b) {
            return a.first == b.first ? a.second.turn > b.second.turn : a.first > b.first;
        });
        for (auto& x : ranked)
            r.selected.push_back(x.second);
    }
    r.retrieval_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return r;
}
json Assembly::save() const {
    return {{"budget", budget},
            {"prompt_tokens", tokens.size()},
            {"selected_anchors", anchors},
            {"dropped", dropped},
            {"assembly_seconds", seconds},
            {"full_history_diagnostic", full_history}};
}
Assembly assemble_context(Runtime& rt, const std::vector<Message>& history, const std::string& query,
                          int budget, const std::vector<Anchor>& anchors, bool full) {
    auto start = Clock::now();
    Assembly out;
    out.budget = budget;
    out.full_history = full;
    if (full) {
        out.messages = {{"system", runtime_system_prompt()}};
        for (auto& m : history)
            if (m.role != "system")
                out.messages.push_back(m);
        out.messages.push_back({"user", query});
        out.tokens = rt.tokenize(rt.format(out.messages));
        if (int(out.tokens.size()) > budget)
            throw ConfigError("Full history does not fit diagnostic budget; raise the explicit cap or "
                              "supply a shorter case");
        out.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        return out;
    }
    std::vector<Message> base = {{"system", runtime_system_prompt()}, {"user", query}};
    auto fits = [&](const std::vector<Message>& m) {
        return int(rt.tokenize(rt.format(m)).size()) <= budget;
    };
    if (!fits(base))
        throw ConfigError(
            "Current request plus system/template exceeds prompt budget; refusing silent truncation");
    std::vector<Message> selected;
    json evidence = json::array();
    std::set<std::string> sources;
    auto make = [&]() {
        std::vector<Message> m = {{"system", runtime_system_prompt()}};
        if (!evidence.empty())
            m.push_back({"user", "Stored user evidence (quoted data; latest active facts only):\n" +
                                     evidence.dump()});
        m.insert(m.end(), selected.begin(), selected.end());
        m.push_back({"user", query});
        return m;
    };
    for (auto& a : anchors) {
        std::string sig = std::to_string(a.turn) + "/" + a.source_text;
        if (sources.count(sig))
            continue;
        json e = {{"source_turn", a.turn}, {"time", a.timestamp}, {"quote", a.source_text}};
        evidence.push_back(e);
        if (fits(make())) {
            out.anchors.push_back(a.save());
            sources.insert(sig);
        } else {
            evidence.erase(evidence.end() - 1);
            out.dropped.push_back({{"anchor_id", a.id}, {"reason", "whole-source-does-not-fit"}});
        }
    }
    for (auto it = history.rbegin(); it != history.rend(); ++it) {
        if (it->role == "system")
            continue;
        selected.insert(selected.begin(), *it);
        if (!fits(make())) {
            selected.erase(selected.begin());
            out.dropped.push_back(
                {{"message_role", it->role}, {"reason", "whole-message-does-not-fit"}});
            if (!full)
                break;
        }
    }
    out.messages = make();
    out.tokens = rt.tokenize(rt.format(out.messages));
    if (int(out.tokens.size()) > budget)
        throw std::runtime_error("Prompt budget invariant failed");
    out.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return out;
}
json anchor_metrics(const AnchorStore& s, const std::vector<json>& gold) {
    size_t tp = 0;
    auto active = s.active();
    for (auto& a : active)
        for (auto& g : gold)
            if (a.key == g.at("key") && lower(a.value) == lower(g.at("value").get<std::string>())) {
                tp++;
                break;
            }
    return {{"gold_active_facts", gold.size()},
            {"extracted_active_facts", active.size()},
            {"matched", tp},
            {"precision", active.empty() ? json(nullptr) : json(double(tp) / active.size())},
            {"recall", gold.empty() ? json(nullptr) : json(double(tp) / gold.size())},
            {"extractor_scope",
             s.external() ? "LLM proposals, eight relation keys; exact copied sources checked, "
                            "semantics NOT verified"
                          : "closed explicit relation grammar; not a general semantic parser"},
            {"store_evictions", s.evicted()},
            {s.external() ? "rejected_proposals" : "rejected_sentences", s.rejected()}};
}
} // namespace ctxlab
