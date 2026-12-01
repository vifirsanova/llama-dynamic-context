#include "contextlab/longmem.hpp"
#include <zlib.h>
namespace ctxlab {
namespace {
constexpr const char* BEGIN = "-----BEGIN CONTEXTLAB GZIP JSONL BASE64 V1-----";
constexpr const char* END = "-----END CONTEXTLAB GZIP JSONL BASE64 V1-----";
const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
struct GzipWriter {
    gzFile file = nullptr;
    std::set<std::string> dictionary;
    explicit GzipWriter(const fs::path& p) {
        file = gzopen(p.c_str(), "wb3");
        if (!file)
            throw ConfigError("Cannot create bundle gzip");
    }
    ~GzipWriter() {
        if (file)
            gzclose(file);
    }
    void line(const json& q) {
        auto s = q.dump() + "\n";
        size_t at = 0;
        while (at < s.size()) {
            unsigned n = std::min(size_t(1 << 20), s.size() - at);
            int wrote = gzwrite(file, s.data() + at, n);
            if (wrote != int(n))
                throw ConfigError("Bundle gzip write failed");
            at += n;
        }
    }
    std::string intern(const std::string& s) {
        auto key = sha256(s);
        if (dictionary.insert(key).second)
            line({{"type", "string"}, {"key", key}, {"value", s}});
        return key;
    }
    json encode(const json& q) {
        if (q.is_object()) {
            json a = json::array();
            for (auto it = q.begin(); it != q.end(); ++it)
                a.push_back(json::array({it.key(), encode(it.value())}));
            return json::array({"O", a});
        }
        if (q.is_array()) {
            json a = json::array();
            for (const auto& x : q)
                a.push_back(encode(x));
            return json::array({"A", a});
        }
        if (q.is_string()) {
            std::string s = q.get<std::string>();
            if (s.size() < 96)
                return json::array({"S", s});
            json refs = json::array();
            size_t start = 0;
            uint64_t hash = 0;
            for (size_t i = 0; i < s.size(); ++i) {
                hash = (hash << 1) + mix64(static_cast<unsigned char>(s[i]) + 1);
                size_t n = i + 1 - start;
                bool boundary =
                    i + 1 == s.size() || (static_cast<unsigned char>(s[i + 1]) & 0xc0) != 0x80;
                if (boundary && (i + 1 == s.size() || n >= 2048 ||
                                 (n >= 256 && ((hash & 1023) == 0 || s[i] == '\n')))) {
                    refs.push_back(intern(s.substr(start, n)));
                    start = i + 1;
                    hash = 0;
                }
            }
            return json::array({"R", refs});
        }
        return json::array({"N", q});
    }
    void close() {
        if (file) {
            int result = gzclose(file);
            file = nullptr;
            if (result != Z_OK)
                throw ConfigError("Bundle gzip finalization failed");
        }
    }
};
bool safe_relative(const std::string& name) {
    fs::path p(name);
    if (name.empty() || p.is_absolute() || name.find('\\') != std::string::npos)
        return false;
    for (const auto& x : p)
        if (x == "." || x == ".." || x.empty())
            return false;
    return true;
}
void base64_write(std::istream& in, std::ostream& out) {
    unsigned char b[3];
    size_t column = 0;
    while (in) {
        in.read(reinterpret_cast<char*>(b), 3);
        auto n = in.gcount();
        if (!n)
            break;
        uint32_t v = uint32_t(b[0]) << 16;
        if (n > 1)
            v |= uint32_t(b[1]) << 8;
        if (n > 2)
            v |= b[2];
        char text[4] = {alphabet[(v >> 18) & 63], alphabet[(v >> 12) & 63],
                        n > 1 ? alphabet[(v >> 6) & 63] : '=', n > 2 ? alphabet[v & 63] : '='};
        out.write(text, 4);
        column += 4;
        if (column == 76) {
            out << '\n';
            column = 0;
        }
    }
    if (column)
        out << '\n';
}
json decode_tree(const json& q, const fs::path& dict, size_t depth = 0) {
    if (depth > 200 || !q.is_array() || q.size() != 2 || !q[0].is_string())
        throw ConfigError("Invalid bundle typed tree");
    std::string tag = q[0];
    if (tag == "N")
        return q[1];
    if (tag == "S")
        return q[1].get<std::string>();
    if (tag == "R") {
        std::string s;
        for (const auto& key : q[1]) {
            std::string k = key;
            if (k.size() != 64 || k.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw ConfigError("Invalid dictionary key");
            auto part = read_text(dict / k);
            if (sha256(part) != k)
                throw ConfigError("Bundle string checksum mismatch");
            s += part;
            if (s.size() > 64 * 1024 * 1024)
                throw ConfigError("Decoded string exceeds bound");
        }
        return s;
    }
    if (tag == "A") {
        json a = json::array();
        for (const auto& x : q[1])
            a.push_back(decode_tree(x, dict, depth + 1));
        return a;
    }
    if (tag == "O") {
        json a = json::object();
        for (const auto& x : q[1]) {
            std::string k = x.at(0);
            if (a.contains(k))
                throw ConfigError("Duplicate decoded object key");
            a[k] = decode_tree(x.at(1), dict, depth + 1);
        }
        return a;
    }
    throw ConfigError("Unknown bundle tree tag");
}
} // namespace
void write_results_bundle(const fs::path& directory) {
    auto out = fs::absolute(directory);
    auto manifest = read_json(out / "manifest.json");
    if (manifest.value("recipe", "") != LONGMEM_RECIPE)
        throw ConfigError("Bundle requires a LongMem output directory");
    std::vector<fs::path> files;
    std::vector<std::string> excluded;
    for (const auto& entry : fs::recursive_directory_iterator(out)) {
        if (entry.is_symlink())
            throw ConfigError("Symlinks forbidden in result bundle input");
        if (!entry.is_regular_file())
            continue;
        auto rel = fs::relative(entry.path(), out).generic_string();
        if (rel.rfind("embedding_cache/", 0) == 0 || rel == ".run.lock" ||
            rel.rfind("RESULTS_FOR_ASSISTANT", 0) == 0 || rel.rfind(".bundle-", 0) == 0 ||
            entry.path().extension() == ".html") {
            continue;
        }
        auto ext = entry.path().extension().string();
        if (ext != ".json" && ext != ".jsonl" && ext != ".csv" && ext != ".md" && ext != ".txt")
            throw ConfigError("Unexpected non-text scientific output: " + rel);
        if (!safe_relative(rel))
            throw ConfigError("Unsafe bundle path");
        files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    auto gzip = out / ".bundle-payload.tmp.gz";
    GzipWriter writer(gzip);
    writer.line({{"type", "header"},
                 {"format", "contextlab-lossless-typed-jsonl-v1"},
                 {"recipe", LONGMEM_RECIPE},
                 {"fingerprint", manifest.at("fingerprint")},
                 {"status", manifest.at("status")},
                 {"note", "JSON strings content-addressed with UTF8-safe chunks; reconstruct native "
                          "bytes and check every file SHA256"}});
    size_t bytes = 0;
    for (const auto& file : files) {
        std::string rel = fs::relative(file, out).generic_string(), text = read_text(file);
        bytes += text.size();
        auto digest = sha256(text);
        std::string codec = "text";
        json data;
        if (file.extension() == ".json") {
            auto parsed = json::parse(text);
            if (parsed.dump(2) + "\n" == text) {
                codec = "json2";
                data = writer.encode(parsed);
            } else
                data = writer.encode(json(text));
        } else if (file.extension() == ".jsonl") {
            writer.line(
                {{"type", "jsonl_begin"}, {"path", rel}, {"bytes", text.size()}, {"sha256", digest}});
            std::istringstream in(text);
            std::string line;
            while (std::getline(in, line)) {
                if (line.empty())
                    throw ConfigError("Empty JSONL line in scientific output");
                auto parsed = json::parse(line);
                if (parsed.dump() != line)
                    throw ConfigError("Noncanonical JSONL cannot be bundled in streaming codec");
                auto tree = writer.encode(parsed);
                writer.line({{"type", "jsonl_line"}, {"tree", tree}});
            }
            writer.line({{"type", "jsonl_end"}});
            continue;
        } else
            data = writer.encode(json(text));
        writer.line({{"type", "file"},
                     {"path", rel},
                     {"codec", codec},
                     {"bytes", text.size()},
                     {"sha256", digest},
                     {"tree", data}});
    }
    writer.line({{"type", "footer"},
                 {"files", files.size()},
                 {"original_bytes", bytes},
                 {"dictionary_chunks", writer.dictionary.size()}});
    writer.close();
    auto gzip_hash = file_sha256(gzip);
    auto temp = out / ".bundle-report.tmp.md";
    std::ofstream md(temp, std::ios::binary);
    if (!md)
        throw ConfigError("Cannot create one-file report");
    md << "# ContextLab / LongMemEval — one-file results\n\nStatus: **"
       << manifest.at("status").get<std::string>() << "**\n\nFingerprint: `"
       << manifest.at("fingerprint").get<std::string>() << "`\n\n";
    md << "Includes " << files.size() << " native text files, " << bytes
       << " original bytes. No model weights, downloaded source corpus, regenerable neural embedding "
          "vectors or duplicate HTML. Frozen selected histories, labels, raw extractor outputs, "
          "stores, answers, CUDA audits, configs, source hashes, metrics and event logs are included. "
          "Raw corpus/model versions are pinned by checksum.\n\n";
    if (fs::exists(out / "reports/RESULTS_RU.md"))
        md << read_text(out / "reports/RESULTS_RU.md") << "\n\n";
    md << "## Lossless attached data\n\nPayload format: gzip of UTF-8 JSONL, base64 below. Typed trees "
          "O/A/S/N/R preserve object order and string chunks. Records: header, string, file, "
          "jsonl_begin/line/end, footer. Native CLI: `./run.sh longmem-unpack --bundle THIS.md --out "
          "EMPTY_DIRECTORY`.\n\nGzip SHA256: `"
       << gzip_hash << "`\n\n"
       << BEGIN << '\n';
    std::ifstream gz(gzip, std::ios::binary);
    base64_write(gz, md);
    md << END << "\n";
    md.close();
    if (!md)
        throw ConfigError("One-file report write failed");
    auto final = out / "RESULTS_FOR_ASSISTANT.md";
    fs::rename(temp, final);
    atomic_text(out / "RESULTS_FOR_ASSISTANT.md.sha256",
                file_sha256(final) + "  RESULTS_FOR_ASSISTANT.md\n");
    fs::remove(gzip);
}
void unpack_results_bundle(const fs::path& bundle, const fs::path& destination) {
    auto out = fs::absolute(destination);
    if (fs::exists(out) && !fs::is_empty(out))
        throw ConfigError("Unpack destination must be empty");
    if (fs::is_symlink(out))
        throw ConfigError("Unpack destination symlink forbidden");
    fs::create_directories(out);
    auto dict = out / ".bundle-strings";
    fs::create_directory(dict);
    auto gp = out / ".bundle-input.gz";
    std::ifstream input(bundle, std::ios::binary);
    std::ofstream binary(gp, std::ios::binary);
    if (!input || !binary)
        throw ConfigError("Cannot open bundle");
    std::string line, expected;
    bool reading = false, ended = false;
    int quad[4], n = 0;
    size_t packed = 0;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.rfind("Gzip SHA256: `", 0) == 0) {
            auto a = line.find('`'), b = line.find('`', a + 1);
            expected = line.substr(a + 1, b - a - 1);
        }
        if (line == BEGIN) {
            if (reading)
                throw ConfigError("Duplicate bundle marker");
            reading = true;
            continue;
        }
        if (line == END) {
            ended = true;
            break;
        }
        if (!reading)
            continue;
        for (unsigned char c : line) {
            if (std::isspace(c))
                continue;
            auto pos = alphabet.find(char(c));
            if (c != '=' && pos == std::string::npos)
                throw ConfigError("Invalid base64 character");
            quad[n++] = c == '=' ? -1 : int(pos);
            if (n == 4) {
                if (quad[0] < 0 || quad[1] < 0 || (quad[2] < 0 && quad[3] >= 0))
                    throw ConfigError("Invalid base64 padding");
                uint32_t v = uint32_t(quad[0]) << 18 | uint32_t(quad[1]) << 12 |
                             (quad[2] < 0 ? 0 : uint32_t(quad[2]) << 6) |
                             (quad[3] < 0 ? 0 : uint32_t(quad[3]));
                binary.put(char(v >> 16));
                if (quad[2] >= 0)
                    binary.put(char(v >> 8));
                if (quad[3] >= 0)
                    binary.put(char(v));
                packed += 3;
                n = 0;
                if (packed > 4ULL * 1024 * 1024 * 1024)
                    throw ConfigError("Bundle compressed size exceeds 4 GiB");
            }
        }
    }
    binary.close();
    if (!reading || !ended || n || expected.size() != 64 || file_sha256(gp) != expected)
        throw ConfigError("Bundle compressed checksum/termination mismatch");
    gzFile gz = gzopen(gp.c_str(), "rb");
    if (!gz)
        throw ConfigError("Cannot decompress bundle");
    std::set<std::string> paths;
    size_t files = 0, total = 0;
    bool header = false, footer = false;
    json open_meta;
    std::ofstream open_file;
    fs::path open_path;
    auto target = [&](const std::string& rel) {
        if (!safe_relative(rel) || rel.rfind(".bundle-", 0) == 0 || !paths.insert(rel).second)
            throw ConfigError("Unsafe/duplicate bundle destination");
        auto path = out / rel;
        for (auto p = path.parent_path(); p != out && p.has_relative_path(); p = p.parent_path())
            if (fs::is_symlink(p))
                throw ConfigError("Symlink in destination path");
        fs::create_directories(path.parent_path());
        return path;
    };
    auto verify_file = [&](const fs::path& path, const json& meta) {
        if (fs::file_size(path) != meta.at("bytes").get<size_t>() ||
            file_sha256(path) != meta.at("sha256"))
            throw ConfigError("Restored native file checksum mismatch");
        ++files;
        total += fs::file_size(path);
    };
    try {
        std::string buffer;
        char chunk[65536];
        while (true) {
            int count = gzread(gz, chunk, sizeof chunk);
            if (count < 0)
                throw ConfigError("Bundle gzip read error");
            if (!count)
                break;
            buffer.append(chunk, count);
            size_t start = 0, pos;
            while ((pos = buffer.find('\n', start)) != std::string::npos) {
                auto record = json::parse(buffer.substr(start, pos - start));
                start = pos + 1;
                std::string type = record.at("type");
                if (type == "header") {
                    if (header || record.at("format") != "contextlab-lossless-typed-jsonl-v1")
                        throw ConfigError("Invalid bundle header");
                    header = true;
                } else if (!header || footer)
                    throw ConfigError("Invalid bundle record order");
                else if (type == "string") {
                    std::string key = record.at("key"), value = record.at("value");
                    if (sha256(value) != key || key.size() != 64)
                        throw ConfigError("String dictionary checksum mismatch");
                    atomic_text(dict / key, value);
                } else if (type == "file") {
                    if (open_file.is_open())
                        throw ConfigError("Interleaved JSONL file");
                    auto path = target(record.at("path"));
                    auto data = decode_tree(record.at("tree"), dict);
                    std::string codec = record.at("codec"),
                                text = codec == "json2" ? data.dump(2) + "\n" : data.get<std::string>();
                    atomic_text(path, text);
                    verify_file(path, record);
                } else if (type == "jsonl_begin") {
                    if (open_file.is_open())
                        throw ConfigError("Nested JSONL file");
                    open_meta = record;
                    open_path = target(record.at("path"));
                    open_file.open(open_path, std::ios::binary);
                    if (!open_file)
                        throw ConfigError("Cannot restore JSONL");
                } else if (type == "jsonl_line") {
                    if (!open_file.is_open())
                        throw ConfigError("JSONL line without file");
                    open_file << decode_tree(record.at("tree"), dict).dump() << '\n';
                    if (!open_file)
                        throw ConfigError("JSONL restore write failure");
                } else if (type == "jsonl_end") {
                    if (!open_file.is_open())
                        throw ConfigError("JSONL end without file");
                    open_file.close();
                    verify_file(open_path, open_meta);
                } else if (type == "footer") {
                    if (open_file.is_open() || files != record.at("files").get<size_t>() ||
                        total != record.at("original_bytes").get<size_t>())
                        throw ConfigError("Bundle footer counts mismatch");
                    footer = true;
                } else
                    throw ConfigError("Unknown bundle record type");
            }
            buffer.erase(0, start);
            if (buffer.size() > 128 * 1024 * 1024)
                throw ConfigError("Bundle record exceeds 128 MiB bound");
        }
        if (!buffer.empty() || !footer)
            throw ConfigError("Incomplete bundle payload");
        int code = gzclose(gz);
        gz = nullptr;
        if (code != Z_OK)
            throw ConfigError("Bundle gzip CRC mismatch");
        fs::remove_all(dict);
        fs::remove(gp);
    } catch (...) {
        if (gz)
            gzclose(gz);
        throw;
    }
}
} // namespace ctxlab
