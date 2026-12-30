#include "engine/kv_store.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <set>
#include <thread>

namespace lune {

namespace fs = std::filesystem;

struct SnapshotHeader {
    char magic[8] = {'L', 'U', 'N', 'E', 'K', 'V', '0', '3'};
    uint64_t identity = 0;
    int32_t count = 0;  // tokens; global slots of whole blocks live in block files, the rest is in here
    int32_t first = 0;  // first sliding slot
    uint64_t bytes = 0;  // of the whole file
};
static constexpr size_t kPage = 16384;
static size_t pages(size_t bytes) { return (bytes + kPage - 1) / kPage * kPage; }

static uint64_t hash(uint64_t h, const void* data, size_t bytes) {  // FNV-1a over 32-bit words with extra mixing
    const auto* p = static_cast<const std::byte*>(data);
    for (size_t i = 0; i + 4 <= bytes; i += 4) {
        uint32_t w;
        std::memcpy(&w, p + i, 4);
        h = (h ^ w) * 0x100000001B3ull;
        h ^= h >> 29;
    }
    return h;
}

// Whether this class named the file: 16 hex digits and an ending. The user can choose any folder, so nothing else in it may be touched.
static bool is_own(const fs::path& path) {
    const std::string name = path.filename().string();
    if (name.size() < 16 || name.find_first_not_of("0123456789abcdef") != 16) return false;
    const std::string end = name.substr(16);
    return end == ".block" || end == ".chat" || end == ".block.part" || end == ".chat.part";
}

KvStore::KvStore(Engine& engine, std::string folder, std::string identity, size_t max_bytes)
    : engine_(engine), folder_(std::move(folder)), max_bytes_(max_bytes) {
    identity.resize((identity.size() + 3) / 4 * 4);
    identity_ = hash(0xCBF29CE484222325ull, identity.data(), identity.size());
    fs::create_directories(folder_);
    scan();
    evict();
}

std::vector<uint64_t> KvStore::block_names(std::span<const int32_t> tokens) const {
    std::vector<uint64_t> names;
    uint64_t h = identity_;
    for (size_t at = 0; at + kBlock <= tokens.size(); at += kBlock) names.push_back(h = hash(h, &tokens[at], size_t(kBlock) * 4));
    return names;
}

std::string KvStore::block_path(uint64_t name) const {
    char text[32];
    std::snprintf(text, sizeof text, "/%016llx.block", static_cast<unsigned long long>(name));
    return folder_ + text;
}

// Copies slots [first, first + count) of all global or all sliding layers between the KV and the file, at the file position.
bool KvStore::transfer(int fd, bool write, bool global, int first, int count, const std::function<bool()>& stop) {
    if (count == 0) return true;
    struct Part {
        std::byte* memory;
        size_t bytes;
        off_t at;
    };
    std::vector<Part> parts;
    off_t at = lseek(fd, 0, SEEK_CUR);
    for (int layer = 0; layer < cfg::kLayers; ++layer) {
        if (cfg::is_global(layer) != global) continue;
        for (int part = 0; part < Engine::kKvParts; ++part) {
            const Engine::KvView kv = engine_.kv(layer, part);
            for (int head = 0; head < kv.heads; ++head)
                for (int slot = first; slot < first + count;) {  // a ring may wrap
                    const int cell = slot % kv.cells, n = std::min(first + count - slot, kv.cells - cell);
                    const size_t bytes = size_t(n) * kv.cell_bytes;
                    parts.push_back({kv.data + (size_t(head) * size_t(kv.cells) + size_t(cell)) * kv.cell_bytes, bytes, at});
                    at += off_t(bytes), slot += n;
                }
        }
    }
    std::atomic<size_t> next = 0;
    std::atomic<bool> failed = false;
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) threads.emplace_back([&] {
        for (size_t i; !failed && (i = next++) < parts.size();) {
            const Part& p = parts[i];
            const ssize_t n = write ? pwrite(fd, p.memory, p.bytes, p.at) : pread(fd, p.memory, p.bytes, p.at);
            if (n != ssize_t(p.bytes) || (stop && stop())) failed = true;
        }
    });
    for (auto& t : threads) t.join();
    lseek(fd, at, SEEK_SET);
    return !failed;
}

static int open_part(const std::string& path) {
    const int fd = open((path + ".part").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd >= 0) fcntl(fd, F_NOCACHE, 1);
    return fd;
}

static bool finish_part(int fd, const std::string& path, bool good) {
    good = good && fsync(fd) == 0;
    good = close(fd) == 0 && good;
    if (good) good = rename((path + ".part").c_str(), path.c_str()) == 0;
    if (!good) unlink((path + ".part").c_str());
    return good;
}

bool KvStore::save(std::span<const int32_t> tokens, int sliding_from, const std::function<bool()>& stop) {
    const int n = int(tokens.size());
    const int first = std::max(sliding_from, n - kSliding);
    if (n < 1 || n - first < std::min(n, cfg::kWindow)) return false;
    for (const Entry& e : entries_)
        if (e.tokens.size() >= size_t(n) && std::equal(tokens.begin(), tokens.end(), e.tokens.begin()) && int(e.tokens.size()) - n < 256) return true;

    const auto names = block_names(tokens);
    for (size_t b = 0; b < names.size(); ++b) {
        const std::string path = block_path(names[b]);
        if (access(path.c_str(), R_OK) == 0) continue;
        const int fd = open_part(path);
        if (fd < 0 || !finish_part(fd, path, transfer(fd, true, true, int(b) * kBlock, kBlock, stop))) return false;
        bytes_ += fs::file_size(path);
    }
    uint64_t name = names.empty() ? identity_ : names.back();
    name = hash(name, &tokens[names.size() * kBlock], (tokens.size() - names.size() * kBlock) * 4);
    char text[32];
    std::snprintf(text, sizeof text, "/%016llx.chat", static_cast<unsigned long long>(name));
    Entry e{folder_ + text, {tokens.begin(), tokens.end()}, first, 0, std::time(nullptr)};
    const int fd = open_part(e.file);
    if (fd < 0) return false;
    SnapshotHeader header;
    header.identity = identity_, header.count = n, header.first = first;
    lseek(fd, off_t(pages(sizeof header + tokens.size_bytes())), SEEK_SET);
    bool good = transfer(fd, true, true, int(names.size()) * kBlock, n % kBlock, stop) && transfer(fd, true, false, first, n - first, stop);
    header.bytes = e.bytes = size_t(lseek(fd, 0, SEEK_CUR));
    good = good && pwrite(fd, tokens.data(), tokens.size_bytes(), sizeof header) == ssize_t(tokens.size_bytes());
    good = good && pwrite(fd, &header, sizeof header, 0) == ssize_t(sizeof header);
    if (!finish_part(fd, e.file, good)) return false;
    // A snapshot of the start of this text is no longer needed.
    for (size_t i = entries_.size(); i-- > 0;) {
        const auto& old = entries_[i];
        if (old.tokens.size() <= tokens.size() && old.tokens.size() + kSliding - cfg::kWindow > tokens.size() && std::equal(old.tokens.begin(), old.tokens.end(), tokens.begin()) && old.file != e.file) drop(i);
    }
    std::erase_if(entries_, [&](const Entry& old) { return old.file == e.file; });
    bytes_ += e.bytes;
    entries_.push_back(std::move(e));
    evict();
    return true;
}

KvStore::Match KvStore::find(std::span<const int32_t> prompt) const {
    Match best;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& t = entries_[i].tokens;
        const int same = int(std::mismatch(t.begin(), t.begin() + ptrdiff_t(std::min(t.size(), prompt.size())), prompt.begin()).first - t.begin());
        if (same > best.length && (entries_[i].first == 0 || same - cfg::kWindow >= entries_[i].first)) best = {int(i), same};
    }
    return best;
}

bool KvStore::load(const Match& match, int valid, int& sliding_from) {
    Entry& e = entries_[size_t(match.snapshot)];
    const int n = int(e.tokens.size());
    const auto names = block_names(e.tokens);
    bool good = true;
    for (size_t b = size_t(valid / kBlock); good && b < names.size() && int(b) * kBlock < match.length; ++b) {
        const int fd = open(block_path(names[b]).c_str(), O_RDONLY);
        if (fd < 0) { good = false; break; }
        fcntl(fd, F_NOCACHE, 1);
        good = transfer(fd, false, true, int(b) * kBlock, kBlock, nullptr);
        close(fd);
    }
    const int fd = good ? open(e.file.c_str(), O_RDONLY) : -1;
    if (fd >= 0) {
        fcntl(fd, F_NOCACHE, 1);
        lseek(fd, off_t(pages(sizeof(SnapshotHeader) + e.tokens.size() * 4)), SEEK_SET);
        good = transfer(fd, false, true, int(names.size()) * kBlock, n % kBlock, nullptr) && transfer(fd, false, false, e.first, n - e.first, nullptr);
        close(fd);
    } else {
        good = false;
    }
    if (!good) {
        drop(size_t(match.snapshot));
        return false;
    }
    sliding_from = e.first;
    e.used = std::time(nullptr);
    const timeval now[2] = {{e.used, 0}, {e.used, 0}};
    utimes(e.file.c_str(), now);
    return true;
}

void KvStore::scan() {
    for (const auto& f : fs::directory_iterator(folder_)) {
        const std::string path = f.path().string();
        if (!is_own(f.path())) continue;
        if (path.ends_with(".part")) { fs::remove(f.path()); continue; }
        if (path.ends_with(".block")) bytes_ += f.file_size();
        if (!path.ends_with(".chat")) continue;
        const int fd = open(path.c_str(), O_RDONLY);
        SnapshotHeader h, expected;
        Entry e{path, {}, 0, f.file_size(), 0};
        bool good = fd >= 0 && read(fd, &h, sizeof h) == ssize_t(sizeof h) && !std::memcmp(h.magic, expected.magic, 8) && h.identity == identity_ && h.bytes == e.bytes &&
                    h.count > 0 && h.count <= engine_.context_cells();
        if (good) {
            e.tokens.resize(size_t(h.count));
            e.first = h.first;
            good = read(fd, e.tokens.data(), e.tokens.size() * 4) == ssize_t(e.tokens.size() * 4);
        }
        struct stat st {};
        if (fd >= 0) fstat(fd, &st), close(fd);
        e.used = st.st_mtimespec.tv_sec;
        if (good) bytes_ += e.bytes, entries_.push_back(std::move(e));
        else fs::remove(f.path());  // written by another version or for other weights
    }
}

void KvStore::drop(size_t i) {
    bytes_ -= entries_[i].bytes;
    unlink(entries_[i].file.c_str());
    entries_.erase(entries_.begin() + ptrdiff_t(i));
}

void KvStore::evict() {
    for (;;) {
        // Blocks that no snapshot uses.
        std::set<std::string> used;
        for (const Entry& e : entries_)
            for (const uint64_t name : block_names(e.tokens)) used.insert(block_path(name));
        for (const auto& f : fs::directory_iterator(folder_))
            if (is_own(f.path()) && f.path().extension() == ".block" && !used.contains(f.path().string())) bytes_ -= std::min(bytes_.load(), size_t(f.file_size())), fs::remove(f.path());
        count_ = entries_.size();
        if (bytes_ <= max_bytes_ || entries_.empty()) return;
        drop(size_t(std::min_element(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) { return a.used < b.used; }) - entries_.begin()));
    }
}

}  // namespace lune
