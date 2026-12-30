#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/engine.h"

namespace lune {

// Prompt cache on SSD. A snapshot restores the KV of a token sequence:
//   global layers: blocks of 1024 slots, named by a hash of all tokens up to their end, shared by all snapshots with that prefix;
//   sliding layers: the newest slots only, enough to continue anywhere in the last part of the sequence.
// Every file is written under a temporary name and renamed when complete.
class KvStore {
public:
    static constexpr int kBlock = 1024;    // slots per global block
    static constexpr int kSliding = 2560;  // sliding slots per snapshot: continues up to 1536 tokens before its end

    // identity: anything that changes when the KV would, such as the weight file.
    KvStore(Engine& engine, std::string folder, std::string identity, size_t max_bytes);

    struct Match {
        int snapshot = -1;
        int length = 0;  // how many leading tokens of the prompt it can restore
    };
    Match find(std::span<const int32_t> prompt) const;
    // Loads slots [0, length) of the match. The first `valid` global slots are already right and are not read again.
    // sliding_from: set to the first sliding slot that is there afterwards.
    // Returns false, with undefined KV, if a file is damaged; the snapshot is then dropped.
    bool load(const Match& match, int valid, int& sliding_from);
    // Saves slots [0, tokens.size()). sliding_from: first slot that the sliding rings still hold.
    // stop() is polled between parts; returning true abandons the save.
    bool save(std::span<const int32_t> tokens, int sliding_from, const std::function<bool()>& stop = nullptr);

    size_t bytes() const { return bytes_; }
    size_t snapshots() const { return count_; }

private:
    struct Entry {
        std::string file;
        std::vector<int32_t> tokens;
        int first = 0;  // first sliding slot
        size_t bytes = 0;
        int64_t used = 0;
    };
    std::vector<uint64_t> block_names(std::span<const int32_t> tokens) const;
    std::string block_path(uint64_t name) const;
    bool transfer(int fd, bool write, bool global, int first, int count, const std::function<bool()>& stop);
    void scan();
    void evict();
    void drop(size_t index);

    Engine& engine_;
    std::string folder_;
    uint64_t identity_;
    size_t max_bytes_;
    std::atomic<size_t> bytes_ = 0, count_ = 0;  // read by the statistics page
    std::vector<Entry> entries_;
};

}  // namespace lune
