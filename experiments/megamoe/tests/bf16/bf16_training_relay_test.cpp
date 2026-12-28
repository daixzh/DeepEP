// Check the actual fixed-proxy send, drain and gather helpers on the CPU.
#include "common/mega_moe_bf16_x_relay.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <random>
#include <vector>

namespace {
constexpr uint32_t kWorkers = 32, kRowBytes = 3072;
constexpr uint64_t kBase = 512;

struct IO {
    uint32_t sender, worker, ranks, width, rows;
    std::array<int, 128> pending{};
    uint32_t sends = 0;
    void SendSpan(uint32_t peer, uint64_t to, uint64_t from, uint32_t bytes)
    {
        assert(peer < ranks && peer / width != sender / width && peer % width == sender % width);
        const auto begin = worker * rows / kWorkers;
        const auto end = (worker + 1) * rows / kWorkers;
        assert(!pending[peer] && bytes && bytes == (end - begin) * kRowBytes && from == begin * kRowBytes);
        assert(to == kBase + uint64_t(sender / width) * rows * kRowBytes + from);
        pending[peer] = 1;
        ++sends;
    }
    void Finish(uint32_t peer)
    {
        const bool active = worker * rows / kWorkers != (worker + 1) * rows / kWorkers;
        assert(peer < ranks && pending[peer] == int(active));
        pending[peer] = 0;
    }
};
}  // namespace

int main()
{
    assert(!Bf16XRelay::MakeLayout(0, 0, 1, 0).Remote(1));
    for (uint32_t rows : {0U, 1U, 2U, 31U, 32U, 33U, 63U, 64U, 65U, 256U}) {
        assert(Bf16XRelay::UseScalarPair(false, true, rows, 64) == (rows == 1U));
        assert(!Bf16XRelay::UseScalarPair(true, true, rows, 64));    // X and p have different peers
        assert(!Bf16XRelay::UseScalarPair(false, false, rows, 64));  // dY has no weight packet
    }
    assert(!Bf16XRelay::UseScalarPair(false, true, 1U, 1U));
    uint32_t schedules = 0;
    for (uint32_t ranks : {8U, 16U, 32U, 64U, 128U}) {
        for (uint32_t width : {4U, 8U}) {
            for (uint32_t rows : {1U, 8191U, 8192U}) {
                for (uint32_t s = 0; s < ranks; ++s) {
                    auto layout = Bf16XRelay::MakeLayout(kBase, s, ranks, width);
                    for (uint32_t lane = 0; lane < kWorkers; ++lane) {
                        IO io{s, lane, ranks, width, rows};
                        Bf16XRelay::Publish<false>(layout, io, s, lane, kWorkers, rows, kRowBytes, 0U);
                        const bool active = lane * rows / kWorkers != (lane + 1) * rows / kWorkers;
                        assert(io.sends == (active ? ranks / width - 1 : 0));
                        Bf16XRelay::Publish<true>(layout, io, s, lane, kWorkers, rows, kRowBytes, 0U);
                        for (int q : io.pending) assert(!q);
                        ++schedules;
                    }
                }
            }
        }
    }
    std::mt19937 rng(20261224);
    for (int sample = 0; sample < 1100; ++sample) {
        std::vector<uint32_t> ids(sample % 257);
        uint32_t token = 0, covered = 0, queued = 0;
        for (auto& id : ids) id = (token += rng() % 3);
        if (sample % 3 == 0) std::shuffle(ids.begin(), ids.end(), rng);
        Bf16XRelay::GatherRuns(
            ids.size(), [&](uint32_t i) { return ids.at(i); },
            [&](uint32_t out, uint32_t in, uint32_t length, bool submit) {
                assert(length && covered == out);
                for (uint32_t j = 0; j < length; ++j) {
                    assert(ids.at(covered) == in + j);
                    ++covered;
                }
                ++queued;
                assert(submit == (queued == 32 || covered == ids.size()));
                if (submit) queued = 0;
            });
        assert(covered == ids.size() && queued == 0);
    }
    std::cout << schedules << " worker schedules and 1100 gather cases passed\n";
}
