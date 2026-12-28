// Test the same QP selection used by the SHMEM bootstrap and the device.
#include "common/mega_moe_bf16_x_relay.hpp"

#include <array>
#include <cassert>
#include <iostream>

namespace {
constexpr uint32_t kWorkers = 32, kLanes = 4, kBytes = 3072;
constexpr uint64_t kBase = 512;

struct Routes {
    uint32_t rank, world, width;

    uint32_t Queue(uint32_t worker) const
    {
        return MegaMoeImpl::TrainingUdmaQueueForOwner(worker, rank, world, width, kWorkers);
    }

    bool Connected(uint32_t dst, uint32_t qp) const
    {
        const uint64_t mask = MegaMoeUdmaPlan::FullPeerMask(rank, dst, world, width, kWorkers, 56U, kLanes);
        return qp < kWorkers && ((mask >> qp) & 1U);
    }
};

struct IO {
    Routes route;
    uint32_t qp, rows;
    std::array<uint32_t, 128>& sent;
    std::array<bool, 128> pending{};

    void SendSpan(uint32_t dst, uint64_t to, uint64_t from, uint32_t bytes)
    {
        assert(dst < route.world && route.Connected(dst, qp) && !pending[dst]);
        assert(dst / route.width != route.rank / route.width && dst % route.width == route.rank % route.width);
        const uint32_t lane = qp % kLanes;
        const uint32_t first = rows * lane / kLanes, end = rows * (lane + 1U) / kLanes;
        assert(first < end && from == first * kBytes && bytes == (end - first) * kBytes);
        assert(to == kBase + uint64_t(route.rank / route.width) * rows * kBytes + from);
        assert(!(sent[dst] & (1U << lane)));
        sent[dst] |= 1U << lane;
        pending[dst] = true;
    }

    void Finish(uint32_t dst)
    {
        assert(dst < route.world && pending[dst] && route.Connected(dst, qp));
        pending[dst] = false;
    }
};

void CheckPublish(Routes route, uint32_t rows)
{
    const auto layout = Bf16XRelay::MakeLayout(kBase, route.rank, route.world, route.width);
    std::array<uint32_t, 128> sent{};
    for (uint32_t worker = 0; worker < kWorkers; ++worker) {
        IO io{route, route.Queue(worker), rows, sent};
        Bf16XRelay::Publish<false>(layout, io, route.rank, worker, kWorkers, rows, kBytes, kLanes);
        Bf16XRelay::Publish<true>(layout, io, route.rank, worker, kWorkers, rows, kBytes, kLanes);
        for (bool pending : io.pending) assert(!pending);
    }
    uint32_t active = 0;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        if (rows * lane / kLanes != rows * (lane + 1U) / kLanes) active |= 1U << lane;
    }
    for (uint32_t dst = 0; dst < route.world; ++dst) {
        const bool remote =
            dst / route.width != route.rank / route.width && dst % route.width == route.rank % route.width;
        assert(sent[dst] == (remote ? active : 0U));
    }
}

void CheckReads(Routes route, bool relay)
{
    const auto layout = Bf16XRelay::MakeLayout(relay ? kBase : 0U, route.rank, route.world, route.width);
    for (uint32_t src = 0; src < route.world; ++src) {
        const bool via = relay && src / route.width != route.rank / route.width;
        const auto x = via ? route.rank / route.width * route.width + src % route.width : src;
        uint64_t inputs = 0, weights = 0;
        const auto lanes = src == route.rank ? kWorkers : kLanes;
        for (uint32_t worker = 0; worker < kWorkers; ++worker) {
            const auto qp = route.Queue(worker);
            const auto owner =
                Bf16XRelay::SparseRead(layout, route.rank, src, worker, kWorkers, route.world, route.width, qp, kLanes);
            if (!owner.input && !owner.weight) continue;
            assert(owner.lanes == lanes && owner.lane < lanes);
            const auto bit = uint64_t{1} << owner.lane;
            if (owner.input) {
                assert(x == route.rank || route.Connected(x, qp));
                assert(!(inputs & bit));
                inputs |= bit;
            }
            if (owner.weight) {
                assert(src == route.rank || route.Connected(src, qp));
                assert(!(weights & bit));
                weights |= bit;
            }
        }
        assert(inputs == weights && inputs == (uint64_t{1} << lanes) - 1U);
    }
}
}  // namespace

int main()
{
    uint32_t publications = 0, reads = 0;
    for (auto world : {8U, 16U, 32U, 64U, 128U}) {
        for (auto width : {4U, 8U}) {
            for (uint32_t rank = 0; rank < world; ++rank) {
                Routes route{rank, world, width};
                for (auto rows : {0U, 1U, 3U, 4U, 31U, 8191U, 8192U}) {
                    CheckPublish(route, rows);
                    ++publications;
                }
                for (bool relay : {false, true}) {
                    CheckReads(route, relay);
                    reads += world;
                }
            }
        }
    }
    std::cout << publications << " sparse publications and " << reads << " source/destination checks passed\n";
}
