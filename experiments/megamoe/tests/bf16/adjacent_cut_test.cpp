// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <algorithm>
#include <iostream>
#include <random>
#include <tuple>
#include <vector>
#include "common/mega_moe_bf16_peer_row_layout.hpp"

using namespace MegaMoeBF16Impl::Wave;
struct Prefix {
    const std::vector<uint32_t>& v;
    uint64_t* calls;
    uint32_t Get(uint32_t i) const
    {
        ++*calls;
        return v.at(i);
    }
};
using Span = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint64_t>;
int main()
{
    std::mt19937 gen(421);
    uint64_t n = 0, reads[2]{};
    for (uint32_t peers : {8U, 16U, 32U, 64U, 128U}) {
        for (int round = 0; round < 65; ++round) {
            constexpr uint32_t experts = 3;
            std::vector<uint32_t> c(peers * experts);
            const uint32_t hot = gen() % peers;
            for (uint32_t i = 0; i < peers; ++i) {
                for (uint32_t e = 0; e < experts; ++e) {
                    uint32_t count = e == 0   ? (i == hot ? 16953U : 0U)
                                     : e == 1 ? 562U
                                              : ((gen() % 4) ? gen() % 1812 : 0U);
                    c[i * experts + e] = count + (i ? c[(i - 1) * experts + e] : 0U);
                }
            }
            const uint32_t rpn = round % 3 ? 8U : 0U;
            const uint32_t rank = gen() % peers;
            SpanBoundary c0{};
            MegaMoeImpl::PeerRowLimitsCache limits[2]{};
            for (uint32_t e : {0U, 1U, 2U, 0U, 2U}) {
                uint32_t rows = c[(peers - 1) * experts + e] - gen() % 97;
                uint32_t base = e * 320000;
                uint32_t width = (gen() % 9 + 1) * 256;
                std::vector<uint32_t> starts;
                for (uint32_t j = 0; j < rows; j += width) starts.push_back(j);
                std::rotate(starts.begin(), starts.begin() + gen() % starts.size(), starts.end());
                for (uint32_t pos : starts) {
                    const uint32_t len = std::min(rows - pos, width);
                    const Slice s{e, pos, len, 0U, rows, base + pos};
                    const uint32_t offset = round % 3 ? gen() % len : 0U;
                    const uint32_t end = round % 3 ? offset + gen() % (len - offset + 1) : len;
                    std::vector<Span> result[2];
                    for (int k = 0; k < 2; ++k) {
                        PeerRowLayout<Prefix> l{{c, &reads[k]}, {c, &reads[k]}, peers, experts, rank, rpn, true};
                        if (k) l.boundary = &c0;
                        l.ForEachSpan(s, s.packed + offset, s.packed + end, limits[k],
                                      [&](const MegaMoeImpl::PeerTransfer& t, uint64_t packed) {
                                          result[k].emplace_back(t.sourceRank, t.sourceOrdinalBegin, t.rowCount,
                                                                 t.destinationRow, packed);
                                      });
                    }
                    assert(result[0] == result[1]);
                    ++n;
                }
            }
        }
    }
    assert(reads[1] < reads[0]);
    std::cout << n << " spans matched, prefix reads " << reads[0] << " -> " << reads[1] << std::endl;
}
