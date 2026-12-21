/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "System/Threading/ThreadPool.h"

/**
 * Thread-private epoch deduplication table for parallel spatial queries.
 *
 * Replaces shared WorldObject::mtTempNum[thread] writes, which put every
 * thread's slot on the same 64-byte cache line inside each unit/feature and
 * trigger heavy MESI invalidation traffic across cores. Keeping one
 * cache-line-aligned epoch vector per thread leaves queried objects strictly
 * read-only in shared L1/L2 cache.
 */
struct alignas(64) MtVisitTracker {
	std::vector<uint32_t> epochs;
	uint32_t curEpoch = 0;

	uint32_t Begin() {
		if (++curEpoch == 0u) [[unlikely]] {
			std::fill(epochs.begin(), epochs.end(), 0u);
			curEpoch = 1u;
		}
		return curEpoch;
	}

	bool TryVisit(int id, uint32_t epoch) {
		if (id < 0) [[unlikely]]
			return true;
		const size_t uid = static_cast<size_t>(id);
		if (uid >= epochs.size()) [[unlikely]] {
			const size_t nextSize = std::max<size_t>(uid + 1u, std::max<size_t>(epochs.size() * 2u, 1024u));
			epochs.resize(nextSize, 0u);
		}
		if (epochs[uid] == epoch)
			return false;
		epochs[uid] = epoch;
		return true;
	}
};

using MtVisitTable = std::array<MtVisitTracker, ThreadPool::MAX_THREADS>;
