/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef SYNCCHECKER_H
#define SYNCCHECKER_H

#include "System/SpringHash.h"
#include "System/HashSpec.h"

#include <cassert>
#include <array>

static constexpr size_t MAX_SYNC_HISTORY = 2500000; // 10MB, ~= 10 seconds of typical midgame
static constexpr size_t MAX_SYNC_HISTORY_FRAMES = 1000;

/**
 * @brief sync checker class
 *
 * A Lightweight sync debugger that just keeps a running checksum over all
 * assignments to synced variables.
 */
class CSyncChecker {

	public:
		/**
		 * Whether one thread (doesn't have to be the current thread!!!) is currently processing a SimFrame.
		 */
		static bool InSyncedCode()    { return (inSyncedCode > 0); }
		static void EnterSyncedCode() { ++inSyncedCode; }
		static void LeaveSyncedCode() { assert(InSyncedCode()); --inSyncedCode; }

		/**
		 * Keeps a running checksum over all assignments to synced variables.
		 */
		static unsigned GetChecksum() { return g_checksum; }
		static unsigned GetPrevChecksum() { return g_prevChecksum; }
		static void SetPrevChecksum(unsigned v) { g_prevChecksum = v; }
		static void NewFrame();
		static void debugSyncCheckThreading();
#ifdef SYNCCHECK
		static inline void Sync(uint32_t val) {
			if (tlMtChecksumPtr != nullptr) [[unlikely]] {
				*tlMtChecksumPtr = spring::hash_combine(val, *tlMtChecksumPtr);
				return;
			}
#ifdef DEBUG_SYNC_MT_CHECK
			debugSyncCheckThreading();
#endif
			g_checksum = spring::hash_combine(val, g_checksum);
#ifdef SYNC_HISTORY
			LogHistory();
#endif
		}

		static inline void Sync4(const void* p) {
			if (tlMtChecksumPtr != nullptr) [[unlikely]] {
				*tlMtChecksumPtr = static_cast<unsigned>(XXH3_64bits_withSeed(p, 4, static_cast<XXH64_hash_t>(*tlMtChecksumPtr)));
				return;
			}
#ifdef DEBUG_SYNC_MT_CHECK
			debugSyncCheckThreading();
#endif
			g_checksum = static_cast<unsigned>(XXH3_64bits_withSeed(p, 4, static_cast<XXH64_hash_t>(g_checksum)));
#ifdef SYNC_HISTORY
			LogHistory();
#endif
		}

		static inline void Sync(const void* p, unsigned size) {
			if (tlMtChecksumPtr != nullptr) [[unlikely]] {
				*tlMtChecksumPtr = spring::LiteHash(p, size, *tlMtChecksumPtr);
				return;
			}
#ifdef DEBUG_SYNC_MT_CHECK
			debugSyncCheckThreading();
#endif
			g_checksum = spring::LiteHash(p, size, g_checksum);
#ifdef SYNC_HISTORY
			LogHistory();
#endif
		}
#else
		static void Sync(uint32_t val);
		static void Sync4(const void* p);
		static void Sync(const void* p, unsigned size);
#endif

#ifdef SYNCCHECK
		static void BeginMtSync(size_t itemCount);
		static void EndMtSync();
		static unsigned* SwapMtChecksumPtr(unsigned* ptr);
		static void StoreMtItemChecksum(size_t itemIndex, unsigned checksum);

		struct ScopedMtSync {
			explicit ScopedMtSync(size_t itemCount) { CSyncChecker::BeginMtSync(itemCount); }
			~ScopedMtSync() { CSyncChecker::EndMtSync(); }
			ScopedMtSync(const ScopedMtSync&) = delete;
			ScopedMtSync& operator=(const ScopedMtSync&) = delete;
		};

		struct ScopedMtItem {
			size_t itemIndex;
			unsigned localChecksum = 0xfade1eaf;
			unsigned* prevPtr;

			explicit ScopedMtItem(size_t idx)
				: itemIndex(idx)
				, prevPtr(CSyncChecker::SwapMtChecksumPtr(&localChecksum))
			{}
			~ScopedMtItem() {
				CSyncChecker::SwapMtChecksumPtr(prevPtr);
				CSyncChecker::StoreMtItemChecksum(itemIndex, localChecksum);
			}
			ScopedMtItem(const ScopedMtItem&) = delete;
			ScopedMtItem& operator=(const ScopedMtItem&) = delete;
		};
#else
		struct ScopedMtSync {
			explicit ScopedMtSync(size_t) {}
		};
		struct ScopedMtItem {
			explicit ScopedMtItem(size_t) {}
		};
#endif
		#ifdef SYNC_HISTORY
		static std::tuple<unsigned, unsigned, unsigned*> GetFrameHistory(unsigned rewindFrames);
		static std::pair<unsigned, unsigned*> GetHistory() { return std::make_pair(nextHistoryIndex, logs.data()); };
		static void NewGameFrame();
		#endif // SYNC_HISTORY

	private:

		static unsigned g_checksum;
		static unsigned g_prevChecksum;
		static int inSyncedCode;
#ifdef SYNCCHECK
		static thread_local unsigned* tlMtChecksumPtr;
#endif

#ifdef SYNC_HISTORY
		static inline void LogHistory() {
			logs[nextHistoryIndex++] = g_checksum;
			if (nextHistoryIndex == MAX_SYNC_HISTORY) [[unlikely]]
				nextHistoryIndex = 0;
		}

		static unsigned nextHistoryIndex;
		static unsigned nextFrameIndex;
		static std::array<unsigned, MAX_SYNC_HISTORY> logs;
		static std::array<unsigned, MAX_SYNC_HISTORY_FRAMES> logFrames;
#endif // SYNC_HISTORY
};

#endif // SYNCDEBUGGER_H
