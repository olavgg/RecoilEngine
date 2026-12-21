/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */


#ifdef SYNCCHECK

#include "SyncChecker.h"

// This cannot be included in the header file (SyncChecker.h) because include conflicts will occur.
#include "System/Threading/ThreadPool.h"
#include "System/HashSpec.h"

#include <vector>


unsigned CSyncChecker::g_checksum;
unsigned CSyncChecker::g_prevChecksum;
int CSyncChecker::inSyncedCode;
thread_local unsigned* CSyncChecker::tlMtChecksumPtr = nullptr;

static std::vector<unsigned> mtItemChecksums;

void CSyncChecker::BeginMtSync(size_t itemCount)
{
	assert(ThreadPool::GetThreadNum() == 0);
	mtItemChecksums.assign(itemCount, 0xfade1eaf);
}

unsigned* CSyncChecker::SwapMtChecksumPtr(unsigned* ptr)
{
	unsigned* prev = tlMtChecksumPtr;
	tlMtChecksumPtr = ptr;
	return prev;
}

void CSyncChecker::StoreMtItemChecksum(size_t itemIndex, unsigned checksum)
{
	assert(itemIndex < mtItemChecksums.size());
	mtItemChecksums[itemIndex] = checksum;
}

void CSyncChecker::EndMtSync()
{
	assert(ThreadPool::GetThreadNum() == 0);
	for (unsigned cs : mtItemChecksums) {
		if (cs != 0xfade1eaf) {
			g_checksum = spring::hash_combine(cs, g_checksum);
		}
	}
#ifdef SYNC_HISTORY
	if (!mtItemChecksums.empty())
		LogHistory();
#endif
	mtItemChecksums.clear();
}

void CSyncChecker::NewFrame()
{
	g_checksum = 0xfade1eaf;
#ifdef SYNC_HISTORY
	LogHistory();
#endif // SYNC_HISTORY
}

void CSyncChecker::debugSyncCheckThreading()
{
	assert(ThreadPool::GetThreadNum() == 0);
}

#ifdef SYNC_HISTORY

unsigned CSyncChecker::nextHistoryIndex = 0;
unsigned CSyncChecker::nextFrameIndex = 0;
std::array<unsigned, MAX_SYNC_HISTORY> CSyncChecker::logs;
std::array<unsigned, MAX_SYNC_HISTORY_FRAMES> CSyncChecker::logFrames;

void CSyncChecker::NewGameFrame()
{
	logFrames[nextFrameIndex++] = nextHistoryIndex;
	if (nextFrameIndex == MAX_SYNC_HISTORY_FRAMES)
		nextFrameIndex = 0;
}

std::tuple<unsigned, unsigned, unsigned*> CSyncChecker::GetFrameHistory(unsigned rewindFrames)
{
	int endFrameIndex = nextFrameIndex - rewindFrames;
	int startFrameIndex = endFrameIndex - 1;

	if (endFrameIndex < 0)
		endFrameIndex = MAX_SYNC_HISTORY_FRAMES + endFrameIndex;
	if (startFrameIndex < 0)
		startFrameIndex = MAX_SYNC_HISTORY_FRAMES + startFrameIndex;

	return std::make_tuple(logFrames[startFrameIndex], logFrames[endFrameIndex], logs.data());
}

#endif // SYNC_HISTORY

#endif // SYNCCHECK
