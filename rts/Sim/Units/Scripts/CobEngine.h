/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef COB_ENGINE_H
#define COB_ENGINE_H

/*
 * Simple VM responsible for "scheduling" and running COB threads.
 * It also manages reading and caching of the actual .cob files.
 */

#include <cstdint>
#include <deque>
#include <vector>

#include "CobThread.h"
#include "CobDeferredCallin.h"
#include "System/creg/creg_cond.h"
#include "System/creg/STL_Deque.h"
#include "System/creg/STL_Queue.h"
#include "System/creg/STL_Map.h"
#include "System/Cpp11Compat.hpp"

class CCobThread;
class CCobInstance;
class CCobFile;
class CCobFileHandler;

class CCobEngine
{
	CR_DECLARE_STRUCT(CCobEngine)

public:
	struct SleepingThread {
		CR_DECLARE_STRUCT(SleepingThread)

		int id;
		int wt;
		uint32_t slot = UINT32_MAX;
	};

	struct CCobThreadComp {
	public:
		bool operator() (const SleepingThread& a, const SleepingThread& b) const {
			return a.wt > b.wt || (a.wt == b.wt && a.id > b.id);
		}
	};

public:
	static constexpr int SLEEP_WHEEL_SHIFT = 5; // 32 ms per bucket
	static constexpr int SLEEP_WHEEL_BITS  = 6; // 64 buckets = 2048 ms horizon
	static constexpr int SLEEP_WHEEL_SIZE  = 1 << SLEEP_WHEEL_BITS;
	static constexpr int SLEEP_WHEEL_MASK  = SLEEP_WHEEL_SIZE - 1;

	void Init() {
		threadPool.clear();
		freeThreadSlots.clear();
		freeThreadSlots.reserve(2048);
		threadInstances.reserve(2048);
		tickAddedThreads.reserve(128);
		tickAddedThreadIDs.reserve(128);

		runningThreadIDs.reserve(512);
		waitingThreadIDs.reserve(512);
		runningThreadSlots.clear();
		waitingThreadSlots.clear();
		runningThreadSlots.reserve(512);
		waitingThreadSlots.reserve(512);

		sleepingThreadIDs = {};
		sleepWheel.assign(SLEEP_WHEEL_SIZE, {});
		sleepWheelBaseTick = 0;

		curThread = nullptr;

		currentTime = 0;
		threadCounter = 0;
	}
	void Kill() {
		// threadInstances is never explicitly iterated in the actual code,
		// but iterated during sync dumps, so clean it with clear_unordered_map
		spring::clear_unordered_map(threadInstances);
		spring::clear_unordered_map(deferredCallins);
		threadPool.clear();
		freeThreadSlots.clear();
		tickAddedThreads.clear();
		tickAddedThreadIDs.clear();

		runningThreadIDs.clear();
		waitingThreadIDs.clear();
		runningThreadSlots.clear();
		waitingThreadSlots.clear();

		while (!sleepingThreadIDs.empty()) {
			sleepingThreadIDs.pop();
		}
		for (auto& bucket : sleepWheel) {
			bucket.clear();
		}
		sleepWheelBaseTick = 0;
	}

	void Tick(int deltaTime);
	void ShowScriptError(const std::string& msg);


	CCobThread* GetThread(int threadID) {
		const auto it = threadInstances.find(threadID);

		if (it == threadInstances.end())
			return nullptr;

		return &threadPool[it->second];
	}
	CCobThread* GetThreadFast(int threadID, uint32_t slotHint) {
		if likely(slotHint < threadPool.size()) {
			CCobThread& t = threadPool[slotHint];
			if likely(t.GetID() == threadID)
				return &t;
		}
		return GetThread(threadID);
	}
	const CCobThread& GetThreadBySlot(uint32_t slot) const { return threadPool[slot]; }

	// requests the data that ticking a thread needs first, in three steps because each leads to the next
	void PrefetchThread(uint32_t slot, int step) const;

	bool RemoveThread(int threadID);
	int AddThread(CCobThread&& thread);
	int EmplaceStartedThread(CCobInstance* inst, int funcId, int sigMask, unsigned int argCount, CCobThread* caller);
	int GenThreadID() { return (threadCounter++); }

	void QueueAddThread(CCobThread&& thread) { tickAddedThreads.emplace_back(std::move(thread)); }
	void QueueRemoveThread(int threadID) { tickRemovedThreads.emplace_back(threadID); }
	void ProcessQueuedThreads() {
		if likely(tickRemovedThreads.empty() && tickAddedThreads.empty() && tickAddedThreadIDs.empty())
			return;
		ProcessQueuedThreadsSlow();
	}
	void ProcessQueuedThreadsSlow();

	void ScheduleThread(const CCobThread* thread);
	void SanityCheckThreads(const CCobInstance* owner);

	const auto& GetThreadInstances() const { return threadInstances; }
//	const auto& GetTickAddedThreads() const { return tickAddedThreads; }
//	const auto& GetTickRemovedThreads() const { return tickRemovedThreads; }
//	const auto& GetRunningThreadIDs() const { return runningThreadIDs; }
	const auto& GetWaitingThreadIDs() const { return waitingThreadIDs; }
	auto GetSleepingThreadIDs() const {
		auto all = sleepingThreadIDs;
		for (const auto& bucket : sleepWheel) {
			for (const auto& st : bucket) {
				all.push(st);
			}
		}
		return all;
	}
	const auto  GetCurrTime() const { return currentTime; }
	const auto  GetThreadCounter() const { return threadCounter; }
	const auto  GetCurrCounter() const { return threadCounter; }

	void AddDeferredCallin(CCobDeferredCallin&& deferredCallin);
	void RunDeferredCallins();
private:
	void TickThread(CCobThread* thread);

	void WakeSleepingThreads();
	void TickRunningThreads();

private:
	// pointer-stable dense storage for live threads + compact ID->slot map
	std::deque<CCobThread> threadPool;
	std::vector<uint32_t> freeThreadSlots;
	spring::unordered_map<int, uint32_t> threadInstances;
	// threads that are spawned during Tick
	std::vector<CCobThread> tickAddedThreads;
	// IDs of threads emplaced directly into threadPool awaiting deferred owner registration
	std::vector<int> tickAddedThreadIDs;
	// threads that are killed during Tick
	std::vector<int> tickRemovedThreads;

	std::vector<int> runningThreadIDs;
	std::vector<int> waitingThreadIDs;
	std::vector<uint32_t> runningThreadSlots;
	std::vector<uint32_t> waitingThreadSlots;

	spring::unordered_map<int, std::vector<CCobDeferredCallin> > deferredCallins;

	// overflow min-heap for sleeps outside the timing wheel horizon or negative sleeps
	std::priority_queue<SleepingThread, std::vector<SleepingThread>, CCobThreadComp> sleepingThreadIDs;
	// O(1) timing wheel for near-term sleeps (< 2048 ms)
	std::vector<std::vector<SleepingThread>> sleepWheel{SLEEP_WHEEL_SIZE};
	int sleepWheelBaseTick = 0;

	CCobThread* curThread = nullptr;

	int currentTime = 0;
	int threadCounter = 0;
};


extern CCobEngine* cobEngine;

#endif // COB_ENGINE_H
