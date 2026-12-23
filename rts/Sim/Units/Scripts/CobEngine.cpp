/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */


#include "CobEngine.h"

#include "CobDeferredCallin.h"
#include "CobThread.h"
#include "CobFile.h"

#include <algorithm>
#include <cstdint>
#include "System/Misc/TracyDefs.h"
#include "System/TimeProfiler.h"
#include "Lua/LuaUI.h"

CR_BIND(CCobEngine, )

CR_REG_METADATA(CCobEngine, (
	CR_MEMBER(threadPool),
	CR_MEMBER(freeThreadSlots),
	CR_MEMBER(threadInstances),
	CR_MEMBER(tickAddedThreads),
	CR_IGNORED(tickAddedThreadIDs),
	CR_MEMBER(tickRemovedThreads),
	CR_MEMBER(runningThreadIDs),
	CR_MEMBER(sleepingThreadIDs),
	CR_MEMBER(sleepWheel),
	CR_MEMBER(sleepWheelBaseTick),
	// always null/empty when saving
	CR_IGNORED(waitingThreadIDs),
	CR_IGNORED(runningThreadSlots),
	CR_IGNORED(waitingThreadSlots),

	CR_IGNORED(curThread),
	CR_IGNORED(deferredCallins),

	CR_MEMBER(currentTime),
	CR_MEMBER(threadCounter)
))

CR_BIND(CCobEngine::SleepingThread, )
CR_REG_METADATA(CCobEngine::SleepingThread, (
	CR_MEMBER(id),
	CR_MEMBER(wt),
	CR_IGNORED(slot)
))

static const char* const numCobThreadsPlot = "CobThreads";

int CCobEngine::AddThread(CCobThread&& thread)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (thread.GetID() == -1)
		thread.SetID(GenThreadID());

	CCobInstance* o = thread.cobInst;
	const int tid = thread.GetID();

	uint32_t slot;
	const auto it = threadInstances.find(tid);
	if (it != threadInstances.end()) {
		slot = it->second;
	} else {
		if (!freeThreadSlots.empty()) {
			slot = freeThreadSlots.back();
			freeThreadSlots.pop_back();
		} else {
			slot = static_cast<uint32_t>(threadPool.size());
			threadPool.emplace_back();
		}
		threadInstances[tid] = slot;
	}

	CCobThread& t = threadPool[slot];

	// move thread into registry, hand its ID to owner
	t = std::move(thread);
	t.SetPoolSlot(slot);
	t.SetRegisteredInOwner(true);
	o->AddThreadID(t.GetID());

	TracyPlot(numCobThreadsPlot, static_cast<int64_t>(threadInstances.size()));

	return (t.GetID());
}

int CCobEngine::EmplaceStartedThread(CCobInstance* inst, int funcId, int sigMask, unsigned int argCount, CCobThread* caller)
{
	RECOIL_DETAILED_TRACY_ZONE;
	const int tid = GenThreadID();

	uint32_t slot;
	if (!freeThreadSlots.empty()) {
		slot = freeThreadSlots.back();
		freeThreadSlots.pop_back();
	} else {
		slot = static_cast<uint32_t>(threadPool.size());
		threadPool.emplace_back();
	}
	threadInstances[tid] = slot;

	CCobThread& t = threadPool[slot];
	t.ReinitInPlace(inst, tid);
	t.SetPoolSlot(slot);
	t.InitStack(argCount, caller);
	t.Start(funcId, sigMask, {{0}}, true);

	tickAddedThreadIDs.push_back(tid);
	TracyPlot(numCobThreadsPlot, static_cast<int64_t>(threadInstances.size()));
	return tid;
}

bool CCobEngine::RemoveThread(int threadID) {
	RECOIL_DETAILED_TRACY_ZONE;
	const auto it = threadInstances.find(threadID);

	if (it != threadInstances.end()) {
		const uint32_t slot = it->second;
		threadInstances.erase(it);
		threadPool[slot].ResetForReuse();
		freeThreadSlots.push_back(slot);
		TracyPlot(numCobThreadsPlot, static_cast<int64_t>(threadInstances.size()));
		return true;
	}

	return false;
}

void CCobEngine::ProcessQueuedThreadsSlow() {
	ZoneScoped;

	// Remove threads killed during Tick by other thread (SIGNAL), we do it
	// here as nothing is actively referencing any thread's memory here.
	for (int threadID: tickRemovedThreads) {
		RemoveThread(threadID);
	}
	tickRemovedThreads.clear();

	// move new threads spawned by START into threadInstances;
	// their ID's will already have been scheduled into either
	// waitingThreadIDs or sleepingThreadIDs
	for (CCobThread& t: tickAddedThreads) {
		AddThread(std::move(t));
	}

	tickAddedThreads.clear();

	for (int tid : tickAddedThreadIDs) {
		if (CCobThread* t = GetThread(tid); t != nullptr && t->cobInst != nullptr) {
			t->SetRegisteredInOwner(true);
			t->cobInst->AddThreadID(tid);
		}
	}

	tickAddedThreadIDs.clear();
}

// a thread wants to continue running at a later time, and adds itself to the scheduler
void CCobEngine::ScheduleThread(const CCobThread* thread)
{
	RECOIL_DETAILED_TRACY_ZONE;
	switch (thread->GetState()) {
		case CCobThread::Run: {
			waitingThreadIDs.push_back(thread->GetID());
			waitingThreadSlots.push_back(thread->GetPoolSlot());
		} break;
		case CCobThread::Sleep: {
			const int wt = thread->GetWakeTime();
			const int tick = wt >> SLEEP_WHEEL_SHIFT;
			const SleepingThread st{thread->GetID(), wt, thread->GetPoolSlot()};
			if likely(wt >= currentTime && tick >= sleepWheelBaseTick && tick < sleepWheelBaseTick + SLEEP_WHEEL_SIZE) {
				sleepWheel[tick & SLEEP_WHEEL_MASK].push_back(st);
			} else {
				sleepingThreadIDs.push(st);
			}
		} break;
		default: {
			LOG_L(L_ERROR, "[COBEngine::%s] unknown state %d for thread %d", __func__, thread->GetState(), thread->GetID());
		} break;
	}
}

void CCobEngine::SanityCheckThreads(const CCobInstance* owner)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (false) {
		// no threads belonging to owner should be left
		for (const auto& p: threadInstances) {
			assert(threadPool[p.second].cobInst != owner);
		}
		for (const CCobThread& t: tickAddedThreads) {
			assert(t.cobInst != owner);
		}
	}
}


void CCobEngine::TickThread(CCobThread* thread)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// for error messages originating in CUnitScript
	curThread = thread;

	// NB: threadID is still in <runningThreadIDs> here, TickRunningThreads clears it
	if (thread != nullptr && !thread->Tick())
		RemoveThread(thread->GetID());

	curThread = nullptr;
}

void CCobEngine::PrefetchThread(uint32_t slot, int step) const
{
	if (slot >= threadPool.size())
		return;

	const CCobThread& t = threadPool[slot];

	switch (step) {
		case 0: {
			__builtin_prefetch(&t);
			__builtin_prefetch(reinterpret_cast<const char*>(&t) + 64);
			__builtin_prefetch(reinterpret_cast<const char*>(&t) + sizeof(CCobThread) - 1);
		} break;
		case 1: {
			t.PrefetchStacks();
		} break;
		default: {
			// the owner of a dead thread can be gone already
			if (t.GetState() == CCobThread::Sleep)
				t.PrefetchOwner();
		} break;
	}
}

void CCobEngine::WakeSleepingThreads()
{
	ZoneScoped;
	SCOPED_TIMER("Sim::Script::CobWake");

	static std::vector<SleepingThread> waking;
	waking.clear();

	const int curTick = currentTime >> SLEEP_WHEEL_SHIFT;
	while (sleepWheelBaseTick < curTick) {
		auto& bucket = sleepWheel[sleepWheelBaseTick & SLEEP_WHEEL_MASK];
		if (!bucket.empty()) {
			waking.insert(waking.end(), bucket.begin(), bucket.end());
			bucket.clear();
		}
		++sleepWheelBaseTick;
	}

	if ((sleepWheelBaseTick << SLEEP_WHEEL_SHIFT) < currentTime) {
		auto& bucket = sleepWheel[sleepWheelBaseTick & SLEEP_WHEEL_MASK];
		size_t keep = 0;
		for (size_t i = 0, n = bucket.size(); i < n; ++i) {
			if (bucket[i].wt < currentTime) {
				waking.push_back(bucket[i]);
			} else {
				bucket[keep++] = bucket[i];
			}
		}
		bucket.resize(keep);
	}

	while (!sleepingThreadIDs.empty() && sleepingThreadIDs.top().wt < currentTime) {
		waking.push_back(sleepingThreadIDs.top());
		sleepingThreadIDs.pop();
	}

	if (waking.empty())
		return;

	if (waking.size() > 1) {
		std::sort(waking.begin(), waking.end(), [](const SleepingThread& a, const SleepingThread& b) {
			return (a.wt < b.wt) || (a.wt == b.wt && a.id < b.id);
		});
	}

	size_t idx = 0;
	while (idx < waking.size() || (!sleepingThreadIDs.empty() && sleepingThreadIDs.top().wt < currentTime)) {
		SleepingThread next;
		if unlikely(!sleepingThreadIDs.empty() && sleepingThreadIDs.top().wt < currentTime) {
			const SleepingThread& heapTop = sleepingThreadIDs.top();
			if (idx >= waking.size() || heapTop.wt < waking[idx].wt || (heapTop.wt == waking[idx].wt && heapTop.id < waking[idx].id)) {
				next = heapTop;
				sleepingThreadIDs.pop();
			} else {
				next = waking[idx++];
			}
		} else {
			next = waking[idx++];
		}

		for (int step = 0; step < 3; ++step) {
			const size_t ahead = idx + 5 - step * 2;
			if (ahead < waking.size())
				PrefetchThread(waking[ahead].slot, step);
		}

		CCobThread* zzzThread = GetThreadFast(next.id, next.slot);
		if (zzzThread == nullptr)
			continue;

		// wake up the thread and tick it (if not dead)
		// this can quite possibly re-add the thread to sleepWheel/sleepingThreadIDs
		switch (zzzThread->GetState()) {
			case CCobThread::Sleep: {
				zzzThread->SetState(CCobThread::Run);
				TickThread(zzzThread);
			} break;
			case CCobThread::Dead: {
				RemoveThread(zzzThread->GetID());
			} break;
			default: {
				LOG_L(L_ERROR, "[COBEngine::%s] unknown state %d for thread %d", __func__, zzzThread->GetState(), zzzThread->GetID());
			} break;
		}
	}
}

void CCobEngine::TickRunningThreads()
{
	ZoneScoped;
	SCOPED_TIMER("Sim::Script::CobRun");
	// advance all currently running threads using O(1) pool slot hints when available
	const bool hasSlotHints = (runningThreadSlots.size() == runningThreadIDs.size());
	for (size_t i = 0, n = runningThreadIDs.size(); i < n; ++i) {
		const uint32_t hint = hasSlotHints ? runningThreadSlots[i] : UINT32_MAX;
		TickThread(GetThreadFast(runningThreadIDs[i], hint));
	}

	// a thread can never go from running->running, so clear the list
	// note: if preemption was to be added, this would no longer hold
	// however, TA scripts can not run preemptively anyway since there
	// aren't any synchronization methods available
	runningThreadIDs.clear();
	runningThreadSlots.clear();

	// prepare threads that will run next frame
	std::swap(runningThreadIDs, waitingThreadIDs);
	std::swap(runningThreadSlots, waitingThreadSlots);
}

void CCobEngine::Tick(int deltaTime)
{
	ZoneScoped;
	currentTime += deltaTime;

	TickRunningThreads();
	ProcessQueuedThreads();

	WakeSleepingThreads();
	ProcessQueuedThreads();
}


void CCobEngine::ShowScriptError(const std::string& msg)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (curThread != nullptr) {
		curThread->ShowError(msg.c_str());
		return;
	}

	LOG_L(L_ERROR, "[COBEngine::%s] \"%s\" outside script execution", __func__, msg.c_str());
}


void CCobEngine::AddDeferredCallin(CCobDeferredCallin&& deferredCallin)
{
	deferredCallins[deferredCallin.funcHash].push_back(deferredCallin);
}


void CCobEngine::RunDeferredCallins()
{
	std::vector<int> funcHashes;
	funcHashes.reserve(deferredCallins.size());
	for(auto& it: deferredCallins)
		funcHashes.push_back(it.first);

	for(auto funcHash: funcHashes) {
		auto it = deferredCallins.find(funcHash); // 'it' has to necessarily be present at this point

		auto callins = std::move(it->second);
		deferredCallins.erase(it);

		const LuaHashString cmdStr = LuaHashString(callins[0].funcName.c_str());
		luaRules->unsyncedLuaHandle.Cob2LuaBatch(cmdStr, callins);
		if (luaUI)
			luaUI->Cob2LuaBatch(cmdStr, callins);
	}
}
