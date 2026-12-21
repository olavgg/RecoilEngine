/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

// #undef NDEBUG

#include "GroundMoveSystem.h"

#include "Sim/Ecs/Registry.h"
#include "Sim/Features/Feature.h"
#include "Sim/Misc/QuadField.h"
#include "Sim/MoveTypes/Components/MoveTypesComponents.h"
#include "Sim/Path/IPathManager.h"
#include "Sim/Units/Unit.h"
#include "Sim/Units/UnitHandler.h"
#include "Sim/Units/Scripts/UnitScript.h"

#include "System/EventHandler.h"
#include "System/Sync/SyncChecker.h"
#include "System/TimeProfiler.h"
#include "System/Threading/ThreadPool.h"

using namespace MoveTypes;

static bool sGmtEntriesDirty = true;

void GroundMoveSystem::Init() { sGmtEntriesDirty = true; }
void GroundMoveSystem::MarkEntriesDirty() { sGmtEntriesDirty = true; }

template<typename T, typename F>
void issue_events(F func)
{
    auto view = Sim::registry.view<T>();
    view.each([&](T& comp){
        std::for_each(comp.value.begin(), comp.value.end(), func);
        comp.value.clear();
    });
}

void GroundMoveSystem::Update() {
	struct GmtEntry {
		CUnit* unit;
		CGroundMoveType* moveType;
	};
	static std::vector<GmtEntry> gmtEntries;

	auto refreshEntries = [](auto& view) {
		const size_t count = view.size();
		gmtEntries.resize(count);
		const auto* storage = view.template storage<GroundMoveType>();
		for (size_t i = 0; i < count; ++i) {
			const auto entity = (*storage)[i];
			const auto unitId = view.template get<GroundMoveType>(entity);
			CUnit* unit = unitHandler.GetUnit(unitId.value);
			CGroundMoveType* moveType = static_cast<CGroundMoveType*>(unit->moveType);
			assert(moveType != nullptr);
			gmtEntries[i] = { unit, moveType };
		}
		sGmtEntriesDirty = false;
	};

	auto view0 = Sim::registry.view<GroundMoveType>();
	refreshEntries(view0);
	const int numThreads = std::max(1, ThreadPool::GetNumThreads());
	const int adaptChunk = std::clamp(static_cast<int>(gmtEntries.size()) / (numThreads * 4), 16, 128);

	{
		SCOPED_TIMER("Sim::Unit::MoveType::1::UpdateTraversalPlan");
		const size_t count = gmtEntries.size();
		for_mt_chunk(0, count, [count](const int i){
			if (static_cast<size_t>(i + 4) < count) {
				__builtin_prefetch(gmtEntries[i + 4].moveType, 1, 1);
				__builtin_prefetch(gmtEntries[i + 4].unit, 0, 1);
			}
			const auto& e = gmtEntries[i];
			#ifndef NDEBUG
			e.unit->SanityCheck();
			#endif
			e.moveType->UpdateTraversalPlan();
		}, 1, std::max(16, adaptChunk / 2));
	}
	{
		SCOPED_TIMER("Sim::Unit::MoveType::2::UpdatePreCollisions");

		struct PendingHeading {
			CUnit* unit;
			short deltaHeading;
			short scriptDelta;
			bool callScript;
		};

		static std::vector<PendingHeading> pendingHeadings;
		{
			pendingHeadings.clear();
			auto view = Sim::registry.view<ChangeHeadingEvent>();
			view.each([](ChangeHeadingEvent& event) {
				if (event.changed) {
					pendingHeadings.push_back({unitHandler.GetUnit(event.unitId), event.deltaHeading, 0, false});
					event.changed = false;
				}
			});

			const size_t count = pendingHeadings.size();
			if (count < 32) {
				for (auto& item : pendingHeadings) {
					if (item.unit == nullptr || item.unit->UsingScriptMoveType())
						continue;
					static_cast<CGroundMoveType*>(item.unit->moveType)->ChangeHeading(item.deltaHeading);
				}
			} else {
				{
					CSyncChecker::ScopedMtSync syncScope(count);
					for_mt_chunk(0, count, [](const int i) {
						CSyncChecker::ScopedMtItem syncItem(i);
						auto& item = pendingHeadings[i];
						if (item.unit == nullptr || item.unit->UsingScriptMoveType())
							return;
						static_cast<CGroundMoveType*>(item.unit->moveType)->ChangeHeading(item.deltaHeading, &item.scriptDelta, &item.callScript);
					}, 1, 64);
				}
				for (const auto& item : pendingHeadings) {
					if (item.callScript && item.unit != nullptr && item.unit->script != nullptr)
						item.unit->script->ChangeHeading(item.scriptDelta);
				}
			}
		}
		{
			pendingHeadings.clear();
			auto view = Sim::registry.view<ChangeMainHeadingEvent>();
			view.each([](ChangeMainHeadingEvent& event) {
				if (event.changed) {
					pendingHeadings.push_back({unitHandler.GetUnit(event.unitId), 0, 0, false});
					event.changed = false;
				}
			});

			const size_t count = pendingHeadings.size();
			if (count < 32) {
				for (auto& item : pendingHeadings) {
					if (item.unit == nullptr || item.unit->UsingScriptMoveType())
						continue;
					static_cast<CGroundMoveType*>(item.unit->moveType)->SetMainHeading();
				}
			} else {
				{
					CSyncChecker::ScopedMtSync syncScope(count);
					for_mt_chunk(0, count, [](const int i) {
						CSyncChecker::ScopedMtItem syncItem(i);
						auto& item = pendingHeadings[i];
						if (item.unit == nullptr || item.unit->UsingScriptMoveType())
							return;
						static_cast<CGroundMoveType*>(item.unit->moveType)->SetMainHeading(&item.scriptDelta, &item.callScript);
					}, 1, 64);
				}
				for (const auto& item : pendingHeadings) {
					if (item.callScript && item.unit != nullptr && item.unit->script != nullptr)
						item.unit->script->ChangeHeading(item.scriptDelta);
				}
			}
		}
	}
	{
		SCOPED_TIMER("Sim::Unit::MoveType::2b::PosAndPreCol");
		auto view = Sim::registry.view<GroundMoveType>();
		if (sGmtEntriesDirty || view.size() != gmtEntries.size())
			refreshEntries(view);
		const size_t count = gmtEntries.size();

		for_mt_chunk(0, count, [count](const int i) {
			if (static_cast<size_t>(i + 4) < count) {
				__builtin_prefetch(gmtEntries[i + 4].moveType, 1, 1);
				__builtin_prefetch(gmtEntries[i + 4].unit, 1, 1);
			}
			gmtEntries[i].moveType->UpdateUnitPosition();
		}, 1, adaptChunk);

		if (count < 32 || pathManager->GetPathFinderType() != QTPFS_TYPE) {
			for (size_t i = 0; i < count; ++i) {
				CUnit* unit = gmtEntries[i].unit;
				CGroundMoveType* moveType = gmtEntries[i].moveType;
				if (unit->moveType != moveType)
					continue;

				moveType->UpdatePreCollisions();

				// this unit is not coming back, kill it now without any death
				// sequence (s.t. deathScriptFinished becomes true immediately)
				if (!unit->pos.IsInBounds() && (unit->speed.w > MAX_UNIT_SPEED))
					unit->ForcedKillUnit(nullptr, false, true, -CSolidObject::DAMAGE_KILLED_OOB);
			}
		} else {
			static std::vector<uint8_t> preColFlags;
			preColFlags.resize(count);

			{
				CSyncChecker::ScopedMtSync syncScope(count);
				for_mt_chunk(0, count, [count](const int i) {
					if (static_cast<size_t>(i + 4) < count) {
						__builtin_prefetch(gmtEntries[i + 4].moveType, 1, 1);
						__builtin_prefetch(gmtEntries[i + 4].unit, 1, 1);
					}
					CSyncChecker::ScopedMtItem syncItem(i);
					preColFlags[i] = gmtEntries[i].moveType->UpdatePreCollisionsMT();
				}, 1, std::max(64, adaptChunk));
			}

			for (size_t i = 0; i < count; ++i) {
				if (preColFlags[i] == CGroundMoveType::PRECOL_NONE)
					continue;
				if (gmtEntries[i].unit->moveType != gmtEntries[i].moveType)
					continue;

				gmtEntries[i].moveType->FinishUpdatePreCollisionsST(preColFlags[i]);
			}
		}
	}
    {
        SCOPED_TIMER("Sim::Unit::MoveType::3::CollisionDetection");
        auto view = Sim::registry.view<GroundMoveType>();
        if (sGmtEntriesDirty || view.size() != gmtEntries.size())
            refreshEntries(view);
        const size_t count = gmtEntries.size();
        if (count >= 16)
            CGroundMoveType::BeginCollisionDetectionPass();
        for_mt_chunk(0, count, [count](const int i){
            if (static_cast<size_t>(i + 4) < count) {
                __builtin_prefetch(gmtEntries[i + 4].moveType, 1, 1);
                __builtin_prefetch(gmtEntries[i + 4].unit, 0, 1);
            }
            CGroundMoveType* moveType = gmtEntries[i].moveType;
            moveType->SetMtJobId(i);
            moveType->UpdateCollisionDetections();
        }, 1, 16);
        if (count >= 16)
            CGroundMoveType::EndCollisionDetectionPass();
    }
	{
        SCOPED_TIMER("Sim::Unit::MoveType::4::ProcessCollisionEvents");

        issue_events<UnitCrushEvents>([](const UnitCrushEvent& event) {
            event.collidee->Kill(event.collider, event.crushImpulse, true);
        });
        issue_events<FeatureCrushEvents>([](const FeatureCrushEvent& event) {
            event.collidee->Kill(event.collider, event.crushImpulse, true);
        });
        issue_events<UnitCollisionEvents>([&](const UnitCollisionEvent& event) {
            eventHandler.UnitUnitCollision(event.collider, event.collidee);
        });
        issue_events<FeatureCollisionEvents>([](const FeatureCollisionEvent& event) {
            eventHandler.UnitFeatureCollision(event.collider, event.collidee);
        });
        issue_events<FeatureMoveEvents>([](const FeatureMoveEvent& event) {
            const float3 oldPos = event.collidee->pos;
            event.collidee->Move(event.moveImpulse, true);
            quadField.MovedFeature(event.collidee, oldPos);
        });
	}
	{
		SCOPED_TIMER("Sim::Unit::MoveType::5::Update");
		auto view = Sim::registry.view<GroundMoveType>();
		if (sGmtEntriesDirty || view.size() != gmtEntries.size())
			refreshEntries(view);
		const size_t count = gmtEntries.size();
		const bool hasUnitMovedWatcher = eventHandler.HasUnitMovedWatcher();

		if (count < 32) {
			for (size_t i = 0; i < count; ++i) {
				if (gmtEntries[i].moveType->Update() && hasUnitMovedWatcher)
					eventHandler.UnitMoved(gmtEntries[i].unit);

				#ifndef NDEBUG
				gmtEntries[i].unit->SanityCheck();
				#endif
			}
		} else {
			static std::vector<uint8_t> unitMoved;
			if (hasUnitMovedWatcher)
				unitMoved.resize(count);

			{
				CSyncChecker::ScopedMtSync syncScope(count);
				for_mt_chunk(0, count, [count, hasUnitMovedWatcher](const int i) {
					if (static_cast<size_t>(i + 4) < count) {
						__builtin_prefetch(gmtEntries[i + 4].moveType, 1, 1);
						__builtin_prefetch(gmtEntries[i + 4].unit, 1, 1);
					}
					CSyncChecker::ScopedMtItem syncItem(i);
					const bool moved = gmtEntries[i].moveType->Update();
					if (hasUnitMovedWatcher)
						unitMoved[i] = moved ? 1 : 0;

					#ifndef NDEBUG
					gmtEntries[i].unit->SanityCheck();
					#endif
				}, 1, std::max(64, adaptChunk));
			}

			if (hasUnitMovedWatcher) {
				for (size_t i = 0; i < count; ++i) {
					if (unitMoved[i]) {
						eventHandler.UnitMoved(gmtEntries[i].unit);
					}
				}
			}
		}
	}
}

void GroundMoveSystem::Shutdown() { sGmtEntriesDirty = true; }
