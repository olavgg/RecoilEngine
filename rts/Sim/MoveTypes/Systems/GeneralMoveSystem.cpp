/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

// #undef NDEBUG

#include "GeneralMoveSystem.h"

#include "Sim/Ecs/Registry.h"
#include "Sim/Misc/QuadField.h"
#include "Sim/MoveTypes/AAirMoveType.h"
#include "Sim/MoveTypes/Components/MoveTypesComponents.h"
#include "Sim/MoveTypes/MoveMath/MoveMath.h"
#include "Sim/Units/Unit.h"
#include "Sim/Units/UnitHandler.h"

#include "System/EventHandler.h"
#include "System/TimeProfiler.h"
#include "System/Threading/ThreadPool.h"
#include "Sim/Units/UnitDef.h"

#include "System/Misc/TracyDefs.h"

using namespace MoveTypes;

void GeneralMoveSystem::Init() {
    RECOIL_DETAILED_TRACY_ZONE;
    CMoveMath::InitRangeIsBlockedHashes();
    Sim::systemUtils.OnPostLoad().connect<&CMoveMath::InitRangeIsBlockedHashes>();
}

void GeneralMoveSystem::Update() {
    RECOIL_DETAILED_TRACY_ZONE;
    auto view = Sim::registry.view<GeneralMoveType>();
	{
        SCOPED_TIMER("Sim::Unit::MoveType::5::Update");

        struct GeneralUnitEntry {
            CUnit* unit;
            AMoveType* moveType;
        };
        static std::vector<GeneralUnitEntry> generalUnits;
        generalUnits.clear();
        view.each([](GeneralMoveType& unitId) {
            CUnit* u = unitHandler.GetUnit(unitId.value);
            __builtin_prefetch(&u->moveType);
            generalUnits.push_back({ u, nullptr });
        });
        for (size_t i = 0, n = generalUnits.size(); i < n; ++i) {
            GeneralUnitEntry& entry = generalUnits[i];
            entry.moveType = entry.unit->moveType;
        }

        // Parallel conservative broadphase for air unit QuadField collision & avoidance scans (100% deterministic!)
        if (generalUnits.size() >= 32u) {
            for_mt_chunk(0, generalUnits.size(), [](const int idx) {
                CUnit* unit = generalUnits[idx].unit;
                if (!unit->unitDef->canfly)
                    return;
                auto* air = dynamic_cast<AAirMoveType*>(unit->moveType);
                if (air == nullptr)
                    return;

                air->mtSkipCollisionQuery = false;
                air->mtSkipAirAvoidQuery = false;

                if (air->aircraftState == AAirMoveType::AIRCRAFT_LANDED)
                    return;

                // Conservative broadphase margin accounts for max single-frame motion of both aircraft
                QuadFieldQuery qfQuery;
                const float colRad = unit->radius + unit->speed.w + 48.0f;
                quadField.GetUnitsExact(qfQuery, unit->pos, colRad);
                bool hasColNeighbor = false;
                for (const CUnit* other : *qfQuery.units) {
                    if (other != unit) {
                        hasColNeighbor = true;
                        break;
                    }
                }
                air->mtSkipCollisionQuery = !hasColNeighbor;

                if (air->collide) {
                    QuadFieldQuery qfAvoid;
                    quadField.GetUnitsExact(qfAvoid, unit->midPos + unit->frontdir * 121.0f, 248.0f);
                    bool hasFlyNeighbor = false;
                    for (const CUnit* other : *qfAvoid.units) {
                        if (other != unit && other->unitDef->canfly) {
                            hasFlyNeighbor = true;
                            break;
                        }
                    }
                    air->mtSkipAirAvoidQuery = !hasFlyNeighbor;
                }
            }, 1, 16);
        } else {
            for (const GeneralUnitEntry& entry : generalUnits) {
                CUnit* unit = entry.unit;
                if (unit->unitDef->canfly) {
                    if (auto* air = dynamic_cast<AAirMoveType*>(unit->moveType)) {
                        air->mtSkipCollisionQuery = false;
                        air->mtSkipAirAvoidQuery = false;
                    }
                }
            }
        }

        for (size_t i = 0, n = generalUnits.size(); i < n; ++i) {
            if (i + 6 < n) {
                __builtin_prefetch(generalUnits[i + 6].moveType);
                __builtin_prefetch(&generalUnits[i + 6].unit->moveType);
                __builtin_prefetch(&generalUnits[i + 6].unit->pos);
            }

            const GeneralUnitEntry& entry = generalUnits[i];
            CUnit* unit = entry.unit;
            AMoveType* moveType = unit->moveType;
            // Skip if an earlier unit's MoveCtrlNotify switched this unit's moveType out of GeneralMoveType.
            if (moveType != entry.moveType)
                continue;

            #ifndef NDEBUG
            unit->SanityCheck();
            #endif

            if (moveType->Update())
                eventHandler.UnitMoved(unit);

            // this unit is not coming back, kill it now without any death
            // sequence (s.t. deathScriptFinished becomes true immediately)
            if (!unit->pos.IsInBounds() && (unit->speed.w > MAX_UNIT_SPEED))
                unit->ForcedKillUnit(nullptr, false, true, -CSolidObject::DAMAGE_KILLED_OOB);

            #ifndef NDEBUG
            unit->SanityCheck();
            #endif
        }
	}
}

void GeneralMoveSystem::Shutdown() {
    Sim::systemUtils.OnPostLoad().disconnect<&CMoveMath::InitRangeIsBlockedHashes>();
}
