/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include <cassert>

#include "UnitHandler.h"
#include "Unit.h"
#include "UnitDefHandler.h"
#include "CommandAI/MobileCAI.h"
#include "UnitMemPool.h"
#include "UnitTypes/Builder.h"
#include "UnitTypes/ExtractorBuilding.h"
#include "UnitTypes/Factory.h"

#include "CommandAI/BuilderCAI.h"
#include "Rendering/GlobalRendering.h"
#include "Sim/Ecs/Registry.h"
#include "Sim/Features/Feature.h"
#include "Sim/Features/FeatureHandler.h"
#include "Sim/Misc/GlobalSynced.h"
#include "Sim/Misc/ModInfo.h"
#include "Sim/Misc/QuadField.h"
#include "Sim/Misc/TeamHandler.h"
#include "Sim/MoveTypes/MoveType.h"
#include "Sim/MoveTypes/Systems/GeneralMoveSystem.h"
#include "Sim/MoveTypes/Systems/GroundMoveSystem.h"
#include "Sim/MoveTypes/Systems/UnitTrapCheckSystem.h"
#include "Sim/Path/IPathManager.h"
#include "Sim/Weapons/Weapon.h"
#include "Sim/Weapons/WeaponDef.h"
#include "System/EventHandler.h"
#include "System/Log/ILog.h"
#include "System/SpringMath.h"
#include "System/Threading/ThreadPool.h"
#include "System/TimeProfiler.h"
#include "System/creg/STL_Deque.h"
#include "System/creg/STL_Set.h"
#include "Sim/Path/HAPFS/PathGlobal.h"

#include "System/Misc/TracyDefs.h"

#include "System/Config/ConfigHandler.h"
CONFIG(bool, UpdateWeaponVectorsMT).deprecated(true);
CONFIG(bool, UpdateBoundingVolumeMT).deprecated(true);


CR_BIND(CUnitHandler, )
CR_REG_METADATA(CUnitHandler, (
	CR_MEMBER(idPool),

	CR_MEMBER(units),
	CR_MEMBER(unitsByDefs),
	CR_MEMBER(activeUnits),
	CR_MEMBER(unitsToBeRemoved),

	CR_MEMBER(builderCAIs),

	CR_MEMBER(activeSlowUpdateUnit),
	CR_MEMBER(activeUpdateUnit),

	CR_MEMBER(maxUnits),
	CR_MEMBER(maxUnitRadius),

	CR_MEMBER(inUpdateCall),
	CR_POSTLOAD(PostLoad)
))



UnitMemPool unitMemPool;

CUnitHandler unitHandler;

namespace {
	static std::vector<CUnit*> sPieceTreeUnits;
	static bool sPieceTreeUnitsValid = false;
	static int sNumNeutralUnits = 0;
	static bool sNeutralUnitsValid = false;
	static std::vector<CUnit*> sTransportingUnits;
	static bool sTransportingUnitsValid = false;
	static bool sTransportingUnitsDirty = false;
}


CUnit* CUnitHandler::NewUnit(const UnitDef* ud)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// special static builder structures that can always be given
	// move orders (which are passed on to all mobile buildees)
	if (ud->IsFactoryUnit())
		return (unitMemPool.alloc<CFactory>());

	if (ud->IsMobileBuilderUnit() || ud->IsStaticBuilderUnit())
		return (unitMemPool.alloc<CBuilder>());

	if (ud->IsBuildingUnit() && ud->IsExtractorUnit())
		return (unitMemPool.alloc<CExtractorBuilding>());

	return (unitMemPool.alloc<CUnit>());
}



void CUnitHandler::PostLoad() {
	sPieceTreeUnits.clear();
	sPieceTreeUnitsValid = true;
	sNumNeutralUnits = 0;
	sNeutralUnitsValid = true;
	sTransportingUnits.clear();
	sTransportingUnitsValid = true;
	sTransportingUnitsDirty = false;
	for (CUnit* u : activeUnits) {
		if (u == nullptr)
			continue;
		if (u->collisionVolume.DefaultToPieceTree() && u->localModel.Initialized())
			sPieceTreeUnits.push_back(u);
		if (u->IsNeutral())
			++sNumNeutralUnits;
		if (!u->transportedUnits.empty())
			sTransportingUnits.push_back(u);
	}
}

void CUnitHandler::Init() {
	RECOIL_DETAILED_TRACY_ZONE;
	sPieceTreeUnits.clear();
	sPieceTreeUnitsValid = true;
	sNumNeutralUnits = 0;
	sNeutralUnitsValid = true;
	sTransportingUnits.clear();
	sTransportingUnitsValid = true;
	sTransportingUnitsDirty = false;
	GroundMoveSystem::Init();
	GeneralMoveSystem::Init();
	UnitTrapCheckSystem::Init();

	{
		// set the global (runtime-constant) unit-limit as the sum
		// of  all team unit-limits, which is *always* <= MAX_UNITS
		// (note that this also counts the Gaia team)
		//
		// teams can not be created at runtime, but they can die and
		// in that case the per-team limit is recalculated for every
		// other team in the respective allyteam
		maxUnits = CalcMaxUnits();
		maxUnitRadius = 0.0f;
	}
	{
		activeSlowUpdateUnit = 0;
		activeUpdateUnit = 0;
	}
	{
		units.resize(maxUnits, nullptr);
		activeUnits.reserve(maxUnits);

		unitMemPool.reserve(128);

		// id's are used as indices, so they must lie in [0, units.size() - 1]
		// (furthermore all id's are treated equally, none have special status)
		idPool.Clear();
		idPool.Expand(0, MAX_UNITS);

		for (int teamNum = 0; teamNum < teamHandler.ActiveTeams(); teamNum++) {
			unitsByDefs[teamNum].resize(unitDefHandler->NumUnitDefs() + 1);
		}
	}
}


void CUnitHandler::Kill()
{
	RECOIL_DETAILED_TRACY_ZONE;
	for (CUnit* u: activeUnits) {
		// ~CUnit dereferences featureHandler which is destroyed already
		u->KilledScriptFinished(-1);
		unitMemPool.free(u);
	}
	sPieceTreeUnits.clear();
	sPieceTreeUnitsValid = false;
	sNumNeutralUnits = 0;
	sNeutralUnitsValid = false;
	sTransportingUnits.clear();
	sTransportingUnitsValid = false;
	sTransportingUnitsDirty = false;
	{
		// do not clear in ctor because creg-loaded objects would be wiped out
		unitMemPool.clear();

		units.clear();

		for (int teamNum = 0; teamNum < MAX_TEAMS; teamNum++) {
			// reuse inner vectors when reloading
			// unitsByDefs[teamNum].clear();

			for (size_t defID = 0; defID < unitsByDefs[teamNum].size(); defID++) {
				unitsByDefs[teamNum][defID].clear();
			}
		}

		activeUnits.clear();
		unitsToBeRemoved.clear();

		// only iterated by unsynced code, GetBuilderCAIs has no synced callers
		builderCAIs.clear();
	}
	{
		maxUnits = 0;
		maxUnitRadius = 0.0f;
	}
}


void CUnitHandler::DeleteScripts()
{
	RECOIL_DETAILED_TRACY_ZONE;
	// predelete scripts since they sometimes reference (pieces
	// of) models, which are already gone before KillSimulation
	for (CUnit* u: activeUnits) {
		u->DeleteScript();
	}
}


void CUnitHandler::InsertActiveUnit(CUnit* unit)
{
	RECOIL_DETAILED_TRACY_ZONE;
	idPool.AssignID(unit);

	assert(unit->id < units.size());
	assert(units[unit->id] == nullptr);

	#if 0
	// randomized insertion is supposed to break up peak loads
	// during the (staggered) SlowUpdate step, but also causes
	// more jumping around in memory for regular Updates
	// in larger games (where it would matter most) the order
	// of insertion is essentially guaranteed to be random by
	// interleaved player actions anyway, and if needed could
	// also be achieved by periodic shuffling
	const unsigned int insertionPos = gsRNG.NextInt(activeUnits.size());

	assert(insertionPos < activeUnits.size());
	activeUnits.insert(activeUnits.begin() + insertionPos, unit);

	// do not (slow)update the same unit twice if the new one
	// gets inserted behind our current iterator position and
	// right-shifts the rest
	activeSlowUpdateUnit += (insertionPos <= activeSlowUpdateUnit);
	activeUpdateUnit += (insertionPos <= activeUpdateUnit);

	#else
	activeUnits.push_back(unit);
	#endif

	units[unit->id] = unit;
}


bool CUnitHandler::AddUnit(CUnit* unit)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// LoadUnit should make sure this is true
	assert(CanAddUnit(unit->id));

	InsertActiveUnit(unit);
	teamHandler.Team(unit->team)->AddUnit(unit, CTeam::AddBuilt);

	// 0 is not a valid UnitDef id, so just use unitsByDefs[team][0]
	// as an unsorted bin to store all units belonging to unit->team
	spring::VectorInsertUnique(GetUnitsByTeamAndDef(unit->team,                 0), unit, false);
	spring::VectorInsertUnique(GetUnitsByTeamAndDef(unit->team, unit->unitDef->id), unit, false);

	maxUnitRadius = std::max(unit->radius, maxUnitRadius);
	if unlikely(unit->collisionVolume.DefaultToPieceTree() || (unit->unitDef != nullptr && unit->unitDef->collisionVolume.DefaultToPieceTree()))
		sPieceTreeUnits.push_back(unit);
	if unlikely(unit->IsNeutral())
		++sNumNeutralUnits;
	return true;
}


bool CUnitHandler::GarbageCollectUnit(unsigned int id)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (inUpdateCall)
		return false;

	assert(unitsToBeRemoved.empty());

	if (!QueueDeleteUnit(units[id]))
		return false;

	// only processes units[id]
	DeleteUnits();

	return (idPool.RecycleID(id));
}


void CUnitHandler::QueueDeleteUnits()
{
	ZoneScoped;
	// gather up dead units
	for (activeUpdateUnit = 0; activeUpdateUnit < activeUnits.size(); ++activeUpdateUnit) {
		QueueDeleteUnit(activeUnits[activeUpdateUnit]);
	}
}

bool CUnitHandler::QueueDeleteUnit(CUnit* unit)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!unit->deathScriptFinished)
		return false;

	// there are many ways to fiddle with "deathScriptFinished", so a unit may
	// arrive here not having been properly killed while isDead is still false
	// make sure we always call Killed; no-op if isDead was already set to true
	unit->ForcedKillUnit(nullptr, false, true);
	unitsToBeRemoved.push_back(unit);
	return true;
}


void CUnitHandler::DeleteUnits()
{
	ZoneScopedC(tracy::Color::Goldenrod);
	while (!unitsToBeRemoved.empty()) {
		DeleteUnit(unitsToBeRemoved.back());
		unitsToBeRemoved.pop_back();
	}
}

void CUnitHandler::DeleteUnit(CUnit* delUnit)
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(delUnit->isDead);

	// we want to call RenderUnitDestroyed while the unit is still valid
	eventHandler.RenderUnitDestroyed(delUnit);

	const auto it = std::find(activeUnits.begin(), activeUnits.end(), delUnit);

	if (it == activeUnits.end()) {
		assert(false);
		return;
	}

	const int delUnitTeam = delUnit->team;
	const int delUnitType = delUnit->unitDef->id;

	teamHandler.Team(delUnitTeam)->RemoveUnit(delUnit, CTeam::RemoveDied);

	if (activeSlowUpdateUnit > std::distance(activeUnits.begin(), it))
		--activeSlowUpdateUnit;

	activeUnits.erase(it);
	if unlikely(delUnit->collisionVolume.DefaultToPieceTree() || (delUnit->unitDef != nullptr && delUnit->unitDef->collisionVolume.DefaultToPieceTree()))
		spring::VectorErase(sPieceTreeUnits, delUnit);
	if unlikely(delUnit->IsNeutral())
		--sNumNeutralUnits;
	if unlikely(!sTransportingUnits.empty())
		spring::VectorErase(sTransportingUnits, delUnit);

	spring::VectorErase(GetUnitsByTeamAndDef(delUnitTeam,           0), delUnit);
	spring::VectorErase(GetUnitsByTeamAndDef(delUnitTeam, delUnitType), delUnit);

	idPool.FreeID(delUnit->id, true);

	units[delUnit->id] = nullptr;

	entt::entity delUnitEntity = delUnit->entityReference;

	CSolidObject::SetDeletingRefID(delUnit->id);
	unitMemPool.free(delUnit);
	CSolidObject::SetDeletingRefID(-1);

	assert( Sim::registry.valid(delUnitEntity) );
	Sim::registry.destroy(delUnitEntity);
}

void CUnitHandler::UpdateUnitMoveTypes()
{
	SCOPED_TIMER("Sim::Unit::MoveType");

	GroundMoveSystem::Update();
	GeneralMoveSystem::Update();
	UnitTrapCheckSystem::Update();
}

void CUnitHandler::UpdateUnitLosStates()
{
	ZoneScopedC(tracy::Color::Goldenrod);
	const int activeAllyTeams = teamHandler.ActiveAllyTeams();
	const size_t unitCount = activeUnits.size();

	if (unitCount < 64 || activeAllyTeams <= 0) {
		for (CUnit* unit: activeUnits) {
			for (int at = 0; at < activeAllyTeams; ++at) {
				unit->UpdateLosStatus(at);
			}
		}
		return;
	}

	struct LosChange {
		uint32_t unitIdx;
		int allyTeam;
	};

	struct alignas(64) PaddedLosChanges {
		std::vector<LosChange> vec;
	};
	static std::array<PaddedLosChanges, ThreadPool::MAX_THREADS> threadChanges;
	const int numThreads = ThreadPool::GetNumThreads();
	for (int t = 0; t < numThreads; ++t) {
		threadChanges[t].vec.clear();
	}

	for_mt_chunk(0, unitCount, [this, activeAllyTeams](const int idx) {
		CUnit* unit = activeUnits[idx];
		auto& localChanges = threadChanges[ThreadPool::GetThreadNum()].vec;

		for (int at = 0; at < activeAllyTeams; ++at) {
			const unsigned short currStatus = unit->losStatus[at];
			if ((currStatus & LOS_ALL_MASK_BITS) == LOS_ALL_MASK_BITS)
				continue;

			if (unit->CalcLosStatus(at) != currStatus) {
				localChanges.push_back({static_cast<uint32_t>(idx), at});
			}
		}
	}, 1, 64);

	static std::vector<LosChange> allChanges;
	allChanges.clear();
	for (int t = 0; t < numThreads; ++t) {
		allChanges.insert(allChanges.end(), threadChanges[t].vec.begin(), threadChanges[t].vec.end());
	}

	if (allChanges.empty())
		return;

	std::sort(allChanges.begin(), allChanges.end(), [](const LosChange& a, const LosChange& b) {
		return (a.unitIdx != b.unitIdx) ? (a.unitIdx < b.unitIdx) : (a.allyTeam < b.allyTeam);
	});

	for (const LosChange& change : allChanges) {
		activeUnits[change.unitIdx]->UpdateLosStatus(change.allyTeam);
	}
}


// The data of a weapon is three steps away: unit, weapon list, weapon. Loops over all units
// spend most of their time waiting for it, unless each step is requested some units ahead.
static inline void PrefetchUnitWeapons(const std::vector<CUnit*>& units, size_t idx)
{
	if (idx + 12 < units.size()) {
		const CUnit* unit = units[idx + 12];
		__builtin_prefetch(&unit->weapons);
		__builtin_prefetch(&unit->curTarget);
		unit->PrefetchState();
	}
	if (idx + 8 < units.size())
		__builtin_prefetch(units[idx + 8]->weapons.data());

	if (idx + 4 < units.size()) {
		const auto& weapons = units[idx + 4]->weapons;

		for (size_t i = 0, n = std::min<size_t>(weapons.size(), 3); i < n; ++i) {
			__builtin_prefetch(weapons[i]);
			__builtin_prefetch(&weapons[i]->weaponDef);
			__builtin_prefetch(&weapons[i]->salvoLeft);
			__builtin_prefetch(&weapons[i]->GetCurrentTarget());
		}
	}
}

void CUnitHandler::SlowUpdateUnits()
{
	SCOPED_TIMER("Sim::Unit::SlowUpdate");

	assert(activeSlowUpdateUnit >= 0);

	// reset the iterator every <UNIT_SLOWUPDATE_RATE> frames
	if ((gs->frameNum % UNIT_SLOWUPDATE_RATE) == 0)
		activeSlowUpdateUnit = 0;

	const size_t idxBeg = activeSlowUpdateUnit;
	const size_t maximumCnt = activeUnits.size() - idxBeg;
	const size_t logicalCnt = (activeUnits.size() / UNIT_SLOWUPDATE_RATE) + 1;
	const size_t indCnt = logicalCnt > maximumCnt ? maximumCnt : logicalCnt;
	const size_t idxEnd = idxBeg + indCnt;

	activeSlowUpdateUnit = idxEnd;
	// stagger the SlowUpdate's

	struct alignas(64) PaddedTargetCands {
		std::vector<WeaponTargetCand> vec;
	};
	static std::vector<CUnit*> updateBoundingVolumeList;
	static std::vector<CWeapon*> mtAutoTargetWeapons;
	static std::vector<CUnit*> mtAutoTargetResults;
	static std::vector<CWeapon*> slavedWeapons;
	static std::array<PaddedTargetCands, ThreadPool::MAX_THREADS> mtTargetCands;
	static std::vector<CMobileCAI::SlowUpdatePrecompute> caiPrecomputes;

	updateBoundingVolumeList.clear();
	mtAutoTargetWeapons.clear();
	slavedWeapons.clear();

	// Gate strictly on synced state so ST and MT clients always execute identical target selection.
	const bool useCaiPreMT = (indCnt >= 32);
	if (useCaiPreMT) {
		FlushPieceTreeTransforms();
		featureHandler.FlushPieceTreeTransforms();

		caiPrecomputes.resize(indCnt);
		SCOPED_TIMER("Sim::Unit::SlowUpd::CaiPreMT");
		for_mt_chunk(0, static_cast<int>(indCnt), [this, idxBeg](const int relIdx) {
			CUnit* unit = activeUnits[idxBeg + static_cast<size_t>(relIdx)];
			auto& pre = caiPrecomputes[static_cast<size_t>(relIdx)];
			pre.frame = -1;
			if (unit->commandAI == nullptr)
				return;
			CMobileCAI* mcai = unit->commandAI->AsMobileCAI();
			if (mcai == nullptr)
				return;
			const int tid = ThreadPool::GetThreadNum();
			mcai->PrecomputeSlowUpdateMT(tid, mtTargetCands[tid].vec, pre);
		}, 1, 8);
	}

	{
		SCOPED_TIMER("Sim::Unit::SlowUpd::UnitST");
		if (useCaiPreMT)
			quadField.BeginColMutationTracking();

		for (size_t i = idxBeg; i < idxEnd; ++i) {
			if (i + 4 < idxEnd) {
				const CUnit* next = activeUnits[i + 4];
				__builtin_prefetch(next->commandAI);
				__builtin_prefetch(next->moveType);
				__builtin_prefetch(&next->resourcesCondUse);
				__builtin_prefetch(&next->resourcesUncondUse);
			}

			CUnit* unit = activeUnits[i];

			const float prevHealth = unit->health;
			const float prevParalyze = unit->paralyzeDamage;
			const bool prevCloaked = unit->isCloaked;
			const bool prevNeutral = unit->IsNeutral();
			const bool prevCrashing = unit->IsCrashing();

			if (useCaiPreMT)
				CMobileCAI::SetActiveSlowPrecompute(&caiPrecomputes[i - idxBeg]);
			unit->SanityCheck();
			unit->SlowUpdate();
			if (useCaiPreMT) {
				CMobileCAI::SetActiveSlowPrecompute(nullptr);
				if (unit->health != prevHealth || unit->paralyzeDamage != prevParalyze
					|| unit->isCloaked != prevCloaked || unit->IsNeutral() != prevNeutral || unit->IsCrashing() != prevCrashing)
				{
					quadField.MarkUnitColQuadsDirty(unit);
				}
			}

			if (!unit->isDead && unit->localModel.GetBoundariesNeedsRecalc())
				updateBoundingVolumeList.emplace_back(unit);
		}

		if (useCaiPreMT)
			quadField.EndColMutationTracking();
	}

	{
		SCOPED_TIMER("Sim::Unit::SlowUpd::WeapPreST");
		static std::vector<CWeapon::SlowCheckResult> slowChecks;
		slowChecks.clear();

		// Gate strictly on synced state so gsRNG draw order is identical across ST and MT clients.
		// Fall back to the interleaved serial loop if any weapon in the batch can invoke a Lua/COB
		// target callback that might draw from gsRNG between weapons' SlowUpdatePreCheck calls.
		bool hasBatchTargetCallback = eventHandler.HasAllowWeaponTargetCheckWatcher();
		if (!hasBatchTargetCallback && indCnt >= 16) {
			for (size_t i = idxBeg; i < idxEnd && !hasBatchTargetCallback; ++i) {
				PrefetchUnitWeapons(activeUnits, i);

				const CUnit* unit = activeUnits[i];
				if (!unit->CanUpdateWeapons())
					continue;
				for (const CWeapon* w : unit->weapons) {
					if (w->hasTargetWeight || eventHandler.HasAllowWeaponTargetWatcher(w->weaponDef->id)) {
						hasBatchTargetCallback = true;
						break;
					}
				}
			}
		}
		const bool useWeapCheckMT = (indCnt >= 16) && !hasBatchTargetCallback;
		if (useWeapCheckMT) {
			for (size_t i = idxBeg; i < idxEnd; ++i) {
				CUnit* unit = activeUnits[i];
				if (!unit->CanUpdateWeapons())
					continue;
				for (CWeapon* w : unit->weapons) {
					if (w->SlowUpdatePreCheck()) {
						auto& sc = slowChecks.emplace_back();
						sc.weapon = w;
					}
				}
			}

			if (!slowChecks.empty()) {
				FlushPieceTreeTransforms();
				featureHandler.FlushPieceTreeTransforms();

				const int scChunk = std::clamp(static_cast<int>(slowChecks.size()) / (std::max(1, ThreadPool::GetNumThreads()) * 4), 4, 32);
				for_mt_chunk(0, slowChecks.size(), [](const int idx) {
					slowChecks[idx].weapon->PrecomputeSlowUpdateCheckMT(slowChecks[idx]);
				}, 1, scChunk);

				for (const auto& sc : slowChecks) {
					const CWeapon::SlowUpdatePreResult res = sc.weapon->CommitSlowUpdateCheck(sc);
					if (res == CWeapon::SlowUpdatePreResult::NeedsMTAutoTarget) {
						mtAutoTargetWeapons.push_back(sc.weapon);
					} else if (res == CWeapon::SlowUpdatePreResult::NeedsSlavedSync && sc.weapon->slavedTo != nullptr) {
						slavedWeapons.push_back(sc.weapon);
					}
				}
			}

			for (size_t i = idxBeg; i < idxEnd; ++i) {
				activeUnits[i]->SanityCheck();
			}
		} else {
			for (size_t i = idxBeg; i < idxEnd; ++i) {
				PrefetchUnitWeapons(activeUnits, i);

				CUnit* unit = activeUnits[i];

				if (unit->CanUpdateWeapons()) {
					for (CWeapon* w : unit->weapons) {
						const CWeapon::SlowUpdatePreResult res = w->SlowUpdatePreAutoTarget();
						if (res == CWeapon::SlowUpdatePreResult::NeedsMTAutoTarget) {
							mtAutoTargetWeapons.push_back(w);
						} else if (res == CWeapon::SlowUpdatePreResult::NeedsSlavedSync && w->slavedTo != nullptr) {
							slavedWeapons.push_back(w);
						}
					}
				}

				unit->SanityCheck();
			}
		}
	}

	if (!mtAutoTargetWeapons.empty()) {
		// Flush dirty piece matrices on piece-tree units so TraceRay -> IntersectPieceTree
		// is strictly read-only across worker threads.
		FlushPieceTreeTransforms();
		featureHandler.FlushPieceTreeTransforms();

		mtAutoTargetResults.resize(mtAutoTargetWeapons.size());
		{
			SCOPED_TIMER("Sim::Unit::SlowUpd::WeapAutoMT");
			for_mt_chunk(0, mtAutoTargetWeapons.size(), [](const int idx) {
				const int threadNum = ThreadPool::GetThreadNum();
				mtAutoTargetResults[idx] = mtAutoTargetWeapons[idx]->FindAutoTargetMT(threadNum, mtTargetCands[threadNum].vec);
			}, 1, 4);
		}

		{
			SCOPED_TIMER("Sim::Unit::SlowUpd::WeapApplyST");
			for (size_t i = 0; i < mtAutoTargetWeapons.size(); ++i) {
				mtAutoTargetWeapons[i]->ApplyAutoTargetResult(mtAutoTargetResults[i]);
			}

			for (CWeapon* w : slavedWeapons) {
				w->SetAttackTarget(w->slavedTo->GetCurrentTarget());
			}
		}
	}

	// Since the bounding volumes are calculated from the maximum piecematrix-offset piece vertices
	// They dont have much of an effect if updated late-ish.
	if (!updateBoundingVolumeList.empty()) {
		SCOPED_TIMER("Sim::Unit::SlowUpd::BVolMT");
		if (updateBoundingVolumeList.size() < 16u) {
			for (CUnit* u : updateBoundingVolumeList) {
				u->localModel.UpdateBoundingVolume();
			}
		} else {
			for_mt_chunk(0, updateBoundingVolumeList.size(), [](int i) {
				updateBoundingVolumeList[i]->localModel.UpdateBoundingVolume();
			}, 1, 16);
		}
	}
}

void CUnitHandler::UpdateUnits()
{
	SCOPED_TIMER("Sim::Unit::Update");

	// units created during the loop get their first update next frame
	const size_t activeUnitCount = activeUnits.size();
	for (size_t i = 0; i < activeUnitCount; ++i) {
		if (i + 6 < activeUnitCount) {
			const CUnit* next = activeUnits[i + 6];
			__builtin_prefetch(next);
			__builtin_prefetch(&next->id);
			__builtin_prefetch(&next->selfDTargetFrame);
			__builtin_prefetch(next + 1); // the first members of the derived classes
		}

		CUnit* unit = activeUnits[i];

		unit->SanityCheck();
		unit->Update();

		// rate checked here, most units are not due and their move type stays untouched
		if (((gs->frameNum + unit->id) % modInfo.unitQuadPositionUpdateRate) == 0)
			unit->moveType->UpdateCollisionMap();

		// unsynced; done on-demand when drawing unit
		// unit->UpdateLocalModel();
		unit->SanityCheck();

		assert(activeUnits[i] == unit);
	}

	static std::array<unsigned int, MAX_UNITS> physicalStateChanges;

	{
		SCOPED_TIMER("Sim::Unit::UpdateWeaponVectors");

		// one parallel pass for both, so the worker threads are woken only once
		/* Unit list is ordered by creation, so stuff like windgens (which cost very
		 * little to process) tends to accumulate at the front and would all be taken
		 * by the same thread with large chunks. Cap chunk size to even things out */
		for_mt_chunk(0, activeUnits.size(), [this, activeUnitCount](const int idx) {
			CUnit* unit = activeUnits[idx];

			if (static_cast<size_t>(idx) < activeUnitCount)
				physicalStateChanges[idx] = unit->UpdateState();

			unit->UpdateWeaponVectors();
		}, 1, 16);
	}

	// sent in unit order; flipping the changed bits back gives the previous state
	for (size_t i = 0; i < activeUnitCount; ++i) {
		if (physicalStateChanges[i] == 0)
			continue;

		CUnit* unit = activeUnits[i];
		unit->SendPhysicalStateEvents(unit->physicalState ^ physicalStateChanges[i]);
	}
}

void CUnitHandler::UpdateUnitWeapons()
{
	SCOPED_TIMER("Sim::Unit::Weapon");

	if (activeUnits.size() < 32) {
		for (activeUpdateUnit = 0; activeUpdateUnit < activeUnits.size(); ++activeUpdateUnit) {
			activeUnits[activeUpdateUnit]->UpdateWeapons();
		}
		return;
	}

	static std::vector<CWeapon::MTUpdatePrecompute> weaponPrecomputes;
	weaponPrecomputes.clear();

	const size_t initialUnitCount = activeUnits.size();
	for (size_t ui = 0; ui < initialUnitCount; ++ui) {
		PrefetchUnitWeapons(activeUnits, ui);

		CUnit* unit = activeUnits[ui];
		if (!unit->CanUpdateWeapons())
			continue;

		for (CWeapon* w : unit->weapons) {
			if (w->SupportsMTUpdate() && w->CanPrecomputeUpdateMT()) {
				auto& pre = weaponPrecomputes.emplace_back();
				pre.unitIdx = ui;
				pre.weapon = w;
			}
		}
	}

	if (weaponPrecomputes.size() < 32) {
		for (activeUpdateUnit = 0; activeUpdateUnit < activeUnits.size(); ++activeUpdateUnit) {
			activeUnits[activeUpdateUnit]->UpdateWeapons();
		}
		return;
	}

	// Flush dirty piece matrices on piece-tree units/features so TraceRay is strictly read-only across threads.
	FlushPieceTreeTransforms();
	featureHandler.FlushPieceTreeTransforms();

	const int wpChunk = std::clamp(static_cast<int>(weaponPrecomputes.size()) / (std::max(1, ThreadPool::GetNumThreads()) * 4), 8, 64);
	{
		SCOPED_TIMER("Sim::Unit::Weapon::PreMT");
		for_mt_chunk(0, weaponPrecomputes.size(), [](const int idx) {
			auto& pre = weaponPrecomputes[idx];
			pre.weapon->PrecomputeUpdateMT(pre);
		}, 1, wpChunk);
	}

	quadField.BeginColMutationTracking();

	size_t preIdx = 0;
	for (activeUpdateUnit = 0; activeUpdateUnit < activeUnits.size(); ++activeUpdateUnit) {
		while (preIdx < weaponPrecomputes.size() && weaponPrecomputes[preIdx].unitIdx < activeUpdateUnit)
			++preIdx;

		PrefetchUnitWeapons(activeUnits, activeUpdateUnit);

		CUnit* unit = activeUnits[activeUpdateUnit];
		if (!unit->CanUpdateWeapons())
			continue;

		bool unitMutatedPieces = false;
		for (CWeapon* w : unit->weapons) {
			if (preIdx < weaponPrecomputes.size() && weaponPrecomputes[preIdx].weapon == w) {
				const auto& pre = weaponPrecomputes[preIdx++];
				if (w->TryCommitPrecomputedUpdate(pre, unitMutatedPieces)) {
					if (!pre.ownerTargetProbe && (pre.needAimScript || (pre.canFire && pre.testedTryTarget && pre.tryTargetOk)))
						unitMutatedPieces = true;
					continue;
				}
			} else if (w->SupportsMTUpdate() && !w->HaveTarget() && unit->curTarget.type == Target_None && w->salvoLeft == 0 && !w->weaponDef->stockpile) {
				// Fast-path exact match of base CWeapon::Update() early-out when idle;
				// subclasses with idle work (CPlasmaRepulser, sweepFire CBeamLaser) return SupportsMTUpdate() == false.
				continue;
			}
			unitMutatedPieces = true;
			w->Update();
		}
	}

	quadField.EndColMutationTracking();
}

void CUnitHandler::UpdatePreFrame()
{
	SCOPED_TIMER("Sim::Unit::UpdatePreFrame");
	inUpdateCall = true;

	if (activeUnits.size() < 128u) {
		for (CUnit* u : activeUnits) {
			u->UpdatePrevFrameTransform();
		}
	} else {
		for_mt_chunk(0, activeUnits.size(), [this](const int idx) {
			if (static_cast<size_t>(idx) + 6 < activeUnits.size())
				activeUnits[idx + 6]->PrefetchPrevFrameTransform();

			activeUnits[idx]->UpdatePrevFrameTransform();
		}, 1, 64);
	}

	inUpdateCall = false;
}

void CUnitHandler::Update()
{
	inUpdateCall = true;

	DeleteUnits();
	UpdateUnitMoveTypes();
	QueueDeleteUnits();
	UpdateUnitLosStates();
	SlowUpdateUnits();
	UpdateUnits();
	UpdateUnitWeapons();

	inUpdateCall = false;
}

void CUnitHandler::OnUnitTransportStateChanged(CUnit* unit, bool hasTransportees)
{
	if (!sTransportingUnitsValid || unit == nullptr)
		return;
	if (hasTransportees) {
		if (spring::VectorInsertUnique(sTransportingUnits, unit, false))
			sTransportingUnitsDirty = (sTransportingUnits.size() > 1u);
	} else {
		spring::VectorErase(sTransportingUnits, unit);
	}
}

void CUnitHandler::UpdatePostAnimation()
{
	SCOPED_TIMER("Sim::Unit::UpdatePostAnimation");
	inUpdateCall = true;

	if likely(sTransportingUnitsValid) {
		if (!sTransportingUnits.empty()) {
			if (sTransportingUnitsDirty) {
				std::sort(sTransportingUnits.begin(), sTransportingUnits.end(), [](const CUnit* a, const CUnit* b) {
					return a->id < b->id;
				});
				sTransportingUnitsDirty = false;
			}
			for (CUnit* unit : sTransportingUnits) {
				unit->UpdateTransportees();
			}
		}
	} else {
		for (auto* unit : activeUnits) {
			unit->UpdateTransportees();
		}
	}

	inUpdateCall = false;
}

void CUnitHandler::AddBuilderCAI(CBuilderCAI* b)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// called from CBuilderCAI --> owner is already valid
	builderCAIs[b->owner->id] = b;
}

void CUnitHandler::RemoveBuilderCAI(CBuilderCAI* b)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// called from ~CUnit --> owner is still valid
	assert(b->owner != nullptr);
	builderCAIs.erase(b->owner->id);
}


void CUnitHandler::ChangeUnitTeam(CUnit* unit, int oldTeamNum, int newTeamNum)
{
	RECOIL_DETAILED_TRACY_ZONE;
	spring::VectorErase       (GetUnitsByTeamAndDef(oldTeamNum,                 0), unit       );
	spring::VectorErase       (GetUnitsByTeamAndDef(oldTeamNum, unit->unitDef->id), unit       );
	spring::VectorInsertUnique(GetUnitsByTeamAndDef(newTeamNum,                 0), unit, false);
	spring::VectorInsertUnique(GetUnitsByTeamAndDef(newTeamNum, unit->unitDef->id), unit, false);
}


bool CUnitHandler::CanBuildUnit(const UnitDef* unitdef, int team) const
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (teamHandler.Team(team)->AtUnitLimit())
		return false;

	return (NumUnitsByTeamAndDef(team, unitdef->id) < unitdef->maxThisUnit);
}

unsigned int CUnitHandler::CalcMaxUnits() const
{
	RECOIL_DETAILED_TRACY_ZONE;
	unsigned int n = 0;

	for (unsigned int i = 0; i < teamHandler.ActiveTeams(); i++) {
		n += teamHandler.Team(i)->GetMaxUnits();
	}

	return n;
}

void CUnitHandler::FlushPieceTreeTransforms() const
{
	if likely(sPieceTreeUnitsValid) {
		const size_t n = sPieceTreeUnits.size();
		if (n >= 64) {
			for_mt_chunk(0, n, [](const int i) {
				const CUnit* unit = sPieceTreeUnits[i];
				if (!unit->collisionVolume.DefaultToPieceTree())
					return;
				for (const auto& lmp : unit->localModel.pieces) {
					if (lmp.GetDirty() || lmp.GetMatDirty())
						lmp.GetModelSpaceMatrix();
				}
			}, 1, 32);
		} else {
			for (const CUnit* unit : sPieceTreeUnits) {
				if (!unit->collisionVolume.DefaultToPieceTree())
					continue;
				for (const auto& lmp : unit->localModel.pieces) {
					if (lmp.GetDirty() || lmp.GetMatDirty())
						lmp.GetModelSpaceMatrix();
				}
			}
		}
		return;
	}

	for (const CUnit* unit : activeUnits) {
		if unlikely(unit->collisionVolume.DefaultToPieceTree()) {
			for (const auto& lmp : unit->localModel.pieces) {
				if (lmp.GetDirty() || lmp.GetMatDirty())
					lmp.GetModelSpaceMatrix();
			}
		}
	}
}

bool CUnitHandler::HasNeutralUnits() const
{
	return !sNeutralUnitsValid || (sNumNeutralUnits > 0);
}

void CUnitHandler::OnUnitNeutralChanged(bool oldNeutral, bool newNeutral)
{
	if (!sNeutralUnitsValid)
		return;
	if (!oldNeutral && newNeutral)
		++sNumNeutralUnits;
	else if (oldNeutral && !newNeutral)
		--sNumNeutralUnits;
}

