/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include <algorithm>
#include <atomic>
#include <cstdint>

#include "Projectile.h"
#include "ProjectileHandler.h"
#include "ProjectileMemPool.h"
#include "Game/GlobalUnsynced.h"
#include "Game/TraceRay.h"
#include "Map/Ground.h"
#include "Map/ReadMap.h"
#include "Rendering/GlobalRendering.h"
#include "Rendering/GroundFlash.h"
#include "Sim/Features/Feature.h"
#include "Sim/Features/FeatureDef.h"
#include "Sim/Features/FeatureHandler.h"
#include "Sim/Misc/CollisionHandler.h"
#include "Sim/Misc/CollisionVolume.h"
#include "Sim/Misc/GlobalSynced.h"
#include "Sim/Misc/QuadField.h"
#include "Sim/Misc/MtVisitTable.h"
#include "Sim/Misc/TeamHandler.h"
#include "Rendering/Env/NanoParticles/NanoParticleSystem.h"
#include "Rendering/Env/Particles/Classes/NanoProjectile.h"
#include "Sim/Projectiles/WeaponProjectiles/WeaponProjectile.h"
#include "Sim/Units/Unit.h"
#include "Sim/Units/UnitDef.h"
#include "Sim/Units/UnitHandler.h"
#include "Sim/Weapons/WeaponDef.h"
#include "Sim/Weapons/PlasmaRepulser.h"
#include "System/Config/ConfigHandler.h"
#include "System/EventHandler.h"
#include "System/Log/ILog.h"
#include "System/Cpp11Compat.hpp"
#include "System/SpringMath.h"
#include "System/TimeProfiler.h"
#include "System/Threading/ThreadPool.h"

#include "System/Misc/TracyDefs.h"


// reserve 5% of maxNanoParticles for important stuff such as capture and reclaim other teams' units
#define NORMAL_NANO_PRIO 0.95f
#define HIGH_NANO_PRIO 1.0f

// spread of an emission that did not come with a spread radius of its own
static constexpr float NANO_SPRAY_JITTER = 0.15f;
// elmos per frame a legacy nano projectile covers
static constexpr float NANO_PROJECTILE_SPEED = 3.0f;


CONFIG(int, MaxParticles).defaultValue(10000).headlessValue(0).minimumValue(0);
CONFIG(int, MaxNanoParticles).defaultValue(2000).headlessValue(0).minimumValue(0);


CR_BIND(CProjectileHandler, )
CR_REG_METADATA(CProjectileHandler, (
	CR_MEMBER(projectiles),
	CR_MEMBER_UN(flyingPieces),
	CR_MEMBER_UN(groundFlashes),
	CR_MEMBER_UN(resortFlyingPieces),

	CR_MEMBER(maxParticles),
	CR_MEMBER(maxNanoParticles),
	CR_MEMBER(currentNanoParticles),
	CR_MEMBER_UN(frameCurrentParticles),
	CR_MEMBER_UN(frameProjectileCounts)
))



// note: stores all ExpGenSpawnable types, not just projectiles
ProjMemPool projMemPool;

CProjectileHandler projectileHandler;



namespace {
	// Unsynced projectiles (particles) almost always have checkCol == false.
	// Tracking whether any active or newly added unsynced projectile has checkCol == true
	// avoids scanning tens of thousands of non-colliding particles every frame.
	static std::atomic<bool> sHasUnsyncedCheckCol{false};
	static std::vector<CProjectile*> sUnsyncedNewSinceUpdate;

	static bool AnyUnsyncedCheckCol()
	{
		if (sHasUnsyncedCheckCol.load(std::memory_order_relaxed))
			return true;

		for (const CProjectile* p : sUnsyncedNewSinceUpdate) {
			if unlikely(!p->deleteMe && p->checkCol) {
				sHasUnsyncedCheckCol.store(true, std::memory_order_relaxed);
				sUnsyncedNewSinceUpdate.clear();
				return true;
			}
		}

		sUnsyncedNewSinceUpdate.clear();
		return false;
	}

	static int sUnsyncedParticleCount = 0;
	static int sFlyingPieceDrawCalls = 0;
	static bool sUnsyncedNeedsFullActionScan = false;
	static std::array<std::vector<CProjectile*>, ThreadPool::MAX_THREADS> sUnsyncedPendingDeletes;

	struct SyncedColCandidate {
		enum Type : uint8_t {
			NONE = 0,
			UNIT = 1,
			FEATURE = 2,
			FALLBACK = 3,
		};

		Type type = NONE;
		short hitObjHeading = 0;
		CUnit* unit = nullptr;
		CFeature* feature = nullptr;
		float3 ppos0;
		float3 pspeed;
		float3 hitObjPos;
		CollisionQuery cq;
	};
}

void CProjectileHandler::Init()
{
	RECOIL_DETAILED_TRACY_ZONE;
	sHasUnsyncedCheckCol.store(false, std::memory_order_relaxed);
	sUnsyncedNewSinceUpdate.clear();
	sUnsyncedParticleCount = 0;
	sFlyingPieceDrawCalls = 0;
	sUnsyncedNeedsFullActionScan = false;
	for (auto& vec : sUnsyncedPendingDeletes)
		vec.clear();
	currentNanoParticles = 0;
	frameCurrentParticles = 0;
	frameProjectileCounts[false] = 0;
	frameProjectileCounts[ true] = 0;

	resortFlyingPieces.fill(false);

	maxParticles     = configHandler->GetInt("MaxParticles");
	maxNanoParticles = configHandler->GetInt("MaxNanoParticles");

	projMemPool.clear();
	projMemPool.reserve(1024);

	for (int modelType = 0; modelType < MODELTYPE_CNT; ++modelType) {
		flyingPieces[modelType].clear();
		flyingPieces[modelType].reserve(1000);
	}

	projectiles[true ].SeedFreeKeys(0, 1 << 14, true); //seed only synced free ids.
	projectiles[false].reserve(static_cast<size_t>(maxParticles) * 2);

	CExpGenSpawnable::InitSpawnables();

	// register ConfigNotify()
	configHandler->NotifyOnChange(this, {"MaxParticles", "MaxNanoParticles"});
}

void CProjectileHandler::Kill()
{
	RECOIL_DETAILED_TRACY_ZONE;
	configHandler->RemoveObserver(this);

	{
		// synced first, to avoid callback crashes
		for (CProjectile* p: projectiles[true])
			projMemPool.free(p);

		projectiles[true].clear();
	}

	{
		for (CProjectile* p: projectiles[false])
			projMemPool.free(p);

		projectiles[false].clear();
	}

	{
		for (CGroundFlash* gf: groundFlashes)
			projMemPool.free(gf);

		groundFlashes.clear();
	}

	{
		for (auto& fpc: flyingPieces) {
			fpc.clear();
		}
	}

	CCollisionHandler::PrintStats();

	sHasUnsyncedCheckCol.store(false, std::memory_order_relaxed);
	sUnsyncedNewSinceUpdate.clear();
	sUnsyncedParticleCount = 0;
	sFlyingPieceDrawCalls = 0;
	sUnsyncedNeedsFullActionScan = false;
	for (auto& vec : sUnsyncedPendingDeletes)
		vec.clear();
}


void CProjectileHandler::ConfigNotify(const std::string& key, const std::string& value)
{
	RECOIL_DETAILED_TRACY_ZONE;
	maxParticles     = configHandler->GetInt("MaxParticles");
	maxNanoParticles = configHandler->GetInt("MaxNanoParticles");

	projectiles[false].reserve(static_cast<size_t>(maxParticles) * 2);
}


static void MAPPOS_SANITY_CHECK(const float3 v)
{
	RECOIL_DETAILED_TRACY_ZONE;
	v.AssertNaNs();
	assert(v.x >= -(float3::maxxpos * 16.0f));
	assert(v.x <=  (float3::maxxpos * 16.0f));
	assert(v.z >= -(float3::maxzpos * 16.0f));
	assert(v.z <=  (float3::maxzpos * 16.0f));
	assert(v.y >= -MAX_PROJECTILE_HEIGHT);
	assert(v.y <=  MAX_PROJECTILE_HEIGHT);
}

template<bool synced>
void CProjectileHandler::UpdateProjectilesImpl()
{
	SCOPED_TIMER("Sim::Projectiles::Update");

	auto& pc = projectiles[synced];
	// WARNING:
	//   we can't use iterators here because ProjectileCreated
	//   and ProjectileDestroyed events may add new projectiles
	//   to the container!
	if constexpr (!synced) {
		SCOPED_TIMER("Sim::Projectiles::Upd::UnsyncAct");
		const int numThreads = ThreadPool::GetNumThreads();
		if unlikely(sUnsyncedNeedsFullActionScan) {
			sUnsyncedNeedsFullActionScan = false;
			for (int t = 0; t < numThreads; ++t)
				sUnsyncedPendingDeletes[t].clear();

			if (pc.size() >= 256) {
				static std::array<std::vector<CProjectile*>, ThreadPool::MAX_THREADS> threadActionProjs;
				for (int t = 0; t < numThreads; ++t)
					threadActionProjs[t].clear();

				for_mt_chunk(0, pc.size(), [&pc](const int i) {
					CProjectile* p = pc[i];
					assert(p != nullptr);
					assert(!p->synced);
					if unlikely(p->createMe || p->deleteMe)
						threadActionProjs[ThreadPool::GetThreadNum()].push_back(p);
				}, 1, 128);

				for (int t = 0; t < numThreads; ++t) {
					for (CProjectile* p : threadActionProjs[t]) {
						if (p->createMe)
							CreateProjectile(p);
						if (p->deleteMe)
							DestroyProjectile(p);
					}
				}
			} else {
				for (size_t i = 0; i < pc.size(); /*no-op*/) {
					CProjectile* p = pc[i];
					assert(p != nullptr);
					assert(!p->synced);
					if (p->createMe)
						CreateProjectile(p);
					if (p->deleteMe) {
						DestroyProjectile(p);
						continue;
					}
					++i;
				}
			}
		} else {
			for (int t = 0; t < numThreads; ++t) {
				for (CProjectile* p : sUnsyncedPendingDeletes[t]) {
					if (p->createMe)
						CreateProjectile(p);
					if (p->deleteMe)
						DestroyProjectile(p);
				}
				sUnsyncedPendingDeletes[t].clear();
			}
		}
	} else {
		SCOPED_TIMER("Sim::Projectiles::Upd::SyncAct");
		for (size_t i = 0; i < pc.size(); /*no-op*/) {
			CProjectile* p = pc[i];

			assert(p != nullptr);
			assert(p->synced == synced);
#ifdef USING_CREG
			assert(p->synced == !!(p->GetClass()->flags & creg::CF_Synced));
#endif

			// (delayed) creation for projectiles added after CheckCollisions()
			if (p->createMe)
				CreateProjectile(p);

			// deletion (FIXME: move outside of loop)
			if (p->deleteMe) {
				DestroyProjectile(p);
				continue;
			}

			// neither
			++i;
		}
	}

	// WARNING: same as above but for p->Update()
	if constexpr (synced) {

		SCOPED_TIMER("Sim::Projectiles::UpdateSyncedST");
		for (size_t i = 0; i < pc.size(); ++i) {
			CProjectile* p = pc[i];
			assert(p != nullptr);

			MAPPOS_SANITY_CHECK(p->pos);
			p->PreUpdate();
			p->Update();
			quadField.MovedProjectile(p);

			MAPPOS_SANITY_CHECK(p->pos);
		}
	}
	else {
		SCOPED_TIMER("Sim::Projectiles::UpdateUnsyncedMT");
		sUnsyncedNewSinceUpdate.clear();
		sHasUnsyncedCheckCol.store(false, std::memory_order_relaxed);

		if (pc.empty()) {
			sUnsyncedParticleCount = 0;
			return;
		}

		if (pc.size() < 256u) {
			bool hasCheckCol = false;
			int totalParticles = 0;
			auto& delVec = sUnsyncedPendingDeletes[0];
			for (size_t i = 0, n = pc.size(); i < n; ++i) {
				CProjectile* p = pc[i];
				assert(p != nullptr);
				MAPPOS_SANITY_CHECK(p->pos);
				p->PreUpdate();
				p->Update();
				if unlikely(p->checkCol)
					hasCheckCol = true;
				if unlikely(p->deleteMe)
					delVec.push_back(p);
				totalParticles += p->GetProjectilesCount();
				MAPPOS_SANITY_CHECK(p->pos);
			}
			if (hasCheckCol)
				sHasUnsyncedCheckCol.store(true, std::memory_order_relaxed);
			sUnsyncedParticleCount = totalParticles;
			return;
		}

		struct alignas(64) PaddedInt { int value = 0; };
		std::array<PaddedInt, ThreadPool::MAX_THREADS> threadParticleCounts{};

		for_mt_chunk(0, pc.size(), [&pc, &threadParticleCounts](int i) {
			CProjectile* p = pc[i];
			assert(p != nullptr);

			MAPPOS_SANITY_CHECK(p->pos);
			p->PreUpdate();
			p->Update();
			if unlikely(p->checkCol)
				sHasUnsyncedCheckCol.store(true, std::memory_order_relaxed);
			if unlikely(p->deleteMe)
				sUnsyncedPendingDeletes[ThreadPool::GetThreadNum()].push_back(p);
			threadParticleCounts[ThreadPool::GetThreadNum()].value += p->GetProjectilesCount();
			MAPPOS_SANITY_CHECK(p->pos);
		}, 1, 128);

		int totalUnsyncedParticles = 0;
		const int numThreads = ThreadPool::GetNumThreads();
		for (int t = 0; t < numThreads; ++t)
			totalUnsyncedParticles += threadParticleCounts[t].value;
		sUnsyncedParticleCount = totalUnsyncedParticles;
	}
}


template<class T>
static void UPDATE_PTR_CONTAINER(T& cont) {
	if (cont.empty())
		return;

#ifndef NDEBUG
	const size_t origSize = cont.size();
#endif
	size_t size = cont.size();

	for (size_t i = 0; i < size; /*no-op*/) {
		CGroundFlash*& gf = cont[i];

		if (!gf->Update()) {
			projMemPool.free(gf);
			gf = cont[size -= 1];
			continue;
		}

		++i;
	}

	// WARNING:
	//   check if the vector was enlarged while iterating, in
	//   which case we will have missed updating newest items
	assert(cont.size() == origSize);

	cont.erase(cont.begin() + size, cont.end());
}

template<class T>
static void UPDATE_REF_CONTAINER(T& cont) {
	if (cont.empty())
		return;

#ifndef NDEBUG
	const size_t origSize = cont.size();
#endif
	size_t size = cont.size();

	for (size_t i = 0; i < size; /*no-op*/) {
		auto& p = cont[i];

		if (!p.Update()) {
			p = std::move(cont[size -= 1]);
			continue;
		}

		++i;
	}

	// WARNING: see UPDATE_PTR_CONTAINER
	assert(cont.size() == origSize);

	cont.erase(cont.begin() + size, cont.end());
}



void CProjectileHandler::CreateProjectile(CProjectile* p)
{
	RECOIL_DETAILED_TRACY_ZONE;
	p->createMe = false;

	if (p->synced || PH_UNSYNCED_PROJECTILE_EVENTS == 1)
		eventHandler.ProjectileCreated(p, p->GetAllyteamID());

	eventHandler.RenderProjectileCreated(p);
}

void CProjectileHandler::DestroyProjectile(CProjectile* p)
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(!p->createMe);

	eventHandler.RenderProjectileDestroyed(p);

	if (p->synced) {
		//modelUniformsStorage.DelObject(p);

		eventHandler.ProjectileDestroyed(p, p->GetAllyteamID());

		projectiles[true].Del(p->id);

		ASSERT_SYNCED(p->pos);
		ASSERT_SYNCED(p->id);
	} else {
	#if (PH_UNSYNCED_PROJECTILE_EVENTS == 1)
		eventHandler.ProjectileDestroyed(p, p->GetAllyteamID());
	#endif
		projectiles[false].Del(p->id);
	}

	projMemPool.free(p);
}

uint32_t CProjectileHandler::UnsyncedRandInt(uint32_t N) { return guRNG.NextInt(N); }
uint32_t CProjectileHandler::SyncedRandInt  (uint32_t N) { return gsRNG.NextInt(N); }

void CProjectileHandler::Update()
{
	{
		SCOPED_TIMER("Sim::Projectiles");

		// check if any projectiles have collided since the previous update
		CheckCollisions();
		UpdateProjectiles();

		UPDATE_PTR_CONTAINER(groundFlashes);

		// flying pieces; sort these every now and then
		int flyingDrawCalls = 0;
		for (int modelType = 0; modelType < MODELTYPE_CNT; ++modelType) {
			auto& fpc = flyingPieces[modelType];

			UPDATE_REF_CONTAINER(fpc);

			if (resortFlyingPieces[modelType]) {
				std::stable_sort(fpc.begin(), fpc.end());
			}

			for (const auto& fp : fpc) {
				flyingDrawCalls += static_cast<int>(fp.GetDrawCallCount());
			}
		}
		sFlyingPieceDrawCalls = flyingDrawCalls;
	}

	// precache part of particles count calculation that else becomes very heavy
	{
		ZoneScopedNC("ProjectileHandler::CountParticles", tracy::Color::Goldenrod);
		frameCurrentParticles = sUnsyncedParticleCount;

		for (const CProjectile* p : projectiles[true]) {
			frameCurrentParticles += p->GetProjectilesCount();
		}

		frameProjectileCounts[true] = projectiles[true].size();
		frameProjectileCounts[false] = projectiles[false].size();
	}
}

void CProjectileHandler::AddProjectile(CProjectile* p)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// already initialized?
	assert(p->id < 0);
	assert(p->createMe);

	if (p->synced)
		p->id = static_cast<int>(projectiles[true ].Add(p, rngFuncs[true]));
	else {
		p->id = static_cast<int>(projectiles[false].Add(p)); //don't bother with shuffling unsynced ids 
		sUnsyncedNewSinceUpdate.push_back(p);
		if unlikely(p->deleteMe)
			sUnsyncedNeedsFullActionScan = true;
	}

	if (p->synced) {
		ASSERT_SYNCED(freeIDs.size());
		ASSERT_SYNCED(p->id);
	}

	CreateProjectile(p);
}

void CProjectileHandler::NotifyUnsyncedDelete()
{
	sUnsyncedNeedsFullActionScan = true;
}




static bool CheckProjectileCollisionFlags(const CProjectile* p, const CUnit* u)
{
	RECOIL_DETAILED_TRACY_ZONE;
	const unsigned int collFlags = p->GetCollisionFlags() * p->weapon;

	// only weapon-projectiles can have non-zero flags
	if (collFlags == 0)
		return true;

	// disregard everything else when this bit is set
	// (ground and feature flags are tested elsewhere)
	if ((collFlags & Collision::NONONTARGETS) != 0)
		return (static_cast<const CWeaponProjectile*>(p)->GetTargetObject() == u);

	if ((collFlags & Collision::NOCLOAKED) != 0 && u->IsCloaked())
		return false;
	if ((collFlags & Collision::NONEUTRALS) != 0 && u->IsNeutral())
		return false;

	if ((collFlags & Collision::NOFIREBASES) != 0) {
		const CUnit* owner = p->owner();
		const CUnit* trans = (owner != nullptr)? owner->GetTransporter(): nullptr;

		// check if the unit being collided with is occupied by p's owner
		if (u == trans && trans->unitDef->isFirePlatform)
			return false;
	}

	if (teamHandler.IsValidAllyTeam(p->GetAllyteamID())) {
		const bool noFriendsBit = ((collFlags & Collision::NOFRIENDLIES) != 0);
		const bool noEnemiesBit = ((collFlags & Collision::NOENEMIES   ) != 0);
		const bool friendlyFire = teamHandler.AlliedAllyTeams(p->GetAllyteamID(), u->allyteam);

		if (noFriendsBit && friendlyFire)
			return false;
		if (noEnemiesBit && !friendlyFire)
			return false;
	}

	return true;
}


void CProjectileHandler::CheckUnitCollisions(
	CProjectile* p,
	std::vector<CUnit*>& tempUnits,
	const float3 ppos0,
	const float3 ppos1
) {
	RECOIL_DETAILED_TRACY_ZONE;
	if (!p->checkCol)
		return;

	CollisionQuery cq;

	for (CUnit* unit: tempUnits) {
		assert(unit != nullptr);

		// if this unit fired this projectile, always ignore
		if (unit == p->owner())
			continue;
		if (!unit->HasCollidableStateBit(CSolidObject::CSTATE_BIT_PROJECTILES))
			continue;

		if (!CheckProjectileCollisionFlags(p, unit))
			continue;

		if (CCollisionHandler::DetectHit(unit, unit->GetTransformMatrix(true), ppos0, ppos1, &cq)) {
			if (cq.GetHitPiece() != nullptr)
				unit->SetLastHitPiece(cq.GetHitPiece(), gs->frameNum, p->synced);

			if (!cq.InsideHit()) {
				p->SetPosition(cq.GetHitPos());
				p->Collision(unit);
				p->SetPosition(ppos0);
			} else {
				p->Collision(unit);
			}

			break;
		}
	}
}

void CProjectileHandler::CheckFeatureCollisions(
	CProjectile* p,
	std::vector<CFeature*>& tempFeatures,
	const float3 ppos0,
	const float3 ppos1
) {
	RECOIL_DETAILED_TRACY_ZONE;
	// already collided with unit?
	if (!p->checkCol)
		return;

	if ((p->GetCollisionFlags() & Collision::NOFEATURES) != 0)
		return;

	CollisionQuery cq;

	for (CFeature* feature: tempFeatures) {
		assert(feature != nullptr);

		if (!feature->HasCollidableStateBit(CSolidObject::CSTATE_BIT_PROJECTILES))
			continue;

		if (CCollisionHandler::DetectHit(feature, feature->GetTransformMatrix(true), ppos0, ppos1, &cq)) {
			if (cq.GetHitPiece() != nullptr)
				feature->SetLastHitPiece(cq.GetHitPiece(), gs->frameNum, p->synced);

			if (!cq.InsideHit()) {
				p->SetPosition(cq.GetHitPos());
				p->Collision(feature);
				p->SetPosition(ppos0);
			} else {
				p->Collision(feature);
			}

			break;
		}
	}
}


void CProjectileHandler::CheckShieldCollisions(
	CProjectile* p,
	std::vector<CPlasmaRepulser*>& tempRepulsers,
	const float3 ppos0,
	const float3 ppos1
) {
	RECOIL_DETAILED_TRACY_ZONE;
	if (!p->checkCol)
		return;
	// skip unsynced and non-weapon projectiles
	if (!p->weapon)
		return;

	CWeaponProjectile* wpro = static_cast<CWeaponProjectile*>(p);
	const WeaponDef* wdef = wpro->GetWeaponDef();

	const unsigned int interceptType = wdef->interceptedByShieldType;
	const unsigned int projAllyTeam = p->GetAllyteamID();

	// bail early
	if (interceptType == 0)
		return;

	CollisionQuery cq;

	for (CPlasmaRepulser* repulser: tempRepulsers) {
		assert(repulser != nullptr);

		if (!repulser->CanIntercept(interceptType, projAllyTeam))
			continue;

		// we sometimes get false inside hits due to the movement of the shield
		// a very hacky solution is to nudge the start of the intersecting ray
		// back (proportional to how far the shield moved last frame) so as to
		// increase its length.
		// it's not 100% accurate so there's a bit of a FIXME here to do a real
		// solution (keep track in the projectile which shields it's in)
		const float3 rpvec  = ppos0 - ppos1;
		const float3 rppos0 = ppos0 + rpvec * repulser->GetDeltaDist();
		const float3 cvpos  = repulser->weaponMuzzlePos - repulser->owner->relMidPos;

		// shield volumes are always spherical, transform directly
		// (CollisionHandler will cancel out the relmidpos offset)
		if (!CCollisionHandler::DetectHit(repulser->owner, &repulser->collisionVolume, CMatrix44f{cvpos}, rppos0, ppos1, &cq))
			continue;

		if (cq.InsideHit() && repulser->IgnoreInteriorHit(wpro))
			continue;

		if (repulser->IncomingProjectile(wpro, cq.GetHitPos()))
			return;
	}
}

static SyncedColCandidate FindSyncedCollisionCandidateMT(int threadNum, CProjectile* p)
{
	SyncedColCandidate cand;
	const float3 ppos0 = p->pos;
	const float3 ppos1 = p->pos + p->speed;
	const float radius = p->speed.w + p->radius;
	cand.ppos0 = ppos0;
	cand.pspeed = p->speed;

	QuadFieldQuery qfQuery;
	qfQuery.threadOwner = threadNum;
	quadField.GetQuads(qfQuery, ppos0, radius);

	const bool singleQuad = (qfQuery.quads->size() == 1);
	static MtVisitTable phUnitVisits;
	static MtVisitTable phFeatVisits;
	const uint32_t unitEpoch = singleQuad ? 0u : phUnitVisits[threadNum].Begin();
	const uint32_t featEpoch = singleQuad ? 0u : phFeatVisits[threadNum].Begin();

	if (p->weapon) {
		CWeaponProjectile* wpro = static_cast<CWeaponProjectile*>(p);
		const unsigned int interceptType = wpro->GetWeaponDef()->interceptedByShieldType;

		if (interceptType != 0) {
			const unsigned int projAllyTeam = p->GetAllyteamID();
			CollisionQuery cq;

			for (const int qi: *qfQuery.quads) {
				for (CPlasmaRepulser* r: quadField.GetQuad(qi).repulsers) {
					const float totRad = radius + r->collisionVolume.GetBoundingRadius();
					if (ppos0.SqDistance(r->weaponMuzzlePos) >= (totRad * totRad))
						continue;
					if (!r->CanIntercept(interceptType, projAllyTeam))
						continue;

					const float3 rpvec  = ppos0 - ppos1;
					const float3 rppos0 = ppos0 + rpvec * r->GetDeltaDist();
					const float3 cvpos  = r->weaponMuzzlePos - r->owner->relMidPos;

					if (!CCollisionHandler::DetectHit(r->owner, &r->collisionVolume, CMatrix44f{cvpos}, rppos0, ppos1, &cq))
						continue;
					if (cq.InsideHit() && r->IgnoreInteriorHit(wpro))
						continue;

					cand.type = SyncedColCandidate::FALLBACK;
					return cand;
				}
			}
		}
	}

	const CUnit* owner = p->owner();

	for (const int qi: *qfQuery.quads) {
		for (CUnit* u: quadField.GetQuad(qi).units) {
			if (!singleQuad && !phUnitVisits[threadNum].TryVisit(u->id, unitEpoch))
				continue;

			const auto* colvol = &u->collisionVolume;
			const float totRad = radius + colvol->GetBoundingRadius();
			if (ppos0.SqDistance(colvol->GetWorldSpacePos(u)) >= (totRad * totRad))
				continue;
			if (u == owner)
				continue;
			if (!u->HasCollidableStateBit(CSolidObject::CSTATE_BIT_PROJECTILES))
				continue;
			if (!CheckProjectileCollisionFlags(p, u))
				continue;

			if (CCollisionHandler::DetectHit(u, u->GetTransformMatrix(true), ppos0, ppos1, &cand.cq)) {
				cand.type = SyncedColCandidate::UNIT;
				cand.unit = u;
				cand.hitObjPos = u->pos;
				cand.hitObjHeading = u->heading;
				return cand;
			}
		}
	}

	if ((p->GetCollisionFlags() & Collision::NOFEATURES) == 0) {
		for (const int qi: *qfQuery.quads) {
			for (CFeature* f: quadField.GetQuad(qi).features) {
				if (!singleQuad && !phFeatVisits[threadNum].TryVisit(f->id, featEpoch))
					continue;

				const auto* colvol = &f->collisionVolume;
				const float totRad = radius + colvol->GetBoundingRadius();
				if (ppos0.SqDistance(colvol->GetWorldSpacePos(f)) >= (totRad * totRad))
					continue;
				if (!f->HasCollidableStateBit(CSolidObject::CSTATE_BIT_PROJECTILES))
					continue;

				if (CCollisionHandler::DetectHit(f, f->GetTransformMatrix(true), ppos0, ppos1, &cand.cq)) {
					cand.type = SyncedColCandidate::FEATURE;
					cand.feature = f;
					cand.hitObjPos = f->pos;
					cand.hitObjHeading = f->heading;
					return cand;
				}
			}
		}
	}

	return cand;
}

void CProjectileHandler::CheckUnitFeatureCollisions(bool synced)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!synced) {
		if (!AnyUnsyncedCheckCol())
			return;
		sUnsyncedNeedsFullActionScan = true;
	}

	static std::vector<CUnit*> tempUnits;
	static std::vector<CFeature*> tempFeatures;
	static std::vector<CPlasmaRepulser*> tempRepulsers;

	auto& pc = projectiles[synced];

	if (synced && pc.size() >= 64) {
		const size_t initialSize = pc.size();

		unitHandler.FlushPieceTreeTransforms();
		featureHandler.FlushPieceTreeTransforms();

		static std::vector<SyncedColCandidate> candidates;
		candidates.resize(initialSize);

		for_mt_chunk(0, initialSize, [&pc](const int i) {
			CProjectile* p = pc[i];
			if (!p->checkCol || p->deleteMe) {
				candidates[i].type = SyncedColCandidate::NONE;
				return;
			}

			candidates[i] = FindSyncedCollisionCandidateMT(ThreadPool::GetThreadNum(), p);
		}, 1, 16);

		quadField.BeginColMutationTracking();

		for (size_t i = 0; i < initialSize; ++i) {
			CProjectile* p = pc[i];
			if (!p->checkCol || p->deleteMe)
				continue;

			const float searchRadius = p->speed.w + p->radius;
			const auto& cand = candidates[i];
			const bool mutatedNear = quadField.HasMutatedColObjNear(p->pos, searchRadius);

			if (!mutatedNear && p->pos == cand.ppos0 && p->speed == cand.pspeed) {
				if (cand.type == SyncedColCandidate::NONE)
					continue;

				if (cand.type == SyncedColCandidate::UNIT) {
					CUnit* unit = cand.unit;
					if (!unit->isDead
						&& !unit->quads.empty()
						&& unit->pos == cand.hitObjPos
						&& unit->heading == cand.hitObjHeading
						&& unit->HasCollidableStateBit(CSolidObject::CSTATE_BIT_PROJECTILES)
						&& CheckProjectileCollisionFlags(p, unit))
					{
						const float3 ppos0 = p->pos;
						if (cand.cq.GetHitPiece() != nullptr)
							unit->SetLastHitPiece(cand.cq.GetHitPiece(), gs->frameNum, true);

						if (!cand.cq.InsideHit()) {
							p->SetPosition(cand.cq.GetHitPos());
							p->Collision(unit);
							p->SetPosition(ppos0);
						} else {
							p->Collision(unit);
						}

						if (!p->checkCol || p->deleteMe)
							continue;

						const float3 ppos1 = p->pos + p->speed;
						quadField.GetUnitsAndFeaturesColVol(ppos0, searchRadius, tempUnits, tempFeatures, nullptr);
						tempUnits.clear();
						CheckFeatureCollisions(p, tempFeatures, ppos0, ppos1);
						tempFeatures.clear();
						continue;
					}
				} else if (cand.type == SyncedColCandidate::FEATURE) {
					CFeature* feature = cand.feature;
					if (!feature->deleteMe
						&& feature->pos == cand.hitObjPos
						&& feature->heading == cand.hitObjHeading
						&& feature->HasCollidableStateBit(CSolidObject::CSTATE_BIT_PROJECTILES))
					{
						const float3 ppos0 = p->pos;
						if (cand.cq.GetHitPiece() != nullptr)
							feature->SetLastHitPiece(cand.cq.GetHitPiece(), gs->frameNum, true);

						if (!cand.cq.InsideHit()) {
							p->SetPosition(cand.cq.GetHitPos());
							p->Collision(feature);
							p->SetPosition(ppos0);
						} else {
							p->Collision(feature);
						}
						continue;
					}
				}
			}

			const float3 ppos0 = p->pos;
			const float3 ppos1 = p->pos + p->speed;

			quadField.GetUnitsAndFeaturesColVol(ppos0, searchRadius, tempUnits, tempFeatures, &tempRepulsers);

			CheckShieldCollisions (p, tempRepulsers, ppos0, ppos1); tempRepulsers.clear();
			CheckUnitCollisions   (p, tempUnits    , ppos0, ppos1); tempUnits.clear();
			CheckFeatureCollisions(p, tempFeatures , ppos0, ppos1); tempFeatures.clear();
		}

		quadField.EndColMutationTracking();

		for (size_t i = initialSize; i < pc.size(); ++i) {
			CProjectile* p = pc[i];
			if (!p->checkCol || p->deleteMe)
				continue;

			const float3 ppos0 = p->pos;
			const float3 ppos1 = p->pos + p->speed;

			quadField.GetUnitsAndFeaturesColVol(ppos0, p->speed.w + p->radius, tempUnits, tempFeatures, &tempRepulsers);

			CheckShieldCollisions (p, tempRepulsers, ppos0, ppos1); tempRepulsers.clear();
			CheckUnitCollisions   (p, tempUnits    , ppos0, ppos1); tempUnits.clear();
			CheckFeatureCollisions(p, tempFeatures , ppos0, ppos1); tempFeatures.clear();
		}
		return;
	}

	if (!synced && pc.size() >= 256) {
		const size_t initialSize = pc.size();
		static std::array<std::vector<size_t>, ThreadPool::MAX_THREADS> threadCandidates;
		const int numThreads = ThreadPool::GetNumThreads();
		for (int t = 0; t < numThreads; ++t) {
			threadCandidates[t].clear();
		}

		for_mt_chunk(0, initialSize, [&pc](const int i) {
			CProjectile* p = pc[i];
			if (!p->checkCol || p->deleteMe)
				return;

			const int threadNum = ThreadPool::GetThreadNum();
			if (p->weapon || quadField.HasUnitsOrFeaturesInColVolMT(threadNum, p->pos, p->speed.w + p->radius)) {
				threadCandidates[threadNum].push_back(static_cast<size_t>(i));
			}
		}, 1, 128);

		static std::vector<size_t> candidates;
		candidates.clear();
		for (int t = 0; t < numThreads; ++t) {
			candidates.insert(candidates.end(), threadCandidates[t].begin(), threadCandidates[t].end());
		}
		std::sort(candidates.begin(), candidates.end());

		for (const size_t i : candidates) {
			CProjectile* p = pc[i];
			if (!p->checkCol || p->deleteMe)
				continue;

			const float3 ppos0 = p->pos;
			const float3 ppos1 = p->pos + p->speed;

			quadField.GetUnitsAndFeaturesColVol(p->pos, p->speed.w + p->radius, tempUnits, tempFeatures, &tempRepulsers);

			CheckShieldCollisions (p, tempRepulsers, ppos0, ppos1); tempRepulsers.clear();
			CheckUnitCollisions   (p, tempUnits    , ppos0, ppos1); tempUnits.clear();
			CheckFeatureCollisions(p, tempFeatures , ppos0, ppos1); tempFeatures.clear();
		}

		for (size_t i = initialSize; i < pc.size(); ++i) {
			CProjectile* p = pc[i];
			if (!p->checkCol || p->deleteMe)
				continue;

			const float3 ppos0 = p->pos;
			const float3 ppos1 = p->pos + p->speed;

			quadField.GetUnitsAndFeaturesColVol(p->pos, p->speed.w + p->radius, tempUnits, tempFeatures, &tempRepulsers);

			CheckShieldCollisions (p, tempRepulsers, ppos0, ppos1); tempRepulsers.clear();
			CheckUnitCollisions   (p, tempUnits    , ppos0, ppos1); tempUnits.clear();
			CheckFeatureCollisions(p, tempFeatures , ppos0, ppos1); tempFeatures.clear();
		}
		return;
	}

	//can't use iterators here, because instructions inside the loop modify projectiles[synced]
	for (size_t i = 0; i < pc.size(); ++i) {
		CProjectile* p = pc[i];

		if (!p->checkCol) continue;
		if ( p->deleteMe) continue;

		const float3 ppos0 = p->pos;
		const float3 ppos1 = p->pos + p->speed;
		// const float3 ppos1 = p->pos + p->dir * (p->speed.w + p->radius);

		quadField.GetUnitsAndFeaturesColVol(p->pos, p->speed.w + p->radius, tempUnits, tempFeatures, &tempRepulsers);

		CheckShieldCollisions (p, tempRepulsers, ppos0, ppos1); tempRepulsers.clear();
		CheckUnitCollisions   (p, tempUnits    , ppos0, ppos1); tempUnits.clear();
		CheckFeatureCollisions(p, tempFeatures , ppos0, ppos1); tempFeatures.clear();
	}
}

void CProjectileHandler::CheckGroundCollisions(bool synced)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!synced) {
		if (!AnyUnsyncedCheckCol())
			return;
		sUnsyncedNeedsFullActionScan = true;
	}

	auto& pc = projectiles[synced];

	auto resolveGroundCollision = [synced](CProjectile* p) {
		if (!p->checkCol)
			return;
		if (p->GetCollisionFlags() & Collision::NOGROUND)
			return;
		if (p->weapon && static_cast<const CWeaponProjectile*>(p)->HasScheduledBounce())
			return;

		const float& px = p->pos.x;
		const float& py = p->pos.y;
		const float& pz = p->pos.z;

		const float gy = CGround::GetHeightReal(px, pz);

		const bool belowGround = (py < gy);
		const bool insideWater = (py <= CGround::GetWaterLevel(px, pz));

		if (!belowGround && (!insideWater || p->ignoreWater))
			return;

		if likely(belowGround) {
			if likely(p->speed.w > 0 && !p->blockPreciseCol) {
				const auto& prePos = p->preFrameTra.t;
				const auto groundDistance = std::clamp(CGround::LineGroundCol(prePos, p->pos, synced), 0.0f, p->speed.w);
				p->SetPosition(prePos + static_cast<float3>(p->speed) * groundDistance / p->speed.w);
			}
			else {
				p->pos.y = gy;
			}
		}

		p->Collision();
	};

	const size_t mtThreshold = synced ? 128u : 256u;
	if (pc.size() >= mtThreshold) {
		const size_t initialSize = pc.size();
		static std::array<std::vector<size_t>, ThreadPool::MAX_THREADS> threadHits;
		const int numThreads = ThreadPool::GetNumThreads();
		for (int t = 0; t < numThreads; ++t) {
			threadHits[t].clear();
		}

		for_mt_chunk(0, initialSize, [&pc](const int i) {
			CProjectile* p = pc[i];
			if (!p->checkCol)
				return;
			if (p->GetCollisionFlags() & Collision::NOGROUND)
				return;
			if (p->weapon && static_cast<const CWeaponProjectile*>(p)->HasScheduledBounce())
				return;

			const float px = p->pos.x;
			const float py = p->pos.y;
			const float pz = p->pos.z;

			if ((py < CGround::GetHeightReal(px, pz)) || (!p->ignoreWater && (py <= CGround::GetWaterLevel(px, pz)))) {
				threadHits[ThreadPool::GetThreadNum()].push_back(static_cast<size_t>(i));
			}
		}, 1, 128);

		static std::vector<size_t> hits;
		hits.clear();
		for (int t = 0; t < numThreads; ++t) {
			hits.insert(hits.end(), threadHits[t].begin(), threadHits[t].end());
		}
		std::sort(hits.begin(), hits.end());

		const uint64_t startHmEpoch = CReadMap::GetSyncedHeightMapEpoch();
		for (const size_t i : hits) {
			resolveGroundCollision(pc[i]);
			if (synced && CReadMap::GetSyncedHeightMapEpoch() != startHmEpoch) {
				// Heightmap changed (e.g. cratering explosion): finish remaining projectiles linearly
				for (size_t j = i + 1; j < initialSize; ++j) {
					resolveGroundCollision(pc[j]);
				}
				break;
			}
		}
		for (size_t i = initialSize; i < pc.size(); ++i) {
			resolveGroundCollision(pc[i]);
		}
		return;
	}

	//can't use iterators here, because instructions inside the loop modify projectiles[synced]
	for (size_t i = 0; i < pc.size(); ++i) {
		resolveGroundCollision(pc[i]);
	}
}

void CProjectileHandler::CheckCollisions()
{
	SCOPED_TIMER("Sim::Projectiles::Collisions");

	{
		SCOPED_TIMER("Sim::Projectiles::Col::UnitsFeat");
		CheckUnitFeatureCollisions(true ); // changes simulation state
		CheckUnitFeatureCollisions(false); // does not change simulation state
	}

	{
		SCOPED_TIMER("Sim::Projectiles::Col::Ground");
		CheckGroundCollisions(true ); // changes simulation state
		CheckGroundCollisions(false); // does not change simulation state
	}
}



void CProjectileHandler::AddFlyingPiece(
	int modelType,
	const S3DModelPiece* piece,
	const CMatrix44f& m,
	const float3 pos,
	const float3 speed,
	const float2 pieceParams,
	const int2 renderParams
) {
	RECOIL_DETAILED_TRACY_ZONE;
	flyingPieces[modelType].emplace_back(piece, m, pos, speed, pieceParams, renderParams);
	sFlyingPieceDrawCalls += static_cast<int>(flyingPieces[modelType].back().GetDrawCallCount());
	resortFlyingPieces[modelType] = true;
}


void CProjectileHandler::AddNanoParticle(
	const float3 startPos,
	const float3 endPos,
	const UnitDef* unitDef,
	int teamNum,
	bool highPriority
) {
	RECOIL_DETAILED_TRACY_ZONE;
	if (!AllowNanoParticleSpawn(highPriority))
		return;
	if (!unitDef->showNanoSpray)
		return;

	float3 dif = endPos - startPos;
	const float l = fastmath::apxsqrt2(dif.SqLength());

	dif /= l;

	if (NanoParticles::system.Enabled()) {
		NanoParticles::system.SpawnSpray(startPos, dif, l, NANO_SPRAY_JITTER, GetNanoParticleColor(unitDef, teamNum), teamNum, unitDef->buildSpeed, false);
		return;
	}

	dif += (guRNG.NextVector() * NANO_SPRAY_JITTER);

	projMemPool.alloc<CNanoProjectile>(startPos, dif, int(l), GetNanoParticleColor(unitDef, teamNum));
}

bool CProjectileHandler::AllowNanoParticleSpawn(bool highPriority) const
{
	RECOIL_DETAILED_TRACY_ZONE;
	// the standalone effect budgets its own spawns; see NanoParticles::System::AllowSpawn
	if (NanoParticles::system.Enabled())
		return NanoParticles::system.AllowSpawn(highPriority);

	const float priority = mix(NORMAL_NANO_PRIO, HIGH_NANO_PRIO, highPriority);
	const float emitProb = 1.0f - GetNanoParticleSaturation(priority);

	return (emitProb >= guRNG.NextFloat());
}

SColor CProjectileHandler::GetNanoParticleColor(const UnitDef* unitDef, int teamNum)
{
	RECOIL_DETAILED_TRACY_ZONE;
	const     float3 udColor = unitDef->nanoColor;
	constexpr float  udAlpha = 20 / 256.0f; // denom=255 is not constexpr-able

	const     uint8_t* tColor = (teamHandler.Team(teamNum))->color;
	constexpr uint8_t  tAlpha = udAlpha * 256;

	const SColor colors[2] = {
		{udColor.r, udColor.g, udColor.b, udAlpha},
		{tColor[0], tColor[1], tColor[2],  tAlpha},
	};

	return colors[globalRendering->teamNanospray];
}

void CProjectileHandler::AddNanoParticle(
	const float3 startPos,
	const float3 endPos,
	const UnitDef* unitDef,
	int teamNum,
	float radius,
	bool inverse,
	bool highPriority,
	const NanoParticles::SpawnParams& spawnParams
) {
	RECOIL_DETAILED_TRACY_ZONE;
	if (!AllowNanoParticleSpawn(highPriority))
		return;
	if (!unitDef->showNanoSpray)
		return;

	float3 dif = endPos - startPos;
	const float len = fastmath::apxsqrt2(dif.SqLength());
	const float jitterFraction = radius / len;

	dif /= len;

	if (NanoParticles::system.Enabled()) {
		NanoParticles::system.SpawnSpray(startPos, dif, len, jitterFraction, GetNanoParticleColor(unitDef, teamNum), teamNum, unitDef->buildSpeed, inverse, spawnParams);
		return;
	}

	dif += (guRNG.NextVector() * jitterFraction);

	const SColor color = GetNanoParticleColor(unitDef, teamNum);

	if (!inverse) {
		projMemPool.alloc<CNanoProjectile>(startPos, dif * NANO_PROJECTILE_SPEED, int(len / NANO_PROJECTILE_SPEED), color);
	} else {
		projMemPool.alloc<CNanoProjectile>(startPos + dif * len, -dif * NANO_PROJECTILE_SPEED, int(len / NANO_PROJECTILE_SPEED), color);
	}
}

float CProjectileHandler::GetParticleSaturation(bool randomized) const
{
	RECOIL_DETAILED_TRACY_ZONE;
	const int curParticles = GetCurrentParticles();

	// use the random mult to weaken the max limit a little
	// so the chance is better spread when being close to the limit
	// i.e. when there are rockets that spam CEGs this gives smaller CEGs still a chance
	const float total = std::max(1.0f, maxParticles * 1.0f);
	const float fract = curParticles / total;
	const float rmult = randomized ? (1.0f + 0.3f * guRNG.NextFloat()) : 1.0f;

	return (fract * rmult);
}

int CProjectileHandler::GetCurrentParticles() const
{
	RECOIL_DETAILED_TRACY_ZONE;
	// use precached part of particles count calculation that else becomes very heavy
	// example where it matters: (in ZK) /cheat /give 20 armraven -> shoot ground
	for (size_t i = frameProjectileCounts[true], e = projectiles[true].size(); i < e; ++i) {
		frameCurrentParticles += projectiles[true][i]->GetProjectilesCount();
	}
	frameProjectileCounts[true ] = projectiles[true ].size();

	for (size_t i = frameProjectileCounts[false], e = projectiles[false].size(); i < e; ++i) {
		frameCurrentParticles += projectiles[false][i]->GetProjectilesCount();
	}
	frameProjectileCounts[false] = projectiles[false].size();

	int partCount = frameCurrentParticles;
	partCount += sFlyingPieceDrawCalls;
	partCount += groundFlashes.size();
	return partCount;
}

