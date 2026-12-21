/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include <algorithm>
#include <cmath>

#include "QuadField.h"
#include "MtVisitTable.h"
#include "SimSimd.h"
#include "Map/ReadMap.h"
#include "Sim/Misc/CollisionVolume.h"
#include "Sim/Misc/GlobalSynced.h"
#include "Sim/Misc/GlobalConstants.h"
#include "Sim/Misc/TeamHandler.h"
#include "System/ContainerUtil.h"
#include "System/Log/ILog.h"
#include "System/Threading/ThreadPool.h"

#ifndef UNIT_TEST
	#include "Sim/Features/Feature.h"
	#include "Sim/Projectiles/Projectile.h"
	#include "Sim/Units/Unit.h"
	#include "Sim/Weapons/PlasmaRepulser.h"
#endif

#include "System/Misc/TracyDefs.h"

static bool sTrackColMutations = false;
static bool sHasDirtyColQuads = false;
static bool sMutatedColOverflow = false;
static uint32_t sColMutationEpoch = 0;
static std::vector<uint32_t> sDirtyColQuadEpoch;
static constexpr size_t MAX_TRACKED_MUTATED_COL_OBJS = 64;
static std::vector<const CUnit*> sMutatedColUnits;
static std::vector<const CFeature*> sMutatedColFeatures;
static std::vector<const CPlasmaRepulser*> sMutatedColRepulsers;

template<typename T>
static inline void RecordMutatedColObj(std::vector<const T*>& vec, const T* obj)
{
	if likely(!sTrackColMutations || sMutatedColOverflow || obj == nullptr)
		return;
	if (std::find(vec.begin(), vec.end(), obj) != vec.end())
		return;
	if (vec.size() >= MAX_TRACKED_MUTATED_COL_OBJS) {
		sMutatedColOverflow = true;
		return;
	}
	vec.push_back(obj);
}

template<typename T>
static inline void EraseMutatedColObj(std::vector<const T*>& vec, const T* obj)
{
	if likely(!sTrackColMutations || vec.empty())
		return;
	auto it = std::find(vec.begin(), vec.end(), obj);
	if (it != vec.end()) {
		*it = vec.back();
		vec.pop_back();
	}
}

static inline void MarkColMutationQuad(int qi)
{
	if likely(!sTrackColMutations)
		return;

	sHasDirtyColQuads = true;
	sDirtyColQuadEpoch[qi] = sColMutationEpoch;
}

static inline void MarkColMutationQuads(const std::vector<int>& quads)
{
	if likely(!sTrackColMutations)
		return;

	if (quads.empty())
		return;

	sHasDirtyColQuads = true;
	for (const int qi: quads) {
		sDirtyColQuadEpoch[qi] = sColMutationEpoch;
	}
}

CR_BIND(CQuadField, )
CR_REG_METADATA(CQuadField, (
	CR_MEMBER(baseQuads),
	CR_MEMBER(numQuadsX),
	CR_MEMBER(numQuadsZ),
	CR_MEMBER(quadSizeX),
	CR_MEMBER(quadSizeZ),
	CR_MEMBER(invQuadSize),

	CR_IGNORED(allyTeamCellUnits),
	CR_IGNORED(numCellsX),
	CR_IGNORED(numAllyTeams),

	CR_IGNORED(tempUnits),
	CR_IGNORED(tempFeatures),
	CR_IGNORED(tempProjectiles),
	CR_IGNORED(tempSolids),
	CR_IGNORED(tempQuads),

	CR_POSTLOAD(PostLoad)
))

CR_BIND(CQuadField::Quad, )
CR_REG_METADATA_SUB(CQuadField, Quad, (
	CR_MEMBER(units),
	CR_IGNORED(teamUnits),
	CR_MEMBER(features),
	CR_MEMBER(projectiles),
	CR_MEMBER(repulsers),

	CR_POSTLOAD(PostLoad)
))


CQuadField quadField;
//#define DEBUG_QUADFIELD

void CQuadField::Quad::PostLoad()
{
	RECOIL_DETAILED_TRACY_ZONE;
#ifndef UNIT_TEST
	Resize(teamHandler.ActiveAllyTeams());

	for (CUnit* unit: units) {
		spring::VectorInsertUnique(teamUnits[unit->allyteam], unit, false);
	}
#endif
}

void CQuadField::Init(int2 mapDims, int quadSize)
{
	RECOIL_DETAILED_TRACY_ZONE;
	quadSizeX = quadSize;
	quadSizeZ = quadSize;
	numQuadsX = (mapDims.x * SQUARE_SIZE) / quadSize;
	numQuadsZ = (mapDims.y * SQUARE_SIZE) / quadSize;

	assert(numQuadsX >= 1);
	assert(numQuadsZ >= 1);
	assert((mapDims.x * SQUARE_SIZE) % quadSize == 0);
	assert((mapDims.y * SQUARE_SIZE) % quadSize == 0);

	invQuadSize = {1.0f / quadSizeX, 1.0f / quadSizeZ};

	baseQuads.resize(numQuadsX * numQuadsZ);

	size_t threadCount = ThreadPool::GetNumThreads();

	for (size_t i = 0; i < threadCount; ++i) {
		tempQuads[i].ReserveAll(numQuadsX * numQuadsZ);
		tempQuads[i].ReleaseAll();
	}


#ifndef UNIT_TEST
	for (Quad& quad: baseQuads) {
		quad.Resize(teamHandler.ActiveAllyTeams());
	}

	CountTeamUnits();
#endif
}

void CQuadField::Kill()
{
	RECOIL_DETAILED_TRACY_ZONE;
	// reuse quads when reloading
	// baseQuads.clear();
	for (Quad& quad: baseQuads) {
		quad.Clear();
	}

	std::fill(allyTeamCellUnits.begin(), allyTeamCellUnits.end(), 0);

	for (auto cache : tempUnits)
		cache.ReleaseAll();

	for (auto cache : tempFeatures)
		cache.ReleaseAll();

	tempProjectiles.ReleaseAll();

	for (auto cache : tempSolids)
		cache.ReleaseAll();

	for (auto cache : tempQuads)
		cache.ReleaseAll();
}


int2 CQuadField::WorldPosToQuadField(const float3 p) const
{
	return int2(
		std::clamp(int(p.x / quadSizeX), 0, numQuadsX - 1),
		std::clamp(int(p.z / quadSizeZ), 0, numQuadsZ - 1)
	);
}


int CQuadField::WorldPosToQuadFieldIdx(const float3 p) const
{
	RECOIL_DETAILED_TRACY_ZONE;
	return std::clamp(int(p.z / quadSizeZ), 0, numQuadsZ - 1) * numQuadsX + std::clamp(int(p.x / quadSizeX), 0, numQuadsX - 1);
}


#ifndef UNIT_TEST // ClampInBounds() is not linked
void CQuadField::GetQuads(QuadFieldQuery& qfq, float3 pos, float radius)
{
	RECOIL_DETAILED_TRACY_ZONE;
	pos.AssertNaNs();
	pos.ClampInBounds();
	qfq.quads = tempQuads[qfq.threadOwner].ReserveVector();

	const int2 min = WorldPosToQuadField(pos - radius);
	const int2 max = WorldPosToQuadField(pos + radius);

	if (max.y < min.y || max.x < min.x)
		return;

	// qsx and qsz are always equal
	const float maxSqLength = (radius + quadSizeX * 0.72f) * (radius + quadSizeZ * 0.72f);

	for (int z = min.y; z <= max.y; ++z) {
		for (int x = min.x; x <= max.x; ++x) {
			assert(x < numQuadsX);
			assert(z < numQuadsZ);
			const float3 quadPos = float3(x * quadSizeX + quadSizeX * 0.5f, 0, z * quadSizeZ + quadSizeZ * 0.5f);
			if (pos.SqDistance2D(quadPos) < maxSqLength) {
				qfq.quads->push_back(z * numQuadsX + x);
			}
		}
	}

	return;
}


void CQuadField::GetQuadsRectangle(QuadFieldQuery& qfq, const float3& mins, const float3& maxs)
{
	RECOIL_DETAILED_TRACY_ZONE;
	mins.AssertNaNs();
	maxs.AssertNaNs();
	qfq.quads = tempQuads[qfq.threadOwner].ReserveVector();

	const int2 min = WorldPosToQuadField(mins);
	const int2 max = WorldPosToQuadField(maxs);

	if (max.y < min.y || max.x < min.x)
		return;

	for (int z = min.y; z <= max.y; ++z) {
		for (int x = min.x; x <= max.x; ++x) {
			assert(x < numQuadsX);
			assert(z < numQuadsZ);
			qfq.quads->push_back(z * numQuadsX + x);
		}
	}

	return;
}
#endif // UNIT_TEST


/// note: this function got an UnitTest, check the tests/ folder!
void CQuadField::GetQuadsOnRay(QuadFieldQuery& qfq, const float3& start, const float3& dir, float length)
{
	RECOIL_DETAILED_TRACY_ZONE;
	dir.AssertNaNs();
	start.AssertNaNs();

	// callers may pass invalid lengths (see https://github.com/beyond-all-reason/RecoilEngine/issues/3018),
	// which violates the preconditions of std::clamp(t0, 0.0f, length) below and aborts on
	// hardened builds (_GLIBCXX_ASSERTIONS). Clamp to 0 instead, which routes execution
	// into the "special case" below and turns this into a zero-length ray query.
	if (!std::isfinite(length) || length < 0.0f) {
		LOG_L(L_ERROR, "[CQuadField::%s] invalid ray length %f (start=(%g,%g,%g) dir=(%g,%g,%g)), clamping to 0"
			, __func__, length, start.x, start.y, start.z, dir.x, dir.y, dir.z);
		length = 0.0f;
	}

	auto& queryQuads = *(qfq.quads = tempQuads[qfq.threadOwner].ReserveVector());

	const float3 to = start + (dir * length);

	const bool noXdir = (math::floor(start.x * invQuadSize.x) == math::floor(to.x * invQuadSize.x));
	const bool noZdir = (math::floor(start.z * invQuadSize.y) == math::floor(to.z * invQuadSize.y));


	// special case
	if (noXdir && noZdir) {
		queryQuads.push_back(WorldPosToQuadFieldIdx(start));
		assert(static_cast<unsigned>(queryQuads.back()) < baseQuads.size());
		return;
	}

	// prevent div0
	if (noZdir) {
		int startX = std::clamp <int> (start.x * invQuadSize.x, 0, numQuadsX - 1);
		int finalX = std::clamp <int> (   to.x * invQuadSize.x, 0, numQuadsX - 1);

		if (finalX < startX)
			std::swap(startX, finalX);

		assert(finalX < numQuadsX);

		const int row = std::clamp <int> (start.z * invQuadSize.y, 0, numQuadsZ - 1) * numQuadsX;

		for (unsigned x = startX; x <= finalX; x++) {
			queryQuads.push_back(row + x);
			assert(static_cast<unsigned>(queryQuads.back()) < baseQuads.size());
		}

		return;
	}


	// iterate z-range; compute which columns (x) are touched for each row (z)
	float startZuc = start.z * invQuadSize.y;
	float finalZuc =    to.z * invQuadSize.y;

	if (finalZuc < startZuc)
		std::swap(startZuc, finalZuc);

	const int startZ = std::clamp <int> (startZuc, 0, numQuadsZ - 1);
	const int finalZ = std::clamp <int> (finalZuc, 0, numQuadsZ - 1);

	assert(finalZ < quadSizeZ);

	const float invDirZ = 1.0f / dir.z;

	for (int z = startZ; z <= finalZ; z++) {
		float t0 = ((z    ) * quadSizeZ - start.z) * invDirZ;
		float t1 = ((z + 1) * quadSizeZ - start.z) * invDirZ;

		if ((startZuc < 0 && z == 0) || (startZuc >= numQuadsZ && z == finalZ))
			t0 = ((startZuc    ) * quadSizeZ - start.z) * invDirZ;

		if ((finalZuc < 0 && z == 0) || (finalZuc >= numQuadsZ && z == finalZ))
			t1 = ((finalZuc + 1) * quadSizeZ - start.z) * invDirZ;

		t0 = std::clamp(t0, 0.0f, length);
		t1 = std::clamp(t1, 0.0f, length);

		unsigned startX = std::clamp <int> ((dir.x * t0 + start.x) * invQuadSize.x, 0, numQuadsX - 1);
		unsigned finalX = std::clamp <int> ((dir.x * t1 + start.x) * invQuadSize.x, 0, numQuadsX - 1);

		if (finalX < startX)
			std::swap(startX, finalX);

		assert(finalX < numQuadsX);

		const int row = std::clamp(z, 0, numQuadsZ - 1) * numQuadsX;

		for (unsigned x = startX; x <= finalX; x++) {
			queryQuads.push_back(row + x);
			assert(static_cast<unsigned>(queryQuads.back()) < baseQuads.size());
		}
	}
}

#ifndef UNIT_TEST // needs GetQuadsRectangle()
// Test with wide ray that also extends width at the extremes.
void CQuadField::GetQuadsOnWideRay(QuadFieldQuery& qfq, const float3& start, const float3& dir, float length, float width)
{
	RECOIL_DETAILED_TRACY_ZONE;
	dir.AssertNaNs();
	start.AssertNaNs();

	// same rationale as GetQuadsOnRay above (see https://github.com/beyond-all-reason/RecoilEngine/issues/3018)
	if (!std::isfinite(length) || length < 0.0f) {
		LOG_L(L_ERROR, "[CQuadField::%s] invalid ray length %f (start=(%g,%g,%g) dir=(%g,%g,%g)), clamping to 0"
			, __func__, length, start.x, start.y, start.z, dir.x, dir.y, dir.z);
		length = 0.0f;
	}

	const float3 baseTo = start + (dir * length);

	const bool noZdir = (math::floor(start.z * invQuadSize.y) == math::floor(baseTo.z * invQuadSize.y));

	// special case, prevent div0.
	if (noZdir) {
		// Having noZdir will roughly result in a rectangle.
		float startX = start.x;
		float finalX = baseTo.x;
		if (finalX < startX)
			std::swap(startX, finalX);

		float startZ = start.z;
		float finalZ = baseTo.z;
		if (finalZ < startZ)
			std::swap(startZ, finalZ);

		const float3 mins(startX - width, 0, startZ - width);
		const float3 maxs(finalX + width, 0, finalZ + width);

		return GetQuadsRectangle(qfq, mins, maxs);
	}

	auto& queryQuads = *(qfq.quads = tempQuads[qfq.threadOwner].ReserveVector());

	// iterate z-range; compute which columns (x) are touched for each row (z)
	const float3 normDirPlanar = float3(dir.x, 0.0, dir.z).UnsafeNormalize();  // we already checked for unsafe cases before
	const float widthFactor = std::abs(normDirPlanar.z / dir.z) * width;

	// Start and stop a bit further to account for width
	const float3 to = baseTo + dir * widthFactor;
	length = (to - start).Length();

	// taking normDirPlanar.z since we want perpendicular proportion
	const float mapMarginX = std::abs(width * normDirPlanar.z);

	// From here on, basically a copy of the same section of GetQuadsOnRay, just here extending
	// startX and finalX with mapMarginX before converting to quad indexes and pushing each row.

	float startZuc = start.z * invQuadSize.y;
	float finalZuc =    to.z * invQuadSize.y;

	if (finalZuc < startZuc)
		std::swap(startZuc, finalZuc);

	const int startZ = std::clamp <int> (startZuc, 0, numQuadsZ - 1);
	const int finalZ = std::clamp <int> (finalZuc, 0, numQuadsZ - 1);

	assert(finalZ < quadSizeZ);

	const float invDirZ = 1.0f / dir.z;

	for (int z = startZ; z <= finalZ; z++) {
		float t0 = ((z    ) * quadSizeZ - start.z) * invDirZ;
		float t1 = ((z + 1) * quadSizeZ - start.z) * invDirZ;

		if ((startZuc < 0 && z == 0) || (startZuc >= numQuadsZ && z == finalZ))
			t0 = ((startZuc    ) * quadSizeZ - start.z) * invDirZ;

		if ((finalZuc < 0 && z == 0) || (finalZuc >= numQuadsZ && z == finalZ))
			t1 = ((finalZuc + 1) * quadSizeZ - start.z) * invDirZ;

		t0 = std::clamp(t0, 0.0f, length);
		t1 = std::clamp(t1, 0.0f, length);

		float mapStartX = dir.x * t0 + start.x;
		float mapFinalX = dir.x * t1 + start.x;

		if (mapFinalX < mapStartX)
			std::swap(mapStartX, mapFinalX);

		const unsigned startX = std::clamp <int> ((mapStartX - mapMarginX) * invQuadSize.x, 0, numQuadsX - 1);
		const unsigned finalX = std::clamp <int> ((mapFinalX + mapMarginX) * invQuadSize.x, 0, numQuadsX - 1);

		const int row = std::clamp(z, 0, numQuadsZ - 1) * numQuadsX;

		for (unsigned x = startX; x <= finalX; x++) {
			queryQuads.push_back(row + x);
			assert(static_cast<unsigned>(queryQuads.back()) < baseQuads.size());
		}
	}
}
#endif


#ifndef UNIT_TEST
bool CQuadField::InsertUnitIf(CUnit* unit, const float3& wpos)
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(unit != nullptr);

	const int wposQuadIdx = WorldPosToQuadFieldIdx(wpos);
	const int uposQuadIdx = WorldPosToQuadFieldIdx(unit->pos);

	// do nothing if unit already exists in cell containing <wpos>
	if (wposQuadIdx == uposQuadIdx)
		return false;

	// unit might also be overlapping the cell, so test for uniqueness
	if (!spring::VectorInsertUnique(unit->quads, wposQuadIdx, true))
		return false;

	spring::VectorInsertUnique(baseQuads[wposQuadIdx].units, unit, false);
	AddTeamUnit(wposQuadIdx, unit);
	MarkColMutationQuad(wposQuadIdx);
	RecordMutatedColObj(sMutatedColUnits, unit);
	return true;
}

bool CQuadField::RemoveUnitIf(CUnit* unit, const float3& wpos)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (unit == nullptr)
		return false;

	const int wposQuadIdx = WorldPosToQuadFieldIdx(wpos);
	const int uposQuadIdx = WorldPosToQuadFieldIdx(unit->pos);

	// do nothing if unit now exists in cell containing <wpos>
	// (meaning it must have somehow moved since InsertUnitIf)
	if (wposQuadIdx == uposQuadIdx)
		return false;

	QuadFieldQuery qfQuery;
	GetQuads(qfQuery, unit->pos, unit->radius);

	// do nothing if the cells touched by unit now contain <wpos>
	if (std::find(qfQuery.quads->begin(), qfQuery.quads->end(), wposQuadIdx) != qfQuery.quads->end()) {
		assert(std::find(unit->quads.begin(), unit->quads.end(), wposQuadIdx) != unit->quads.end());
		return false;
	}

	if (!spring::VectorErase(unit->quads, wposQuadIdx))
		return false;

	spring::VectorErase(baseQuads[wposQuadIdx].units, unit);
	EraseTeamUnit(wposQuadIdx, unit);
	return true;
}
#endif



#ifndef UNIT_TEST
int CQuadField::CellUnitsIndex(int quadIdx, int allyTeam) const
{
	const int cellX = (quadIdx % numQuadsX) / CELL_QUADS;
	const int cellZ = (quadIdx / numQuadsX) / CELL_QUADS;

	return (cellZ * numCellsX + cellX) * numAllyTeams + allyTeam;
}

void CQuadField::AddTeamUnit(int quadIdx, CUnit* unit)
{
	spring::VectorInsertUnique(baseQuads[quadIdx].teamUnits[unit->allyteam], unit, false);
	allyTeamCellUnits[CellUnitsIndex(quadIdx, unit->allyteam)] += 1;
}

void CQuadField::EraseTeamUnit(int quadIdx, CUnit* unit)
{
	if (spring::VectorErase(baseQuads[quadIdx].teamUnits[unit->allyteam], unit))
		allyTeamCellUnits[CellUnitsIndex(quadIdx, unit->allyteam)] -= 1;
}

void CQuadField::CountTeamUnits()
{
	numCellsX = (numQuadsX + CELL_QUADS - 1) / CELL_QUADS;
	numAllyTeams = teamHandler.ActiveAllyTeams();
	allyTeamCellUnits.assign(numCellsX * ((numQuadsZ + CELL_QUADS - 1) / CELL_QUADS) * numAllyTeams, 0);

	// from Quad::units, which unlike Quad::teamUnits is saved
	for (size_t qi = 0; qi < baseQuads.size(); ++qi) {
		for (const CUnit* unit: baseQuads[qi].units) {
			allyTeamCellUnits[CellUnitsIndex(qi, unit->allyteam)] += 1;
		}
	}
}

void CQuadField::PostLoad()
{
	CountTeamUnits();
}

bool CQuadField::MayHaveEnemyUnits(float3 pos, float radius, int allyTeam) const
{
	RECOIL_DETAILED_TRACY_ZONE;
	// same quad range as GetQuads
	pos.ClampInBounds();

	const int2 min = WorldPosToQuadField(pos - radius);
	const int2 max = WorldPosToQuadField(pos + radius);

	for (int z = min.y / CELL_QUADS; z <= max.y / CELL_QUADS; ++z) {
		for (int x = min.x / CELL_QUADS; x <= max.x / CELL_QUADS; ++x) {
			const int* cellUnits = &allyTeamCellUnits[(z * numCellsX + x) * numAllyTeams];

			for (int t = 0; t < numAllyTeams; ++t) {
				if (cellUnits[t] > 0 && !teamHandler.Ally(allyTeam, t))
					return true;
			}
		}
	}

	return false;
}

void CQuadField::MovedUnit(CUnit* unit)
{
	RECOIL_DETAILED_TRACY_ZONE;
	QuadFieldQuery qfQuery;
	GetQuads(qfQuery, unit->pos, unit->radius);

	MarkColMutationQuads(*qfQuery.quads);
	RecordMutatedColObj(sMutatedColUnits, unit);

	// compare if the quads have changed, if not stop here
	if (qfQuery.quads->size() == unit->quads.size()) {
		if (std::equal(qfQuery.quads->begin(), qfQuery.quads->end(), unit->quads.begin()))
			return;
	}

	MarkColMutationQuads(unit->quads);
	for (const int qi: unit->quads) {
		spring::VectorErase(baseQuads[qi].units, unit);
		EraseTeamUnit(qi, unit);
	}

	for (const int qi: *qfQuery.quads) {
		spring::VectorInsertUnique(baseQuads[qi].units, unit, false);
		AddTeamUnit(qi, unit);
	}

	// copy, moving would take the pooled vector's buffer and make the next query reallocate it
	unit->quads = *qfQuery.quads;
}

void CQuadField::RemoveUnit(CUnit* unit)
{
	RECOIL_DETAILED_TRACY_ZONE;
	MarkColMutationQuads(unit->quads);
	EraseMutatedColObj(sMutatedColUnits, unit);
	for (const int qi: unit->quads) {
		spring::VectorErase(baseQuads[qi].units, unit);
		EraseTeamUnit(qi, unit);
	}

	unit->quads.clear();

	#ifdef DEBUG_QUADFIELD
	for (const Quad& q: baseQuads) {
		for (auto& teamUnits: q.teamUnits) {
			for (CUnit* u: teamUnits) {
				assert(u != unit);
			}
		}
	}
	#endif
}


void CQuadField::MovedRepulser(CPlasmaRepulser* repulser)
{
	RECOIL_DETAILED_TRACY_ZONE;
	QuadFieldQuery qfQuery;
	GetQuads(qfQuery, repulser->weaponMuzzlePos, repulser->GetRadius());

	MarkColMutationQuads(*qfQuery.quads);
	RecordMutatedColObj(sMutatedColRepulsers, repulser);

	const auto& repulserQuads = repulser->GetQuads();

	// compare if the quads have changed, if not stop here
	if (qfQuery.quads->size() == repulserQuads.size()) {
		if (std::equal(qfQuery.quads->begin(), qfQuery.quads->end(), repulserQuads.begin()))
			return;
	}

	MarkColMutationQuads(repulserQuads);
	for (const int qi: repulserQuads) {
		spring::VectorErase(baseQuads[qi].repulsers, repulser);
	}

	for (const int qi: *qfQuery.quads) {
		spring::VectorInsertUnique(baseQuads[qi].repulsers, repulser, false);
	}

	repulser->SetQuads(*qfQuery.quads);
}

void CQuadField::RemoveRepulser(CPlasmaRepulser* repulser)
{
	RECOIL_DETAILED_TRACY_ZONE;
	MarkColMutationQuads(repulser->GetQuads());
	EraseMutatedColObj(sMutatedColRepulsers, repulser);
	for (const int qi: repulser->GetQuads()) {
		spring::VectorErase(baseQuads[qi].repulsers, repulser);
	}

	repulser->ClearQuads();

	#ifdef DEBUG_QUADFIELD
	for (const Quad& q: baseQuads) {
		for (CPlasmaRepulser* r: q.repulsers) {
			assert(r != repulser);
		}
	}
	#endif
}


void CQuadField::MovedFeature(CFeature* feature, const float3& oldPos)
{
	RECOIL_DETAILED_TRACY_ZONE;
	const float radius = feature->radius;

	// Preserve exact swap-erase + push_back ordering of RemoveFeature + AddFeature.
	const auto reinsertInQuad = [this, feature](int qi) {
		auto& fv = baseQuads[qi].features;
		if likely(!fv.empty() && fv.back() == feature)
			return;
		auto it = std::find(fv.begin(), fv.end(), feature);
		if likely(it != fv.end()) {
			std::swap(*it, fv.back());
		} else {
			fv.push_back(feature);
		}
	};

	if likely(radius >= 0.0f) {
		const float3 pos0 = oldPos.cClampInBounds();
		const float3 pos1 = feature->pos.cClampInBounds();
		const int2 min0 = WorldPosToQuadField(pos0 - radius);
		const int2 max0 = WorldPosToQuadField(pos0 + radius);

		if (min0 == max0) {
			const int2 min1 = WorldPosToQuadField(pos1 - radius);
			const int2 max1 = WorldPosToQuadField(pos1 + radius);

			if (min1 == min0 && max1 == max0) {
				const int qi = min0.y * numQuadsX + min0.x;
				reinsertInQuad(qi);
				MarkColMutationQuad(qi);
				RecordMutatedColObj(sMutatedColFeatures, feature);
				return;
			}
		}
	}

	QuadFieldQuery qfOld;
	QuadFieldQuery qfNew;
	GetQuads(qfOld, oldPos, radius);
	GetQuads(qfNew, feature->pos, radius);

	if (*qfOld.quads == *qfNew.quads) {
		for (const int qi: *qfNew.quads) {
			reinsertInQuad(qi);
		}
		MarkColMutationQuads(*qfNew.quads);
		RecordMutatedColObj(sMutatedColFeatures, feature);
		return;
	}

	MarkColMutationQuads(*qfOld.quads);
	for (const int qi: *qfOld.quads) {
		spring::VectorErase(baseQuads[qi].features, feature);
	}

	MarkColMutationQuads(*qfNew.quads);
	RecordMutatedColObj(sMutatedColFeatures, feature);

	for (const int qi: *qfNew.quads) {
		spring::VectorInsertUnique(baseQuads[qi].features, feature, false);
	}
}

void CQuadField::AddFeature(CFeature* feature)
{
	RECOIL_DETAILED_TRACY_ZONE;
	QuadFieldQuery qfQuery;
	GetQuads(qfQuery, feature->pos, feature->radius);
	MarkColMutationQuads(*qfQuery.quads);

	MarkColMutationQuads(*qfQuery.quads);
	RecordMutatedColObj(sMutatedColFeatures, feature);

	for (const int qi: *qfQuery.quads) {
		spring::VectorInsertUnique(baseQuads[qi].features, feature, false);
	}
}

void CQuadField::RemoveFeature(CFeature* feature)
{
	RECOIL_DETAILED_TRACY_ZONE;
	EraseMutatedColObj(sMutatedColFeatures, feature);
	QuadFieldQuery qfQuery;
	GetQuads(qfQuery, feature->pos, feature->radius);
	MarkColMutationQuads(*qfQuery.quads);

	for (const int qi: *qfQuery.quads) {
		spring::VectorErase(baseQuads[qi].features, feature);
	}

	#ifdef DEBUG_QUADFIELD
	for (const Quad& q: baseQuads) {
		for (CFeature* f: q.features) {
			assert(f != feature);
		}
	}
	#endif
}



void CQuadField::MovedProjectile(CProjectile* p)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!p->synced)
		return;
	// hit-scan projectiles do NOT move!
	if (p->hitscan)
		return;

	const int newQuad = WorldPosToQuadFieldIdx(p->pos);
	if (newQuad != p->quads.back()) {
		RemoveProjectile(p);
		AddProjectile(p);
	}
}

void CQuadField::AddProjectile(CProjectile* p)
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(p->synced);

	if (p->hitscan) {
		QuadFieldQuery qfQuery;
		GetQuadsOnRay(qfQuery, p->pos, p->dir, p->speed.w);

		for (const int qi: *qfQuery.quads) {
			spring::VectorInsertUnique(baseQuads[qi].projectiles, p, false);
		}

		p->quads = *qfQuery.quads;
	} else {
		int newQuad = WorldPosToQuadFieldIdx(p->pos);
		spring::VectorInsertUnique(baseQuads[newQuad].projectiles, p, false);
		p->quads.clear();
		p->quads.push_back(newQuad);
	}
}

void CQuadField::RemoveProjectile(CProjectile* p)
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(p->synced);

	for (const int qi: p->quads) {
		spring::VectorErase(baseQuads[qi].projectiles, p);
	}

	p->quads.clear();
}





static MtVisitTable qfUnitVisits;
static MtVisitTable qfFeatureVisits;

void CQuadField::GetUnits(QuadFieldQuery& qfq, const float3& pos, float radius)
{
	RECOIL_DETAILED_TRACY_ZONE;
	auto curThread = qfq.threadOwner;
	QuadFieldQuery qfQuery;
	qfQuery.threadOwner = curThread;
	GetQuads(qfQuery, pos, radius);
	const bool singleQuad = (qfQuery.quads->size() == 1);
	const uint32_t visitEpoch = singleQuad ? 0u : qfUnitVisits[curThread].Begin();
	qfq.units = tempUnits[curThread].ReserveVector();

	for (const int qi: *qfQuery.quads) {
		for (CUnit* u: baseQuads[qi].units) {
			if (!singleQuad && !qfUnitVisits[curThread].TryVisit(u->id, visitEpoch))
				continue;

			qfq.units->push_back(u);
		}
	}

	return;
}

void CQuadField::GetUnitsExact(QuadFieldQuery& qfq, const float3& pos, float radius, bool spherical)
{
	RECOIL_DETAILED_TRACY_ZONE;
	auto curThread = qfq.threadOwner;
	QuadFieldQuery qfQuery;
	qfQuery.threadOwner = curThread;
	GetQuads(qfQuery, pos, radius);
	const bool singleQuad = (qfQuery.quads->size() == 1);
	const uint32_t visitEpoch = singleQuad ? 0u : qfUnitVisits[curThread].Begin();
	qfq.units = tempUnits[curThread].ReserveVector();

	CUnit* batchPtr[8];
	alignas(32) float batchPx[8], batchPy[8], batchPz[8], batchRad[8];
	int batchN = 0;

	const auto flushUnitBatch = [&]() {
		if (batchN == 8) {
			uint32_t mask = SimSimd::FilterRadiusBatch8(batchPx, batchPy, batchPz, batchRad, pos.x, pos.y, pos.z, radius, spherical);
			while (mask != 0u) {
				const int k = __builtin_ctz(mask);
				mask &= (mask - 1u);
				qfq.units->push_back(batchPtr[k]);
			}
		} else {
			for (int k = 0; k < batchN; ++k) {
				const float totRad = radius + batchRad[k];
				const float dx = pos.x - batchPx[k];
				const float dz = pos.z - batchPz[k];
				const float distSq = spherical
					? ((dx * dx + (pos.y - batchPy[k]) * (pos.y - batchPy[k])) + dz * dz)
					: (dx * dx + dz * dz);
				if (distSq < totRad * totRad)
					qfq.units->push_back(batchPtr[k]);
			}
		}
		batchN = 0;
	};

	for (const int qi: *qfQuery.quads) {
		for (CUnit* u: baseQuads[qi].units) {
			if (!singleQuad && !qfUnitVisits[curThread].TryVisit(u->id, visitEpoch))
				continue;

			batchPtr[batchN] = u;
			batchPx[batchN]  = u->pos.x;
			batchPy[batchN]  = u->pos.y;
			batchPz[batchN]  = u->pos.z;
			batchRad[batchN] = u->radius;
			if (++batchN == 8)
				flushUnitBatch();
		}
	}
	if (batchN > 0)
		flushUnitBatch();

	return;
}

void CQuadField::GetUnitsExact(QuadFieldQuery& qfq, const float3& mins, const float3& maxs)
{
	RECOIL_DETAILED_TRACY_ZONE;
	auto curThread = qfq.threadOwner;
	QuadFieldQuery qfQuery;
	qfQuery.threadOwner = curThread;
	GetQuadsRectangle(qfQuery, mins, maxs);
	const bool singleQuad = (qfQuery.quads->size() == 1);
	const uint32_t visitEpoch = singleQuad ? 0u : qfUnitVisits[curThread].Begin();
	qfq.units = tempUnits[curThread].ReserveVector();

	for (const int qi: *qfQuery.quads) {
		for (CUnit* unit: baseQuads[qi].units) {

			if (!singleQuad && !qfUnitVisits[curThread].TryVisit(unit->id, visitEpoch))
				continue;

			const float3& pos = unit->pos;
			if (pos.x < mins.x || pos.x > maxs.x)
				continue;
			if (pos.z < mins.z || pos.z > maxs.z)
				continue;

			qfq.units->push_back(unit);
		}
	}

	return;
}


void CQuadField::GetFeaturesExact(QuadFieldQuery& qfq, const float3& pos, float radius, bool spherical)
{
	RECOIL_DETAILED_TRACY_ZONE;
	auto curThread = qfq.threadOwner;
	QuadFieldQuery qfQuery;
	qfQuery.threadOwner = curThread;
	GetQuads(qfQuery, pos, radius);
	const bool singleQuad = (qfQuery.quads->size() == 1);
	const uint32_t visitEpoch = singleQuad ? 0u : qfFeatureVisits[curThread].Begin();
	qfq.features = tempFeatures[curThread].ReserveVector();

	CFeature* batchPtr[8];
	alignas(32) float batchPx[8], batchPy[8], batchPz[8], batchRad[8];
	int batchN = 0;

	const auto flushFeatBatch = [&]() {
		if (batchN == 8) {
			uint32_t mask = SimSimd::FilterRadiusBatch8(batchPx, batchPy, batchPz, batchRad, pos.x, pos.y, pos.z, radius, spherical);
			while (mask != 0u) {
				const int k = __builtin_ctz(mask);
				mask &= (mask - 1u);
				qfq.features->push_back(batchPtr[k]);
			}
		} else {
			for (int k = 0; k < batchN; ++k) {
				const float totRad = radius + batchRad[k];
				const float dx = pos.x - batchPx[k];
				const float dz = pos.z - batchPz[k];
				const float distSq = spherical
					? ((dx * dx + (pos.y - batchPy[k]) * (pos.y - batchPy[k])) + dz * dz)
					: (dx * dx + dz * dz);
				if (distSq < totRad * totRad)
					qfq.features->push_back(batchPtr[k]);
			}
		}
		batchN = 0;
	};

	for (const int qi: *qfQuery.quads) {
		for (CFeature* f: baseQuads[qi].features) {
			if (!singleQuad && !qfFeatureVisits[curThread].TryVisit(f->id, visitEpoch))
				continue;

			batchPtr[batchN] = f;
			batchPx[batchN]  = f->pos.x;
			batchPy[batchN]  = f->pos.y;
			batchPz[batchN]  = f->pos.z;
			batchRad[batchN] = f->radius;
			if (++batchN == 8)
				flushFeatBatch();
		}
	}
	if (batchN > 0)
		flushFeatBatch();

	return;
}

void CQuadField::GetFeaturesExact(QuadFieldQuery& qfq, const float3& mins, const float3& maxs)
{
	RECOIL_DETAILED_TRACY_ZONE;
	auto curThread = qfq.threadOwner;
	QuadFieldQuery qfQuery;
	qfQuery.threadOwner = curThread;
	GetQuadsRectangle(qfQuery, mins, maxs);
	const bool singleQuad = (qfQuery.quads->size() == 1);
	const uint32_t visitEpoch = singleQuad ? 0u : qfFeatureVisits[curThread].Begin();
	qfq.features = tempFeatures[curThread].ReserveVector();

	for (const int qi: *qfQuery.quads) {
		for (CFeature* feature: baseQuads[qi].features) {
			if (!singleQuad && !qfFeatureVisits[curThread].TryVisit(feature->id, visitEpoch))
				continue;

			const float3& pos = feature->pos;
			if (pos.x < mins.x || pos.x > maxs.x)
				continue;
			if (pos.z < mins.z || pos.z > maxs.z)
				continue;

			qfq.features->push_back(feature);
		}
	}

	return;
}



void CQuadField::GetProjectilesExact(QuadFieldQuery& qfq, const float3& pos, float radius)
{
	RECOIL_DETAILED_TRACY_ZONE;
	QuadFieldQuery qfQuery;
	GetQuads(qfQuery, pos, radius);
	const int tempNum = gs->GetTempNum();
	qfq.projectiles = tempProjectiles.ReserveVector();

	for (const int qi: *qfQuery.quads) {
		for (CProjectile* p: baseQuads[qi].projectiles) {
			if (p->tempNum == tempNum)
				continue;

			p->tempNum = tempNum;

			if (pos.SqDistance(p->pos) >= Square(radius + p->radius))
				continue;

			qfq.projectiles->push_back(p);
		}
	}

	return;
}

void CQuadField::GetProjectilesExact(QuadFieldQuery& qfq, const float3& mins, const float3& maxs)
{
	RECOIL_DETAILED_TRACY_ZONE;
	QuadFieldQuery qfQuery;
	GetQuadsRectangle(qfQuery, mins, maxs);
	const int tempNum = gs->GetTempNum();
	qfq.projectiles = tempProjectiles.ReserveVector();

	for (const int qi: *qfQuery.quads) {
		for (CProjectile* p: baseQuads[qi].projectiles) {
			if (p->tempNum == tempNum)
				continue;

			p->tempNum = tempNum;

			const float3& pos = p->pos;
			if (pos.x < mins.x || pos.x > maxs.x)
				continue;
			if (pos.z < mins.z || pos.z > maxs.z)
				continue;

			qfq.projectiles->push_back(p);
		}
	}

	return;
}



void CQuadField::GetSolidsExact(
	QuadFieldQuery& qfq,
	const float3& pos,
	const float radius,
	const unsigned int physicalStateBits,
	const unsigned int collisionStateBits
) {
	RECOIL_DETAILED_TRACY_ZONE;
	auto curThread = qfq.threadOwner;
	QuadFieldQuery qfQuery;
	qfQuery.threadOwner = curThread;
	GetQuads(qfQuery, pos, radius);
	const bool singleQuad = (qfQuery.quads->size() == 1);
	const uint32_t unitEpoch = singleQuad ? 0u : qfUnitVisits[curThread].Begin();
	const uint32_t featEpoch = singleQuad ? 0u : qfFeatureVisits[curThread].Begin();
	qfq.solids = tempSolids[curThread].ReserveVector();
	

	for (const int qi: *qfQuery.quads) {
		for (CUnit* u: baseQuads[qi].units) {
			if (!singleQuad && !qfUnitVisits[curThread].TryVisit(u->id, unitEpoch))
				continue;

			if (!u->HasPhysicalStateBit(physicalStateBits))
				continue;
			if (!u->HasCollidableStateBit(collisionStateBits))
				continue;
			if ((pos - u->pos).SqLength() >= Square(radius + u->radius))
				continue;

			qfq.solids->push_back(u);
		}

		for (CFeature* f: baseQuads[qi].features) {
			if (!singleQuad && !qfFeatureVisits[curThread].TryVisit(f->id, featEpoch))
				continue;

			if (!f->HasPhysicalStateBit(physicalStateBits))
				continue;
			if (!f->HasCollidableStateBit(collisionStateBits))
				continue;
			if ((pos - f->pos).SqLength() >= Square(radius + f->radius))
				continue;

			qfq.solids->push_back(f);
		}
	}

	return;
}


bool CQuadField::NoSolidsExact(
	const float3& pos,
	const float radius,
	const unsigned int physicalStateBits,
	const unsigned int collisionStateBits
) {
	RECOIL_DETAILED_TRACY_ZONE;
	QuadFieldQuery qfQuery;
	GetQuads(qfQuery, pos, radius);
	const int tempNum = gs->GetTempNum();

	for (const int qi: *qfQuery.quads) {
		for (CUnit* u: baseQuads[qi].units) {
			if (u->tempNum == tempNum)
				continue;

			u->tempNum = tempNum;

			if (!u->HasPhysicalStateBit(physicalStateBits))
				continue;
			if (!u->HasCollidableStateBit(collisionStateBits))
				continue;
			if ((pos - u->pos).SqLength() >= Square(radius + u->radius))
				continue;

			return false;
		}

		for (CFeature* f: baseQuads[qi].features) {
			if (f->tempNum == tempNum)
				continue;

			f->tempNum = tempNum;

			if (!f->HasPhysicalStateBit(physicalStateBits))
				continue;
			if (!f->HasCollidableStateBit(collisionStateBits))
				continue;
			if ((pos - f->pos).SqLength() >= Square(radius + f->radius))
				continue;

			return false;
		}
	}

	return true;
}


// optimization specifically for projectile collisions
void CQuadField::GetUnitsAndFeaturesColVol(
	const float3& pos,
	const float radius,
	std::vector<CUnit*>& units,
	std::vector<CFeature*>& features,
	std::vector<CPlasmaRepulser*>* repulsers
) {
	RECOIL_DETAILED_TRACY_ZONE;
	QuadFieldQuery qfQuery;
	GetQuads(qfQuery, pos, radius);

	auto filterColVolBatch = [&](auto& dstVec, auto** ptrs, const float px[8], const float py[8], const float pz[8], const float rads[8], int count) {
		if (count == 8) {
			uint32_t mask = SimSimd::FilterRadiusBatch8(px, py, pz, rads, pos.x, pos.y, pos.z, radius, true);
			while (mask != 0u) {
				const int k = __builtin_ctz(mask);
				mask &= (mask - 1u);
				dstVec.push_back(ptrs[k]);
			}
		} else {
			for (int k = 0; k < count; ++k) {
				const float dx = pos.x - px[k];
				const float dy = pos.y - py[k];
				const float dz = pos.z - pz[k];
				const float totRad = radius + rads[k];
				if (((dx * dx + dy * dy) + dz * dz) < (totRad * totRad))
					dstVec.push_back(ptrs[k]);
			}
		}
	};

	CUnit* uPtr[8];
	CFeature* fPtr[8];
	alignas(32) float bPx[8], bPy[8], bPz[8], bRad[8];

	if (qfQuery.quads->size() == 1) {
		const Quad& quad = baseQuads[(*qfQuery.quads)[0]];

		int bn = 0;
		for (CUnit* u: quad.units) {
			const auto* colvol = &u->collisionVolume;
			const float3 wp = colvol->GetWorldSpacePos(u);
			uPtr[bn] = u; bPx[bn] = wp.x; bPy[bn] = wp.y; bPz[bn] = wp.z;
			bRad[bn] = colvol->GetBoundingRadius();
			if (++bn == 8) { filterColVolBatch(units, uPtr, bPx, bPy, bPz, bRad, 8); bn = 0; }
		}
		if (bn > 0) filterColVolBatch(units, uPtr, bPx, bPy, bPz, bRad, bn);

		bn = 0;
		for (CFeature* f: quad.features) {
			const auto* colvol = &f->collisionVolume;
			const float3 wp = colvol->GetWorldSpacePos(f);
			fPtr[bn] = f; bPx[bn] = wp.x; bPy[bn] = wp.y; bPz[bn] = wp.z;
			bRad[bn] = colvol->GetBoundingRadius();
			if (++bn == 8) { filterColVolBatch(features, fPtr, bPx, bPy, bPz, bRad, 8); bn = 0; }
		}
		if (bn > 0) filterColVolBatch(features, fPtr, bPx, bPy, bPz, bRad, bn);

		if (repulsers != nullptr) {
			for (CPlasmaRepulser* r: quad.repulsers) {
				const auto* colvol = &r->collisionVolume;
				const float totRad = radius + colvol->GetBoundingRadius();

				if (pos.SqDistance(r->weaponMuzzlePos) >= (totRad * totRad))
					continue;

				repulsers->push_back(r);
			}
		}

		return;
	}

	const int tempNum = gs->GetTempNum();

	for (const int qi: *qfQuery.quads) {
		const Quad& quad = baseQuads[qi];

		int bn = 0;
		for (CUnit* u: quad.units) {
			// prevent double adding
			if (u->tempNum == tempNum)
				continue;

			u->tempNum = tempNum;

			const auto* colvol = &u->collisionVolume;
			const float3 wp = colvol->GetWorldSpacePos(u);
			uPtr[bn] = u; bPx[bn] = wp.x; bPy[bn] = wp.y; bPz[bn] = wp.z;
			bRad[bn] = colvol->GetBoundingRadius();
			if (++bn == 8) { filterColVolBatch(units, uPtr, bPx, bPy, bPz, bRad, 8); bn = 0; }
		}
		if (bn > 0) filterColVolBatch(units, uPtr, bPx, bPy, bPz, bRad, bn);

		bn = 0;
		for (CFeature* f: quad.features) {
			// prevent double adding
			if (f->tempNum == tempNum)
				continue;

			f->tempNum = tempNum;

			const auto* colvol = &f->collisionVolume;
			const float3 wp = colvol->GetWorldSpacePos(f);
			fPtr[bn] = f; bPx[bn] = wp.x; bPy[bn] = wp.y; bPz[bn] = wp.z;
			bRad[bn] = colvol->GetBoundingRadius();
			if (++bn == 8) { filterColVolBatch(features, fPtr, bPx, bPy, bPz, bRad, 8); bn = 0; }
		}
		if (bn > 0) filterColVolBatch(features, fPtr, bPx, bPy, bPz, bRad, bn);
		if (repulsers != nullptr) {
			for (CPlasmaRepulser* r: quad.repulsers) {
				// prevent double adding
				if (r->tempNum == tempNum)
					continue;

				r->tempNum = tempNum;

				const auto* colvol = &r->collisionVolume;
				const float totRad = radius + colvol->GetBoundingRadius();

				if (pos.SqDistance(r->weaponMuzzlePos) >= (totRad * totRad))
					continue;

				repulsers->push_back(r);
			}
		}
	}
}

bool CQuadField::HasUnitsOrFeaturesInColVolMT(
	int threadNum,
	const float3& pos,
	const float radius
) {
	RECOIL_DETAILED_TRACY_ZONE;
	QuadFieldQuery qfQuery;
	qfQuery.threadOwner = threadNum;
	GetQuads(qfQuery, pos, radius);

	for (const int qi: *qfQuery.quads) {
		const Quad& quad = baseQuads[qi];

		for (const CUnit* u: quad.units) {
			const auto* colvol = &u->collisionVolume;
			const float totRad = radius + colvol->GetBoundingRadius();

			if (pos.SqDistance(colvol->GetWorldSpacePos(u)) < (totRad * totRad))
				return true;
		}

		for (const CFeature* f: quad.features) {
			const auto* colvol = &f->collisionVolume;
			const float totRad = radius + colvol->GetBoundingRadius();

			if (pos.SqDistance(colvol->GetWorldSpacePos(f)) < (totRad * totRad))
				return true;
		}
	}

	return false;
}
#endif // UNIT_TEST

void CQuadField::BeginColMutationTracking()
{
	if unlikely(sDirtyColQuadEpoch.size() != baseQuads.size()) {
		sDirtyColQuadEpoch.assign(baseQuads.size(), 0);
		sColMutationEpoch = 0;
	}

	if unlikely(++sColMutationEpoch == 0) {
		std::fill(sDirtyColQuadEpoch.begin(), sDirtyColQuadEpoch.end(), 0);
		sColMutationEpoch = 1;
	}

	sTrackColMutations = true;
	sHasDirtyColQuads = false;
	sMutatedColOverflow = false;
	sMutatedColUnits.clear();
	sMutatedColFeatures.clear();
	sMutatedColRepulsers.clear();
}

void CQuadField::EndColMutationTracking()
{
	sTrackColMutations = false;
	sHasDirtyColQuads = false;
	sMutatedColOverflow = false;
	sMutatedColUnits.clear();
	sMutatedColFeatures.clear();
	sMutatedColRepulsers.clear();
}

void CQuadField::MarkUnitColQuadsDirty(const CUnit* unit)
{
#ifndef UNIT_TEST
	if (unit != nullptr)
		MarkColMutationQuads(unit->quads);
#else
	(void)unit;
#endif
}

bool CQuadField::HasDirtyColQuad(const float3& pos, float radius) const
{
	if (!sHasDirtyColQuads)
		return false;

	const float cx = std::clamp(pos.x, 0.0f, float(numQuadsX * quadSizeX));
	const float cz = std::clamp(pos.z, 0.0f, float(numQuadsZ * quadSizeZ));
	const int2 min = WorldPosToQuadField(float3(cx - radius, 0.0f, cz - radius));
	const int2 max = WorldPosToQuadField(float3(cx + radius, 0.0f, cz + radius));

	for (int z = min.y; z <= max.y; ++z) {
		const int row = z * numQuadsX;
		for (int x = min.x; x <= max.x; ++x) {
			if (sDirtyColQuadEpoch[row + x] == sColMutationEpoch)
				return true;
		}
	}

	return false;
}

bool CQuadField::HasDirtyColQuadSegment(const float3& posA, const float3& posB, const float3& posC, float pad) const
{
	if (!sHasDirtyColQuads)
		return false;

	const float maxW = float(numQuadsX * quadSizeX);
	const float maxH = float(numQuadsZ * quadSizeZ);
	const float minX = std::clamp(std::min({posA.x, posB.x, posC.x}) - pad, 0.0f, maxW);
	const float maxX = std::clamp(std::max({posA.x, posB.x, posC.x}) + pad, 0.0f, maxW);
	const float minZ = std::clamp(std::min({posA.z, posB.z, posC.z}) - pad, 0.0f, maxH);
	const float maxZ = std::clamp(std::max({posA.z, posB.z, posC.z}) + pad, 0.0f, maxH);

	const int2 minQ = WorldPosToQuadField(float3(minX, 0.0f, minZ));
	const int2 maxQ = WorldPosToQuadField(float3(maxX, 0.0f, maxZ));

	for (int z = minQ.y; z <= maxQ.y; ++z) {
		const int row = z * numQuadsX;
		for (int x = minQ.x; x <= maxQ.x; ++x) {
			if (sDirtyColQuadEpoch[row + x] == sColMutationEpoch)
				return true;
		}
	}

	return false;
}

bool CQuadField::HasMutatedColObjNear(const float3& pos, float radius) const
{
	if (!HasDirtyColQuad(pos, radius))
		return false;
	if (sMutatedColOverflow)
		return true;

#ifndef UNIT_TEST
	for (const CPlasmaRepulser* r : sMutatedColRepulsers) {
		const float totRad = radius + r->collisionVolume.GetBoundingRadius();
		if (pos.SqDistance(r->weaponMuzzlePos) < (totRad * totRad))
			return true;
	}
	for (const CUnit* u : sMutatedColUnits) {
		const float totRad = radius + u->collisionVolume.GetBoundingRadius();
		if (pos.SqDistance(u->collisionVolume.GetWorldSpacePos(u)) < (totRad * totRad))
			return true;
	}
	for (const CFeature* f : sMutatedColFeatures) {
		const float totRad = radius + f->collisionVolume.GetBoundingRadius();
		if (pos.SqDistance(f->collisionVolume.GetWorldSpacePos(f)) < (totRad * totRad))
			return true;
	}
#endif
	return false;
}
