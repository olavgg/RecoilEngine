/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "FeatureHandler.h"
#include "Feature.h"
#include "FeatureDef.h"
#include "FeatureDefHandler.h"
#include "FeatureMemPool.h"
#include "Map/Ground.h"
#include "Map/ReadMap.h"
#include "Sim/Ecs/Registry.h"
#include "Sim/Misc/QuadField.h"
#include "Sim/Projectiles/ProjectileHandler.h"
#include "Sim/Units/CommandAI/BuilderCaches.h"
#include "System/ContainerUtil.h"
#include "System/creg/STL_Set.h"
#include "System/EventHandler.h"
#include "System/Log/ILog.h"
#include "System/Sync/SyncChecker.h"
#include "System/Threading/ThreadPool.h"
#include "System/TimeProfiler.h"

#include "System/Misc/TracyDefs.h"

/******************************************************************************/

CR_BIND(CFeatureHandler, )
CR_REG_METADATA(CFeatureHandler, (
	CR_MEMBER(idPool),
	CR_MEMBER(deletedFeatureIDs),
	CR_MEMBER(activeFeatureIDs),
	CR_MEMBER(features),
	CR_MEMBER(updateFeatures),
	CR_POSTLOAD(PostLoad)
))

/******************************************************************************/

FeatureMemPool featureMemPool;

CFeatureHandler featureHandler;

namespace {
	static std::vector<CFeature*> sPieceTreeFeatures;
	static bool sPieceTreeFeaturesValid = false;
	static std::vector<int> sPrevTraDirtyIDs;
	static std::vector<uint8_t> sPrevTraDirtyMark;
}


void CFeatureHandler::PostLoad() {
	sPieceTreeFeatures.clear();
	sPieceTreeFeaturesValid = true;
	sPrevTraDirtyIDs.clear();
	sPrevTraDirtyMark.clear();
	for (const int featureID : activeFeatureIDs) {
		CFeature* f = features[featureID];
		if (f == nullptr)
			continue;
		if (f->collisionVolume.DefaultToPieceTree() && f->localModel.Initialized())
			sPieceTreeFeatures.push_back(f);
		MarkPrevTransformDirty(f);
	}
}

void CFeatureHandler::Init() {
	RECOIL_DETAILED_TRACY_ZONE;
	sPieceTreeFeatures.clear();
	sPieceTreeFeaturesValid = true;
	sPrevTraDirtyIDs.clear();
	sPrevTraDirtyMark.clear();
	features.resize(MAX_FEATURES, nullptr);
	activeFeatureIDs.reserve(MAX_FEATURES); // internal table size must be constant
	featureMemPool.reserve(128);

	idPool.Clear();
	idPool.Expand(0, MAX_FEATURES);
}

void CFeatureHandler::Kill() {
	RECOIL_DETAILED_TRACY_ZONE;
	for (const int featureID: activeFeatureIDs) {
		Sim::registry.destroy(features[featureID]->entityReference);
		featureMemPool.free(features[featureID]);
	}

	// do not clear in ctor because creg-loaded objects would be wiped out
	featureMemPool.clear();

	activeFeatureIDs.clear();
	deletedFeatureIDs.clear();
	features.clear();
	updateFeatures.clear();
	sPieceTreeFeatures.clear();
	sPieceTreeFeaturesValid = false;
	sPrevTraDirtyIDs.clear();
	sPrevTraDirtyMark.clear();
}


void CFeatureHandler::LoadFeaturesFromMap()
{
	RECOIL_DETAILED_TRACY_ZONE;
	// create map-specified feature instances
	const int numFeatures = readMap->GetNumFeatures();

	if (numFeatures == 0)
		return;

	std::vector<MapFeatureInfo> mfi;
	mfi.resize(numFeatures);
	readMap->GetFeatureInfo(&mfi[0]);

	for (int a = 0; a < numFeatures; ++a) {
		const FeatureDef* def = featureDefHandler->GetFeatureDef(readMap->GetFeatureTypeName(mfi[a].featureType), true);

		if (def == nullptr)
			continue;

		FeatureLoadParams params = {
			nullptr,
			nullptr,
			def,

			float3(mfi[a].pos.x, CGround::GetHeightReal(mfi[a].pos.x, mfi[a].pos.z), mfi[a].pos.z),
			ZeroVector,

			-1, // featureID
			-1, // teamID
			-1, // allyTeamID

			static_cast<short int>(mfi[a].rotation),
			FACING_SOUTH,

			0, // wreckLevels
			0, // smokeTime
		};

		LoadFeature(params);
	}
}


CFeature* CFeatureHandler::LoadFeature(const FeatureLoadParams& params) {
	RECOIL_DETAILED_TRACY_ZONE;
	// need to check this BEFORE creating the instance
	if (!CanAddFeature(params.featureID))
		return nullptr;

	CFeature* feature = featureMemPool.alloc<CFeature>();
	feature->entityReference = Sim::registry.create();

	// calls back into AddFeature
	feature->Initialize(params);
	return feature;
}


void CFeatureHandler::InsertActiveFeature(CFeature* feature)
{
	RECOIL_DETAILED_TRACY_ZONE;
	idPool.AssignID(feature);

	assert(feature->id < features.size());
	assert(features[feature->id] == nullptr);

	activeFeatureIDs.insert(feature->id);

	features[feature->id] = feature;
	if unlikely(feature->collisionVolume.DefaultToPieceTree() || (feature->def != nullptr && feature->def->collisionVolume.DefaultToPieceTree()))
		sPieceTreeFeatures.push_back(feature);
}



bool CFeatureHandler::AddFeature(CFeature* feature)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// LoadFeature should make sure this is true
	assert(CanAddFeature(feature->id));

	InsertActiveFeature(feature);
	SetFeatureUpdateable(feature);
	return true;
}


void CFeatureHandler::DeleteFeature(CFeature* feature)
{
	RECOIL_DETAILED_TRACY_ZONE;
	SetFeatureUpdateable(feature);
	feature->deleteMe = true;
}


CFeature* CFeatureHandler::CreateWreckage(const FeatureLoadParams& cparams)
{
	RECOIL_DETAILED_TRACY_ZONE;
	const FeatureDef* fd = cparams.featureDef;

	if (fd == nullptr)
		return nullptr;

	// move down the wreck-chain by <numWreckLevels> steps beyond <fd>
	for (int i = 0; i < cparams.wreckLevels; i++) {
		if ((fd = featureDefHandler->GetFeatureDefByID(fd->deathFeatureDefID)) == nullptr)
			return nullptr;
	}

	if (!eventHandler.AllowFeatureCreation(fd, cparams.teamID, cparams.pos))
		return nullptr;

	FeatureLoadParams params = cparams;

	params.parentObj = cparams.parentObj;
	params.unitDef = ((fd->resurrectable == 0) || (cparams.wreckLevels > 0 && fd->resurrectable < 0))? nullptr: cparams.unitDef;
	params.featureDef = fd;

	// for the CreateWreckage call, params.smokeTime acts as a multiplier
	params.smokeTime = fd->smokeTime * cparams.smokeTime;

	return (LoadFeature(params));
}

void CFeatureHandler::MarkPrevTransformDirty(const CFeature* feature)
{
	if (feature == nullptr || feature->id < 0)
		return;
	const size_t uid = static_cast<size_t>(feature->id);
	if (uid >= sPrevTraDirtyMark.size())
		sPrevTraDirtyMark.resize(uid + 256u, 0u);
	if (sPrevTraDirtyMark[uid] == 0u) {
		sPrevTraDirtyMark[uid] = 1u;
		sPrevTraDirtyIDs.push_back(feature->id);
	}
}

void CFeatureHandler::UpdatePreFrame()
{
	SCOPED_TIMER("Sim::Features::UpdatePreFrame");

	if (sPrevTraDirtyIDs.empty())
		return;

	static std::vector<CFeature*> dirtyFeatureList;
	dirtyFeatureList.clear();
	dirtyFeatureList.reserve(sPrevTraDirtyIDs.size());

	size_t writeIdx = 0;
	for (size_t i = 0, n = sPrevTraDirtyIDs.size(); i < n; ++i) {
		const int fid = sPrevTraDirtyIDs[i];
		CFeature* f = GetFeature(static_cast<unsigned int>(fid));
		if (f == nullptr) {
			if (static_cast<size_t>(fid) < sPrevTraDirtyMark.size())
				sPrevTraDirtyMark[fid] = 0u;
			continue;
		}
		dirtyFeatureList.push_back(f);
		if (f->inUpdateQue) {
			sPrevTraDirtyIDs[writeIdx++] = fid;
		} else {
			if (static_cast<size_t>(fid) < sPrevTraDirtyMark.size())
				sPrevTraDirtyMark[fid] = 0u;
		}
	}
	sPrevTraDirtyIDs.resize(writeIdx);

	if (dirtyFeatureList.size() < 64u) {
		for (CFeature* f : dirtyFeatureList) {
			f->UpdatePrevFrameTransform();
		}
	} else {
		for_mt_chunk(0, dirtyFeatureList.size(), [](const int idx) {
			dirtyFeatureList[idx]->UpdatePrevFrameTransform();
		}, 1, 64);
	}
}

void CFeatureHandler::Update()
{
	SCOPED_TIMER("Sim::Features");

	if ((gs->frameNum & 31) == 0) {
		const auto& pred = [this](int id) { return (this->TryFreeFeatureID(id)); };
		const auto& iter = std::remove_if(deletedFeatureIDs.begin(), deletedFeatureIDs.end(), pred);

		deletedFeatureIDs.erase(iter, deletedFeatureIDs.end());
	}

	{
		const bool canEmitSmoke = (projectileHandler.GetParticleSaturation(false) < 0.7f);
		const size_t origCount = updateFeatures.size();

		if (origCount < 64) {
			SCOPED_TIMER("Sim::Features::UpdateST");
			const auto& pred = [this, canEmitSmoke](CFeature* feature) { return (this->UpdateFeature(feature, canEmitSmoke)); };
			const auto& iter = std::remove_if(updateFeatures.begin(), updateFeatures.end(), pred);

			updateFeatures.erase(iter, updateFeatures.end());
		} else {
			static std::vector<uint8_t> mtFlags;
			static std::vector<CFeature::UnsettledPrecompute> mtPrecomputes;
			mtFlags.resize(origCount);
			mtPrecomputes.resize(origCount);

			{
				SCOPED_TIMER("Sim::Features::UpdateMT");
				for_mt_chunk(0, origCount, [this, canEmitSmoke](const int i) {
					mtFlags[i] = updateFeatures[i]->TryUpdateSettledMT(canEmitSmoke, mtPrecomputes[i]);
				}, 1, 64);
			}
			{
				SCOPED_TIMER("Sim::Features::UpdateST");
				for (size_t i = 0; i < origCount; ++i) {
					const uint8_t flags = mtFlags[i];
					CFeature* feature = updateFeatures[i];
					if (flags == CFeature::FEAT_MT_UNSETTLED_PRE) {
						const auto& pre = mtPrecomputes[i];
						auto exactEq = [](const float3& a, const float3& b) {
							return a.x == b.x && a.y == b.y && a.z == b.z;
						};
						const bool unchanged = !feature->deleteMe && !feature->moveCtrl.enabled
							&& exactEq(feature->pos, pre.origPos)
							&& exactEq(float3(feature->speed), pre.origSpeed)
							&& exactEq(float3(feature->updir), pre.origUpdir)
							&& exactEq(feature->moveCtrl.movementMask, pre.origMovMask)
							&& exactEq(feature->moveCtrl.velocityMask, pre.origVelMask)
							&& feature->heading == pre.origHeading;
						const bool done = unchanged
							? feature->CommitUnsettledPrecomputeST(pre, canEmitSmoke)
							: UpdateFeature(feature, canEmitSmoke);
						if (done)
							mtFlags[i] = CFeature::FEAT_MT_REMOVE;
					} else if (flags == CFeature::FEAT_MT_NEEDS_SERIAL) {
						if (UpdateFeature(feature, canEmitSmoke))
							mtFlags[i] = CFeature::FEAT_MT_REMOVE;
					} else {
						feature->SyncSettledState();
						if (flags & CFeature::FEAT_MT_EMIT_SMOKE)
							feature->EmitSettledSmoke(feature->smokeTime + 1);
						if (flags & CFeature::FEAT_MT_DELETE_FIRE)
							DeleteFeature(feature);
					}
				}
			}

			size_t writeIdx = 0;
			for (size_t i = 0; i < origCount; ++i) {
				if (!(mtFlags[i] & CFeature::FEAT_MT_REMOVE))
					updateFeatures[writeIdx++] = updateFeatures[i];
			}
			for (size_t i = origCount, n = updateFeatures.size(); i < n; ++i) {
				updateFeatures[writeIdx++] = updateFeatures[i];
			}
			updateFeatures.resize(writeIdx);
		}
	}
}


bool CFeatureHandler::TryFreeFeatureID(int id)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (CBuilderCaches::IsFeatureBeingReclaimed(id)) {
		// postpone putting this ID back into the free pool
		// (this gives area-reclaimers time to choose a new
		// target with a different ID)
		return false;
	}

	assert(features[id] == nullptr);
	idPool.FreeID(id, true);

	return true;
}


bool CFeatureHandler::UpdateFeature(CFeature* feature, bool canEmitSmoke)
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(feature->inUpdateQue);

	if (feature->deleteMe) {
		SCOPED_TIMER("Sim::Features::Delete");
		Sim::registry.destroy(feature->entityReference);

		eventHandler.RenderFeatureDestroyed(feature);
		eventHandler.FeatureDestroyed(feature);

		deletedFeatureIDs.push_back(feature->id);
		activeFeatureIDs.erase(feature->id);
		if unlikely(feature->collisionVolume.DefaultToPieceTree() || (feature->def != nullptr && feature->def->collisionVolume.DefaultToPieceTree()))
			spring::VectorErase(sPieceTreeFeatures, feature);

		features[feature->id] = nullptr;

		// ID must match parameter for object commands, just use this
		CSolidObject::SetDeletingRefID(feature->GetBlockingMapID());
		// destructor removes feature from update-queue
		featureMemPool.free(feature);
		CSolidObject::SetDeletingRefID(-1);
		return true;
	}

	if (!feature->Update(canEmitSmoke)) {
		// feature is done updating itself, remove from queue
		feature->inUpdateQue = false;
		return true;
	}

	return false;
}


void CFeatureHandler::SetFeatureUpdateable(CFeature* feature)
{
	RECOIL_DETAILED_TRACY_ZONE;
	MarkPrevTransformDirty(feature);
	if (feature->inUpdateQue) {
		assert(std::find(updateFeatures.begin(), updateFeatures.end(), feature) != updateFeatures.end());
		return;
	}

	assert(std::find(updateFeatures.begin(), updateFeatures.end(), feature) == updateFeatures.end());
	updateFeatures.push_back(feature);
	feature->inUpdateQue = true;
}


void CFeatureHandler::TerrainChanged(int x1, int y1, int x2, int y2)
{
	RECOIL_DETAILED_TRACY_ZONE;
	const float3 mins(x1 * SQUARE_SIZE, 0, y1 * SQUARE_SIZE);
	const float3 maxs(x2 * SQUARE_SIZE, 0, y2 * SQUARE_SIZE);

	QuadFieldQuery qfQuery;
	quadField.GetQuadsRectangle(qfQuery, mins, maxs);

	for (const int qi: *qfQuery.quads) {
		for (CFeature* f: quadField.GetQuad(qi).features) {
			f->isSettled = false;
			// put this feature back in the update-queue
			SetFeatureUpdateable(f);
		}
	}
}

void CFeatureHandler::FlushPieceTreeTransforms() const
{
	if likely(sPieceTreeFeaturesValid) {
		for (const CFeature* f : sPieceTreeFeatures) {
			if (!f->collisionVolume.DefaultToPieceTree())
				continue;
			for (const auto& lmp : f->localModel.pieces) {
				if (lmp.GetDirty() || lmp.GetMatDirty())
					lmp.GetModelSpaceMatrix();
			}
		}
		return;
	}

	for (const int fid : activeFeatureIDs) {
		const CFeature* f = features[fid];
		if unlikely(f != nullptr && f->collisionVolume.DefaultToPieceTree()) {
			for (const auto& lmp : f->localModel.pieces) {
				if (lmp.GetDirty() || lmp.GetMatDirty())
					lmp.GetModelSpaceMatrix();
			}
		}
	}
}

