#include "FeatureDrawerData.h"

#include "System/Config/ConfigHandler.h"
#include "System/StringHash.h"
#include "Game/Camera.h"
#include "Game/CameraHandler.h"
#include "Game/GlobalUnsynced.h"
#include "Sim/Features/Feature.h"
#include "Sim/Features/FeatureDef.h"
#include "Rendering/LuaObjectDrawer.h"
#include "Rendering/ShadowHandler.h"
#include "Rendering/Env/IWater.h"
#include "Rendering/Common/ModelDrawerHelpers.h"
#include "Rendering/Vulkan/VkRenderer.h"

#include "System/Misc/TracyDefs.h"

CONFIG(float, FeatureDrawDistance)
.defaultValue(6000.0f)
.minimumValue(0.0f)
.description("Maximum distance at which features will be drawn.");

CONFIG(float, FeatureFadeDistance)
.defaultValue(4500.0f)
.minimumValue(0.0f)
.description("Distance at which features will begin to fade from view.");


void CFeatureDrawerData::RenderFeaturePreCreated(const CFeature* feature)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (feature->def->drawType != DRAWTYPE_MODEL)
		return;

	UpdateObject(feature, true);
}

//TODO remove
void CFeatureDrawerData::RenderFeatureCreated(const CFeature* feature)
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(
		feature->def->drawType != DRAWTYPE_MODEL ||
		std::find(unsortedObjects.begin(), unsortedObjects.end(), feature) != unsortedObjects.end()
	);
}

void CFeatureDrawerData::RenderFeatureDestroyed(const CFeature* feature)
{
	RECOIL_DETAILED_TRACY_ZONE;
	DelObject(feature, feature->def->drawType == DRAWTYPE_MODEL);
	LuaObjectDrawer::SetObjectLOD(const_cast<CFeature*>(feature), LUAOBJ_FEATURE, 0);
}

CFeatureDrawerData::CFeatureDrawerData(bool& mtModelDrawer_)
	: CFeatureDrawerDataBase("[CFeatureDrawerData]", 313373, mtModelDrawer_)
{
	RECOIL_DETAILED_TRACY_ZONE;
	eventHandler.AddClient(this); //cannot be done in CModelRenderDataConcept, because object is not fully constructed
	configHandler->NotifyOnChange(this, { "FeatureDrawDistance", "FeatureFadeDistance" });

	featureDrawDistance = configHandler->GetFloat("FeatureDrawDistance");
	featureFadeDistance = std::min(configHandler->GetFloat("FeatureFadeDistance"), featureDrawDistance);
}

CFeatureDrawerData::~CFeatureDrawerData()
{
	RECOIL_DETAILED_TRACY_ZONE;
	configHandler->RemoveObserver(this);
}

void CFeatureDrawerData::ConfigNotify(const std::string& key, const std::string& value)
{
	RECOIL_DETAILED_TRACY_ZONE;
	switch (hashStringLower(key.c_str())) {
	case hashStringLower("FeatureDrawDistance"): {
		featureDrawDistance = std::strtof(value.c_str(), nullptr);
	} break;
	case hashStringLower("FeatureFadeDistance"): {
		featureFadeDistance = std::strtof(value.c_str(), nullptr);
	} break;
	default: {} break;
	}

	featureDrawDistance = std::max(0.0f, featureDrawDistance);
	featureFadeDistance = std::max(0.0f, featureFadeDistance);
	featureFadeDistance = std::min(featureFadeDistance, featureDrawDistance);

	LOG_L(L_INFO, "[FeatureDrawer::%s] {draw,fade}distance set to {%f,%f}", __func__, featureDrawDistance, featureFadeDistance);
}

void CFeatureDrawerData::Update()
{
	RECOIL_DETAILED_TRACY_ZONE;
	const bool vkActive = vkRenderer.IsActive();
	frameDrawReflPass = !vkActive && IWater::GetWater()->CanDrawReflectionPass();
	frameDrawShadowPass = !vkActive && ((shadowHandler.shadowGenBits & CShadowHandler::SHADOWGEN_BIT_MODEL) != 0);

	if (mtModelDrawer) {
		for_mt_chunk(0, unsortedObjects.size(), [this](const int k) {
			CFeature* f = unsortedObjects[k];
			UpdateDrawPos(f);
			UpdateCommon(f);
		}, CModelDrawerDataConcept::MT_CHUNK_OR_MIN_CHUNK_SIZE_UPDT);
	}
	else {
		for (CFeature* f : unsortedObjects) {
			UpdateDrawPos(f);
			UpdateCommon(f);
		}
	}
}

bool CFeatureDrawerData::IsAlpha(const CFeature* co) const
{
	RECOIL_DETAILED_TRACY_ZONE;
	return (co->drawAlpha < 1.0f);
}

void CFeatureDrawerData::UpdateObjectDrawFlags(CSolidObject* o) const
{
	RECOIL_DETAILED_TRACY_ZONE;

	CFeature* f = static_cast<CFeature*>(o);
	f->ResetDrawFlag();

	if (!f->noDraw && !f->IsInVoid() && (f->IsInLosForAllyTeam(gu->myAllyTeam) || gu->spectatingFullView)) {
		const float drawRadius = f->GetDrawRadius();

		const CCamera* camPlayer = CCameraHandler::GetCamera(CCamera::CAMTYPE_PLAYER);
		if (camPlayer->InView(f->drawMidPos, drawRadius)) {
			if (!f->alphaFade) {
				f->SetDrawFlag(DrawFlags::SO_OPAQUE_FLAG);
				f->drawAlpha = 1.0f;
			} else {
				const float camDistSq = (f->drawPos - camPlayer->GetPos()).SqLength();
				const float drawDistSq = featureDrawDistance * featureDrawDistance;
				const float fadeDistSq = featureFadeDistance * featureFadeDistance;

				if (camDistSq > drawDistSq) {
					f->drawAlpha = 0.0f;
				} else if (camDistSq < fadeDistSq) {
					f->drawAlpha = 1.0f;
					f->SetDrawFlag(DrawFlags::SO_OPAQUE_FLAG);
					if (f->IsInWater())
						f->AddDrawFlag(DrawFlags::SO_REFRAC_FLAG);
				} else if (featureDrawDistance == featureFadeDistance) {
					f->drawAlpha = 0.0f;
				} else {
					const float camDist = math::sqrt(camDistSq);
					f->drawAlpha = std::max(0.0f, 1.0f - (camDist - featureFadeDistance) / (featureDrawDistance - featureFadeDistance));
					f->SetDrawFlag(DrawFlags::SO_ALPHAF_FLAG);
					if (f->IsInWater())
						f->AddDrawFlag(DrawFlags::SO_REFRAC_FLAG);
				}
			}
		}

		if (frameDrawReflPass && f->drawAlpha > 0.0f
		 && (f->HasDrawFlag(DrawFlags::SO_OPAQUE_FLAG) || f->HasDrawFlag(DrawFlags::SO_ALPHAF_FLAG)))
		{
			const CCamera* camRefl = CCameraHandler::GetCamera(CCamera::CAMTYPE_UWREFL);
			if (camRefl->InView(f->drawMidPos, drawRadius)
			 && CModelDrawerHelper::ObjectVisibleReflection(f->drawMidPos, camRefl->GetPos(), drawRadius))
			{
				f->AddDrawFlag(DrawFlags::SO_REFLEC_FLAG);
			}
		}

		if (frameDrawShadowPass && f->drawAlpha > 0.0f) {
			const CCamera* camShadow = CCameraHandler::GetCamera(CCamera::CAMTYPE_SHADOW);
			if (camShadow->InView(f->drawMidPos, drawRadius)) {
				if unlikely(IsAlpha(f))
					f->AddDrawFlag(DrawFlags::SO_SHTRAN_FLAG);
				else
					f->AddDrawFlag(DrawFlags::SO_SHOPAQ_FLAG);
			}
		}
	}

	if (f->alwaysUpdateMat || (f->drawFlag > DrawFlags::SO_NODRAW_FLAG && f->drawFlag < DrawFlags::SO_DRICON_FLAG)) {
		f->UpdateTransform(f->drawPos, false);
	}
}

void CFeatureDrawerData::UpdateDrawPos(CFeature* f)
{
	RECOIL_DETAILED_TRACY_ZONE;
	f->drawPos    = f->GetDrawPos(globalRendering->timeOffset);
	f->drawMidPos = f->GetMdlDrawMidPos();
}