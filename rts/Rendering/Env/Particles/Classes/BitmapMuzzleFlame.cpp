/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "BitmapMuzzleFlame.h"

#include <algorithm>
#include <cmath>

#include "Map/Ground.h"

#include "Sim/Misc/GlobalSynced.h"
#include "Game/GlobalUnsynced.h"
#include "Game/Camera.h"
#include "Rendering/GlobalRendering.h"
#include "Rendering/Env/Particles/ProjectileDrawer.h"
#include "Rendering/GL/RenderBuffers.h"
#include "Rendering/Textures/ColorMap.h"
#include "Rendering/Textures/TextureAtlas.h"
#include "Sim/Projectiles/ExpGenSpawnableMemberInfo.h"
#include "Sim/Projectiles/ProjectileHandler.h"
#include "System/creg/DefTypes.h"
#include "System/SpringMath.h"

#include "System/Misc/TracyDefs.h"

CR_BIND_DERIVED(CBitmapMuzzleFlame, CProjectile, )

CR_REG_METADATA(CBitmapMuzzleFlame,
(
	CR_MEMBER(invttl),
	CR_MEMBER_BEGINFLAG(CM_Config),
		CR_IGNORED(sideTexture),
		CR_IGNORED(frontTexture),
		CR_MEMBER(colorMap),
		CR_MEMBER(size),
		CR_MEMBER(length),
		CR_MEMBER(sizeGrowth),
		CR_MEMBER(ttl),
		CR_MEMBER(frontOffset),
		CR_MEMBER(particleSpeed),
		CR_MEMBER(particleSpeedSpread),
		CR_MEMBER(airdrag),
		CR_MEMBER(gravity),
		CR_MEMBER(fixedSideDir),
	CR_MEMBER_ENDFLAG(CM_Config),
	CR_SERIALIZER(Serialize)
))

CBitmapMuzzleFlame::CBitmapMuzzleFlame()
	: sideTexture(nullptr)
	, frontTexture(nullptr)
	, colorMap(nullptr)
	, size(0.0f)
	, length(0.0f)
	, sizeGrowth(0.0f)
	, frontOffset(0.0f)
	, particleSpeed(0.0f)
	, particleSpeedSpread(0.0f)
	, airdrag(0.0f)
	, gravity(0.0f, 0.0f, 0.0f)
	, ttl(0)
	, invttl(0.0f)
	, fixedSideDir(true)
{
	// set fields from super-classes
	useAirLos = true;
	checkCol  = false;
	deleteMe  = false;
}

void CBitmapMuzzleFlame::Serialize(creg::ISerializer* s)
{
	RECOIL_DETAILED_TRACY_ZONE;
	std::string sideName, frontName;
	if (s->IsWriting()) {
		sideName = projectileDrawer->textureAtlas->GetTextureName(sideTexture);
		frontName = projectileDrawer->textureAtlas->GetTextureName(frontTexture);
	}
	creg::GetType(sideName)->Serialize(s, &sideName);
	creg::GetType(frontName)->Serialize(s, &frontName);
	if (!s->IsWriting()) {
		sideTexture = projectileDrawer->textureAtlas->GetTexturePtr(sideName);
		frontTexture = projectileDrawer->textureAtlas->GetTexturePtr(frontName);
	}
}

float CBitmapMuzzleFlame::GetSizeScale(float life) const
{
	return 1.0f + sizeGrowth * (1.0f - Square(1.0f - life));
}

float CBitmapMuzzleFlame::GetDrawRadius() const
{
	// Negative dimensions reverse texture orientation; they still occupy space.
	// Compute this before culling, including growth while the effect is offscreen.
	const float life = (gs->frameNum - createFrame + globalRendering->timeOffset) * invttl;
	const float growth = GetSizeScale(life);
	const float halfWidth = std::fabs(size * growth);
	const float extent = std::fabs(length * growth) * dir.Length();
	const float sideRadius = std::hypot(halfWidth, extent);
	const float frontRadius = std::hypot(halfWidth, halfWidth) + std::fabs(frontOffset) * extent;
	return std::max(sideRadius, frontRadius);
}

void CBitmapMuzzleFlame::Draw()
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!UpdateAnimParams())
		return;

	UpdateRotation();

	const float3 drawPos = pos + speed * globalRendering->timeOffset;
	const float life = (gs->frameNum - createFrame + globalRendering->timeOffset) * invttl;
	const float growth = GetSizeScale(life);

	const float isize = size * growth;
	const float ilength = length * growth;

	unsigned char col[4];
	colorMap->GetColor(col, life);

	float3 fpos = drawPos + dir * frontOffset * ilength;

	float3 zdir;
	if (fixedSideDir) {
		zdir = (std::fabs(dir.dot(UpVector)) >= 0.99f) ? FwdVector : UpVector;
	}
	else {
		// make zdir look at drawPos, but then rotate around "dir" by 45 degree to create cross planes
		zdir = (drawPos - camera->GetPos()).rotate<false>(math::QUARTERPI, dir);
	}
	const float3 xdir = (dir.cross(zdir)).SafeANormalize();
	const float3 ydir = (dir.cross(xdir)).SafeANormalize();

	std::array<float3, 12> bounds = {
		  xdir * isize                ,
		  xdir * isize + dir * ilength,
		 -xdir * isize + dir * ilength,
		 -xdir * isize                ,

		  ydir * isize                ,
		  ydir * isize + dir * ilength,
		 -ydir * isize + dir * ilength,
		 -ydir * isize                ,

		 -xdir * isize + ydir * isize,
		  xdir * isize + ydir * isize,
		  xdir * isize - ydir * isize,
		 -xdir * isize - ydir * isize
	};

	if (math::fabs(rotVal) > 0.01f) {
		float3::rotate<false>(rotVal, dir, bounds);
	}

	if (IsValidTexture(sideTexture)) {
		AddEffectsQuad<2>(
			sideTexture->pageNum,
			{ drawPos + bounds[0], sideTexture->xstart, sideTexture->ystart, col },
			{ drawPos + bounds[1], sideTexture->xend  , sideTexture->ystart, col },
			{ drawPos + bounds[2], sideTexture->xend  , sideTexture->yend  , col },
			{ drawPos + bounds[3], sideTexture->xstart, sideTexture->yend  , col }
		);
		AddEffectsQuad<2>(
			sideTexture->pageNum,
			{ drawPos + bounds[4], sideTexture->xstart, sideTexture->ystart, col },
			{ drawPos + bounds[5], sideTexture->xend  , sideTexture->ystart, col },
			{ drawPos + bounds[6], sideTexture->xend  , sideTexture->yend  , col },
			{ drawPos + bounds[7], sideTexture->xstart, sideTexture->yend  , col }
		);
	}

	if (IsValidTexture(frontTexture)) {
		AddEffectsQuad<1>(
			frontTexture->pageNum,
			{ fpos + bounds[8 ], frontTexture->xstart, frontTexture->ystart, col },
			{ fpos + bounds[9 ], frontTexture->xend  , frontTexture->ystart, col },
			{ fpos + bounds[10], frontTexture->xend  , frontTexture->yend  , col },
			{ fpos + bounds[11], frontTexture->xstart, frontTexture->yend  , col }
		);
	}
}

void CBitmapMuzzleFlame::Update()
{
	RECOIL_DETAILED_TRACY_ZONE;
	deleteMe |= ((ttl--) == 0);

	pos += speed;
	speed += gravity;
	speed *= airdrag;
}

void CBitmapMuzzleFlame::Init(const CUnit* owner, const float3& offset)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// grab the dir length to stay compatible with the old behavior, where dir was unnormalized
	const float dirLen = dir.Length();
	length *= dirLen;

	speed = (particleSpeed + guRNG.NextFloat() * particleSpeedSpread) * dir;

	if likely(dirLen > float3::nrm_eps())
		dir /= dirLen;

	CProjectile::Init(owner, offset);

	invttl = 1.0f / ttl;

	validTextures[1] = IsValidTexture(frontTexture);
	validTextures[2] = IsValidTexture(sideTexture);
	validTextures[0] = validTextures[1] || validTextures[2];
}

int CBitmapMuzzleFlame::GetProjectilesCount() const
{
	RECOIL_DETAILED_TRACY_ZONE;
	return 2 * IsValidTexture(sideTexture) + 1 * IsValidTexture(frontTexture);
}

bool CBitmapMuzzleFlame::GetDynamicLightParams(
	float3& outPosA, float3& outPosB, float3& outColor,
	float& outRadius, float& outIntensity, bool& outIsCapsule
) const
{
	if (colorMap == nullptr || deleteMe || ttl <= 0 || invttl <= 0.0f)
		return false;
	const float curLife = 1.0f - static_cast<float>(ttl) * invttl;
	if (curLife < 0.0f || curLife >= 1.0f)
		return false;
	if (std::max(std::fabs(size), std::fabs(length)) < 18.0f)
		return false;

	unsigned char col[4] = { 0, 0, 0, 0 };
	colorMap->GetColor(col, curLife);
	const float maxC = static_cast<float>(std::max(col[0], std::max(col[1], col[2]))) * (1.0f / 255.0f);
	const float alpha = static_cast<float>(col[3]) * (1.0f / 255.0f);
	const float strength = std::max(maxC, alpha) * (1.0f - curLife * 0.65f);
	if (maxC < 0.18f || strength < 0.12f)
		return false;

	const float curScale = GetSizeScale(curLife);
	const float curSize = std::fabs(size * curScale);
	const float curLen = std::fabs(length * curScale);
	const float maxDim = std::max(curSize, curLen);
	const float gY = CGround::GetHeightReal(pos.x, pos.z, false);

	outPosA = pos + dir * std::max(0.0f, frontOffset * curLen);
	if (maxDim >= 150.0f) {
		outPosA.y = std::max(outPosA.y, gY + 68.0f);
		outIsCapsule = (curLen >= 65.0f);
		outPosB = outPosA + dir * std::min(curLen * 0.85f, 240.0f);
		outPosB.y = std::max(outPosB.y, outPosA.y + 160.0f);
	} else {
		outPosA.y = std::max(outPosA.y, gY + 14.0f);
		outIsCapsule = (curLen >= 65.0f);
		outPosB = outPosA + dir * std::min(curLen * 0.85f, 240.0f);
		outPosB.y = std::max(outPosB.y, gY + 26.0f);
	}

	outColor = float3(col[0] * (1.0f / 255.0f), col[1] * (1.0f / 255.0f), col[2] * (1.0f / 255.0f));
	if (maxDim >= 150.0f) {
		outRadius = std::clamp(std::max(curSize * 3.2f, curLen * 2.6f), 90.0f, 950.0f);
		outIntensity = std::clamp(strength * (2.4f + std::min(outRadius / 140.0f, 5.2f)), 0.4f, 9.5f);
	} else {
		outRadius = std::clamp(std::max(curSize * 1.45f, curLen * 1.35f), 90.0f, 520.0f);
		outIntensity = std::clamp(strength * (1.6f + std::min(outRadius / 200.0f, 2.0f)), 0.4f, 4.5f);
	}
	return true;
}


bool CBitmapMuzzleFlame::GetMemberInfo(SExpGenSpawnableMemberInfo& memberInfo)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (CProjectile::GetMemberInfo(memberInfo))
		return true;

	CHECK_MEMBER_INFO_PTR   (CBitmapMuzzleFlame, sideTexture,  projectileDrawer->textureAtlas->GetTexturePtr);
	CHECK_MEMBER_INFO_PTR   (CBitmapMuzzleFlame, frontTexture, projectileDrawer->textureAtlas->GetTexturePtr);
	CHECK_MEMBER_INFO_PTR   (CBitmapMuzzleFlame, colorMap, CColorMap::LoadFromDefString                     );
	CHECK_MEMBER_INFO_FLOAT (CBitmapMuzzleFlame, size               );
	CHECK_MEMBER_INFO_FLOAT (CBitmapMuzzleFlame, length             );
	CHECK_MEMBER_INFO_FLOAT (CBitmapMuzzleFlame, sizeGrowth         );
	CHECK_MEMBER_INFO_FLOAT (CBitmapMuzzleFlame, frontOffset        );
	CHECK_MEMBER_INFO_FLOAT (CBitmapMuzzleFlame, particleSpeed      );
	CHECK_MEMBER_INFO_FLOAT (CBitmapMuzzleFlame, particleSpeedSpread);
	CHECK_MEMBER_INFO_FLOAT (CBitmapMuzzleFlame, airdrag            );
	CHECK_MEMBER_INFO_FLOAT3(CBitmapMuzzleFlame, gravity            );
	CHECK_MEMBER_INFO_INT   (CBitmapMuzzleFlame, ttl                );
	CHECK_MEMBER_INFO_BOOL  (CBitmapMuzzleFlame, fixedSideDir       );

	return false;
}
