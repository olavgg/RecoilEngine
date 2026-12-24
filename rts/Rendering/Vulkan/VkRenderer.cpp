/*-------------------------------------------------------------------------
 *
 * VkRenderer.cpp
 *	  Implementation of the Zero-OpenGL Vulkan 1.4 world & HDR frame pipeline.
 *
 * Every frame flows through these clear, sequential stages:
 *	  1. Sync & Gather (CPU): apply config/HDR changes safely before opening
 *		 the command buffer, sync map/info/model buffers, gather visible
 *		 opaque units, features, under-construction units (separate batch
 *		 map so finished & nanoframe copies never collide), particles, ground
 *		 flashes, nano-spray, and dynamic lights (RecoilLights).
 *	  2. Pass 1 / 1b (Shadow & Water Reflection): draw the directional shadow
 *		 map (unless RTX shadows replace it) and planar water reflection.
 *	  3. Pass 2 (Opaque World G-Buffer): draw sky, terrain (mesh shader or
 *		 classic vertex fallback), solid units, and alpha-cutout features.
 *	  4. Pass 3 (Ray Tracing / Water): optional hardware RT shadows, GI, or
 *		 multi-bounce path tracing + SVGF denoising, followed by water.
 *	  5. Pass 3.5 (Transparent World): under-construction building holograms
 *		 (modelBuildPipe, alpha-blended, after lighting), particles and
 *		 nano-spray, and the layer of the ground flashes.
 *	  6. Pass 4 (Upscale & Post): DLSS SR/RR or built-in TAAU/post-process
 *		 writes the final world image (SDR RGBA8 or HDR FP16).
 *	  7. PresentSwapchain(): records offscreen FBO passes, 3D world overlays
 *		 (the ground flashes come after the widgets' scorch marks; with
 *		 overlaysInScene both are drawn between the ground and the units),
 *		 building placement ghosts, and 2D HUD (in HDR mode, 2D UI renders into
 *		 a dedicated RGBA8_UNORM presentUiImgs layer and is composited with
 *		 exact piecewise sRGB EOTF in vk_hdr_present.frag), then presents.
 *
 * Reload safety:
 *	  WorldDrawer::Kill() calls CVkRenderer::Kill(), which submits any open
 *	  command buffer so its fence is never left unsignaled, waits idle, and
 *	  calls FlushReloadTransient() to clear queued overlay/offscreen/GL4
 *	  state before destroying map-scoped render targets.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "VkRenderer.h"
#include "System/Config/ConfigHandler.h"
#include "System/Log/ILog.h"

CONFIG(bool, VulkanRenderer).defaultValue(false).safemodeValue(false).description("Enable Pure Zero-OpenGL Vulkan 1.4 renderer (requires restart)");
CONFIG(int,  VulkanQuality).defaultValue(3).minimumValue(0).maximumValue(3).description("Vulkan rendering quality preset: 0=Low (legacy/iGPU), 1=Medium, 2=High, 3=Ultra");
CONFIG(bool, VulkanRTXShadows).defaultValue(false).description("Enable hardware ray-traced sun shadows (requires VulkanRenderer + RT GPU)");
CONFIG(bool, VulkanRTXGI).defaultValue(false).description("Enable hardware ray-traced global illumination (requires VulkanRenderer + RT GPU)");
CONFIG(int,  VulkanRTXPathTracing).defaultValue(0).minimumValue(0).maximumValue(2).description("Hardware multi-bounce path tracing: 0=Off, 1=Fast, 2=Quality (per-triangle textured bounces + SVGF)");
CONFIG(int,  VulkanRecoilLights).defaultValue(1).minimumValue(0).maximumValue(2).description("RecoilLights many-lights tiled stochastic area/spot/beam lighting for Path Tracing: 0=Off, 1=Standard, 2=Cinematic");
CONFIG(int,  VulkanDLSS).defaultValue(0).minimumValue(0).maximumValue(4).description("Vulkan DLSS / Temporal Super-Resolution: 0=Off, 1=DLAA, 2=Quality, 3=Balanced, 4=Performance");
CONFIG(bool, VulkanDLSSRR).defaultValue(true).description("NVIDIA DLSS Ray Reconstruction AI denoiser for RTX Path Tracing");
CONFIG(bool, VulkanFrameGen).defaultValue(false).description("Enable Vulkan 2x motion-vector Frame Generation");
CONFIG(int,  VulkanNeuralTextures).defaultValue(0).minimumValue(0).maximumValue(3).description("Vulkan Neural Textures: 0=Off, 1=Balanced (~4x VRAM), 2=High Compression (~12x VRAM), 3=Super-Detail (Neural 2x Detail Enhance)");
CONFIG(bool, VulkanHDR).defaultValue(false).description("Enable native Vulkan HDR swapchain output (HDR10 ST.2084 / extended linear scRGB)");
CONFIG(int,  VulkanHDRPeakNits).defaultValue(1000).minimumValue(300).maximumValue(4000).description("HDR peak display brightness in nits (300..4000)");
CONFIG(float, VulkanFeatureBrightness).defaultValue(1.0f).minimumValue(0.0f).description("How much of their brightness trees and rocks keep. Set by the game when night falls, not meant to be saved.");
CONFIG(int,  VulkanHDRUINits).defaultValue(250).minimumValue(80).maximumValue(1000).description("HDR SDR/UI paper-white brightness in nits (80..1000)");

CVkRenderer vkRenderer;

#ifdef HEADLESS

CVkRenderer::CVkRenderer() = default;
CVkRenderer::~CVkRenderer() = default;
void CVkRenderer::Init() {}
void CVkRenderer::Kill() {}
void CVkRenderer::FlushReloadTransient() {}
void CVkRenderer::ShutdownAll() {}
const char* CVkRenderer::GetVulkanLoaderPath() { return nullptr; }
bool CVkRenderer::InitZeroGLContext(struct SDL_Window*, uint32_t, uint32_t) { return false; }
bool CVkRenderer::PresentSwapchain() { return false; }
bool CVkRenderer::HasNativeSwapchain() const { return false; }
bool CVkRenderer::GetZeroGLShadowViewMatrix(CMatrix44f&) const { return false; }
void CVkRenderer::QueueGhostModel(const S3DModel*, const CMatrix44f&, const float[4], int) {}
uint32_t CVkRenderer::ResolveGLTexToBindlessSlot(uint32_t, uint32_t fallbackSlot) const { return fallbackSlot; }
bool CVkRenderer::ReadbackScreenPixels(int, int, uint32_t, uint32_t, void*) { return false; }
bool CVkRenderer::ReadbackScreenDepth(int, int, uint32_t, uint32_t, float*) { return false; }
void CVkRenderer::ConfigNotify(const std::string&, const std::string&) {}
void CVkRenderer::OnMapChanged() {}
void CVkRenderer::NotifyTransformsChanged() {}
void CVkRenderer::NotifyHeightMapChanged() {}
void CVkRenderer::NotifyHeightMapChanged(int, int, int, int) {}
void CVkRenderer::NotifyMapSquareTextureChanged(int, int, unsigned int) {}
void CVkRenderer::NotifyMapShadingTextureChanged() {}
void CVkRenderer::NotifySunOrShadingChanged() {}
bool CVkRenderer::RenderWorld() { return false; }
bool CVkRenderer::HandlesShadows() const { return false; }
void CVkRenderer::NotifyWidgetSharpening() {}
void CVkRenderer::NotifySceneDepthUse() {}
void CVkRenderer::NotifyMapDepthUse() {}
void CVkRenderer::NotifyModelDepthUse() {}
bool CVkRenderer::HasWidgetGbuffer() const { return false; }
bool CVkRenderer::WillHaveWidgetGbuffer() const { return false; }
void CVkRenderer::NotifyWidgetGbufferUse(uint32_t) {}
bool CVkRenderer::WillPathTraceQuality() const { return false; }
void CVkRenderer::QueueWidgetLights(const WidgetLightGroup&, const WidgetLight*) {}
void CVkRenderer::QueueFire(float, const FireParticle*, uint32_t) {}
bool CVkRenderer::IsPresentTargetHdr() const { return false; }

#else

#include "Shaders/VkEmbeddedShaders.h"
#include "VkGLShim.h"

#include "Game/Camera.h"
#include "Rendering/Env/IGroundDecalDrawer.h"
#include "Game/GlobalUnsynced.h"
#include "Map/BaseGroundDrawer.h"
#include "Map/BaseGroundTextures.h"
#include "Map/Ground.h"
#include "Map/MapInfo.h"
#include "Map/MetalMap.h"
#include "Map/ReadMap.h"
#include "Map/SMF/SMFGroundTextures.h"
#include "Map/SMF/SMFReadMap.h"
#include "Rendering/Common/ModelDrawerHelpers.h"
#include "Rendering/Env/CubeMapHandler.h"
#include "Rendering/Env/ISky.h"
#include "Rendering/Env/MapRendering.h"
#include "Rendering/Env/NanoParticles/NanoParticleConfig.h"
#include "Rendering/Env/NanoParticles/NanoParticleRenderer.h"
#include "Rendering/Env/Particles/Classes/SimpleParticleSystem.h"
#include "Rendering/Env/Particles/ProjectileDrawer.h"
#include "Rendering/Env/SkyLight.h"
#include "Rendering/Env/SunLighting.h"
#include "Rendering/Env/WaterRendering.h"
#include "Rendering/Features/FeatureDrawer.h"
#include "Rendering/GL/VertexArrayTypes.h"
#include "Rendering/GlobalRendering.h"
#include "Rendering/VerticalSync.h"
#include "Rendering/GroundFlash.h"
#include "Rendering/Map/InfoTexture/IInfoTextureHandler.h"
#include "Rendering/Map/InfoTexture/InfoTexture.h"
#include "Rendering/Models/3DModel.hpp"
#include "Rendering/Models/3DModelPiece.hpp"
#include "Rendering/Models/3DModelVAO.hpp"
#include "Rendering/Models/LocalModelPiece.hpp"
#include "Rendering/Models/ModelsMemStorage.h"
#include "Rendering/ModelsDataUploader.h"
#include "Rendering/Textures/3DOTextureHandler.h"
#include "Rendering/Textures/S3OTextureHandler.h"
#include "Rendering/Textures/TextureAtlas.h"
#include "Rendering/Units/UnitDrawer.h"
#include "Sim/Features/Feature.h"
#include "Sim/Features/FeatureDef.h"
#include "Sim/Features/FeatureHandler.h"
#include "Sim/Misc/GlobalConstants.h"
#include "Sim/Misc/GlobalSynced.h"
#include "Sim/Misc/LosHandler.h"
#include "Sim/Misc/ModInfo.h"
#include "Sim/Misc/TeamHandler.h"
#include "Sim/Projectiles/PieceProjectile.h"
#include "Sim/Projectiles/Projectile.h"
#include "Sim/Projectiles/ProjectileHandler.h"
#include "Sim/Projectiles/WeaponProjectiles/WeaponProjectile.h"
#include "Sim/Units/Scripts/UnitScript.h"
#include "Sim/Units/Unit.h"
#include "Sim/Units/UnitDef.h"
#include "Sim/Weapons/WeaponDef.h"
#include "System/FileSystem/DataDirLocater.h"
#include "System/FileSystem/FileHandler.h"
#include "System/Matrix44f.h"
#include "System/Simd/SimdDispatch.h"
#include "System/Threading/ThreadPool.h"

#include <SDL_video.h>
#include <algorithm>
#include <bit>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <functional>
#include <sstream>
#ifndef _WIN32
#include <limits.h>
#include <unistd.h>
#endif

using namespace RecoilVk;


static void CopyMat4(float dst[16], const CMatrix44f& src)
{
	std::memcpy(dst, &src.m[0], sizeof(float) * 16u);
}

// View-projection matrices mix map-sized translations with a tiny near plane; inverting them in float32 shifts
// reconstructed positions by up to an elmo, differently for every camera position
static bool InvertToDouble(const CMatrix44f& mat, double (&a)[4][8])
{
	for (int row = 0; row < 4; ++row) {
		for (int col = 0; col < 4; ++col) {
			a[row][col] = mat.m[col * 4 + row];
			a[row][col + 4] = (row == col) ? 1.0 : 0.0;
		}
	}
	for (int col = 0; col < 4; ++col) {
		int pivot = col;
		for (int row = col + 1; row < 4; ++row) {
			if (std::abs(a[row][col]) > std::abs(a[pivot][col]))
				pivot = row;
		}
		if (a[pivot][col] == 0.0)
			return false;
		std::swap(a[pivot], a[col]);
		const double invPivot = 1.0 / a[col][col];
		for (double& v : a[col])
			v *= invPivot;
		for (int row = 0; row < 4; ++row) {
			if (row == col)
				continue;
			const double factor = a[row][col];
			for (int k = 0; k < 8; ++k)
				a[row][k] -= factor * a[col][k];
		}
	}
	return true;
}

static CMatrix44f InvertPrecise(const CMatrix44f& mat)
{
	double a[4][8];
	if (!InvertToDouble(mat, a))
		return mat.Invert();
	CMatrix44f inv;
	for (int row = 0; row < 4; ++row) {
		for (int col = 0; col < 4; ++col)
			inv.m[col * 4 + row] = static_cast<float>(a[row][col + 4]);
	}
	return inv;
}

// Maps clip space of one camera to that of another
static CMatrix44f ReprojectionMatrix(const CMatrix44f& fromViewProj, const CMatrix44f& toViewProj)
{
	double a[4][8];
	CMatrix44f res;
	if (!InvertToDouble(fromViewProj, a))
		return res;
	for (int row = 0; row < 4; ++row) {
		for (int col = 0; col < 4; ++col) {
			double sum = 0.0;
			for (int k = 0; k < 4; ++k)
				sum += toViewProj.m[k * 4 + row] * a[k][col + 4];
			res.m[col * 4 + row] = static_cast<float>(sum);
		}
	}
	return res;
}

// Convert OpenGL camera projection matrix to Vulkan clip space:
//  - Y flipped (top = -1, bottom = +1)
//  - Z in [0, 1] (RecoilEngine already uses [0, 1] when supportClipSpaceControl is true)
static CMatrix44f BuildVulkanProjMatrix(const CMatrix44f& glProj, float jitterX, float jitterY)
{
	CMatrix44f p = glProj;
	if (!globalRendering->supportClipSpaceControl) {
		// Remap GL NDC z in [-1, 1] -> Vulkan z in [0, 1]: z' = 0.5*z + 0.5*w
		for (int col = 0; col < 4; ++col) {
			p.m[col * 4 + 2] = 0.5f * p.m[col * 4 + 2] + 0.5f * p.m[col * 4 + 3];
		}
	}
	// Flip Y row (row 1 of column-major matrix) for Vulkan top-down clip space
	p.m[1]  = -p.m[1];
	p.m[5]  = -p.m[5];
	p.m[9]  = -p.m[9];
	p.m[13] = -p.m[13];

	// Apply sub-pixel Halton jitter in NDC to column 2 (multiplies z_view, i.e., clip.w for perspective)
	// More generally: x' = x + jitterX * w => row0 += jitterX * row3
	if (jitterX != 0.0f || jitterY != 0.0f) {
		for (int col = 0; col < 4; ++col) {
			p.m[col * 4 + 0] += jitterX * p.m[col * 4 + 3];
			p.m[col * 4 + 1] += jitterY * p.m[col * 4 + 3];
		}
	}
	return p;
}

// A convex polygon that planes cut pieces off. A quad cut by six planes has at most ten corners.
struct ClipPolygon {
	float3 points[16];
	uint32_t count = 0u;

	// Keeps the side the plane's normal points to
	void Clip(const float3& normal, float dist)
	{
		float3 kept[16];
		uint32_t keptCount = 0u;
		for (uint32_t i = 0u; i < count; ++i) {
			const float3& a = points[i];
			const float3& b = points[(i + 1u) % count];
			const float da = normal.dot(a) + dist;
			const float db = normal.dot(b) + dist;
			if (da >= 0.0f && keptCount < 16u)
				kept[keptCount++] = a;
			if ((da >= 0.0f) != (db >= 0.0f) && keptCount < 16u)
				kept[keptCount++] = a + (b - a) * (da / (da - db));
		}
		std::copy_n(kept, keptCount, points);
		count = keptCount;
	}
};

// Corners in the order of CCamera's FRUSTUM_POINT_*
using HexahedronCorners = std::array<float3, 8>;
static constexpr uint8_t HEXAHEDRON_FACES[6][4] = { {0, 1, 2, 3}, {4, 5, 6, 7}, {0, 3, 7, 4}, {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 2, 6, 7} };

static HexahedronCorners BoxCorners(const float3& mins, const float3& maxs)
{
	return {
		float3(mins.x, mins.y, mins.z), float3(maxs.x, mins.y, mins.z), float3(maxs.x, maxs.y, mins.z), float3(mins.x, maxs.y, mins.z),
		float3(mins.x, mins.y, maxs.z), float3(maxs.x, mins.y, maxs.z), float3(maxs.x, maxs.y, maxs.z), float3(mins.x, maxs.y, maxs.z),
	};
}

// Calls func with every corner of the volume two hexahedra have in common
template<typename TFunc>
static void ForEachIntersectionCorner(const HexahedronCorners& first, const HexahedronCorners& second, TFunc&& func)
{
	for (const auto& [shape, other] : { std::pair(&first, &second), std::pair(&second, &first) }) {
		float3 center;
		for (const float3& corner : *other)
			center += corner * 0.125f;
		float4 planes[6];
		for (uint32_t i = 0u; i < 6u; ++i) {
			const float3& corner = (*other)[HEXAHEDRON_FACES[i][0]];
			// The diagonals, as a frustum's near side can be tiny
			const float3 d1 = (*other)[HEXAHEDRON_FACES[i][2]] - corner;
			const float3 d2 = (*other)[HEXAHEDRON_FACES[i][3]] - (*other)[HEXAHEDRON_FACES[i][1]];
			float3 normal = d1.cross(d2).SafeNormalize();
			if (normal.dot(center - corner) < 0.0f)
				normal = -normal;
			planes[i] = float4(normal, -normal.dot(corner));
		}
		for (const auto& face : HEXAHEDRON_FACES) {
			ClipPolygon poly;
			poly.count = 4u;
			for (uint32_t i = 0u; i < 4u; ++i)
				poly.points[i] = (*shape)[face[i]];
			for (const float4& plane : planes)
				poly.Clip(plane, plane.w);
			std::for_each_n(poly.points, poly.count, func);
		}
	}
}

struct ShadowFit {
	CMatrix44f viewProj;
	float2 casterMins, casterMaxs; // XZ bounds of the terrain whose shadow can reach the view
	float  texelSize  = 1.0f; // in elmos
	float  depthRange = 1.0f; // in elmos
};

// Fits the shadow map to the visible part of the map like CShadowHandler, but keeps its orientation and snaps it to
// whole texels, so that shadow edges don't crawl while the camera moves
static ShadowFit FitShadowMap(const CCamera* cam, const float3& sunDir, uint32_t shadowMapRes)
{
	const float3 L = float3(sunDir).SafeNormalize();
	float3 xDir = (std::fabs(L.x) < std::fabs(L.z)) ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f);
	xDir = (xDir - L * xDir.dot(L)).SafeNormalize();
	const float3 yDir = xDir.cross(L); // down, like in Vulkan's clip space

	const float3 mapMins(0.0f, readMap->GetCurrMinHeight() - 10.0f, 0.0f);
	const float3 mapMaxs(mapDims.mapx * SQUARE_SIZE, readMap->GetCurrMaxHeight() + 100.0f, mapDims.mapy * SQUARE_SIZE);
	const HexahedronCorners mapBox = BoxCorners(mapMins, mapMaxs);

	HexahedronCorners frustum;
	for (uint32_t i = 0u; i < 8u; ++i)
		frustum[i] = cam->GetFrustumVert(i);

	float2 mins(std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
	float2 maxs = mins * -1.0f;
	ForEachIntersectionCorner(frustum, mapBox, [&](const float3& p) {
		mins = float2(std::min(mins.x, xDir.dot(p)), std::min(mins.y, yDir.dot(p)));
		maxs = float2(std::max(maxs.x, xDir.dot(p)), std::max(maxs.y, yDir.dot(p)));
	});
	if (mins.x >= maxs.x || mins.y >= maxs.y) {
		// No map in sight
		const float2 center(xDir.dot(cam->GetPos()), yDir.dot(cam->GetPos()));
		mins = center - float2(1000.0f, 1000.0f);
		maxs = center + float2(1000.0f, 1000.0f);
	}

	// Sizes in steps of 9%, so that zooming doesn't change the texel grid each frame
	const auto quantize = [](float size) { return std::exp2(std::ceil(std::log2(std::max(size, 256.0f) * 1.01f) * 8.0f) * 0.125f); };
	const float2 size(quantize(maxs.x - mins.x), quantize(maxs.y - mins.y));
	const float2 texel = size * (1.0f / static_cast<float>(std::max(1u, shadowMapRes)));
	mins.x = std::floor((mins.x + maxs.x - size.x) * 0.5f / texel.x) * texel.x;
	mins.y = std::floor((mins.y + maxs.y - size.y) * 0.5f / texel.y) * texel.y;
	maxs = mins + size;

	float minDepth = std::numeric_limits<float>::max();
	float maxDepth = -minDepth;
	for (const float3& corner : mapBox) {
		minDepth = std::min(minDepth, -L.dot(corner));
		maxDepth = std::max(maxDepth, -L.dot(corner));
	}
	minDepth -= 1500.0f; // aircraft

	ShadowFit fit;
	fit.texelSize = std::max(texel.x, texel.y);
	fit.depthRange = maxDepth - minDepth;
	float* m = fit.viewProj.m;
	const auto setRow = [m](uint32_t row, const float3& dir, float scale, float offset) {
		m[row] = dir.x * scale;
		m[row + 4u] = dir.y * scale;
		m[row + 8u] = dir.z * scale;
		m[row + 12u] = offset;
	};
	setRow(0u, xDir, 2.0f / size.x, -2.0f * mins.x / size.x - 1.0f);
	setRow(1u, yDir, 2.0f / size.y, -2.0f * mins.y / size.y - 1.0f);
	setRow(2u, -L, 1.0f / fit.depthRange, -minDepth / fit.depthRange);
	setRow(3u, ZeroVector, 0.0f, 1.0f);

	HexahedronCorners lightBox = BoxCorners(float3(mins.x, mins.y, minDepth), float3(maxs.x, maxs.y, maxDepth));
	for (float3& corner : lightBox)
		corner = xDir * corner.x + yDir * corner.y - L * corner.z;
	fit.casterMins = float2(mapMaxs.x, mapMaxs.z);
	fit.casterMaxs = float2(0.0f, 0.0f);
	ForEachIntersectionCorner(lightBox, mapBox, [&](const float3& p) {
		fit.casterMins = float2(std::min(fit.casterMins.x, p.x), std::min(fit.casterMins.y, p.z));
		fit.casterMaxs = float2(std::max(fit.casterMaxs.x, p.x), std::max(fit.casterMaxs.y, p.z));
	});
	return fit;
}

struct VkQualityProfile {
	float    renderScale;         // Applied when DLSS=Off (Low=0.75, Medium=0.85, High/Ultra=1.0)
	uint32_t shadowMapSize;       // 0=Off, else the limit for the engine's ShadowMapSize setting
	bool     shadowEvery2ndFrame; // Update shadow map every 2nd frame on Medium
	uint32_t waterReflSize;       // 0=Off, 256=Medium, 512=High/Ultra
	bool     waterReflTerrain;    // Draw terrain into water reflection pass
	bool     waterBlurRefl;       // 8-tap blurred water reflection
	bool     waterShore;          // Shorewave foam + coastmap sampling
	bool     waterRefractDistort; // Distorted screen-space refraction
	bool     terrainNormals;      // Map normals
	bool     terrainFullDetail;   // Blend normals, splat normals, sky-refl-mod
	bool     allowExtraEffects;   // Allow RTX, FrameGen, Neural Super-Detail
	uint32_t maxDecals;           // Max visible ground decals per frame
	size_t   maxParticleVerts;    // Particle vertex cap (4 verts/quad)
	size_t   maxParticleIndcs;    // Particle index cap (6 indices/quad)
	size_t   maxNanoParticles;    // Nano-spray instance cap
	uint32_t anisoTier;           // 0=1x, 1=4x, 2=8x, 3=16x
};

VkQualityProfile GetQualityProfile(int quality)
{
	switch (std::clamp(quality, 0, 3)) {
		case 0: // Low — legacy Vulkan 1.2/1.3 GPUs & low-VRAM integrated graphics
			return { 0.75f, 0u, false, 0u, false, false, false, false, false, false, false, 0u, 16384u, 24576u, 1024u, 0u };
		case 1: // Medium — older discrete GPUs (GTX 750 Ti / 960 / 1050 / RX 460 / Vega 8)
			return { 0.85f, 2048u, true, 256u, false, false, true, true, true, false, false, 512u, 49152u, 73728u, 4096u, 1u };
		case 2: // High — balanced fidelity & performance
			return { 1.0f, 8192u, false, 512u, true, false, true, true, true, true, true, 4096u, 98304u, 147456u, 8192u, 2u };
		case 3: // Ultra — default full fidelity
		default:
			return { 1.0f, 8192u, false, 512u, true, true, true, true, true, true, true, 4096u, 131072u, 196608u, 65536u, 3u };
	}
}

CVkRenderer::CVkRenderer() = default;

CVkRenderer::~CVkRenderer()
{
	ShutdownAll();
}

void CVkRenderer::Init()
{
	if (!configRegistered) {
		// Switching OpenGL <-> Vulkan requires a restart; keep Vulkan inactive in OpenGL sessions.
		enabledConfig        = zeroGlMode && configHandler->GetBool("VulkanRenderer");
		qualityConfig        = std::clamp(configHandler->GetInt("VulkanQuality"), 0, 3);
		rtxShadowsConfig     = configHandler->GetBool("VulkanRTXShadows");
		rtxGiConfig          = configHandler->GetBool("VulkanRTXGI");
		rtxPathTracingConfig = std::clamp(configHandler->GetInt("VulkanRTXPathTracing"), 0, 2);
		recoilLightsConfig     = std::clamp(configHandler->GetInt("VulkanRecoilLights"), 0, 2);
		dlssModeConfig       = configHandler->GetInt("VulkanDLSS");
		dlssRrConfig         = configHandler->GetBool("VulkanDLSSRR");
		frameGenConfig       = configHandler->GetBool("VulkanFrameGen");
		neuralTexModeConfig  = std::clamp(configHandler->GetInt("VulkanNeuralTextures"), 0, 3);
		hdrConfig            = configHandler->GetBool("VulkanHDR");
		hdrPeakNitsConfig    = static_cast<float>(std::clamp(configHandler->GetInt("VulkanHDRPeakNits"), 300, 4000));
		hdrUiNitsConfig      = static_cast<float>(std::clamp(configHandler->GetInt("VulkanHDRUINits"), 80, 1000));
		featureBrightnessConfig = configHandler->GetFloat("VulkanFeatureBrightness");

		configHandler->NotifyOnChange(this, {
			"VulkanFeatureBrightness",
			"VulkanRenderer",
			"VulkanQuality",
			"VulkanRTXShadows",
			"VulkanRTXGI",
			"VulkanRTXPathTracing",
			"VulkanRecoilLights",
			"VulkanDLSS",
			"VulkanDLSSRR",
			"VulkanFrameGen",
			"VulkanNeuralTextures",
			"VulkanHDR",
			"VulkanHDRPeakNits",
			"VulkanHDRUINits"
		});
		configRegistered = true;
	}

	if (zeroGlMode && enabledConfig && !initialized && !initFailed) {
		EnsureInitialized();
	}
}

const char* CVkRenderer::GetVulkanLoaderPath()
{
#ifndef _WIN32
	static std::string cachedPath;
	if (!cachedPath.empty())
		return cachedPath.c_str();
	if (const char* loaded = ctx.fn.GetLoadedLibraryPath(); loaded != nullptr && loaded[0] != '\0') {
		cachedPath = loaded;
		return cachedPath.c_str();
	}
	char exePath[PATH_MAX]{};
	const ssize_t exeLen = ::readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
	if (exeLen > 0) {
		exePath[exeLen] = '\0';
		std::string exeDir(exePath);
		const size_t slash = exeDir.find_last_of('/');
		if (slash != std::string::npos) {
			exeDir.resize(slash);
			const std::string bundledLib = exeDir + "/lib/libvulkan.so.1";
			if (::access(bundledLib.c_str(), R_OK) == 0) {
				cachedPath = bundledLib;
				return cachedPath.c_str();
			}
			const std::string bundledRoot = exeDir + "/libvulkan.so.1";
			if (::access(bundledRoot.c_str(), R_OK) == 0) {
				cachedPath = bundledRoot;
				return cachedPath.c_str();
			}
		}
	}
#endif
	return nullptr;
}

bool CVkRenderer::InitZeroGLContext(SDL_Window* vulkanWindow, uint32_t w, uint32_t h)
{
	Init();
	zeroGlMode = true;
	enabledConfig = true;
	if (!EnsureInitialized()) {
		ShutdownAll();
		zeroGlMode = false;
		enabledConfig = false;
		initFailed = true;
		return false;
	}
	const int vsync = configHandler->GetInt("VSync");
	swapchain.SetHdrConfig(ctx, hdrConfig, hdrPeakNitsConfig, hdrUiNitsConfig);
	if (!swapchain.InitZeroGL(ctx, vulkanWindow, w, h, vsync)) {
		ShutdownAll();
		zeroGlMode = false;
		enabledConfig = false;
		initFailed = true;
		return false;
	}
	if (!EnsurePresentTarget(swapchain.swapExtent.width, swapchain.swapExtent.height)) {
		ShutdownAll();
		zeroGlMode = false;
		enabledConfig = false;
		initFailed = true;
		return false;
	}
	gl4Runtime.Init(ctx);
	texCache.BeginFrameUploads(ctx, ctx.frameIndex);
	overlay.BeginFrame(ctx.frameIndex);
	gl4Runtime.BeginFrame(ctx, ctx.frameIndex);
	cmdOpenThisFrame = false;
	presentImgHasWorld = false;
	return true;
}

bool CVkRenderer::EnsurePresentTarget(uint32_t w, uint32_t h)
{
	if (w == 0 || h == 0)
		return false;
	const bool wantHdrTarget = swapchain.IsHdrActive();
	bool allPresentReady = (presentHdrAllocated == wantHdrTarget)
		&& (dummyZeroGlDepthImg.image != VK_NULL_HANDLE)
		&& (dummyZeroGlNormImg.image != VK_NULL_HANDLE);
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT && allPresentReady; ++i) {
		allPresentReady = (presentColorImgs[i].image != VK_NULL_HANDLE)
			&& (presentHdrImgs[i].image != VK_NULL_HANDLE)
			&& (presentUiImgs[i].image != VK_NULL_HANDLE)
			&& (presentColorImgs[i].extent.width == w && presentColorImgs[i].extent.height == h);
	}
	if (allPresentReady)
		return true;

	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	auto cleanupPresent = [&]() {
		hasValidPresentSlot = false;
		for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
			DestroyImage(ctx, presentColorImgs[i]);
			DestroyImage(ctx, presentHdrImgs[i]);
			DestroyImage(ctx, presentUiImgs[i]);
			presentSlotLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
			uiSlotLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
		}
		DestroyImage(ctx, coveredOverlayImg);
		DestroyImage(ctx, dummyZeroGlDepthImg);
		DestroyImage(ctx, dummyZeroGlNormImg);
		DestroyImage(ctx, subViewColorImg);
		DestroyImage(ctx, subViewHdrImg);
		presentHdrAllocated = false;
		ClearDescWriteCache();
	};
	cleanupPresent();

	const VkImageUsageFlags presUsage =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT
		| VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	const VkImageUsageFlags uiUsage =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
		| VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	const VkExtent2D hdrExtent = wantHdrTarget ? VkExtent2D{ w, h } : VkExtent2D{ 1u, 1u };
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		if (!CreateImage2D(ctx, { w, h }, VK_FORMAT_R8G8B8A8_UNORM, presUsage, VK_IMAGE_ASPECT_COLOR_BIT, presentColorImgs[i], false, 1)
		 || !CreateImage2D(ctx, hdrExtent, VK_FORMAT_R16G16B16A16_SFLOAT, presUsage, VK_IMAGE_ASPECT_COLOR_BIT, presentHdrImgs[i], false, 1)
		 || !CreateImage2D(ctx, hdrExtent, VK_FORMAT_R8G8B8A8_UNORM, uiUsage, VK_IMAGE_ASPECT_COLOR_BIT, presentUiImgs[i], false, 1)) {
			cleanupPresent();
			return false;
		}
	}
	if (!CreateImage2D(ctx, { w, h }, wantHdrTarget ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM,
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, coveredOverlayImg, false, 1)) {
		cleanupPresent();
		return false;
	}
	presentHdrAllocated = wantHdrTarget;
	// Tiny 1x1 dummy storage images for vk_post.comp unused bindings 8/9 in Zero-GL mode (zero bandwidth!)
	if (!CreateImage2D(ctx, { 1, 1 }, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, dummyZeroGlDepthImg, false, 1)
	 || !CreateImage2D(ctx, { 1, 1 }, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, dummyZeroGlNormImg, false, 1)) {
		cleanupPresent();
		return false;
	}

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd != VK_NULL_HANDLE) {
		for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
			ctx.TransitionImage(cmd, presentColorImgs[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT);
			ctx.TransitionImage(cmd, presentHdrImgs[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT);
			ctx.TransitionImage(cmd, presentUiImgs[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		}
		ctx.TransitionImage(cmd, dummyZeroGlDepthImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		ctx.TransitionImage(cmd, dummyZeroGlNormImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		ctx.EndOneShot(cmd);
	}
	hasValidPresentSlot = false;
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		presentSlotLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
		uiSlotLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
	}
	UpdatePresentTargetDescriptors();
	return true;
}

bool CVkRenderer::EnsureSubViewTargets(uint32_t w, uint32_t h)
{
	if (w == 0 || h == 0)
		return false;
	if (subViewColorImg.image != VK_NULL_HANDLE
	 && subViewHdrImg.image != VK_NULL_HANDLE
	 && subViewColorImg.extent.width == w && subViewColorImg.extent.height == h)
		return true;

	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	DestroyImage(ctx, subViewColorImg);
	DestroyImage(ctx, subViewHdrImg);
	ClearDescWriteCache();

	const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	if (!CreateImage2D(ctx, { w, h }, VK_FORMAT_R8G8B8A8_UNORM, usage, VK_IMAGE_ASPECT_COLOR_BIT, subViewColorImg, false, 1)
	 || !CreateImage2D(ctx, { w, h }, VK_FORMAT_R16G16B16A16_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, subViewHdrImg, false, 1))
		return false;

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd != VK_NULL_HANDLE) {
		ctx.TransitionImage(cmd, subViewColorImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		ctx.TransitionImage(cmd, subViewHdrImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		ctx.EndOneShot(cmd);
	}
	hasValidPresentSlot = false;
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		presentSlotLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
		uiSlotLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
	}
	return true;
}

uint32_t CVkRenderer::ResolveGLTexToBindlessSlot(uint32_t glTexId, uint32_t fallbackSlot) const
{
	if (zeroGlMode && VkGLShim::IsActive())
		return VkGLShim::GetBindlessSlot(static_cast<GLuint>(glTexId), fallbackSlot);
	return fallbackSlot;
}

static float HalfBitsToFloat(uint16_t h)
{
	const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
	uint32_t exp = (h >> 10u) & 0x1Fu;
	uint32_t mant = h & 0x03FFu;
	uint32_t bits = 0u;
	if (exp == 0u) {
		if (mant == 0u) {
			bits = sign;
		} else {
			while ((mant & 0x0400u) == 0u) { mant <<= 1u; --exp; }
			mant &= 0x03FFu;
			bits = sign | ((exp + 113u) << 23u) | (mant << 13u);
		}
	} else if (exp == 31u) {
		bits = sign | 0x7F800000u | (mant << 13u);
	} else {
		bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
	}
	float f = 0.0f;
	std::memcpy(&f, &bits, sizeof(f));
	return f;
}

namespace {

// Mirrors vk_depth_resolve.frag
enum DepthResolveFlags : uint32_t {
	DEPTH_RESOLVE_MODELS_NEAR = 1u,
	DEPTH_RESOLVE_MODELS_FAR  = 2u,
	DEPTH_RESOLVE_REPROJECT   = 4u,
	DEPTH_RESOLVE_FLIP_Y      = 8u,
	DEPTH_RESOLVE_REUSE       = 16u,
	DEPTH_RESOLVE_PARTICLES   = 32u,
	DEPTH_RESOLVE_SCENE_BEHIND = 64u,
	DEPTH_RESOLVE_GRASS       = 128u,
	DEPTH_RESOLVE_ONLY_MODELS = 256u,
};
struct DepthResolvePC {
	float reprojection[16];
	uint32_t flags;
};

struct LightGlowPC {
	int32_t viewOffset[2];
	uint32_t isGenerated;
	uint32_t hasParticles;
	uint32_t hasFlashes;
};

} // namespace

// The light of the sun and the sky for vk_linear_light.glsl. They come out such that level ground, in the sun as well as
// in a shadow, gets the same brightness as from the colours that OpenGL adds up without linearizing them.
static void SetLinearLight(VkFrameUBO& ubo)
{
	constexpr float GAMMA = 2.2f;
	constexpr float TERRAIN_SCALE = 210.0f / 255.0f; // SMF_INTENSITY_MULT
	constexpr float MODEL_SCALE = 1.4f;              // MODEL_LIGHT_GAIN in vk_linear_light.glsl, gamma encoded
	const float sunHeight = std::max(ubo.sunDir[1], 0.25f);

	const auto convert = [&](const float* sun, const float* ambient, float shadowDensity, float scale, float* linearSun, float* linearAmbient) {
		for (int i = 0; i < 3; ++i) {
			const float sunlit = scale * (ambient[i] + sun[i] * sunHeight);
			// Half of what OpenGL lets through its shadows is taken for light from the sky
			const float shadowed = scale * (ambient[i] + 0.5f * sun[i] * sunHeight * (1.0f - std::clamp(shadowDensity, 0.0f, 1.0f)));
			linearAmbient[i] = std::pow(std::max(shadowed, 0.0f), GAMMA);
			linearSun[i] = std::max(std::pow(std::max(sunlit, 0.0f), GAMMA) - linearAmbient[i], 0.0f) / sunHeight;
		}
	};
	const auto luma = [](const float* color) { return color[0] * 0.2126f + color[1] * 0.7152f + color[2] * 0.0722f; };
	const float* modelSun = (luma(ubo.sunSpecularModel) > luma(ubo.sunDiffuseModel)) ? ubo.sunSpecularModel : ubo.sunDiffuseModel; // see vk_model.frag
	convert(ubo.sunDiffuseMap, ubo.sunAmbientMap, ubo.sunDiffuseMap[3], TERRAIN_SCALE, ubo.linearSunMap, ubo.linearAmbientMap);
	convert(modelSun, ubo.sunAmbientModel, ubo.sunAmbientMap[3], MODEL_SCALE, ubo.linearSunModel, ubo.linearAmbientModel);
	// The eye adapts to a bright day
	ubo.linearSunMap[3] = std::clamp(0.2f / std::max(luma(ubo.linearAmbientMap) + luma(ubo.linearSunMap) * sunHeight, 1e-3f), 0.25f, 1.0f);
}

// OpenGL's framebuffer, which clamps whatever is drawn into it, unless something needs the range beyond
static constexpr VkFormat GetSceneColorFormat(bool needsHighRange)
{
	return needsHighRange ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
}

VkFormat CVkRenderer::GetParticleLayerFormat() const
{
	auto getFormatProps = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
		ctx.fn.vkGetInstanceProcAddr(ctx.instance, "vkGetPhysicalDeviceFormatProperties"));
	VkFormatProperties props{};
	if (getFormatProps != nullptr)
		getFormatProps(ctx.physicalDevice, VK_FORMAT_R16G16B16A16_UNORM, &props);
	constexpr VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
	return ((props.optimalTilingFeatures & needed) == needed) ? VK_FORMAT_R16G16B16A16_UNORM : VK_FORMAT_R16G16B16A16_SFLOAT;
}

void CVkRenderer::DrawDepthResolve(VkCommandBuffer cb, uint32_t fi, VkPipeline pipe, uint32_t flags)
{
	DepthResolvePC pc{};
	pc.flags = flags & (DEPTH_RESOLVE_PARTICLES | DEPTH_RESOLVE_SCENE_BEHIND);
	if (lastFrameWasGenerated) {
		CMatrix44f renderedVp;
		std::memcpy(&renderedVp.m[0], prevViewProjMat, sizeof(prevViewProjMat));
		const CMatrix44f currentVp = BuildVulkanProjMatrix(camera->GetProjectionMatrix(), 0.0f, 0.0f) * camera->GetViewMatrix();
		const bool toRendered = (flags & DEPTH_RESOLVE_REUSE) != 0u;
		CopyMat4(pc.reprojection, toRendered ? ReprojectionMatrix(currentVp, renderedVp) : ReprojectionMatrix(renderedVp, currentVp));
		pc.flags |= DEPTH_RESOLVE_REPROJECT;
	}
	ctx.fn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
	VkDescriptorSet drBind[2] = { texCache.bindlessSet, depthResolveSets[fi] };
	ctx.fn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, depthResolvePipeLayout, 0, 2, drBind, 0, nullptr);
	ctx.fn.vkCmdPushConstants(cb, depthResolvePipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
	ctx.fn.vkCmdDraw(cb, 3u, 1u, 0u, 0u);
}

// Smoke has no sharp edges
static uint32_t GetSmokeShadowSize(uint32_t shadowMapSize) { return std::max(1u, shadowMapSize / 4u); }

void CVkRenderer::RecordSmokeShadow(VkCommandBuffer cb, uint32_t fi, const VkDescriptorSet (&sceneBind)[2])
{
	const uint32_t size = GetSmokeShadowSize(curShadowMapSize);
	ctx.TransitionImage(cb, smokeShadowImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

	VkRenderingAttachmentInfo colorAtt{};
	colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	colorAtt.imageView = smokeShadowImg.view;
	colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	colorAtt.clearValue.color = { { 1.0f, 1.0f, 1.0f, 1.0f } };

	VkRenderingInfo rend{};
	rend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	rend.renderArea = { { 0, 0 }, { size, size } };
	rend.layerCount = 1;
	rend.colorAttachmentCount = 1;
	rend.pColorAttachments = &colorAtt;

	const VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(size), static_cast<float>(size), 0.0f, 1.0f };
	const VkDeviceSize zeroOff = 0;
	ctx.fn.vkCmdBeginRendering(cb, &rend);
	ctx.fn.vkCmdSetViewport(cb, 0, 1, &viewport);
	ctx.fn.vkCmdSetScissor(cb, 0, 1, &rend.renderArea);
	ctx.fn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipeLayout, 0, 2, sceneBind, 0, nullptr);
	ctx.fn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, smokeShadowPipe);
	ctx.fn.vkCmdBindVertexBuffers(cb, 0, 1, &particleVertBufs[fi].buffer, &zeroOff);
	ctx.fn.vkCmdBindIndexBuffer(cb, particleIndxBufs[fi].buffer, 0, VK_INDEX_TYPE_UINT32);
	ctx.fn.vkCmdDrawIndexedIndirect(cb, indirectBufs[fi].buffer, SMOKE_SHADOW_CMD * sizeof(VkDrawIndexedIndirectCommand), 1u, sizeof(VkDrawIndexedIndirectCommand));
	ctx.fn.vkCmdEndRendering(cb);

	ctx.TransitionImage(cb, smokeShadowImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

// Fills an image behind $map_gbuffer_zvaltex, $model_gbuffer_zvaltex or a copy of the depth buffer
void CVkRenderer::ResolveWidgetDepth(VkCommandBuffer cb, uint32_t fi, const VkImageObj& img, VkPipeline pipe, uint32_t flags)
{
	if (img.view == VK_NULL_HANDLE || pipe == VK_NULL_HANDLE)
		return;
	ctx.TransitionImage(cb, img.image, VK_IMAGE_ASPECT_DEPTH_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

	VkRenderingAttachmentInfo dAtt{};
	dAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	dAtt.imageView = img.view;
	dAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
	dAtt.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	dAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

	VkRenderingInfo rend{};
	rend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	rend.renderArea = { {0, 0}, img.extent };
	rend.layerCount = 1;
	rend.pDepthAttachment = &dAtt;

	ctx.fn.vkCmdBeginRendering(cb, &rend);
	const VkViewport vp{ 0.0f, 0.0f, static_cast<float>(img.extent.width), static_cast<float>(img.extent.height), 0.0f, 1.0f };
	ctx.fn.vkCmdSetViewport(cb, 0, 1, &vp);
	ctx.fn.vkCmdSetScissor(cb, 0, 1, &rend.renderArea);
	DrawDepthResolve(cb, fi, pipe, flags);
	ctx.fn.vkCmdEndRendering(cb);

	ctx.TransitionImage(cb, img.image, VK_IMAGE_ASPECT_DEPTH_BIT,
		VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void CVkRenderer::RunGL4DepthResolve(VkCommandBuffer cb, uint32_t fi)
{
	ResolveWidgetDepth(cb, fi, gl4DepthCopyImg, gl4DepthResolvePipe, 0u);
	if (frameCounter - mapDepthUseFrame <= 2u)
		ResolveWidgetDepth(cb, fi, gl4MapDepthImg, gl4MapDepthResolvePipe, DEPTH_RESOLVE_REUSE);
	if (frameCounter - modelDepthUseFrame <= 2u)
		ResolveWidgetDepth(cb, fi, gl4ModelDepthImg, gl4ModelDepthResolvePipe, DEPTH_RESOLVE_REUSE);
}

void CVkRenderer::NotifyWidgetSharpening() { widgetSharpenFrame = frameCounter; }
void CVkRenderer::NotifySceneDepthUse() { sceneDepthUseFrame = frameCounter; }
void CVkRenderer::NotifyMapDepthUse() { mapDepthUseFrame = frameCounter; }
void CVkRenderer::NotifyModelDepthUse() { (overlay.inGroundPhase ? mapDepthUseFrame : modelDepthUseFrame) = frameCounter; } // see GetGL4ModelDepthView()
void CVkRenderer::NotifyWidgetGbufferUse(uint32_t output) { widgetGbufferUseFrame[output] = frameCounter; }
bool CVkRenderer::IsPresentTargetHdr() const { return presentHdrAllocated; }

bool CVkRenderer::HasWidgetGbuffer() const
{
	return rtxPathTracingConfig <= 0 || !rt.supported || !GetQualityProfile(qualityConfig).allowExtraEffects;
}

bool CVkRenderer::WillHaveWidgetGbuffer() const
{
	const int quality = std::clamp(configHandler->GetInt("VulkanQuality"), 0, 3);
	return configHandler->GetInt("VulkanRTXPathTracing") <= 0 || !rt.supported || !GetQualityProfile(quality).allowExtraEffects;
}

bool CVkRenderer::WillPathTraceQuality() const
{
	return !WillHaveWidgetGbuffer() && configHandler->GetInt("VulkanRTXPathTracing") >= 2;
}

void CVkRenderer::QueueWidgetLights(const WidgetLightGroup& group, const WidgetLight* lights)
{
	if (widgetLightsFrame != globalRendering->drawFrame) {
		widgetLightsFrame = globalRendering->drawFrame;
		widgetLightsSimFrame = gs->frameNum;
		widgetLights.clear();
		widgetLightGroups.clear();
	}
	widgetLights.insert(widgetLights.end(), lights, lights + group.count);
	widgetLightGroups.push_back(group);
}

bool CVkRenderer::CreateWidgetGbufferPipeline(uint32_t outputs)
{
	VkShaderModule vs = VK_NULL_HANDLE;
	VkShaderModule fs = VK_NULL_HANDLE;
	if (CreateShaderModule(ctx, kVkSkyVertSpv, kVkSkyVertSpvWords, vs) && CreateShaderModule(ctx, kVkWidgetGbufferFragSpv, kVkWidgetGbufferFragSpvWords, fs)) {
		VkPipelineShaderStageCreateInfo stages[2]{};
		stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "main";
		stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fs; stages[1].pName = "main";

		const VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
		VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
		ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
		VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
		vp.viewportCount = 1; vp.scissorCount = 1;
		VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
		rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
		VkPipelineMultisampleStateCreateInfo msState{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
		msState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

		const uint32_t depthOutput = outputs >> WIDGET_GBUFFER_COUNT;
		const VkBool32 writeDepth = (depthOutput != 0u) ? VK_TRUE : VK_FALSE;
		const VkSpecializationMapEntry depthOutputEntry{ 0u, 0u, sizeof(depthOutput) };
		const VkSpecializationInfo depthOutputSpec{ 1u, &depthOutputEntry, sizeof(depthOutput), &depthOutput };
		stages[1].pSpecializationInfo = &depthOutputSpec;
		VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
		ds.depthTestEnable = writeDepth; ds.depthWriteEnable = writeDepth; ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;

		VkFormat formats[WIDGET_GBUFFER_COUNT];
		VkPipelineColorBlendAttachmentState blends[WIDGET_GBUFFER_COUNT]{};
		for (uint32_t i = 0; i < WIDGET_GBUFFER_COUNT; ++i) {
			formats[i] = ((outputs & (1u << i)) != 0u) ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_UNDEFINED;
			blends[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
		}
		VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
		cb.attachmentCount = WIDGET_GBUFFER_COUNT; cb.pAttachments = blends;
		const VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dyn{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
		dyn.dynamicStateCount = 2; dyn.pDynamicStates = dynStates;
		VkPipelineRenderingCreateInfo rendCi{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
		rendCi.colorAttachmentCount = WIDGET_GBUFFER_COUNT; rendCi.pColorAttachmentFormats = formats;
		rendCi.depthAttachmentFormat = (writeDepth == VK_TRUE) ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED;

		VkGraphicsPipelineCreateInfo gpCi{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
		gpCi.pNext = &rendCi;
		gpCi.stageCount = 2; gpCi.pStages = stages;
		gpCi.pVertexInputState = &vi; gpCi.pInputAssemblyState = &ia; gpCi.pViewportState = &vp;
		gpCi.pRasterizationState = &rs; gpCi.pMultisampleState = &msState; gpCi.pDepthStencilState = &ds; gpCi.pColorBlendState = &cb; gpCi.pDynamicState = &dyn;
		gpCi.layout = depthResolvePipeLayout;
		if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &widgetGbufferPipes[outputs]) != VK_SUCCESS)
			widgetGbufferPipes[outputs] = VK_NULL_HANDLE;
	}
	if (vs != VK_NULL_HANDLE) ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
	if (fs != VK_NULL_HANDLE) ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
	return widgetGbufferPipes[outputs] != VK_NULL_HANDLE;
}

// Runs right after the opaque pass, with its colour attachments still in that layout. The bits after those of
// WidgetGbufferOutput stand for gl4DepthCopyImg and gl4ModelDepthImg, of which one pass can only fill one. They need
// gDepth in the read-only layout, and gl4DepthCopyImg also gl4MapDepthImg.
void CVkRenderer::RunWidgetGbufferPass(VkCommandBuffer cb, uint32_t fi, uint32_t outputs)
{
	if (widgetGbufferPipes[outputs] == VK_NULL_HANDLE && !CreateWidgetGbufferPipeline(outputs))
		return;

	constexpr VkImageLayout attLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	constexpr VkImageLayout readLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	constexpr VkPipelineStageFlags2 attStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	constexpr VkPipelineStageFlags2 readStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	const bool writeDepth = (outputs >> WIDGET_GBUFFER_COUNT) != 0u;
	const VkImageObj& depthImg = ((outputs >> WIDGET_GBUFFER_COUNT) == 2u) ? gl4ModelDepthImg : gl4DepthCopyImg;
	VkImageMemoryBarrier2 bars[3u + WIDGET_GBUFFER_COUNT + 1u]{};
	uint32_t numBars = 0u;
	const auto addBarrier = [&](VkImage img, VkImageLayout from, VkImageLayout to, bool toRead, VkAccessFlags2 attAccess) {
		VkImageMemoryBarrier2& b = bars[numBars++];
		b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		b.srcStageMask = toRead ? attStage : readStage;
		b.srcAccessMask = toRead ? attAccess : 0;
		b.dstStageMask = toRead ? readStage : attStage;
		b.dstAccessMask = toRead ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : attAccess;
		b.oldLayout = from; b.newLayout = to;
		b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.image = img;
		b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
	};
	const auto submitBarriers = [&]() {
		VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dep.imageMemoryBarrierCount = numBars;
		dep.pImageMemoryBarriers = bars;
		ctx.fn.vkCmdPipelineBarrier2(cb, &dep);
		numBars = 0u;
	};
	const VkImage sources[3] = { hdrA.image, gAlbedo.image, gNormal.image };

	for (VkImage src : sources)
		addBarrier(src, attLayout, readLayout, true, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	VkRenderingAttachmentInfo atts[WIDGET_GBUFFER_COUNT]{};
	for (uint32_t i = 0; i < WIDGET_GBUFFER_COUNT; ++i) {
		atts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		if ((outputs & (1u << i)) == 0u)
			continue;
		addBarrier(widgetGbufferImgs[i].image, VK_IMAGE_LAYOUT_UNDEFINED, attLayout, false, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		atts[i].imageView = widgetGbufferImgs[i].view;
		atts[i].imageLayout = attLayout;
		atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	}
	const auto addDepthBarrier = [&](VkImageLayout from, VkImageLayout to, bool toRead) {
		constexpr VkPipelineStageFlags2 testStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		constexpr VkAccessFlags2 testAccess = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		addBarrier(depthImg.image, from, to, toRead, testAccess);
		VkImageMemoryBarrier2& b = bars[numBars - 1u];
		(toRead ? b.srcStageMask : b.dstStageMask) = testStages;
		b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
	};
	VkRenderingAttachmentInfo depthAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	if (writeDepth) {
		addDepthBarrier(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, false);
		depthAtt.imageView = depthImg.view;
		depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
		depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	}
	submitBarriers();

	const VkExtent2D extent = widgetGbufferImgs[0].extent;
	VkRenderingInfo rend{ VK_STRUCTURE_TYPE_RENDERING_INFO };
	rend.renderArea = { {0, 0}, extent };
	rend.layerCount = 1;
	rend.colorAttachmentCount = WIDGET_GBUFFER_COUNT;
	rend.pColorAttachments = atts;
	rend.pDepthAttachment = &depthAtt;
	ctx.fn.vkCmdBeginRendering(cb, &rend);
	const VkViewport vp{ 0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f };
	ctx.fn.vkCmdSetViewport(cb, 0, 1, &vp);
	ctx.fn.vkCmdSetScissor(cb, 0, 1, &rend.renderArea);
	ctx.fn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, widgetGbufferPipes[outputs]);
	const VkDescriptorSet sets[2] = { texCache.bindlessSet, depthResolveSets[fi] };
	ctx.fn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, depthResolvePipeLayout, 0, 2, sets, 0, nullptr);
	ctx.fn.vkCmdDraw(cb, 3u, 1u, 0u, 0u);
	ctx.fn.vkCmdEndRendering(cb);

	for (VkImage src : sources)
		addBarrier(src, readLayout, attLayout, false, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	for (uint32_t i = 0; i < WIDGET_GBUFFER_COUNT; ++i) {
		if ((outputs & (1u << i)) != 0u)
			addBarrier(widgetGbufferImgs[i].image, attLayout, readLayout, true, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	}
	if (writeDepth)
		addDepthBarrier(VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, true);
	submitBarriers();
}

// The world covers worldViewRect of the present image, or all of it when that rectangle is unset or invalid
void CVkRenderer::SetWorldViewport(VkCommandBuffer cb, VkExtent2D targetExtent)
{
	VkRect2D sc = { {0, 0}, targetExtent };
	if (worldViewRect.extent.width > 0u && worldViewRect.extent.height > 0u
	 && worldViewRect.offset.x >= 0 && worldViewRect.offset.y >= 0
	 && static_cast<uint32_t>(worldViewRect.offset.x) + worldViewRect.extent.width <= targetExtent.width
	 && static_cast<uint32_t>(worldViewRect.offset.y) + worldViewRect.extent.height <= targetExtent.height) {
		sc = worldViewRect;
	}
	const VkViewport vp{
		static_cast<float>(sc.offset.x), static_cast<float>(sc.offset.y),
		static_cast<float>(sc.extent.width), static_cast<float>(sc.extent.height),
		0.0f, 1.0f
	};
	ctx.fn.vkCmdSetViewport(cb, 0, 1, &vp);
	ctx.fn.vkCmdSetScissor(cb, 0, 1, &sc);
}

void CVkRenderer::RunDepthResolve(
	VkCommandBuffer cb,
	uint32_t fi,
	const VkImageObj& curPresentImg,
	VkPipeline pipe,
	bool firstPass
)
{
	if (firstPass) {
		RunGL4DepthResolve(cb, fi);
		// One image serves all frames in flight, so this has to wait for the previous frame's depth writes
		ctx.TransitionImage(cb, screenDepthStencilImg.image,
			VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
	} else {
		ctx.TransitionImage(cb, screenDepthStencilImg.image,
			VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
			VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
	}

	const bool isSubRect = (worldViewRect.extent.width > 0u && worldViewRect.extent.height > 0u)
		&& (worldViewRect.offset.x != 0 || worldViewRect.offset.y != 0
		 || worldViewRect.extent.width != curPresentImg.extent.width
		 || worldViewRect.extent.height != curPresentImg.extent.height);
	VkRenderingAttachmentInfo dAtt{};
	dAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	dAtt.imageView = screenDepthStencilImg.view;
	dAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	dAtt.loadOp = (firstPass && isSubRect) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	dAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	dAtt.clearValue.depthStencil = { 1.0f, 0u };

	VkRenderingAttachmentInfo sAtt = dAtt;
	sAtt.loadOp = firstPass ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
	sAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

	VkRenderingInfo drRend{};
	drRend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	drRend.renderArea = { {0, 0}, curPresentImg.extent };
	drRend.layerCount = 1;
	drRend.pDepthAttachment = &dAtt;
	drRend.pStencilAttachment = &sAtt;

	ctx.fn.vkCmdBeginRendering(cb, &drRend);
	SetWorldViewport(cb, curPresentImg.extent);
	DrawDepthResolve(cb, fi, pipe, DEPTH_RESOLVE_REUSE);
	ctx.fn.vkCmdEndRendering(cb);
	ctx.TransitionImage(cb, screenDepthStencilImg.image,
		VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
}

void CVkRenderer::UpdatePresentTargetDescriptors()
{
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		if (presentHdrAllocated && presentUiImgs[i].view != VK_NULL_HANDLE) {
			const uint32_t slot = texCache.BindExternalView(ctx, presentUiImgs[i].view, (uiLayerSlots[i] != 0u) ? uiLayerSlots[i] : UINT32_MAX);
			uiLayerSlots[i] = (slot != UINT32_MAX) ? slot : 0u;
		}
		overlay.uiLayerSlots[i] = presentHdrAllocated ? uiLayerSlots[i] : 0u;

		if (depthResolveSets[i] == VK_NULL_HANDLE || coveredOverlayImg.view == VK_NULL_HANDLE)
			continue;
		const VkDescriptorImageInfo info{ texCache.nearestClampSampler, coveredOverlayImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		VkWriteDescriptorSet write{};
		write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		write.dstSet = depthResolveSets[i];
		write.dstBinding = 6u;
		write.descriptorCount = 1;
		write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		write.pImageInfo = &info;
		ctx.fn.vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
	}
}

void CVkRenderer::CopyPresentImage(VkCommandBuffer cb, const VkImageObj& presentImg, const VkImageObj& dst, std::span<const VkRect2D> areas)
{
	ctx.TransitionImage(cb, presentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
	ctx.TransitionImage(cb, dst.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
	for (const VkRect2D& area : areas) {
		VkImageBlit blit{};
		blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
		blit.srcOffsets[0] = { area.offset.x, area.offset.y, 0 };
		blit.srcOffsets[1] = { area.offset.x + static_cast<int32_t>(area.extent.width), area.offset.y + static_cast<int32_t>(area.extent.height), 1 };
		blit.dstSubresource = blit.srcSubresource;
		blit.dstOffsets[0] = blit.srcOffsets[0];
		blit.dstOffsets[1] = blit.srcOffsets[1];
		ctx.fn.vkCmdBlitImage(cb,
			presentImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			1u, &blit, VK_FILTER_NEAREST);
	}
	ctx.TransitionImage(cb, dst.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	ctx.TransitionImage(cb, presentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
}

// False only when everything in view at sea level is inside the map and above water
bool CVkRenderer::MayWaterBeOnScreen()
{
	const CMatrix44f invVp = InvertPrecise(camera->GetProjectionMatrix() * camera->GetViewMatrix());
	const float3& camPos = camera->GetPos();
	if (camPos.y <= 0.0f)
		return true;
	for (int c = 0; c < 4; ++c) {
		const float nx = (c & 1) ? 1.0f : -1.0f;
		const float ny = (c >> 1) ? 1.0f : -1.0f;
		const float w = invVp.m[3] * nx + invVp.m[7] * ny + invVp.m[11] * 0.5f + invVp.m[15];
		if (std::abs(w) < 1e-12f)
			return true;
		const float3 p{
			(invVp.m[0] * nx + invVp.m[4] * ny + invVp.m[ 8] * 0.5f + invVp.m[12]) / w,
			(invVp.m[1] * nx + invVp.m[5] * ny + invVp.m[ 9] * 0.5f + invVp.m[13]) / w,
			(invVp.m[2] * nx + invVp.m[6] * ny + invVp.m[10] * 0.5f + invVp.m[14]) / w
		};
		const float3 dir = p - camPos;
		if (dir.y >= -1e-6f * dir.Length())
			return true; // sees the horizon
		const float3 hit = camPos - dir * (camPos.y / dir.y);
		if (hit.x < 0.0f || hit.z < 0.0f || hit.x > float3::maxxpos || hit.z > float3::maxzpos)
			return true;
	}
	const float4 bounds = GetWaterScreenBounds();
	return (bounds.x <= bounds.z && bounds.y <= bounds.w);
}

// How far away vk_terrain.task may leave out a patch's vertices, for the heightmap corners in the given rectangle
void CVkRenderer::UpdateTerrainPatches(int x1, int z1, int x2, int z2)
{
	constexpr int QUADS = 8;
	constexpr float PATCH_ELMOS = QUADS * SQUARE_SIZE;
	// A vertex that is left out moves the surface by at most three pixels at 1440p, or a cliff would jump while zooming
	constexpr float DIST_PER_ELMO = 600.0f;
	constexpr float MIN_FULL_DETAIL_DIST = 1500.0f;
	constexpr float MIN_HALF_DETAIL_DIST = 3100.0f;

	const float* heights = readMap->GetCornerHeightMapUnsynced();
	const int numX = (mapDims.mapx + QUADS - 1) / QUADS;
	const int numZ = (mapDims.mapy + QUADS - 1) / QUADS;
	auto* gpuPatches = static_cast<VkTerrainPatch*>(terrainPatchBuf.mapped);
	if (heights == nullptr || gpuPatches == nullptr || numX <= 0 || numZ <= 0)
		return;
	if (terrainPatches.size() != static_cast<size_t>(numX * numZ)) {
		terrainPatches.assign(numX * numZ, {});
		x1 = z1 = 0;
		x2 = mapDims.mapx;
		z2 = mapDims.mapy;
	}
	const int px1 = std::clamp((x1 - 1) / QUADS, 0, numX - 1);
	const int pz1 = std::clamp((z1 - 1) / QUADS, 0, numZ - 1);
	const int px2 = std::clamp(x2 / QUADS, px1, numX - 1);
	const int pz2 = std::clamp(z2 / QUADS, pz1, numZ - 1);

	const auto analyzeRow = [&](int pz) {
		for (int px = px1; px <= px2; ++px) {
			float h[QUADS + 1][QUADS + 1];
			float minH = std::numeric_limits<float>::max();
			float maxH = std::numeric_limits<float>::lowest();
			for (int z = 0; z <= QUADS; ++z) {
				const float* row = heights + static_cast<size_t>(std::min(pz * QUADS + z, mapDims.mapy)) * mapDims.mapxp1;
				for (int x = 0; x <= QUADS; ++x) {
					h[z][x] = row[std::min(px * QUADS + x, mapDims.mapx)];
					minH = std::min(minH, h[z][x]);
					maxH = std::max(maxH, h[z][x]);
				}
			}
			// Largest distance between the surface and what is left of it with only every step-th vertex
			const auto deviation = [&](int step) {
				float dev = 0.0f;
				for (int z = 0; z <= QUADS; ++z) {
					const int cz = std::min(z - z % step, QUADS - step);
					const float fz = static_cast<float>(z - cz) / step;
					for (int x = 0; x <= QUADS; ++x) {
						const int cx = std::min(x - x % step, QUADS - step);
						const float fx = static_cast<float>(x - cx) / step;
						const float top    = h[cz       ][cx] + (h[cz       ][cx + step] - h[cz       ][cx]) * fx;
						const float bottom = h[cz + step][cx] + (h[cz + step][cx + step] - h[cz + step][cx]) * fx;
						dev = std::max(dev, std::abs(top + (bottom - top) * fz - h[z][x]));
					}
				}
				return dev;
			};
			VkTerrainPatch& p = terrainPatches[pz * numX + px];
			p.fullDetailDist = MIN_FULL_DETAIL_DIST + deviation(2) * DIST_PER_ELMO;
			p.halfDetailDist = std::max(MIN_HALF_DETAIL_DIST, MIN_FULL_DETAIL_DIST + deviation(4) * DIST_PER_ELMO);
			p.minHeight = minH;
			p.maxHeight = maxH;
		}
	};
	if ((px2 - px1) * (pz2 - pz1) > 4096 && ThreadPool::HasThreads() && !ThreadPool::IsInMultiThreadedSection()) {
		for_mt(pz1, pz2 + 1, analyzeRow);
	} else {
		for (int pz = pz1; pz <= pz2; ++pz)
			analyzeRow(pz);
	}

	// Stitching closes the gap between neighbours one level apart, so next to full detail there has to be half detail
	const size_t maxPatches = terrainPatchBuf.size / sizeof(VkTerrainPatch);
	for (int pz = std::max(0, pz1 - 1); pz <= std::min(numZ - 1, pz2 + 1); ++pz) {
		for (int px = std::max(0, px1 - 1); px <= std::min(numX - 1, px2 + 1); ++px) {
			const size_t idx = static_cast<size_t>(pz) * numX + px;
			if (idx >= maxPatches)
				return;
			VkTerrainPatch p = terrainPatches[idx];
			const auto keepUpWith = [&](int nx, int nz) {
				if (nx < 0 || nz < 0 || nx >= numX || nz >= numZ)
					return;
				const VkTerrainPatch& n = terrainPatches[nz * numX + nx];
				const float heightDiff = 0.5f * std::abs(n.minHeight + n.maxHeight - p.minHeight - p.maxHeight);
				p.halfDetailDist = std::max(p.halfDetailDist, n.fullDetailDist + std::hypot(PATCH_ELMOS, heightDiff) + 1.0f);
			};
			keepUpWith(px - 1, pz);
			keepUpWith(px + 1, pz);
			keepUpWith(px, pz - 1);
			keepUpWith(px, pz + 1);
			gpuPatches[idx] = p;
		}
	}
}

// Which of a patch's 8x8 cells of 16 squares reach below the water, one bit each
uint64_t CVkRenderer::GetWaterCells(int patchX, int patchZ)
{
	constexpr int CELL = CReadMap::PATCH_SIZE / 8;
	const int numX = mapDims.mapx / CReadMap::PATCH_SIZE;
	const int numZ = mapDims.mapy / CReadMap::PATCH_SIZE;
	if (waterCells.size() != static_cast<size_t>(numX * numZ)) {
		waterCells.assign(numX * numZ, 0u);
		waterCellsDirty.assign(numX * numZ, 1u);
	}
	const int idx = patchZ * numX + patchX;
	if (waterCellsDirty[idx] == 0u)
		return waterCells[idx];

	const float* heights = readMap->GetCornerHeightMapUnsynced();
	uint64_t cells = 0u;
	for (int z = 0; z <= CReadMap::PATCH_SIZE; ++z) {
		const float* row = heights + static_cast<size_t>(patchZ * CReadMap::PATCH_SIZE + z) * mapDims.mapxp1 + patchX * CReadMap::PATCH_SIZE;
		for (int x = 0; x <= CReadMap::PATCH_SIZE; ++x) {
			if (row[x] >= 0.0f)
				continue;
			// A corner belongs to all cells that touch it
			for (int cz = std::max(0, (z - 1) / CELL); cz <= std::min(7, z / CELL); ++cz) {
				for (int cx = std::max(0, (x - 1) / CELL); cx <= std::min(7, x / CELL); ++cx)
					cells |= uint64_t(1) << (cz * 8 + cx);
			}
		}
	}
	waterCells[idx] = cells;
	waterCellsDirty[idx] = 0u;
	return cells;
}

// The screen edges that a point in clip space lies beyond, one bit each. What has a bit in common for all its corners is out of view.
static uint32_t GetOutsideMask(float x, float y, float w)
{
	return uint32_t(x < -w) | (uint32_t(x > w) << 1) | (uint32_t(y < -w) << 2) | (uint32_t(y > w) << 3);
}

// Bounds the water on screen by the parts of the map that reach below it, and their mirror images around the map, where
// widgets extend the terrain. The result is x1, y1, x2, y2 in clip space, with x1 > x2 when there is none.
float4 CVkRenderer::GetWaterScreenBounds()
{
	constexpr float patchSize = CReadMap::PATCH_SIZE * SQUARE_SIZE;
	const int numX = mapDims.mapx / CReadMap::PATCH_SIZE;
	const int numZ = mapDims.mapy / CReadMap::PATCH_SIZE;
	const CMatrix44f vp = camera->GetProjectionMatrix() * camera->GetViewMatrix();
	if (waterBoundsValid && std::memcmp(vp.m, waterBoundsViewProj.m, sizeof(vp.m)) == 0)
		return waterBounds;
	waterBoundsViewProj = vp;
	waterBoundsValid = true;

	float4& total = waterBounds;
	total = { 1.0f, 1.0f, -1.0f, -1.0f };
	enum { OFFSCREEN, BOUNDED, UNBOUNDED };
	const auto projectQuad = [&vp](float wx0, float wz0, float size, float4& box) {
		box = { 1e9f, 1e9f, -1e9f, -1e9f };
		int numBehind = 0;
		uint32_t outside = ~0u;
		for (int c = 0; c < 4; ++c) {
			const float wx = wx0 + (c & 1) * size;
			const float wz = wz0 + (c >> 1) * size;
			const float x = vp.m[0] * wx + vp.m[8] * wz + vp.m[12];
			const float y = vp.m[1] * wx + vp.m[9] * wz + vp.m[13];
			const float w = vp.m[3] * wx + vp.m[11] * wz + vp.m[15];
			outside &= GetOutsideMask(x, y, w);
			if (w <= 1.0f) {
				++numBehind;
				continue;
			}
			const float nx = x / w;
			const float ny = y / w;
			box = { std::min(box.x, nx), std::min(box.y, ny), std::max(box.z, nx), std::max(box.w, ny) };
		}
		if (numBehind == 4 || outside != 0u)
			return OFFSCREEN;
		if (numBehind > 0)
			return UNBOUNDED;
		box = { std::max(box.x, -1.0f), std::max(box.y, -1.0f), std::min(box.z, 1.0f), std::min(box.w, 1.0f) };
		return (box.x > box.z || box.y > box.w) ? OFFSCREEN : BOUNDED;
	};
	const auto isCovered = [&total](const float4& box) {
		return box.x >= total.x && box.y >= total.y && box.z <= total.z && box.w <= total.w;
	};
	const auto addBox = [&total](const float4& box) {
		total = { std::min(total.x, box.x), std::min(total.y, box.y), std::max(total.z, box.z), std::max(total.w, box.w) };
	};
	constexpr float4 fullScreen{ -1.0f, -1.0f, 1.0f, 1.0f };

	for (int pz = -numZ; pz < numZ * 2; ++pz) {
		const bool flipZ = (pz < 0 || pz >= numZ);
		const int mapPZ = (pz < 0) ? (-1 - pz) : (flipZ ? (2 * numZ - 1 - pz) : pz);
		for (int px = -numX; px < numX * 2; ++px) {
			const bool flipX = (px < 0 || px >= numX);
			const int mapPX = (px < 0) ? (-1 - px) : (flipX ? (2 * numX - 1 - px) : px);
			if (readMap->GetUnsyncedHeightInfo(mapPX, mapPZ).x >= 0.0f)
				continue;
			float4 box;
			const auto patchView = projectQuad(px * patchSize, pz * patchSize, patchSize, box);
			if (patchView == OFFSCREEN || (patchView == BOUNDED && isCovered(box)))
				continue;
			uint64_t cells = GetWaterCells(mapPX, mapPZ);
			if (patchView == BOUNDED && cells == ~uint64_t(0)) {
				addBox(box);
				cells = 0u;
			}
			for (; cells != 0u; cells &= cells - 1u) {
				const int bit = std::countr_zero(cells);
				const int cx = flipX ? (7 - (bit & 7)) : (bit & 7);
				const int cz = flipZ ? (7 - (bit >> 3)) : (bit >> 3);
				const auto cellView = projectQuad(px * patchSize + cx * patchSize * 0.125f, pz * patchSize + cz * patchSize * 0.125f, patchSize * 0.125f, box);
				if (cellView == UNBOUNDED)
					return total = fullScreen;
				if (cellView == BOUNDED)
					addBox(box);
			}
			if (isCovered(fullScreen))
				return total;
		}
	}
	return total;
}

// Screen area of the box in normalized device coordinates (left, bottom, right, top); everything if it reaches behind the camera
static float4 GetScreenBounds(const AABB& box, const CMatrix44f& viewProj)
{
	constexpr float4 nothing{ 1.0f, 1.0f, -1.0f, -1.0f };
	if (box.IsReset())
		return nothing;
	float4 bounds = nothing;
	uint32_t outside = ~0u;
	bool isBehind = false;
	for (const float3& corner : box.GetCorners()) {
		const float4 clip = viewProj * float4(corner, 1.0f);
		outside &= GetOutsideMask(clip.x, clip.y, clip.w);
		if (clip.w <= 1.0f) {
			isBehind = true;
			continue;
		}
		const float nx = clip.x / clip.w;
		const float ny = clip.y / clip.w;
		bounds = { std::min(bounds.x, nx), std::min(bounds.y, ny), std::max(bounds.z, nx), std::max(bounds.w, ny) };
	}
	if (outside != 0u)
		return nothing;
	return isBehind ? float4{ -1.0f, -1.0f, 1.0f, 1.0f } : bounds;
}

static VkRect2D UnionRect(const VkRect2D& a, const VkRect2D& b)
{
	const int32_t left   = std::min(a.offset.x, b.offset.x);
	const int32_t top    = std::min(a.offset.y, b.offset.y);
	const int32_t right  = std::max(a.offset.x + static_cast<int32_t>(a.extent.width),  b.offset.x + static_cast<int32_t>(b.extent.width));
	const int32_t bottom = std::max(a.offset.y + static_cast<int32_t>(a.extent.height), b.offset.y + static_cast<int32_t>(b.extent.height));
	return { { left, top }, { static_cast<uint32_t>(right - left), static_cast<uint32_t>(bottom - top) } };
}

// Fills coveredOverlayAreas with the parts of the screen where water or particles were drawn, which never overlap
void CVkRenderer::UpdateCoveredOverlayAreas(VkExtent2D targetExtent, bool drewWater)
{
	numCoveredOverlayAreas = 0u;
	const bool isSubRect = (worldViewRect.extent.width > 0u && worldViewRect.extent.height > 0u)
		&& (worldViewRect.offset.x != 0 || worldViewRect.offset.y != 0
		 || worldViewRect.extent.width != targetExtent.width || worldViewRect.extent.height != targetExtent.height);
	if (isSubRect) {
		coveredOverlayAreas[numCoveredOverlayAreas++] = { {0, 0}, targetExtent };
		return;
	}

	const float w = static_cast<float>(targetExtent.width);
	const float h = static_cast<float>(targetExtent.height);
	const float margin = 4.0f * w / std::max(1.0f, static_cast<float>(curRenderExtent.width));
	const auto addArea = [&](const float4& bounds) {
		const int32_t left   = static_cast<int32_t>(std::clamp((bounds.x * 0.5f + 0.5f) * w - margin, 0.0f, w));
		const int32_t right  = static_cast<int32_t>(std::clamp((bounds.z * 0.5f + 0.5f) * w + margin, 0.0f, w));
		const int32_t top    = static_cast<int32_t>(std::clamp((0.5f - bounds.w * 0.5f) * h - margin, 0.0f, h));
		const int32_t bottom = static_cast<int32_t>(std::clamp((0.5f - bounds.y * 0.5f) * h + margin, 0.0f, h));
		if (bounds.x > bounds.z || bounds.y > bounds.w || left >= right || top >= bottom)
			return;
		const VkRect2D area{ { left, top }, { static_cast<uint32_t>(right - left), static_cast<uint32_t>(bottom - top) } };
		if (numCoveredOverlayAreas > 0u) {
			VkRect2D& other = coveredOverlayAreas[0];
			const VkRect2D both = UnionRect(area, other);
			if (both.extent.width < area.extent.width + other.extent.width && both.extent.height < area.extent.height + other.extent.height) {
				other = both;
				return;
			}
		}
		coveredOverlayAreas[numCoveredOverlayAreas++] = area;
	};

	if (drewWater)
		addArea(GetWaterScreenBounds());
	if (particlesDrawnLastRender) {
		// Generated frames look the particles up where the rendered frame had them
		const float4& a = particleScreenBounds;
		const float4 b = GetScreenBounds(particleBounds, camera->GetProjectionMatrix() * camera->GetViewMatrix());
		addArea({ std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.z, b.z), std::max(a.w, b.w) });
	}
}

void CVkRenderer::BeginCoveredOverlays(VkCommandBuffer cb, const VkImageObj& curPresentImg)
{
	if (coveredOverlayPending || didPostUnitThisFrame)
		return;
	if (coveredOverlayImg.extent.width != curPresentImg.extent.width || coveredOverlayImg.extent.height != curPresentImg.extent.height)
		return;
	if (hasLightGlow && !lightGlowPending) {
		const VkRect2D wholeImage{ { 0, 0 }, curPresentImg.extent };
		CopyPresentImage(cb, curPresentImg, coveredOverlayImg, { &wholeImage, 1u });
		lightGlowPending = true;
	}
	if (coveredOverlayPipes[frameHdrActive ? 1 : 0] == VK_NULL_HANDLE)
		return;
	const bool drewWater = globalRendering->drawWater && readMap->HasVisibleWater();
	if ((!drewWater && !particlesDrawnLastRender) || !overlay.HasPreUnitDraws())
		return;
	UpdateCoveredOverlayAreas(curPresentImg.extent, drewWater);
	if (numCoveredOverlayAreas == 0u)
		return;
	if (!lightGlowPending)
		CopyPresentImage(cb, curPresentImg, coveredOverlayImg, { coveredOverlayAreas.data(), numCoveredOverlayAreas });
	coveredOverlayPending = true;
}

void CVkRenderer::FinishCoveredOverlays(VkCommandBuffer cb, uint32_t fi, const VkImageObj& curPresentImg)
{
	if (!coveredOverlayPending)
		return;
	coveredOverlayPending = false;
	ctx.TransitionImage(cb, screenDepthStencilImg.image,
		VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);

	VkRenderingAttachmentInfo cAtt{};
	cAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	cAtt.imageView = curPresentImg.view;
	cAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	cAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	cAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingAttachmentInfo dsAtt = cAtt;
	dsAtt.imageView = screenDepthStencilImg.view;
	dsAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	VkRenderingInfo rend{};
	rend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	rend.renderArea = (numCoveredOverlayAreas > 1u) ? UnionRect(coveredOverlayAreas[0], coveredOverlayAreas[1]) : coveredOverlayAreas[0];
	rend.layerCount = 1;
	rend.colorAttachmentCount = 1;
	rend.pColorAttachments = &cAtt;
	rend.pDepthAttachment = &dsAtt;
	rend.pStencilAttachment = &dsAtt;
	ctx.fn.vkCmdBeginRendering(cb, &rend);
	SetWorldViewport(cb, curPresentImg.extent);
	for (uint32_t i = 0; i < numCoveredOverlayAreas; ++i) {
		ctx.fn.vkCmdSetScissor(cb, 0, 1, &coveredOverlayAreas[i]);
		DrawDepthResolve(cb, fi, coveredOverlayPipes[frameHdrActive ? 1 : 0], particlesDrawnLastRender ? DEPTH_RESOLVE_PARTICLES : 0u);
	}
	ctx.fn.vkCmdEndRendering(cb);
}

// The ground flashes come after the game's scorch marks, which are drawn over the finished image, and before the grass
void CVkRenderer::RecordFlashLayer(VkCommandBuffer cb, uint32_t fi, const VkImageObj& curPresentImg)
{
	constexpr VkPipelineStageFlags2 readStages = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	constexpr VkPipelineStageFlags2 colorStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	constexpr VkAccessFlags2 colorAccess = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	constexpr VkImageLayout colorLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	constexpr VkImageLayout readLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	const auto addFlashes = [&](const VkImageObj& target) {
		VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
		colorAtt.imageView = target.view;
		colorAtt.imageLayout = colorLayout;
		colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
		colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		VkRenderingInfo rend{ VK_STRUCTURE_TYPE_RENDERING_INFO };
		rend.renderArea = { {0, 0}, target.extent };
		rend.layerCount = 1;
		rend.colorAttachmentCount = 1;
		rend.pColorAttachments = &colorAtt;
		ctx.fn.vkCmdBeginRendering(cb, &rend);
		SetWorldViewport(cb, target.extent);
		DrawDepthResolve(cb, fi, flashLayerPipes[frameHdrActive ? 1 : 0], particlesDrawnLastRender ? DEPTH_RESOLVE_PARTICLES : 0u);
		ctx.fn.vkCmdEndRendering(cb);
	};
	const auto waitForImage = [&]() {
		ctx.TransitionImage(cb, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT, colorLayout, colorLayout,
			colorStage, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, colorStage, colorAccess);
	};
	waitForImage();
	addFlashes(curPresentImg);
	waitForImage();
	if (coveredOverlayPending || lightGlowPending) {
		ctx.TransitionImage(cb, coveredOverlayImg.image, VK_IMAGE_ASPECT_COLOR_BIT, readLayout, colorLayout, readStages, 0, colorStage, colorAccess);
		addFlashes(coveredOverlayImg);
		ctx.TransitionImage(cb, coveredOverlayImg.image, VK_IMAGE_ASPECT_COLOR_BIT, colorLayout, readLayout,
			colorStage, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, readStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	}
	constexpr VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	ctx.TransitionImage(cb, screenDepthStencilImg.image, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
}

// Workers may still be writing this frame's particles; they have to be done before the GPU may read them
static void WaitForParticleCopy()
{
	if (projectileDrawer != nullptr)
		projectileDrawer->WaitForAlphaCopy();
}

static std::array<VkCommandBufferSubmitInfo, VkFrameSlot::MAX_CMD_BUFS> GetSubmitInfos(const VkFrameSlot& slot)
{
	std::array<VkCommandBufferSubmitInfo, VkFrameSlot::MAX_CMD_BUFS> infos{};
	for (uint32_t i = 0; i <= slot.numFinishedCmdBufs; ++i) {
		infos[i].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
		infos[i].commandBuffer = (i < slot.numFinishedCmdBufs) ? slot.finishedCmdBufs[i] : slot.cmdBuf;
	}
	return infos;
}

// Ends and submits what was recorded for the frame, without presenting it
void CVkRenderer::SubmitFrame(VkFrameSlot& slot)
{
	ctx.fn.vkEndCommandBuffer(slot.cmdBuf);
	WaitForParticleCopy();
	const auto cmdBufs = GetSubmitInfos(slot);
	VkSubmitInfo2 submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submit.commandBufferInfoCount = slot.numFinishedCmdBufs + 1u;
	submit.pCommandBufferInfos = cmdBufs.data();
	ctx.fn.vkQueueSubmit2(ctx.graphicsQueue, 1, &submit, slot.inFlight);
	slot.numFinishedCmdBufs = 0u;
}

// What the widgets queued before the units has to be drawn after the ground and before the units, but RenderWorld() has
// already recorded both. This goes into a command buffer that is submitted between theirs.
void CVkRenderer::RecordGroundOverlays(VkFrameSlot& slot, uint32_t fi)
{
	if (!presentImgHasWorld || midFrameFlushedThisFrame)
		return;
	const bool hasPreUnitDraws = overlay.HasPreUnitDraws();
	if (!overlaysInScene) {
		if (hasPreUnitDraws)
			RecordMapExtension(slot);
		return;
	}
	if (!hasPreUnitDraws && pendingGroundDecals == 0u && pendingGroundFlashIndices == 0u)
		return;
	VkCommandBuffer cmd = slot.cmdBufs[slot.numFinishedCmdBufs];
	VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	ctx.fn.vkBeginCommandBuffer(cmd, &bi);
	texCache.RecordPendingUploads(ctx, cmd);
	std::function<void(VkCommandBuffer)> onGroundDecals;
	if (pendingGroundDecals > 0u || pendingGroundFlashIndices > 0u)
		onGroundDecals = [this, fi](VkCommandBuffer cb) { RecordGroundDecals(cb, fi); };
	overlay.RecordGroundPass(ctx, texCache, cmd, hdrA.image, hdrA.view, hdrA.format, gDepth.view, hdrA.extent, &gl4Runtime, onGroundDecals);
	RecordGroundDecals(cmd, fi); // after a mid-frame flush from DrawPreDecals
	ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	constexpr VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
	ctx.fn.vkEndCommandBuffer(cmd);
	slot.finishedCmdBufs[slot.numFinishedCmdBufs++] = cmd;
	sceneStencilCleared = true;
}

void CVkRenderer::DrawGroundFlashes(VkCommandBuffer cmd, uint32_t fi, VkPipeline pipe, uint32_t numIndices) const
{
	const VkDeviceSize zeroOff = 0;
	ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
	ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &groundFlashVertBufs[fi].buffer, &zeroOff);
	ctx.fn.vkCmdBindIndexBuffer(cmd, groundFlashIndxBufs[fi].buffer, 0, VK_INDEX_TYPE_UINT32);
	ctx.fn.vkCmdDrawIndexed(cmd, numIndices, 1u, 0u, 0, 0u);
}

// The engine's decals (building plates, craters, unit tracks) and ground flashes, on top of the widgets' decals
void CVkRenderer::RecordGroundDecals(VkCommandBuffer cmd, uint32_t fi)
{
	const uint32_t numDecals = std::exchange(pendingGroundDecals, 0u);
	const uint32_t numFlashIndices = std::exchange(pendingGroundFlashIndices, 0u);
	if (numDecals == 0u && numFlashIndices == 0u)
		return;

	constexpr VkImageAspectFlags depthAspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
	constexpr VkImageLayout depthWriteLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	constexpr VkImageLayout depthReadLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	constexpr VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	const auto waitForColor = [&]() {
		ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	};
	waitForColor();
	ctx.TransitionImage(cmd, gDepth.image, depthAspects, depthWriteLayout, depthReadLayout,
		depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		depthStages | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

	VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	colorAtt.imageView = hdrA.view;
	colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingAttachmentInfo testAtt = colorAtt;
	testAtt.imageView = gDepth.view;
	testAtt.imageLayout = depthReadLayout;
	testAtt.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
	VkRenderingInfo rend{ VK_STRUCTURE_TYPE_RENDERING_INFO };
	rend.renderArea = { {0, 0}, curRenderExtent };
	rend.layerCount = 1;
	rend.colorAttachmentCount = 1;
	rend.pColorAttachments = &colorAtt;
	rend.pDepthAttachment = &testAtt;
	ctx.fn.vkCmdBeginRendering(cmd, &rend);

	const VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(curRenderExtent.width), static_cast<float>(curRenderExtent.height), 0.0f, 1.0f };
	const VkDescriptorSet sceneBind[2] = { texCache.bindlessSet, sceneSets[fi] };
	ctx.fn.vkCmdSetViewport(cmd, 0, 1, &viewport);
	ctx.fn.vkCmdSetScissor(cmd, 0, 1, &rend.renderArea);
	ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipeLayout, 0, 2, sceneBind, 0, nullptr);
	if (numDecals > 0u) {
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, decalPipe);
		ctx.fn.vkCmdDraw(cmd, 96u, numDecals, 0u, 0u);
	}
	if (numFlashIndices > 0u)
		DrawGroundFlashes(cmd, fi, groundFlashPipe, numFlashIndices);
	ctx.fn.vkCmdEndRendering(cmd);
	waitForColor();
	ctx.TransitionImage(cmd, gDepth.image, depthAspects, depthReadLayout, depthWriteLayout,
		depthStages | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
		depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
}

// Of the widgets' draws before the units, the terrain that map_edge_extension2.lua adds around the map always has to be
// in the scene: the sea there takes its color and depth from it, and units and trees at the edge have it behind them.
void CVkRenderer::RecordMapExtension(VkFrameSlot& slot)
{
	if (mapExtensionPipe == VK_NULL_HANDLE)
		return;
	const std::vector<int32_t> draws = overlay.TakeMapExtensionDraws();
	if (draws.empty() || lastFrameWasGenerated) // a generated frame already shows it
		return;

	constexpr VkPipelineStageFlags2 colorStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	constexpr VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	constexpr VkPipelineStageFlags2 readStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	constexpr VkAccessFlags2 colorAccess = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	constexpr VkAccessFlags2 depthAccess = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	constexpr VkImageLayout colorLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	constexpr VkImageLayout depthLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
	constexpr VkImageLayout stencilLayout = VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL;

	VkCommandBuffer cmd = slot.cmdBufs[slot.numFinishedCmdBufs];
	VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	ctx.fn.vkBeginCommandBuffer(cmd, &bi);
	texCache.RecordPendingUploads(ctx, cmd);
	const auto waitForColors = [&]() {
		for (const VkImageObj* img : { &hdrA, &gAlbedo, &gNormal, &gMotion })
			ctx.TransitionImage(cmd, img->image, VK_IMAGE_ASPECT_COLOR_BIT, colorLayout, colorLayout, colorStage, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, colorStage, colorAccess);
	};
	waitForColors();
	ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT, depthLayout, depthLayout, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, depthStages, depthAccess);
	ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_UNDEFINED, stencilLayout, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, depthStages, depthAccess);

	VkRenderingAttachmentInfo colorAtts[3]{};
	for (VkRenderingAttachmentInfo& att : colorAtts) {
		att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		att.imageLayout = colorLayout;
		att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
		att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	}
	VkRenderingAttachmentInfo depthAtt = colorAtts[0];
	depthAtt.imageView = gDepth.view;
	depthAtt.imageLayout = depthLayout;
	VkRenderingAttachmentInfo stencilAtt = depthAtt;
	stencilAtt.imageLayout = stencilLayout;
	stencilAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;

	VkRenderingInfo rend{ VK_STRUCTURE_TYPE_RENDERING_INFO };
	rend.renderArea = { {0, 0}, curRenderExtent };
	rend.layerCount = 1;
	rend.colorAttachmentCount = 1;
	rend.pColorAttachments = colorAtts;
	rend.pDepthAttachment = &depthAtt;
	rend.pStencilAttachment = &stencilAtt;
	colorAtts[0].imageView = hdrA.view;

	const float width = static_cast<float>(curRenderExtent.width);
	const float height = static_cast<float>(curRenderExtent.height);
	const VkViewport jitteredViewport{
		0.5f * lastRealFrameUbo.jitterParams[0] * width, height + 0.5f * lastRealFrameUbo.jitterParams[1] * height, width, -height, 0.0f, 1.0f
	};
	ctx.fn.vkCmdBeginRendering(cmd, &rend);
	for (int32_t draw : draws)
		gl4Runtime.RecordDraw(ctx, cmd, draw, hdrA.format, sceneDepthFmt, curRenderExtent, false, true, false, &jitteredViewport);
	ctx.fn.vkCmdEndRendering(cmd);

	ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT, colorLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		colorStage, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, readStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT, depthLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, readStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_STENCIL_BIT, stencilLayout, stencilLayout,
		depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);

	colorAtts[0].imageView = gAlbedo.view;
	colorAtts[1].imageView = gNormal.view;
	colorAtts[2].imageView = gMotion.view;
	rend.colorAttachmentCount = 3;
	rend.pDepthAttachment = nullptr;
	stencilAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	const VkViewport viewport{ 0.0f, 0.0f, width, height, 0.0f, 1.0f };
	const VkDescriptorSet sets[2] = { texCache.bindlessSet, depthResolveSets[openFrameIdx] };
	ctx.fn.vkCmdBeginRendering(cmd, &rend);
	ctx.fn.vkCmdSetViewport(cmd, 0, 1, &viewport);
	ctx.fn.vkCmdSetScissor(cmd, 0, 1, &rend.renderArea);
	ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mapExtensionPipe);
	ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, depthResolvePipeLayout, 0, 2, sets, 0, nullptr);
	ctx.fn.vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
	ctx.fn.vkCmdEndRendering(cmd);

	ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, colorLayout, readStage, 0, colorStage, colorAccess);
	ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, depthLayout, readStage, 0, depthStages, depthAccess);
	waitForColors();
	ctx.fn.vkEndCommandBuffer(cmd);
	slot.finishedCmdBufs[slot.numFinishedCmdBufs++] = cmd;
}

// Records the overlays and the UI that are queued so far, on top of the world if there is one
void CVkRenderer::RecordQueuedOverlays(VkCommandBuffer cmd, uint32_t fi, bool endOfFrame)
{
	VkImageObj& curPresentImg = frameHdrActive ? presentHdrImgs[fi] : presentColorImgs[fi];
	constexpr float unusedClear[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	if (!presentImgHasWorld && frameHdrActive) {
		overlay.RecordScreenPass(ctx, texCache, cmd, presentUiImgs[fi].view, VK_NULL_HANDLE,
			presentUiImgs[fi].extent, false, unusedClear, &gl4Runtime, false, {}, VK_FORMAT_R8G8B8A8_UNORM,
			VK_NULL_HANDLE, presentUiImgs[fi].image, VK_NULL_HANDLE, midFrameFlushedThisFrame,
			&didPostUnitThisFrame, &didScreenUiThisFrame);
		if (endOfFrame)
			queuedGhosts.clear();
		return;
	}

	VkImageView depthView = VK_NULL_HANDLE;
	bool clearDepth = false;
	bool keepStencil = true;
	bool resolvesDepth = false;
	std::function<void(VkCommandBuffer)> onPostUnitPhase;
	std::function<void(VkCommandBuffer)> onGrass;
	const auto drawGhosts = [this, fi, &curPresentImg, &depthView](VkCommandBuffer cb) {
		if (drewGhostsThisFrame || queuedGhosts.empty())
			return;
		RecordDrawGhostModels(cb, fi, curPresentImg, depthView);
		drewGhostsThisFrame = true;
		queuedGhosts.clear();
	};
	if (presentImgHasWorld && overlaysInScene) {
		depthView = gDepth.view;
		keepStencil = sceneStencilCleared;
		sceneStencilCleared |= overlay.HasWork();
		if (gDepthLayout != VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
			ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
				gDepthLayout, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
			gDepthLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
		}
		if (!queuedGhosts.empty())
			onPostUnitPhase = drawGhosts;
	} else if (presentImgHasWorld && screenDepthStencilImg.view != VK_NULL_HANDLE
	 && screenDepthStencilImg.extent.width == curPresentImg.extent.width
	 && screenDepthStencilImg.extent.height == curPresentImg.extent.height) {
		depthView = screenDepthStencilImg.view;
		resolvesDepth = (depthResolvePipe != VK_NULL_HANDLE) && (depthResolveOccluderPipe != VK_NULL_HANDLE) && (depthResolveGrassPipe != VK_NULL_HANDLE)
			&& (gl4DepthResolvePipe != VK_NULL_HANDLE) && (depthResolveSets[fi] != VK_NULL_HANDLE)
			&& (gDepth.image != VK_NULL_HANDLE) && (gNormal.image != VK_NULL_HANDLE);
		if (resolvesDepth) {
			// Before the units everything they cover is nearest, so that the ground overlays never clip over them
			if (!depthResolvedThisFrame)
				RunDepthResolve(cmd, fi, curPresentImg, didPostUnitThisFrame ? depthResolvePipe : depthResolveOccluderPipe, true);
			BeginCoveredOverlays(cmd, curPresentImg);
			onPostUnitPhase = [this, fi, &curPresentImg, &drawGhosts](VkCommandBuffer cb) {
				FinishCoveredOverlays(cb, fi, curPresentImg);
				RunDepthResolve(cb, fi, curPresentImg, depthResolvePipe, false);
				drawGhosts(cb);
			};
			onGrass = [this, fi, &curPresentImg](VkCommandBuffer cb) { RunDepthResolve(cb, fi, curPresentImg, depthResolveGrassPipe, false); };
		} else if (!depthResolvedThisFrame) {
			clearDepth = true;
			keepStencil = false;
			ctx.TransitionImage(cmd, screenDepthStencilImg.image,
				VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
		}
		depthResolvedThisFrame = true;
	}
	VkOverlayRenderer::GlowCallback onWorldDone;
	if (resolvesDepth && curNeedBloomTargets && effectGlowPipe != VK_NULL_HANDLE
	 && effectGlowImg.extent.width == curPresentImg.extent.width && effectGlowImg.extent.height == curPresentImg.extent.height) {
		onWorldDone = [this, fi, &curPresentImg](VkCommandBuffer cb, const std::vector<int32_t>& draws) {
			RecordEffectGlow(cb, fi, curPresentImg, draws);
		};
	}
	std::function<void(VkCommandBuffer)> onWorldDrawn;
	if (lightGlowPending)
		onWorldDrawn = [this, fi, &curPresentImg](VkCommandBuffer cb) { RecordLightGlow(cb, fi, curPresentImg); };
	std::function<void(VkCommandBuffer)> onGroundDecals;
	if (hasFlashLayer && resolvesDepth && flashLayerPipes[frameHdrActive ? 1 : 0] != VK_NULL_HANDLE)
		onGroundDecals = [this, fi, &curPresentImg](VkCommandBuffer cb) { RecordFlashLayer(cb, fi, curPresentImg); };
	overlay.RecordScreenPass(ctx, texCache, cmd, curPresentImg.view, depthView,
		curPresentImg.extent, false, unusedClear, &gl4Runtime, clearDepth, onPostUnitPhase, curPresentImg.format,
		frameHdrActive ? presentUiImgs[fi].view : VK_NULL_HANDLE,
		curPresentImg.image,
		frameHdrActive ? presentUiImgs[fi].image : VK_NULL_HANDLE,
		keepStencil,
		&didPostUnitThisFrame, &didScreenUiThisFrame, onWorldDone, onGrass, onWorldDrawn, onGroundDecals);
	if (!endOfFrame)
		return;
	if (!drewGhostsThisFrame && !queuedGhosts.empty() && (resolvesDepth || overlaysInScene)) {
		if (resolvesDepth)
			RunDepthResolve(cmd, fi, curPresentImg, depthResolvePipe, false);
		drawGhosts(cmd);
	}
	queuedGhosts.clear();
}

void CVkRenderer::CloseOpenFrameBeforeWorld()
{
	if (!cmdOpenThisFrame)
		return;
	VkFrameSlot& prevSlot = ctx.frames[openFrameIdx];
	SubmitFrame(prevSlot);
	ctx.fn.vkWaitForFences(ctx.device, 1, &prevSlot.inFlight, VK_TRUE, UINT64_MAX);
	cmdOpenThisFrame = false;
	presentImgHasWorld = false;
	midFrameFlushedThisFrame = false;
	uiImgClearedThisFrame = false;
	depthResolvedThisFrame = false;
	didPostUnitThisFrame = false;
	coveredOverlayPending = false;
	lightGlowPending = false;
	didScreenUiThisFrame = false;
	drewGhostsThisFrame = false;
}

bool CVkRenderer::FlushCurrentFrameForReadback(bool forOffscreenFbo)
{
	if (!initialized || !zeroGlMode)
		return false;

	auto flushTexCacheOneShot = [&]() {
		if (!texCache.pendingLayoutInits.empty() || !texCache.pendingUploads.empty() || !texCache.pendingMipGens.empty()) {
			VkCommandBuffer ucmd = ctx.BeginOneShot();
			if (ucmd != VK_NULL_HANDLE) {
				texCache.RecordPendingUploads(ctx, ucmd);
				ctx.EndOneShot(ucmd);
			}
		}
	};

	if (forOffscreenFbo && !overlay.HasPendingScreenCopies()) {
		if (!cmdOpenThisFrame || overlay.queuedCmds.empty()) {
			if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
				ctx.fn.vkDeviceWaitIdle(ctx.device);
			flushTexCacheOneShot();
			overlay.FlushOffscreenPassesImmediate(ctx, texCache, &gl4Runtime);
			return true;
		}
	}

	if (!cmdOpenThisFrame) {
		if (overlay.queuedCmds.empty() && overlay.queuedOffscreenPasses.empty()) {
			if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
				ctx.fn.vkDeviceWaitIdle(ctx.device);
			flushTexCacheOneShot();
			return hasValidPresentSlot;
		}
		if (overlay.queuedCmds.empty()) {
			if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
				ctx.fn.vkDeviceWaitIdle(ctx.device);
			flushTexCacheOneShot();
			overlay.FlushOffscreenPassesImmediate(ctx, texCache, &gl4Runtime);
			return true;
		}

		int curW = 0, curH = 0;
		if (globalRendering != nullptr && globalRendering->GetWindow() != nullptr)
			SDL_GetWindowSize(globalRendering->GetWindow(), &curW, &curH);
		const uint32_t winW = static_cast<uint32_t>(std::max(0, curW));
		const uint32_t winH = static_cast<uint32_t>(std::max(0, curH));
		if (winW == 0u || winH == 0u || !EnsurePresentTarget(winW, winH))
			return false;

		const uint32_t fi = ctx.frameIndex;
		VkFrameSlot& slot = ctx.frames[fi];
		VkCommandBuffer cmd = slot.cmdBuf;
		frameHdrActive = swapchain.IsHdrActive();
		ctx.fn.vkWaitForFences(ctx.device, 1, &slot.inFlight, VK_TRUE, UINT64_MAX);
		ctx.fn.vkResetFences(ctx.device, 1, &slot.inFlight);
		ctx.fn.vkResetCommandPool(ctx.device, slot.cmdPool, 0);

		VkCommandBufferBeginInfo bi{};
		bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		ctx.fn.vkBeginCommandBuffer(cmd, &bi);

		VkImageObj& curPresentImg = frameHdrActive ? presentHdrImgs[fi] : presentColorImgs[fi];
		texCache.RecordPendingUploads(ctx, cmd);

		if (frameHdrActive) {
			const VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
			const VkClearColorValue blackVal{ { 0.0f, 0.0f, 0.0f, 1.0f } };
			const VkClearColorValue zeroVal{ { 0.0f, 0.0f, 0.0f, 0.0f } };
			ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
			ctx.fn.vkCmdClearColorImage(cmd, curPresentImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &blackVal, 1u, &colorRange);
			ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);

			ctx.TransitionImage(cmd, presentUiImgs[fi].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
			ctx.fn.vkCmdClearColorImage(cmd, presentUiImgs[fi].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroVal, 1u, &colorRange);
			ctx.TransitionImage(cmd, presentUiImgs[fi].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
				VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

			const float transparentClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			overlay.RecordScreenPass(ctx, texCache, cmd, presentUiImgs[fi].view, VK_NULL_HANDLE,
				presentUiImgs[fi].extent, true, transparentClear, &gl4Runtime, false, {}, VK_FORMAT_R8G8B8A8_UNORM,
				VK_NULL_HANDLE, presentUiImgs[fi].image, VK_NULL_HANDLE, false);
			uiImgClearedThisFrame = true;
			uiSlotLayouts[fi] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		} else {
			ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

			const float blackClear[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			overlay.RecordScreenPass(ctx, texCache, cmd, curPresentImg.view, VK_NULL_HANDLE,
				curPresentImg.extent, true, blackClear, &gl4Runtime, false, {}, curPresentImg.format,
				VK_NULL_HANDLE, curPresentImg.image, VK_NULL_HANDLE, false);

			ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
			uiSlotLayouts[fi] = VK_IMAGE_LAYOUT_UNDEFINED;
		}

		SubmitFrame(slot);
		ctx.fn.vkWaitForFences(ctx.device, 1, &slot.inFlight, VK_TRUE, UINT64_MAX);
		ctx.fn.vkResetFences(ctx.device, 1, &slot.inFlight);
		ctx.fn.vkResetCommandPool(ctx.device, slot.cmdPool, 0);
		ctx.fn.vkBeginCommandBuffer(cmd, &bi);

		overlay.ClearQueuedCommandsKeepRing();
		cmdOpenThisFrame = true;
		openFrameIdx = fi;
		presentImgHasWorld = false;
		depthResolvedThisFrame = false;
		midFrameFlushedThisFrame = true;
		lastPresentedSlot = fi;
		lastPresentedWasHdr = frameHdrActive;
		hasValidPresentSlot = true;
		presentSlotLayouts[fi] = VK_IMAGE_LAYOUT_GENERAL;
		return true;
	}

	// Open frame (after RenderWorld or an earlier mid-frame flush): record all pending uploads + interleaved
	// offscreen/screen overlays into the current command buffer, submit, wait, and reopen for the rest of the frame.
	const uint32_t fi = openFrameIdx;
	VkFrameSlot& slot = ctx.frames[fi];
	RecordGroundOverlays(slot, fi);
	VkCommandBuffer cmd = slot.cmdBuf;
	VkImageObj& curPresentImg = frameHdrActive ? presentHdrImgs[fi] : presentColorImgs[fi];

	texCache.RecordPendingUploads(ctx, cmd);

	if (frameHdrActive && !uiImgClearedThisFrame) {
		const VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
		const VkClearColorValue zeroVal{ { 0.0f, 0.0f, 0.0f, 0.0f } };
		ctx.TransitionImage(cmd, presentUiImgs[fi].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
		ctx.fn.vkCmdClearColorImage(cmd, presentUiImgs[fi].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroVal, 1u, &colorRange);
		ctx.TransitionImage(cmd, presentUiImgs[fi].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		uiImgClearedThisFrame = true;
		uiSlotLayouts[fi] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	}

	ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
		VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

	RecordQueuedOverlays(cmd, fi, false);

	ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);

	SubmitFrame(slot);
	ctx.fn.vkWaitForFences(ctx.device, 1, &slot.inFlight, VK_TRUE, UINT64_MAX);
	ctx.fn.vkResetFences(ctx.device, 1, &slot.inFlight);
	ctx.fn.vkResetCommandPool(ctx.device, slot.cmdPool, 0);

	VkCommandBufferBeginInfo bi{};
	bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	ctx.fn.vkBeginCommandBuffer(cmd, &bi);

	overlay.ClearQueuedCommandsKeepRing();
	midFrameFlushedThisFrame = true;
	lastPresentedSlot = fi;
	lastPresentedWasHdr = frameHdrActive;
	hasValidPresentSlot = true;
	presentSlotLayouts[fi] = VK_IMAGE_LAYOUT_GENERAL;
	if (frameHdrActive)
		uiSlotLayouts[fi] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	if (presentImgHasWorld)
		gDepthValid = true;
	return true;
}

bool CVkRenderer::ReadbackScreenPixels(int x, int y, uint32_t w, uint32_t h, void* outRgbaBottomUp)
{
	if (!initialized || !zeroGlMode || outRgbaBottomUp == nullptr || w == 0 || h == 0)
		return false;

	if (!FlushCurrentFrameForReadback(false) || !hasValidPresentSlot)
		return false;

	const uint32_t slotIdx = lastPresentedSlot % MAX_FRAMES_IN_FLIGHT;
	const bool readHdr = lastPresentedWasHdr && presentHdrAllocated;
	const VkImageObj& readImg = readHdr ? presentHdrImgs[slotIdx] : presentColorImgs[slotIdx];
	const VkImageObj& uiImg = presentUiImgs[slotIdx];
	const VkImageLayout curLayout = presentSlotLayouts[slotIdx];
	const VkImageLayout curUiLayout = uiSlotLayouts[slotIdx];
	const bool readUi = readHdr && uiImg.image != VK_NULL_HANDLE
		&& curUiLayout != VK_IMAGE_LAYOUT_UNDEFINED
		&& uiImg.extent.width == readImg.extent.width && uiImg.extent.height == readImg.extent.height
		&& uiImg.extent.width > 1u && uiImg.extent.height > 1u;
	if (readImg.image == VK_NULL_HANDLE || curLayout == VK_IMAGE_LAYOUT_UNDEFINED)
		return false;

	const uint32_t imgW = readImg.extent.width;
	const uint32_t imgH = readImg.extent.height;
	const uint32_t bytesPerPx = readHdr ? 8u : 4u;
	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(imgW) * static_cast<VkDeviceSize>(imgH) * bytesPerPx;
	const VkDeviceSize uiByteSize = static_cast<VkDeviceSize>(imgW) * static_cast<VkDeviceSize>(imgH) * 4u;

	VkBufferObj staging{};
	if (!CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, staging))
		return false;
	VkBufferObj uiStaging{};
	const bool hasUiStaging = readUi && CreateBuffer(ctx, uiByteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, uiStaging);

	VkCommandBuffer cmd = ctx.BeginOneShot();
	bool ok = false;
	if (cmd != VK_NULL_HANDLE) {
		ctx.TransitionImage(cmd, readImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			curLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		VkBufferImageCopy reg{};
		reg.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
		reg.imageExtent = { imgW, imgH, 1u };
		ctx.fn.vkCmdCopyImageToBuffer(cmd, readImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1, &reg);
		if (curLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
			ctx.TransitionImage(cmd, readImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, curLayout,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
		}
		if (hasUiStaging) {
			ctx.TransitionImage(cmd, uiImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				curUiLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
			ctx.fn.vkCmdCopyImageToBuffer(cmd, uiImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, uiStaging.buffer, 1, &reg);
			ctx.TransitionImage(cmd, uiImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, curUiLayout,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
		}
		ok = ctx.EndOneShot(cmd);
	}

	if (ok && staging.mapped != nullptr) {
		auto* dst = static_cast<uint8_t*>(outRgbaBottomUp);
		std::memset(dst, 0, static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
		const int64_t dstX0 = std::max<int64_t>(0, -static_cast<int64_t>(x));
		const int64_t dstY0 = std::max<int64_t>(0, -static_cast<int64_t>(y));
		const int64_t srcX0 = static_cast<int64_t>(x) + dstX0;
		const int64_t srcY0 = static_cast<int64_t>(y) + dstY0;
		const int64_t copyW = std::min<int64_t>(static_cast<int64_t>(w) - dstX0, static_cast<int64_t>(imgW) - srcX0);
		const int64_t copyH = std::min<int64_t>(static_cast<int64_t>(h) - dstY0, static_cast<int64_t>(imgH) - srcY0);
		if (copyW > 0 && copyH > 0) {
			if (readHdr) {
				const auto* src = static_cast<const uint16_t*>(staging.mapped);
				const auto* uiSrc = (hasUiStaging && uiStaging.mapped != nullptr) ? static_cast<const uint8_t*>(uiStaging.mapped) : nullptr;
				for (int64_t rIdx = 0; rIdx < copyH; ++rIdx) {
					const uint32_t dstRowIdx = static_cast<uint32_t>(dstY0 + rIdx);
					const uint32_t srcRow = (imgH - 1u) - static_cast<uint32_t>(srcY0 + rIdx);
					uint8_t* dstRow = dst + (static_cast<size_t>(dstRowIdx) * w + static_cast<size_t>(dstX0)) * 4u;
					const uint16_t* sRow = src + (static_cast<size_t>(srcRow) * imgW + static_cast<size_t>(srcX0)) * 4u;
					const uint8_t* uRow = uiSrc ? (uiSrc + (static_cast<size_t>(srcRow) * imgW + static_cast<size_t>(srcX0)) * 4u) : nullptr;
					for (int64_t col = 0; col < copyW; ++col) {
						float r = HalfBitsToFloat(sRow[col * 4u + 0u]);
						float g = HalfBitsToFloat(sRow[col * 4u + 1u]);
						float b = HalfBitsToFloat(sRow[col * 4u + 2u]);
						if (uRow != nullptr) {
							const float uiA = static_cast<float>(uRow[col * 4u + 3u]) * (1.0f / 255.0f);
							const float uiR = static_cast<float>(uRow[col * 4u + 0u]) * (1.0f / 255.0f);
							const float uiG = static_cast<float>(uRow[col * 4u + 1u]) * (1.0f / 255.0f);
							const float uiB = static_cast<float>(uRow[col * 4u + 2u]) * (1.0f / 255.0f);
							r = r * (1.0f - uiA) + uiR;
							g = g * (1.0f - uiA) + uiG;
							b = b * (1.0f - uiA) + uiB;
						}
						dstRow[col * 4u + 0u] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f + 0.5f);
						dstRow[col * 4u + 1u] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f + 0.5f);
						dstRow[col * 4u + 2u] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f + 0.5f);
						dstRow[col * 4u + 3u] = 255u;
					}
				}
			} else {
				const auto* src = static_cast<const uint8_t*>(staging.mapped);
				// OpenGL glReadPixels returns bottom-to-top rows (Screenshot.cpp then reverses Y!)
				for (int64_t rIdx = 0; rIdx < copyH; ++rIdx) {
					const uint32_t dstRowIdx = static_cast<uint32_t>(dstY0 + rIdx);
					const uint32_t srcRow = (imgH - 1u) - static_cast<uint32_t>(srcY0 + rIdx);
					std::memcpy(dst + (static_cast<size_t>(dstRowIdx) * w + static_cast<size_t>(dstX0)) * 4u,
					            src + (static_cast<size_t>(srcRow) * imgW + static_cast<size_t>(srcX0)) * 4u,
					            static_cast<size_t>(copyW) * 4u);
				}
			}
		}
	}
	DestroyBuffer(ctx, uiStaging);
	DestroyBuffer(ctx, staging);
	return ok;
}

bool CVkRenderer::ReadbackImagePixels(
	VkImage srcImg,
	VkFormat srcFmt,
	VkExtent2D srcExt,
	uint32_t srcMip,
	int x,
	int y,
	uint32_t w,
	uint32_t h,
	bool flipY,
	bool flushOffscreen,
	std::vector<float>& outRgbaFloat
)
{
	if (!initialized || !zeroGlMode || srcImg == VK_NULL_HANDLE || w == 0u || h == 0u
	 || srcExt.width == 0u || srcExt.height == 0u)
		return false;

	uint32_t bytesPerPx = 0u;
	switch (srcFmt) {
		case VK_FORMAT_R8_UNORM:              bytesPerPx = 1u; break;
		case VK_FORMAT_R8G8_UNORM:            bytesPerPx = 2u; break;
		case VK_FORMAT_R16_SFLOAT:            bytesPerPx = 2u; break;
		case VK_FORMAT_R8G8B8A8_UNORM:
		case VK_FORMAT_R8G8B8A8_SRGB:
		case VK_FORMAT_B8G8R8A8_UNORM:
		case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
		case VK_FORMAT_R16G16_SFLOAT:
		case VK_FORMAT_R32_SFLOAT:            bytesPerPx = 4u; break;
		case VK_FORMAT_R16G16B16A16_SFLOAT:
		case VK_FORMAT_R32G32_SFLOAT:         bytesPerPx = 8u; break;
		case VK_FORMAT_R32G32B32A32_SFLOAT:   bytesPerPx = 16u; break;
		default:
			return false;
	}

	if (flushOffscreen) {
		FlushCurrentFrameForReadback(true);
	} else if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr) {
		ctx.fn.vkDeviceWaitIdle(ctx.device);
	}

	const uint32_t mipW = std::max(1u, srcExt.width >> srcMip);
	const uint32_t mipH = std::max(1u, srcExt.height >> srcMip);
	const int64_t dstX0 = std::max<int64_t>(0, -static_cast<int64_t>(x));
	const int64_t dstY0 = std::max<int64_t>(0, -static_cast<int64_t>(y));
	const int64_t srcX0 = static_cast<int64_t>(x) + dstX0;
	const int64_t srcY0 = static_cast<int64_t>(y) + dstY0;
	const int64_t copyW = std::min<int64_t>(static_cast<int64_t>(w) - dstX0, static_cast<int64_t>(mipW) - srcX0);
	const int64_t copyH = std::min<int64_t>(static_cast<int64_t>(h) - dstY0, static_cast<int64_t>(mipH) - srcY0);
	if (copyW <= 0 || copyH <= 0) {
		outRgbaFloat.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0.0f);
		return true;
	}

	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(copyW) * static_cast<VkDeviceSize>(copyH) * bytesPerPx;
	VkBufferObj staging{};
	if (!CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, staging))
		return false;

	VkCommandBuffer cmd = ctx.BeginOneShot();
	bool ok = false;
	if (cmd != VK_NULL_HANDLE) {
		VkImageMemoryBarrier2 bar{};
		bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		bar.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		bar.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
		bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
		bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		bar.image = srcImg;
		bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, srcMip, 1u, 0u, 1u };
		VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dep.imageMemoryBarrierCount = 1u;
		dep.pImageMemoryBarriers = &bar;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

		VkBufferImageCopy reg{};
		reg.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, srcMip, 0u, 1u };
		reg.imageOffset = { static_cast<int32_t>(srcX0), static_cast<int32_t>(flipY ? (mipH - srcY0 - copyH) : srcY0), 0 };
		reg.imageExtent = { static_cast<uint32_t>(copyW), static_cast<uint32_t>(copyH), 1u };
		ctx.fn.vkCmdCopyImageToBuffer(cmd, srcImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1u, &reg);

		bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
		bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
		ok = ctx.EndOneShot(cmd);
	}

	if (ok && staging.mapped != nullptr) {
		outRgbaFloat.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0.0f);
		const auto* raw = static_cast<const uint8_t*>(staging.mapped);
		constexpr float inv255 = 1.0f / 255.0f;
		for (int64_t rIdx = 0; rIdx < copyH; ++rIdx) {
			const uint32_t dstRowIdx = static_cast<uint32_t>(dstY0 + rIdx);
			const int64_t srcRow = flipY ? (copyH - 1 - rIdx) : rIdx;
			float* dstRow = outRgbaFloat.data() + (static_cast<size_t>(dstRowIdx) * w + static_cast<size_t>(dstX0)) * 4u;
			const uint8_t* srcRowPtr = raw + static_cast<size_t>(srcRow * copyW) * bytesPerPx;
			for (int64_t col = 0; col < copyW; ++col) {
				const uint8_t* sp = srcRowPtr + static_cast<size_t>(col) * bytesPerPx;
				float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
				switch (srcFmt) {
					case VK_FORMAT_R8_UNORM:
						r = static_cast<float>(sp[0]) * inv255;
						break;
					case VK_FORMAT_R8G8_UNORM:
						r = static_cast<float>(sp[0]) * inv255;
						g = static_cast<float>(sp[1]) * inv255;
						break;
					case VK_FORMAT_R8G8B8A8_UNORM:
					case VK_FORMAT_R8G8B8A8_SRGB:
						r = static_cast<float>(sp[0]) * inv255;
						g = static_cast<float>(sp[1]) * inv255;
						b = static_cast<float>(sp[2]) * inv255;
						a = static_cast<float>(sp[3]) * inv255;
						break;
					case VK_FORMAT_B8G8R8A8_UNORM:
						b = static_cast<float>(sp[0]) * inv255;
						g = static_cast<float>(sp[1]) * inv255;
						r = static_cast<float>(sp[2]) * inv255;
						a = static_cast<float>(sp[3]) * inv255;
						break;
					case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
						uint32_t pk = 0u;
						std::memcpy(&pk, sp, 4u);
						r = static_cast<float>(pk & 0x3FFu) * (1.0f / 1023.0f);
						g = static_cast<float>((pk >> 10u) & 0x3FFu) * (1.0f / 1023.0f);
						b = static_cast<float>((pk >> 20u) & 0x3FFu) * (1.0f / 1023.0f);
						a = static_cast<float>((pk >> 30u) & 0x3u) * (1.0f / 3.0f);
					} break;
					case VK_FORMAT_R16_SFLOAT: {
						uint16_t h0 = 0u;
						std::memcpy(&h0, sp, 2u);
						r = HalfBitsToFloat(h0);
					} break;
					case VK_FORMAT_R16G16_SFLOAT: {
						uint16_t hs[2]{};
						std::memcpy(hs, sp, 4u);
						r = HalfBitsToFloat(hs[0]);
						g = HalfBitsToFloat(hs[1]);
					} break;
					case VK_FORMAT_R16G16B16A16_SFLOAT: {
						uint16_t hs[4]{};
						std::memcpy(hs, sp, 8u);
						r = HalfBitsToFloat(hs[0]);
						g = HalfBitsToFloat(hs[1]);
						b = HalfBitsToFloat(hs[2]);
						a = HalfBitsToFloat(hs[3]);
					} break;
					case VK_FORMAT_R32_SFLOAT:
						std::memcpy(&r, sp, 4u);
						break;
					case VK_FORMAT_R32G32_SFLOAT:
						std::memcpy(&r, sp, 4u);
						std::memcpy(&g, sp + 4u, 4u);
						break;
					case VK_FORMAT_R32G32B32A32_SFLOAT:
						std::memcpy(&r, sp, 4u);
						std::memcpy(&g, sp + 4u, 4u);
						std::memcpy(&b, sp + 8u, 4u);
						std::memcpy(&a, sp + 12u, 4u);
						break;
					default:
						break;
				}
				dstRow[col * 4u + 0u] = r;
				dstRow[col * 4u + 1u] = g;
				dstRow[col * 4u + 2u] = b;
				dstRow[col * 4u + 3u] = a;
			}
		}
	}
	DestroyBuffer(ctx, staging);
	return ok;
}

bool CVkRenderer::ReadbackScreenDepth(int x, int y, uint32_t w, uint32_t h, float* outDepthBottomUp)
{
	if (!initialized || !zeroGlMode || outDepthBottomUp == nullptr || w == 0u || h == 0u)
		return false;
	FlushCurrentFrameForReadback(false);
	const size_t pxCount = static_cast<size_t>(w) * static_cast<size_t>(h);
	if (!gDepthValid || gDepth.image == VK_NULL_HANDLE || gDepth.extent.width == 0u || gDepth.extent.height == 0u) {
		for (size_t i = 0; i < pxCount; ++i)
			outDepthBottomUp[i] = 1.0f;
		return true;
	}

	const uint32_t imgW = gDepth.extent.width;
	const uint32_t imgH = gDepth.extent.height;
	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(imgW) * static_cast<VkDeviceSize>(imgH) * sizeof(float);
	VkBufferObj staging{};
	if (!CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, staging))
		return false;

	VkCommandBuffer cmd = ctx.BeginOneShot();
	bool ok = false;
	if (cmd != VK_NULL_HANDLE) {
		ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
			gDepthLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		VkBufferImageCopy reg{};
		reg.imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u };
		reg.imageExtent = { imgW, imgH, 1u };
		ctx.fn.vkCmdCopyImageToBuffer(cmd, gDepth.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1u, &reg);
		ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, gDepthLayout,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
		ok = ctx.EndOneShot(cmd);
	}

	if (ok && staging.mapped != nullptr) {
		const auto* src = static_cast<const uint32_t*>(staging.mapped);
		const auto decodeDepth = [this](uint32_t bits) {
			return (sceneDepthFmt == VK_FORMAT_D24_UNORM_S8_UINT) ? static_cast<float>(bits & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu) : std::bit_cast<float>(bits);
		};
		const uint32_t dispW = std::max(1u, curDisplayExtent.width > 0u ? curDisplayExtent.width : imgW);
		const uint32_t dispH = std::max(1u, curDisplayExtent.height > 0u ? curDisplayExtent.height : imgH);
		for (uint32_t ry = 0; ry < h; ++ry) {
			const int64_t glY = static_cast<int64_t>(y) + static_cast<int64_t>(ry);
			for (uint32_t rx = 0; rx < w; ++rx) {
				const int64_t glX = static_cast<int64_t>(x) + static_cast<int64_t>(rx);
				float d = 1.0f;
				if (glX >= 0 && glX < static_cast<int64_t>(dispW) && glY >= 0 && glY < static_cast<int64_t>(dispH)) {
					const uint32_t sx = std::min(imgW - 1u, static_cast<uint32_t>((glX * imgW) / dispW));
					const uint32_t syBottom = std::min(imgH - 1u, static_cast<uint32_t>((glY * imgH) / dispH));
					const uint32_t srcRow = (imgH - 1u) - syBottom;
					d = decodeDepth(src[static_cast<size_t>(srcRow) * imgW + sx]);
				}
				outDepthBottomUp[static_cast<size_t>(ry) * w + rx] = d;
			}
		}
	}
	DestroyBuffer(ctx, staging);
	return ok;
}

bool CVkRenderer::PresentSwapchain()
{
	if (!initialized || !swapchain.IsActive())
		return false;
	int curW = 0, curH = 0;
	SDL_GetWindowSize(globalRendering->GetWindow(), &curW, &curH);
	const uint32_t winW = static_cast<uint32_t>(std::max(0, curW));
	const uint32_t winH = static_cast<uint32_t>(std::max(0, curH));
	const int vsync = configHandler->GetInt("VSync");

	if (!zeroGlMode)
		return false;

	if (winW == 0 || winH == 0) {
		if (cmdOpenThisFrame) {
			VkFrameSlot& slot = ctx.frames[openFrameIdx];
			texCache.RecordPendingUploads(ctx, slot.cmdBuf);
			SubmitFrame(slot);
			cmdOpenThisFrame = false;
			presentImgHasWorld = false;
			midFrameFlushedThisFrame = false;
			uiImgClearedThisFrame = false;
			depthResolvedThisFrame = false;
			didPostUnitThisFrame = false;
			coveredOverlayPending = false;
			lightGlowPending = false;
			didScreenUiThisFrame = false;
			drewGhostsThisFrame = false;
			ctx.frameIndex = (openFrameIdx + 1u) % MAX_FRAMES_IN_FLIGHT;
		} else if (texCache.HasPendingUploads()) {
			texCache.FlushPendingUploadsNow(ctx);
		}
		ctx.fn.vkWaitForFences(ctx.device, 1, &ctx.frames[ctx.frameIndex].inFlight, VK_TRUE, UINT64_MAX);
		texCache.BeginFrameUploads(ctx, ctx.frameIndex);
		overlay.BeginFrame(ctx.frameIndex);
		gl4Runtime.BeginFrame(ctx, ctx.frameIndex);
		return true;
	}

	const uint32_t fi = cmdOpenThisFrame ? openFrameIdx : ctx.frameIndex;
	VkFrameSlot& slot = ctx.frames[fi];
	if (cmdOpenThisFrame)
		RecordGroundOverlays(slot, fi);
	VkCommandBuffer cmd = slot.cmdBuf;

	if (!cmdOpenThisFrame) {
		swapchain.SetHdrConfig(ctx, hdrConfig, hdrPeakNitsConfig, hdrUiNitsConfig);
		swapchain.SyncHdrState(ctx, winW, winH, vsync);
		if (!EnsurePresentTarget(winW, winH))
			return false;
		frameHdrActive = swapchain.IsHdrActive();
		if (frameHdrActive)
			EnsureHdrPresentPipeline(swapchain.swapFormat);
		ctx.fn.vkWaitForFences(ctx.device, 1, &slot.inFlight, VK_TRUE, UINT64_MAX);
		ctx.fn.vkResetFences(ctx.device, 1, &slot.inFlight);
		ctx.fn.vkResetCommandPool(ctx.device, slot.cmdPool, 0);

		VkCommandBufferBeginInfo bi{};
		bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		ctx.fn.vkBeginCommandBuffer(cmd, &bi);

		VkImageObj& curPresentImg = frameHdrActive ? presentHdrImgs[fi] : presentColorImgs[fi];
		texCache.RecordPendingUploads(ctx, cmd);

		if (frameHdrActive) {
			const VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
			const VkClearColorValue blackVal{ { 0.0f, 0.0f, 0.0f, 1.0f } };
			const VkClearColorValue zeroVal{ { 0.0f, 0.0f, 0.0f, 0.0f } };
			ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
			ctx.fn.vkCmdClearColorImage(cmd, curPresentImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &blackVal, 1u, &colorRange);
			ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

			ctx.TransitionImage(cmd, presentUiImgs[fi].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
			ctx.fn.vkCmdClearColorImage(cmd, presentUiImgs[fi].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroVal, 1u, &colorRange);
			ctx.TransitionImage(cmd, presentUiImgs[fi].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

			const float transparentClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			overlay.RecordScreenPass(ctx, texCache, cmd, presentUiImgs[fi].view, VK_NULL_HANDLE,
				presentUiImgs[fi].extent, true, transparentClear, &gl4Runtime, false, {}, VK_FORMAT_R8G8B8A8_UNORM,
				VK_NULL_HANDLE, presentUiImgs[fi].image, VK_NULL_HANDLE);
		} else {
			ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

			const float blackClear[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			overlay.RecordScreenPass(ctx, texCache, cmd, curPresentImg.view, VK_NULL_HANDLE,
				curPresentImg.extent, true, blackClear, &gl4Runtime, false, {}, curPresentImg.format,
				VK_NULL_HANDLE, curPresentImg.image, VK_NULL_HANDLE);
		}
	} else {
		VkImageObj& curPresentImg = frameHdrActive ? presentHdrImgs[fi] : presentColorImgs[fi];
		texCache.RecordPendingUploads(ctx, cmd);

		if (frameHdrActive && !uiImgClearedThisFrame) {
			const VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
			const VkClearColorValue zeroVal{ { 0.0f, 0.0f, 0.0f, 0.0f } };
			ctx.TransitionImage(cmd, presentUiImgs[fi].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
			ctx.fn.vkCmdClearColorImage(cmd, presentUiImgs[fi].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroVal, 1u, &colorRange);
			ctx.TransitionImage(cmd, presentUiImgs[fi].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
				VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			uiImgClearedThisFrame = true;
		}

		// World pass already wrote curPresentImg in VK_IMAGE_LAYOUT_GENERAL!
		ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
			VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

		RecordQueuedOverlays(cmd, fi, true);
	}

	VkImageObj& curPresentImg = frameHdrActive ? presentHdrImgs[fi] : presentColorImgs[fi];

	uint32_t imgIdx = 0;
	VkSemaphore imgAvailSem = VK_NULL_HANDLE;
	if (!swapchain.AcquireZeroGL(ctx, fi, winW, winH, vsync, imgIdx, imgAvailSem)) {
		SubmitFrame(slot);
		if (presentImgHasWorld)
			gDepthValid = true;
		cmdOpenThisFrame = false;
		presentImgHasWorld = false;
		midFrameFlushedThisFrame = false;
		uiImgClearedThisFrame = false;
		depthResolvedThisFrame = false;
		didPostUnitThisFrame = false;
		coveredOverlayPending = false;
		lightGlowPending = false;
		didScreenUiThisFrame = false;
		drewGhostsThisFrame = false;
		ctx.frameIndex = (fi + 1u) % MAX_FRAMES_IN_FLIGHT;
		ctx.fn.vkWaitForFences(ctx.device, 1, &ctx.frames[ctx.frameIndex].inFlight, VK_TRUE, UINT64_MAX);
		texCache.BeginFrameUploads(ctx, ctx.frameIndex);
		overlay.BeginFrame(ctx.frameIndex);
		gl4Runtime.BeginFrame(ctx, ctx.frameIndex);
		return false;
	}

	const bool useHdrPresent = frameHdrActive && swapchain.IsHdrActive()
		&& presentHdrAllocated
		&& presentHdrImgs[fi].extent.width > 1u && presentHdrImgs[fi].extent.height > 1u
		&& presentUiImgs[fi].extent.width > 1u && presentUiImgs[fi].extent.height > 1u
		&& imgIdx < swapchain.swapImageViews.size()
		&& EnsureHdrPresentPipeline(swapchain.swapFormat)
		&& hdrPresentSets[fi] != VK_NULL_HANDLE;

	if (useHdrPresent) {
		ctx.TransitionImage(cmd, curPresentImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		ctx.TransitionImage(cmd, presentUiImgs[fi].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		ctx.TransitionImage(cmd, swapchain.swapImages[imgIdx], VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

		VkDescriptorImageInfo hdrInInfos[2] = {
			{ texCache.linearClampSampler, curPresentImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
			{ texCache.linearClampSampler, presentUiImgs[fi].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		};
		const uint64_t hdrKey[4] = {
			reinterpret_cast<uint64_t>(texCache.linearClampSampler), reinterpret_cast<uint64_t>(curPresentImg.view),
			reinterpret_cast<uint64_t>(texCache.linearClampSampler), reinterpret_cast<uint64_t>(presentUiImgs[fi].view),
		};
		if (!IsDescCacheHit(hdrPresentSets[fi], hdrKey, 4u)) {
			VkWriteDescriptorSet ws[2]{};
			ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			ws[0].dstSet = hdrPresentSets[fi];
			ws[0].dstBinding = 0u;
			ws[0].descriptorCount = 1u;
			ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			ws[0].pImageInfo = &hdrInInfos[0];
			ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			ws[1].dstSet = hdrPresentSets[fi];
			ws[1].dstBinding = 1u;
			ws[1].descriptorCount = 1u;
			ws[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			ws[1].pImageInfo = &hdrInInfos[1];
			ctx.fn.vkUpdateDescriptorSets(ctx.device, 2u, ws, 0u, nullptr);
		}

		VkRenderingAttachmentInfo outAtt{};
		outAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		outAtt.imageView = swapchain.swapImageViews[imgIdx];
		outAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		outAtt.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		outAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

		VkRenderingInfo hdrRi{};
		hdrRi.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		hdrRi.renderArea = { {0, 0}, swapchain.swapExtent };
		hdrRi.layerCount = 1u;
		hdrRi.colorAttachmentCount = 1u;
		hdrRi.pColorAttachments = &outAtt;

		struct HdrPresentPC { float peakNits; float uiNits; uint32_t hdrMode; uint32_t pad; };
		const HdrPresentPC pc{ swapchain.hdrPeakNits, swapchain.hdrUiNits, swapchain.activeHdrMode, 0u };

		ctx.fn.vkCmdBeginRendering(cmd, &hdrRi);
		VkViewport hvp{ 0.0f, 0.0f, static_cast<float>(swapchain.swapExtent.width), static_cast<float>(swapchain.swapExtent.height), 0.0f, 1.0f };
		VkRect2D hsc{ {0, 0}, swapchain.swapExtent };
		ctx.fn.vkCmdSetViewport(cmd, 0, 1, &hvp);
		ctx.fn.vkCmdSetScissor(cmd, 0, 1, &hsc);
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hdrPresentPipe);
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hdrPresentPipeLayout, 0, 1, &hdrPresentSets[fi], 0, nullptr);
		ctx.fn.vkCmdPushConstants(cmd, hdrPresentPipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
		ctx.fn.vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
		ctx.fn.vkCmdEndRendering(cmd);

		ctx.TransitionImage(cmd, swapchain.swapImages[imgIdx], VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);
	} else {
		// Blit curPresentImg (top-down) -> VK_KHR_swapchain image (top-down, ZERO Y-flip!)
		VkImageObj& sdrSrcImg = presentColorImgs[fi];
		const VkImageLayout sdrOldLayout = frameHdrActive ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		ctx.TransitionImage(cmd, sdrSrcImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			sdrOldLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		ctx.TransitionImage(cmd, swapchain.swapImages[imgIdx], VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

		if (sdrSrcImg.format == swapchain.swapFormat
		 && sdrSrcImg.extent.width == swapchain.swapExtent.width
		 && sdrSrcImg.extent.height == swapchain.swapExtent.height) {
			VkImageCopy copyReg{};
			copyReg.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			copyReg.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			copyReg.extent = { swapchain.swapExtent.width, swapchain.swapExtent.height, 1 };
			ctx.fn.vkCmdCopyImage(cmd,
				sdrSrcImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				swapchain.swapImages[imgIdx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				1, &copyReg);
		} else {
			VkImageBlit blit{};
			blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			blit.srcOffsets[0] = { 0, 0, 0 };
			blit.srcOffsets[1] = { static_cast<int32_t>(sdrSrcImg.extent.width), static_cast<int32_t>(sdrSrcImg.extent.height), 1 };
			blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			blit.dstOffsets[0] = { 0, 0, 0 };
			blit.dstOffsets[1] = { static_cast<int32_t>(swapchain.swapExtent.width), static_cast<int32_t>(swapchain.swapExtent.height), 1 };
			ctx.fn.vkCmdBlitImage(cmd,
				sdrSrcImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				swapchain.swapImages[imgIdx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				1, &blit, VK_FILTER_NEAREST);
		}

		ctx.TransitionImage(cmd, swapchain.swapImages[imgIdx], VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);
	}

	ctx.fn.vkEndCommandBuffer(cmd);

	WaitForParticleCopy();
	const auto cmdBufs = GetSubmitInfos(slot);
	const bool presented = swapchain.SubmitAndPresentZeroGL(ctx, imgIdx, imgAvailSem, { cmdBufs.data(), slot.numFinishedCmdBufs + 1u }, slot.inFlight, winW, winH, vsync);
	slot.numFinishedCmdBufs = 0u;
	if (presented) {
		lastPresentedSlot = fi;
		lastPresentedWasHdr = useHdrPresent;
		hasValidPresentSlot = true;
		presentSlotLayouts[fi] = useHdrPresent ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		uiSlotLayouts[fi] = useHdrPresent ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
	}
	if (presentImgHasWorld)
		gDepthValid = true;

	cmdOpenThisFrame = false;
	presentImgHasWorld = false;
	midFrameFlushedThisFrame = false;
	uiImgClearedThisFrame = false;
	depthResolvedThisFrame = false;
	didPostUnitThisFrame = false;
	coveredOverlayPending = false;
	lightGlowPending = false;
	didScreenUiThisFrame = false;
	drewGhostsThisFrame = false;
	ctx.frameIndex = (fi + 1u) % MAX_FRAMES_IN_FLIGHT;
	ctx.fn.vkWaitForFences(ctx.device, 1, &ctx.frames[ctx.frameIndex].inFlight, VK_TRUE, UINT64_MAX);
	texCache.BeginFrameUploads(ctx, ctx.frameIndex);
	overlay.BeginFrame(ctx.frameIndex);
	gl4Runtime.BeginFrame(ctx, ctx.frameIndex);
	VkGLShim::NotifyFramePresented();
	return presented;
}

bool CVkRenderer::HasNativeSwapchain() const
{
	return initialized && zeroGlMode && swapchain.IsActive();
}

bool CVkRenderer::HandlesShadows() const
{
	return IsEnabled() && (GetQualityProfile(qualityConfig).shadowMapSize > 0u);
}

bool CVkRenderer::GetZeroGLShadowViewMatrix(CMatrix44f& outMat) const
{
	if (!zeroGlMode)
		return false;
	const VkQualityProfile qp = GetQualityProfile(qualityConfig);
	if (qp.shadowMapSize == 0u)
		return false;

	if (shadowMapValid) {
		std::memcpy(&outMat.m[0], cachedShadowVP, sizeof(cachedShadowVP));
	} else if (camera != nullptr && readMap != nullptr) {
		const auto& sky = ISky::GetSky();
		const float4 sunDir4 = (sky != nullptr && sky->GetLight() != nullptr)
			? sky->GetLight()->GetLightDir()
			: float4(0.4f, 0.8f, 0.4f, 1.0f);
		const float3 sunDir3 = float3(sunDir4.x, sunDir4.y, sunDir4.z).SafeNormalize();
		const uint32_t shRes = (curShadowMapSize > 1u) ? curShadowMapSize : qp.shadowMapSize;
		outMat = FitShadowMap(camera, sunDir3, shRes).viewProj;
	} else {
		return false;
	}
	// Scale NDC xy [-1,1] -> [-0.5,0.5] so GL4 shaders computing pos.xy + 0.5 sample [0,1] Vulkan shadowMap UVs
	for (int col = 0; col < 4; ++col) {
		outMat.m[col * 4 + 0] *= 0.5f;
		outMat.m[col * 4 + 1] *= 0.5f;
	}
	// A bias of 1.4 elmos, small enough for the shadows of short grass blades
	outMat.m[14] -= 1.4f * float3(outMat.m[2], outMat.m[6], outMat.m[10]).Length();
	return true;
}

void CVkRenderer::QueueGhostModel(const S3DModel* model, const CMatrix44f& worldMat, const float tintRgba[4], int team)
{
	if (!zeroGlMode || model == nullptr || model->indxCount == 0u || model->indxStart == ~0u || model->id < 0)
		return;
	if (queuedGhosts.size() >= MAX_GHOSTS)
		return;
	GhostDraw gd{};
	gd.model = model;
	std::memcpy(gd.worldMat, worldMat.m, sizeof(gd.worldMat));
	if (tintRgba != nullptr) {
		std::memcpy(gd.tint, tintRgba, sizeof(gd.tint));
	}
	gd.team = team;
	// Warm texture cache before PresentSwapchain() calls texCache.RecordPendingUploads(ctx, cmd)
	RefreshSlotCachesIfReallocated();
	if (model->textureType == 0) {
		if (!cached3doValid) {
			cached3doTex1 = texCache.MirrorGLTexture(ctx, textureHandler3DO.GetAtlasTex1ID(), false, true, VkTextureCache::FALLBACK_WHITE);
			cached3doTex2 = texCache.MirrorGLTexture(ctx, textureHandler3DO.GetAtlasTex2ID(), false, true, VkTextureCache::FALLBACK_BLACK);
			cached3doNtcId = 0u;
			cached3doValid = true;
		}
	} else {
		const uint32_t tt = static_cast<uint32_t>(model->textureType);
		if (tt >= modelTexCache.size())
			modelTexCache.resize(tt + 64u);
		if (!modelTexCache[tt].valid) {
			ModelTexCacheEntry& entry = modelTexCache[tt];
			entry.tex1 = VkTextureCache::FALLBACK_WHITE;
			entry.tex2 = VkTextureCache::FALLBACK_BLACK;
			entry.ntcId = 0u;
			if (const auto* texMat = textureHandlerS3O.GetTexture(tt)) {
				entry.tex1 = texCache.MirrorGLTexture(ctx, texMat->tex1, false, true, VkTextureCache::FALLBACK_WHITE);
				entry.tex2 = texCache.MirrorGLTexture(ctx, texMat->tex2, false, true, VkTextureCache::FALLBACK_BLACK);
			}
			entry.valid = true;
		}
	}
	queuedGhosts.push_back(gd);
}

bool CVkRenderer::EnsureHdrPresentPipeline(VkFormat swapFmt)
{
	if (hdrPresentPipe != VK_NULL_HANDLE && hdrPresentPipeFmt == swapFmt)
		return true;
	if (hdrPresentPipe != VK_NULL_HANDLE) {
		if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
			ctx.fn.vkDeviceWaitIdle(ctx.device);
		ctx.fn.vkDestroyPipeline(ctx.device, hdrPresentPipe, nullptr);
		hdrPresentPipe = VK_NULL_HANDLE;
	}
	VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
	if (!CreateShaderModule(ctx, kVkSkyVertSpv, kVkSkyVertSpvWords, vs)
	 || !CreateShaderModule(ctx, kVkHdrPresentFragSpv, kVkHdrPresentFragSpvWords, fs)) {
		if (vs) ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
		if (fs) ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
		return false;
	}

	VkPipelineShaderStageCreateInfo stages[2]{};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fs; stages[1].pName = "main";

	VkPipelineVertexInputStateCreateInfo vi{};
	vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	VkPipelineInputAssemblyStateCreateInfo ia{};
	ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	VkPipelineViewportStateCreateInfo vp{};
	vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	vp.viewportCount = 1; vp.scissorCount = 1;
	VkPipelineRasterizationStateCreateInfo rs{};
	rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
	VkPipelineMultisampleStateCreateInfo ms{};
	ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	VkPipelineDepthStencilStateCreateInfo ds{};
	ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	VkPipelineColorBlendAttachmentState blend{};
	blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
	VkPipelineColorBlendStateCreateInfo cb{};
	cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	cb.attachmentCount = 1; cb.pAttachments = &blend;
	VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo dyn{};
	dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dyn.dynamicStateCount = 2; dyn.pDynamicStates = dynStates;
	VkPipelineRenderingCreateInfo rendCi{};
	rendCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
	rendCi.colorAttachmentCount = 1; rendCi.pColorAttachmentFormats = &swapFmt;

	VkGraphicsPipelineCreateInfo gpCi{};
	gpCi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	gpCi.pNext = &rendCi;
	gpCi.stageCount = 2; gpCi.pStages = stages;
	gpCi.pVertexInputState = &vi; gpCi.pInputAssemblyState = &ia;
	gpCi.pViewportState = &vp; gpCi.pRasterizationState = &rs;
	gpCi.pMultisampleState = &ms; gpCi.pDepthStencilState = &ds;
	gpCi.pColorBlendState = &cb; gpCi.pDynamicState = &dyn;
	gpCi.layout = hdrPresentPipeLayout;

	const VkResult res = ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &hdrPresentPipe);
	ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
	ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
	if (res == VK_SUCCESS) {
		hdrPresentPipeFmt = swapFmt;
		return true;
	}
	hdrPresentPipe = VK_NULL_HANDLE;
	hdrPresentPipeFmt = VK_FORMAT_UNDEFINED;
	return false;
}

void CVkRenderer::EnsureGhostPipeline(VkFormat colorFmt)
{
	if (ghostPipe != VK_NULL_HANDLE && ghostPipeColorFmt == colorFmt)
		return;
	if (ghostPipe != VK_NULL_HANDLE) {
		if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
			ctx.fn.vkDeviceWaitIdle(ctx.device);
		ctx.fn.vkDestroyPipeline(ctx.device, ghostPipe, nullptr);
		ghostPipe = VK_NULL_HANDLE;
	}
	VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
	if (!CreateShaderModule(ctx, kVkModelVertSpv, kVkModelVertSpvWords, vs)
	 || !CreateShaderModule(ctx, kVkModelFragSpv, kVkModelFragSpvWords, fs)) {
		if (vs) ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
		if (fs) ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
		return;
	}

	VkVertexInputBindingDescription modelBind{};
	modelBind.binding = 0;
	modelBind.stride = sizeof(SVertexData);
	modelBind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription modelAttrs[7]{};
	modelAttrs[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(offsetof(SVertexData, pos)) };
	modelAttrs[1] = { 1, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(offsetof(SVertexData, normal)) };
	modelAttrs[2] = { 2, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(offsetof(SVertexData, sTangent)) };
	modelAttrs[3] = { 3, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(offsetof(SVertexData, tTangent)) };
	modelAttrs[4] = { 4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(SVertexData, texCoords[0])) };
	modelAttrs[5] = { 5, 0, VK_FORMAT_R32G32B32_UINT,      static_cast<uint32_t>(offsetof(SVertexData, boneIDsLow)) };
	modelAttrs[6] = { 6, 0, VK_FORMAT_R8G8B8A8_UNORM,      static_cast<uint32_t>(offsetof(SVertexData, color)) };

	VkPipelineShaderStageCreateInfo stages[2]{};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fs; stages[1].pName = "main";

	VkPipelineVertexInputStateCreateInfo vi{};
	vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vi.vertexBindingDescriptionCount = 1;
	vi.pVertexBindingDescriptions = &modelBind;
	vi.vertexAttributeDescriptionCount = 7;
	vi.pVertexAttributeDescriptions = modelAttrs;

	VkPipelineInputAssemblyStateCreateInfo ia{};
	ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

	VkPipelineViewportStateCreateInfo vp{};
	vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	vp.viewportCount = 1;
	vp.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo rs{};
	rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rs.polygonMode = VK_POLYGON_MODE_FILL;
	rs.cullMode = VK_CULL_MODE_NONE; // OpenGL also blends the back faces of ghosts
	rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rs.lineWidth = 1.0f;

	VkPipelineMultisampleStateCreateInfo ms{};
	ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

	VkPipelineDepthStencilStateCreateInfo ds{};
	ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	ds.depthTestEnable = VK_TRUE;
	ds.depthWriteEnable = VK_FALSE;
	ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

	// Blend = modelColor * (tint.rgb * tint.a) + dstColor * (1 - tint.a)
	VkPipelineColorBlendAttachmentState blend{};
	blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
	blend.blendEnable = VK_TRUE;
	blend.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
	blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
	blend.colorBlendOp = VK_BLEND_OP_ADD;
	blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
	blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
	blend.alphaBlendOp = VK_BLEND_OP_ADD;

	VkPipelineColorBlendStateCreateInfo cb{};
	cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	cb.attachmentCount = 1;
	cb.pAttachments = &blend;

	VkDynamicState dynStates[3] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS };
	VkPipelineDynamicStateCreateInfo dyn{};
	dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dyn.dynamicStateCount = 3;
	dyn.pDynamicStates = dynStates;

	VkPipelineRenderingCreateInfo rendCi{};
	rendCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
	rendCi.colorAttachmentCount = 1;
	rendCi.pColorAttachmentFormats = &colorFmt;
	rendCi.depthAttachmentFormat = screenDepthStencilFmt;
	rendCi.stencilAttachmentFormat = screenDepthStencilFmt;

	VkGraphicsPipelineCreateInfo gpCi{};
	gpCi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	gpCi.pNext = &rendCi;
	gpCi.stageCount = 2;
	gpCi.pStages = stages;
	gpCi.pVertexInputState = &vi;
	gpCi.pInputAssemblyState = &ia;
	gpCi.pViewportState = &vp;
	gpCi.pRasterizationState = &rs;
	gpCi.pMultisampleState = &ms;
	gpCi.pDepthStencilState = &ds;
	gpCi.pColorBlendState = &cb;
	gpCi.pDynamicState = &dyn;
	gpCi.layout = scenePipeLayout;

	if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &ghostPipe) == VK_SUCCESS) {
		ghostPipeColorFmt = colorFmt;
	} else {
		ghostPipe = VK_NULL_HANDLE;
		ghostPipeColorFmt = VK_FORMAT_UNDEFINED;
	}
	ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
	ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
}

void CVkRenderer::RecordDrawGhostModels(VkCommandBuffer cb, uint32_t fi, const RecoilVk::VkImageObj& colorTarget, VkImageView depthView)
{
	if (queuedGhosts.empty() || modelVertBuf.buffer == VK_NULL_HANDLE || modelIndxBuf.buffer == VK_NULL_HANDLE
	 || depthView == VK_NULL_HANDLE || colorTarget.view == VK_NULL_HANDLE
	 || mirroredVertCount == 0 || mirroredIndxCount == 0)
		return;
	static VkDevice sBlendDev = VK_NULL_HANDLE;
	static PFN_vkCmdSetBlendConstants sSetBlendConstants = nullptr;
	if (sBlendDev != ctx.device) {
		sBlendDev = ctx.device;
		sSetBlendConstants = (ctx.fn.vkGetDeviceProcAddr != nullptr)
			? reinterpret_cast<PFN_vkCmdSetBlendConstants>(ctx.fn.vkGetDeviceProcAddr(ctx.device, "vkCmdSetBlendConstants"))
			: nullptr;
	}
	if (sSetBlendConstants == nullptr)
		return;

	EnsureGhostPipeline(colorTarget.format);
	if (ghostPipe == VK_NULL_HANDLE)
		return;

	const uint32_t frameTransformBase = GetFrameTransformBase(fi);
	auto* dstTra = static_cast<Transform*>(transformBuf.mapped) + frameTransformBase;
	auto* dstInst = static_cast<VkModelInstance*>(instanceBufs[fi].mapped);

	const auto& traDataRef = transformsMemStorage.GetData();
	const size_t totalTraCount = transformsMemStorage.GetSize();
	const uint32_t ghostTraBase = MAX_TRANSFORMS - GHOST_TRA_RESERVE;
	const uint32_t ghostInstBase = MAX_INSTANCES - MAX_GHOSTS;
	uint32_t traCursor = ghostTraBase;
	uint32_t instCursor = ghostInstBase;
	static spring::unordered_map<const S3DModel*, uint32_t> packedBposes;
	packedBposes.clear();

	VkRenderingAttachmentInfo colorAtt{};
	colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	colorAtt.imageView = colorTarget.view;
	colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

	VkRenderingAttachmentInfo depthAtt{};
	depthAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	depthAtt.imageView = depthView;
	depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

	VkRenderingInfo ri{};
	ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	ri.renderArea = { {0, 0}, colorTarget.extent };
	ri.layerCount = 1;
	ri.colorAttachmentCount = 1;
	ri.pColorAttachments = &colorAtt;
	ri.pDepthAttachment = &depthAtt;
	ri.pStencilAttachment = &depthAtt;

	ctx.fn.vkCmdBeginRendering(cb, &ri);
	VkRect2D sc{ {0, 0}, colorTarget.extent };
	if (worldViewRect.extent.width > 0u && worldViewRect.extent.height > 0u
	 && worldViewRect.offset.x >= 0 && worldViewRect.offset.y >= 0
	 && static_cast<uint32_t>(worldViewRect.offset.x) + worldViewRect.extent.width <= colorTarget.extent.width
	 && static_cast<uint32_t>(worldViewRect.offset.y) + worldViewRect.extent.height <= colorTarget.extent.height) {
		sc = worldViewRect;
	}
	VkViewport vp{
		static_cast<float>(sc.offset.x), static_cast<float>(sc.offset.y),
		static_cast<float>(sc.extent.width), static_cast<float>(sc.extent.height),
		0.0f, 1.0f
	};
	ctx.fn.vkCmdSetViewport(cb, 0, 1, &vp);
	ctx.fn.vkCmdSetScissor(cb, 0, 1, &sc);
	ctx.fn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, ghostPipe);
	VkDescriptorSet bindPair[2] = { texCache.bindlessSet, sceneSets[fi] };
	ctx.fn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipeLayout, 0, 2, bindPair, 0, nullptr);
	VkDeviceSize zeroOff = 0;
	ctx.fn.vkCmdBindVertexBuffers(cb, 0, 1, &modelVertBuf.buffer, &zeroOff);
	ctx.fn.vkCmdBindIndexBuffer(cb, modelIndxBuf.buffer, 0, VK_INDEX_TYPE_UINT32);

	for (const GhostDraw& g : queuedGhosts) {
		if (instCursor >= MAX_INSTANCES)
			break;
		const S3DModel* model = g.model;
		if (model == nullptr || model->indxCount == 0u || model->indxStart == ~0u
		 || static_cast<size_t>(model->indxStart) + static_cast<size_t>(model->indxCount) > mirroredIndxCount)
			continue;
		const size_t bposeOff = transformsUploader.GetElemOffset(model);
		const size_t nPieces = static_cast<size_t>(std::max(1, model->numPieces));
		if (bposeOff == TransformsMemStorage::INVALID_INDEX || bposeOff + nPieces > totalTraCount)
			continue;
		if (traCursor + nPieces + 1u > MAX_TRANSFORMS)
			break;

		const auto [bposeIt, isNewModel] = packedBposes.emplace(model, traCursor);
		const uint32_t packedBpose = bposeIt->second;
		if (isNewModel) {
			std::memcpy(dstTra + traCursor, traDataRef.data() + bposeOff, nPieces * sizeof(Transform));
			traCursor += static_cast<uint32_t>(nPieces);
		}

		CMatrix44f wm;
		std::memcpy(wm.m, g.worldMat, sizeof(wm.m));
		const uint32_t packedWorld = traCursor++;
		dstTra[packedWorld] = Transform::FromMatrix(wm);

		uint32_t tex1Slot = VkTextureCache::FALLBACK_WHITE;
		uint32_t tex2Slot = VkTextureCache::FALLBACK_BLACK;
		uint32_t ntcId = 0u;
		if (model->textureType == 0) {
			if (cached3doValid) {
				tex1Slot = cached3doTex1;
				tex2Slot = cached3doTex2;
				ntcId = cached3doNtcId;
			}
		} else {
			const uint32_t tt = static_cast<uint32_t>(model->textureType);
			if (tt < modelTexCache.size() && modelTexCache[tt].valid) {
				tex1Slot = modelTexCache[tt].tex1;
				tex2Slot = modelTexCache[tt].tex2;
				ntcId = modelTexCache[tt].ntcId;
			}
		}

		const float4 teamCol = CModelDrawerHelper::GetTeamColor(g.team, 1.0f);
		VkModelInstance inst{};
		inst.matOffset = frameTransformBase + packedWorld;
		inst.bposeOffset = frameTransformBase + packedBpose;
		inst.tex1Slot = tex1Slot;
		inst.tex2Slot = tex2Slot;
		inst.teamColor[0] = teamCol.x;
		inst.teamColor[1] = teamCol.y;
		inst.teamColor[2] = teamCol.z;
		inst.teamColor[3] = std::max(1.0f, model->maxs.y);
		inst.flags = 2u | 8u | 128u | (255u << 8u) | (255u << 16u); // isStatic | isGhost (unjittered + display gamma) | engineShading
		inst.buildProgress = -1.0f;
		inst.normalTexSlot = VkTextureCache::FALLBACK_NORMAL;
		inst.ntcMatId = ntcId;

		const uint32_t instIdx = instCursor++;
		dstInst[instIdx] = inst;

		const float alpha = std::clamp(g.tint[3], 0.05f, 1.0f);
		const float bc[4] = {
			std::clamp(g.tint[0], 0.0f, 1.0f) * alpha,
			std::clamp(g.tint[1], 0.0f, 1.0f) * alpha,
			std::clamp(g.tint[2], 0.0f, 1.0f) * alpha,
			alpha
		};
		sSetBlendConstants(cb, bc);
		ctx.fn.vkCmdDrawIndexed(cb, model->indxCount, 1u, model->indxStart, 0, instIdx);
	}

	ctx.fn.vkCmdEndRendering(cb);
}

void CVkRenderer::ConfigNotify(const std::string& key, const std::string& value)
{
	if (key == "VulkanRenderer") {
		const bool reqEnabled = configHandler->GetBool("VulkanRenderer");
		if (zeroGlMode && !reqEnabled) {
			enabledConfig = true;
			LOG_L(L_WARNING, "[Vulkan] Switching from Vulkan to OpenGL requires restarting the game.");
			return;
		}
		if (!zeroGlMode && reqEnabled) {
			enabledConfig = false;
			LOG_L(L_WARNING, "[Vulkan] Switching from OpenGL to Vulkan requires restarting the game.");
			return;
		}
		enabledConfig = reqEnabled;
		LOG("[Vulkan] VulkanRenderer set to %d", static_cast<int>(enabledConfig));
	} else if (key == "VulkanFeatureBrightness") {
		featureBrightnessConfig = configHandler->GetFloat("VulkanFeatureBrightness");
	} else if (key == "VulkanQuality") {
		qualityConfig = std::clamp(configHandler->GetInt("VulkanQuality"), 0, 3);
		hasPrevFrame = false;
		shadowMapValid = false;
		fgHasTwoRealFrames = false;
		fgNextIsGenerated = false;
		lastFrameWasGenerated = false;
		nextFrameIsGenerated = false;
		static const char* const kQualNames[4] = { "Low", "Medium", "High", "Ultra" };
		LOG("[Vulkan] VulkanQuality set to %d (%s)", qualityConfig, kQualNames[qualityConfig]);
	} else if (key == "VulkanRTXShadows") {
		rtxShadowsConfig = configHandler->GetBool("VulkanRTXShadows");
		hasPrevFrame = false;
		LOG("[Vulkan] VulkanRTXShadows set to %d", static_cast<int>(rtxShadowsConfig));
	} else if (key == "VulkanRTXGI") {
		rtxGiConfig = configHandler->GetBool("VulkanRTXGI");
		hasPrevFrame = false;
		LOG("[Vulkan] VulkanRTXGI set to %d", static_cast<int>(rtxGiConfig));
	} else if (key == "VulkanRTXPathTracing") {
		rtxPathTracingConfig = std::clamp(configHandler->GetInt("VulkanRTXPathTracing"), 0, 2);
		hasPrevFrame = false;
		LOG("[Vulkan] VulkanRTXPathTracing set to %d", rtxPathTracingConfig);
	} else if (key == "VulkanRecoilLights") {
		recoilLightsConfig = std::clamp(configHandler->GetInt("VulkanRecoilLights"), 0, 2);
		hasPrevFrame = false;
		LOG("[Vulkan] VulkanRecoilLights set to %d", recoilLightsConfig);
	} else if (key == "VulkanDLSS") {
		dlssModeConfig = std::clamp(configHandler->GetInt("VulkanDLSS"), 0, 4);
		hasPrevFrame = false;
		fgHasTwoRealFrames = false;
		nextFrameIsGenerated = false;
		LOG("[Vulkan] VulkanDLSS set to %d (%s)", dlssModeConfig, VkDlss::ModeName(static_cast<DlssMode>(dlssModeConfig)));
	} else if (key == "VulkanDLSSRR") {
		dlssRrConfig = configHandler->GetBool("VulkanDLSSRR");
		dlss.RequestReset();
		hasPrevFrame = false;
		LOG("[Vulkan] VulkanDLSSRR set to %d", static_cast<int>(dlssRrConfig));
	} else if (key == "VulkanFrameGen") {
		frameGenConfig = configHandler->GetBool("VulkanFrameGen");
		fgHasTwoRealFrames = false;
		fgNextIsGenerated = false;
		lastFrameWasGenerated = false;
		nextFrameIsGenerated = false;
		LOG("[Vulkan] VulkanFrameGen set to %d", static_cast<int>(frameGenConfig));
	} else if (key == "VulkanNeuralTextures") {
		const int prevMode = neuralTexModeConfig;
		neuralTexModeConfig = std::clamp(configHandler->GetInt("VulkanNeuralTextures"), 0, 3);
		// Only re-encode textures when switching into/out of compressed NTC modes (1 or 2); Off <-> SuperDetail is instant!
		const bool prevCompressed = (prevMode == 1 || prevMode == 2);
		const bool nextCompressed = (neuralTexModeConfig == 1 || neuralTexModeConfig == 2);
		if (prevCompressed != nextCompressed || (prevCompressed && prevMode != neuralTexModeConfig)) {
			syncedNeuralTexMode = -1;
			modelTexCache.clear();
			cached3doValid = false;
		}
		LOG("[Vulkan] VulkanNeuralTextures set to %d", neuralTexModeConfig);
	} else if (key == "VulkanHDR") {
		hdrConfig = configHandler->GetBool("VulkanHDR");
		LOG("[Vulkan] VulkanHDR set to %d", static_cast<int>(hdrConfig));
	} else if (key == "VulkanHDRPeakNits") {
		hdrPeakNitsConfig = static_cast<float>(std::clamp(configHandler->GetInt("VulkanHDRPeakNits"), 300, 4000));
		LOG("[Vulkan] VulkanHDRPeakNits set to %.0f", hdrPeakNitsConfig);
	} else if (key == "VulkanHDRUINits") {
		hdrUiNitsConfig = static_cast<float>(std::clamp(configHandler->GetInt("VulkanHDRUINits"), 80, 1000));
		LOG("[Vulkan] VulkanHDRUINits set to %.0f", hdrUiNitsConfig);
	}
}

void CVkRenderer::OnMapChanged()
{
	if (!initialized)
		return;
	cachedReadMapPtr = nullptr;
	heightTexSlot = UINT32_MAX;
	waterCells.clear();
	waterBoundsValid = false;
	envCubeSlot = UINT32_MAX;
	lastEnvCubeFrame = 0;
	waterNormalSlot = VkTextureCache::FALLBACK_NORMAL;
	waterFoamSlot = VkTextureCache::FALLBACK_BLACK;
	waterWaveRandSlot = VkTextureCache::FALLBACK_WHITE;
	waterCoastSlot = UINT32_MAX;
	grassDensityTexSlot = VkTextureCache::FALLBACK_BLACK;
	nuclearAfterglows.clear();
	fires.clear();
	fireTextures.clear();
	crystalGlows.clear();
	crystalFeatures.clear();
	nextCrystalScanFrame = 0u;
	waterTexturesLoaded = false;
	terrainBlasBuilt = false;
	terrainBlasDirty = false;
	waterCausticSlots.clear();
	waterCoastDirty = false;
	squareTexSlots.clear();
	ownedBc1SquareSlots.clear();
	luaSquareTexGlIds.clear();
	cachedParticleAtlasGlId = 0;
	particleAtlasSlots.clear();
	particleAtlasReady = false;
	cachedGroundFxAtlasGlId = 0;
	groundFxAtlasSlots.clear();
	lastInfoSimFrame = -999;
	lastInfoAllyTeam = -999;
	lastInfoFullView = false;
	triedBuildDecalAtlas = false;
	modelTexCache.clear();
	cached3doValid = false;
	unitDefNormalSlots.clear();
	featureDefNormalSlots.clear();
	featureDefKinds.clear();
	unitDefMaterials.clear();
	damageNoiseSlot = 0u;
	modelIdToBatch.clear();
	pieceToBatch.clear();
	buildModelIdToBatch.clear();
	meshBatches.clear();
	activeBatchIds.clear();
	hasPrevFrame = false;
	fgHasTwoRealFrames = false;
	fgNextIsGenerated = false;
	lastFrameWasGenerated = false;
	nextFrameIsGenerated = false;
	dlss.RequestReset();
	texCache.ResetDynamic(ctx);
	queuedGhosts.clear();
	ClearDescWriteCache();
	neuralTex.Reset(ctx);
	syncedNeuralTexMode = -1;
	rt.ResetScene(ctx);
	cpuModelVerts.clear();
	cpuModelIndcs.clear();
	mirroredVertCount = 0;
	mirroredIndxCount = 0;
	heightMapDirty = false;
	hasDirtyHmRect = false;
	shadingTexDirty = false;
	terrainBlasDirty = false;
	hasDirtyBlasRect = false;
	lastTerrainBlasFrame = 0;
	waterCoastDirty = false;
	lastWaterCoastFrame = 0;
	unitDefIsCommander.clear();
}

void CVkRenderer::NotifyHeightMapChanged()
{
	if (!initialized)
		return;
	heightMapDirty = true;
	hasDirtyHmRect = false;
	terrainBlasDirty = true;
	hasDirtyBlasRect = false;
	waterCoastDirty = true;
	waterCells.clear();
	waterBoundsValid = false;
}

void CVkRenderer::NotifyHeightMapChanged(int x1, int z1, int x2, int z2)
{
	if (!initialized)
		return;
	const int maxX = std::max(0, mapDims.mapx);
	const int maxZ = std::max(0, mapDims.mapy);
	const int cx1 = std::clamp(std::min(x1, x2), 0, maxX);
	const int cz1 = std::clamp(std::min(z1, z2), 0, maxZ);
	const int cx2 = std::clamp(std::max(x1, x2), cx1, maxX);
	const int cz2 = std::clamp(std::max(z1, z2), cz1, maxZ);

	if (!heightMapDirty) {
		heightMapDirty = true;
		hasDirtyHmRect = true;
		dirtyHmX1 = cx1; dirtyHmZ1 = cz1;
		dirtyHmX2 = cx2; dirtyHmZ2 = cz2;
	} else if (hasDirtyHmRect) {
		dirtyHmX1 = std::min(dirtyHmX1, cx1);
		dirtyHmZ1 = std::min(dirtyHmZ1, cz1);
		dirtyHmX2 = std::max(dirtyHmX2, cx2);
		dirtyHmZ2 = std::max(dirtyHmZ2, cz2);
	}

	const int numPatchesX = mapDims.mapx / CReadMap::PATCH_SIZE;
	const int numPatchesZ = mapDims.mapy / CReadMap::PATCH_SIZE;
	waterBoundsValid = false;
	if (waterCellsDirty.size() == static_cast<size_t>(numPatchesX * numPatchesZ)) {
		// Patches share their border corners
		for (int pz = std::max(0, cz1 - 1) / CReadMap::PATCH_SIZE; pz <= std::min(numPatchesZ - 1, cz2 / CReadMap::PATCH_SIZE); ++pz) {
			for (int px = std::max(0, cx1 - 1) / CReadMap::PATCH_SIZE; px <= std::min(numPatchesX - 1, cx2 / CReadMap::PATCH_SIZE); ++px)
				waterCellsDirty[pz * numPatchesX + px] = 1u;
		}
	}

	if (!terrainBlasDirty) {
		terrainBlasDirty = true;
		hasDirtyBlasRect = true;
		dirtyBlasX1 = cx1; dirtyBlasZ1 = cz1;
		dirtyBlasX2 = cx2; dirtyBlasZ2 = cz2;
	} else if (hasDirtyBlasRect) {
		dirtyBlasX1 = std::min(dirtyBlasX1, cx1);
		dirtyBlasZ1 = std::min(dirtyBlasZ1, cz1);
		dirtyBlasX2 = std::max(dirtyBlasX2, cx2);
		dirtyBlasZ2 = std::max(dirtyBlasZ2, cz2);
	}

	// Only rebuild the water coastmap if the crater actually approaches or touches water level (<= 16 elmos)
	if (!waterCoastDirty && readMap != nullptr) {
		const float* hm = readMap->GetCornerHeightMapUnsynced();
		const int hmW = mapDims.mapxp1;
		const int hmH = mapDims.mapyp1;
		if (hm != nullptr && hmW > 1 && hmH > 1) {
			const int sx0 = std::max(0, cx1 - 16);
			const int sz0 = std::max(0, cz1 - 16);
			const int sx1 = std::min(hmW - 1, cx2 + 16);
			const int sz1 = std::min(hmH - 1, cz2 + 16);
			bool nearWater = false;
			for (int z = sz0; z <= sz1 && !nearWater; ++z) {
				const float* row = hm + static_cast<size_t>(z) * static_cast<size_t>(hmW);
				for (int x = sx0; x <= sx1; ++x) {
					if (row[x] <= 16.0f) {
						nearWater = true;
						break;
					}
				}
			}
			if (nearWater)
				waterCoastDirty = true;
		} else {
			waterCoastDirty = true;
		}
	}
}

void CVkRenderer::NotifySunOrShadingChanged()
{
	if (!initialized)
		return;
	shadingTexDirty = true;
}

void CVkRenderer::NotifyMapShadingTextureChanged()
{
	mapTextureSlotsDirty = true;
}

void CVkRenderer::NotifyMapSquareTextureChanged(int texSquareX, int texSquareY, unsigned int glTexID)
{
	if (!initialized || cachedReadMapPtr == nullptr || readMap == nullptr || squareTexSlots.empty() || terrainSquareBuf.mapped == nullptr)
		return;
	if (texSquareX < 0 || texSquareY < 0
	 || static_cast<uint32_t>(texSquareX) >= numBigTexX
	 || static_cast<uint32_t>(texSquareY) >= numBigTexY)
		return;

	const uint32_t idx = static_cast<uint32_t>(texSquareY) * numBigTexX + static_cast<uint32_t>(texSquareX);
	if (idx >= squareTexSlots.size())
		return;

	if (idx < ownedBc1SquareSlots.size() && ownedBc1SquareSlots[idx] != UINT32_MAX) {
		texCache.ReleaseSlot(ctx, ownedBc1SquareSlots[idx]);
		ownedBc1SquareSlots[idx] = UINT32_MAX;
	}

	if (idx < luaSquareTexGlIds.size())
		luaSquareTexGlIds[idx] = glTexID;
	if (glTexID != 0u) {
		squareTexSlots[idx] = texCache.MirrorGLTexture(ctx, glTexID, true, true, minimapTexSlot);
	} else {
		const CSMFReadMap* smf = dynamic_cast<const CSMFReadMap*>(readMap);
		CBaseGroundDrawer* gd = readMap->GetGroundDrawer();
		CBaseGroundTextures* gt = (gd != nullptr) ? gd->GetGroundTextures() : nullptr;
		const CSMFGroundTextures* smfGt = dynamic_cast<const CSMFGroundTextures*>(gt);
		if (smf != nullptr && smfGt != nullptr && smfGt->CanExtractBC1() && smf->bigTexSize == 1024) {
			uint32_t bc1Sizes[4]{};
			uint32_t bc1Offs[4]{};
			uint32_t bytesPerSq = 0u;
			for (int m = 0; m < 4; ++m) {
				const uint32_t dim = static_cast<uint32_t>(smf->bigTexSize >> m);
				bc1Offs[m] = bytesPerSq;
				bc1Sizes[m] = (dim * dim) / 2u;
				bytesPerSq += bc1Sizes[m];
			}
			std::vector<uint8_t> sqBuf(bytesPerSq);
			for (int m = 0; m < 4; ++m)
				smfGt->ExtractSquareTilesBC1(texSquareX, texSquareY, m, sqBuf.data() + bc1Offs[m]);
			const void* bc1Ptrs[4] = {
				sqBuf.data() + bc1Offs[0], sqBuf.data() + bc1Offs[1],
				sqBuf.data() + bc1Offs[2], sqBuf.data() + bc1Offs[3]
			};
			const uint32_t slot = texCache.UploadBC1Mips(
				ctx, bc1Ptrs, bc1Sizes, 4u,
				static_cast<uint32_t>(smf->bigTexSize), static_cast<uint32_t>(smf->bigTexSize),
				true, UINT32_MAX, true
			);
			if (texCache.HasPendingUploads())
				texCache.FlushPendingUploadsNow(ctx);
			squareTexSlots[idx] = slot;
			if (idx < ownedBc1SquareSlots.size() && slot >= VkTextureCache::FIRST_DYNAMIC_SLOT)
				ownedBc1SquareSlots[idx] = slot;
		} else if (gt != nullptr) {
			const unsigned int origGl = gt->GetSquareTextureID(texSquareX, texSquareY);
			squareTexSlots[idx] = (origGl != 0u)
				? texCache.MirrorGLTexture(ctx, origGl, true, true, minimapTexSlot)
				: minimapTexSlot;
		} else {
			squareTexSlots[idx] = minimapTexSlot;
		}
	}

	if (idx < 4096u) {
		auto* dstSlots = static_cast<uint32_t*>(terrainSquareBuf.mapped);
		dstSlots[idx] = squareTexSlots[idx];
	}
}

void CVkRenderer::FlushReloadTransient()
{
	if (!zeroGlMode || !initialized)
		return;
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);
	overlay.ResetMatchState(ctx);
	queuedGhosts.clear();
	ClearDescWriteCache();
	if (texCache.HasPendingUploads())
		texCache.FlushPendingUploadsNow(ctx);
	for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
		gl4Runtime.BeginFrame(ctx, f);
		texCache.BeginFrameUploads(ctx, f);
	}
	gl4Runtime.BeginFrame(ctx, ctx.frameIndex);
	texCache.BeginFrameUploads(ctx, ctx.frameIndex);
}

void CVkRenderer::Kill()
{
	// In Zero-GL mode, WorldDrawer::Kill() only resets match-scoped world resources so
	// VkContext, VkSwapchain, VkOverlayRenderer, and VkGLShim stay alive for menus/reloads!
	if (zeroGlMode) {
		if (!initialized)
			return;
		if (cmdOpenThisFrame) {
			VkFrameSlot& slot = ctx.frames[openFrameIdx];
			SubmitFrame(slot);
			cmdOpenThisFrame = false;
			presentImgHasWorld = false;
			midFrameFlushedThisFrame = false;
			uiImgClearedThisFrame = false;
			depthResolvedThisFrame = false;
			didPostUnitThisFrame = false;
			coveredOverlayPending = false;
			lightGlowPending = false;
			didScreenUiThisFrame = false;
			drewGhostsThisFrame = false;
			ctx.frameIndex = (openFrameIdx + 1u) % MAX_FRAMES_IN_FLIGHT;
		}
		presentImgHasWorld = false;
		FlushReloadTransient();
		OnMapChanged();
		DestroyRenderTargets();
		return;
	}
	ShutdownAll();
}

void CVkRenderer::ShutdownAll()
{
	if (configRegistered) {
		configHandler->RemoveObserver(this);
		configRegistered = false;
	}

	if (!initialized)
		return;

	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	VkGLShim::Uninstall();
	DestroyRenderTargets();
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		DestroyImage(ctx, presentColorImgs[i]);
		DestroyImage(ctx, presentHdrImgs[i]);
		DestroyImage(ctx, presentUiImgs[i]);
	}
	presentHdrAllocated = false;
	frameHdrActive = false;
	lastPresentedWasHdr = false;
	std::fill(std::begin(uiLayerSlots), std::end(uiLayerSlots), 0u);
	std::fill(std::begin(widgetGbufferSlots), std::end(widgetGbufferSlots), 0u);
	DestroyImage(ctx, coveredOverlayImg);
	DestroyImage(ctx, dummyZeroGlDepthImg);
	DestroyImage(ctx, dummyZeroGlNormImg);
	DestroyImage(ctx, subViewColorImg);
	DestroyImage(ctx, subViewHdrImg);
	gl4Runtime.Destroy(ctx);
	overlay.Destroy(ctx);
	swapchain.Destroy(ctx);
	rt.Destroy(ctx);
	neuralTex.Destroy(ctx);
	dlss.Destroy(ctx);
	texCache.Destroy(ctx);

	DestroyBuffer(ctx, modelVertBuf);
	DestroyBuffer(ctx, modelIndxBuf);
	cpuModelVerts.clear();
	cpuModelIndcs.clear();
	unitDefNormalSlots.clear();
	featureDefNormalSlots.clear();
	featureDefKinds.clear();
	unitDefMaterials.clear();
	damageNoiseSlot = 0u;
	DestroyBuffer(ctx, terrainSquareBuf);
	DestroyBuffer(ctx, terrainPatchBuf);
	DestroyBuffer(ctx, recoilLightTileBuf);
	recoilLightTileCapacity = 0u;
	DestroyImage(ctx, waterReflColorImg);
	DestroyImage(ctx, waterReflDepthImg);
	DestroyImage(ctx, shadowMap);
	DestroyImage(ctx, smokeShadowImg);
	smokeShadowSlot = 0u;
	smokeShadowIndxCount = 0u;
	smokeShadowValid = false;
	curShadowMapSize = 0;
	curWaterReflSize = 0;
	shadowMapValid = false;
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		DestroyBuffer(ctx, uboBufs[i]);
		DestroyBuffer(ctx, fgUboBufs[i]);
		DestroyBuffer(ctx, waterReflUboBufs[i]);
		DestroyBuffer(ctx, transformStagingBufs[i]);
		DestroyBuffer(ctx, instanceBufs[i]);
		DestroyBuffer(ctx, indirectBufs[i]);
		DestroyBuffer(ctx, particleVertBufs[i]);
		DestroyBuffer(ctx, particleIndxBufs[i]);
		DestroyBuffer(ctx, groundFlashVertBufs[i]);
		DestroyBuffer(ctx, groundFlashIndxBufs[i]);
		DestroyBuffer(ctx, nanoInstBufs[i]);
		DestroyBuffer(ctx, dynLightBufs[i]);
		DestroyBuffer(ctx, decalBufs[i]);
	}
	DestroyBuffer(ctx, transformBuf);
	DestroyBuffer(ctx, terrainPatchIndxBuf);

	auto destroyPipe = [&](VkPipeline& p) {
		if (p != VK_NULL_HANDLE) { ctx.fn.vkDestroyPipeline(ctx.device, p, nullptr); p = VK_NULL_HANDLE; }
	};
	DestroyPipelines();
	destroyPipe(ghostPipe);
	ghostPipeColorFmt = VK_FORMAT_UNDEFINED;
	queuedGhosts.clear();
	nuclearAfterglows.clear();
	for (VkPipeline& pipe : widgetGbufferPipes)
		destroyPipe(pipe);
	destroyPipe(rtxShadowsPipe);
	destroyPipe(rtxGiPipe);
	destroyPipe(rtxRecoilLightsCullPipe);
	destroyPipe(rtxPathPipe);
	destroyPipe(rtxPathQualityPipe);
	destroyPipe(rtxSvgfAtrousPipe);
	destroyPipe(rtxSvgfCompositePipe);
	destroyPipe(rtxQualityCompositePipe);
	destroyPipe(bloomPipe);
	destroyPipe(effectGlowPipe);
	destroyPipe(lightGlowPipe);
	destroyPipe(rtxDenoisePipe);
	destroyPipe(taauPipe);
	destroyPipe(frameGenPipe);
	destroyPipe(hdrPresentPipe);
	hdrPresentPipeFmt = VK_FORMAT_UNDEFINED;
	particleAtlasReady = false;
	nanoPipelineReady = false;
	lastFrameWasGenerated = false;
	nextFrameIsGenerated = false;

	auto destroyLayout = [&](VkPipelineLayout& l) {
		if (l != VK_NULL_HANDLE) { ctx.fn.vkDestroyPipelineLayout(ctx.device, l, nullptr); l = VK_NULL_HANDLE; }
	};
	destroyLayout(scenePipeLayout);
	destroyLayout(rtPipeLayout);
	destroyLayout(svgfPipeLayout);
	destroyLayout(postPipeLayout);
	destroyLayout(depthResolvePipeLayout);
	destroyLayout(hdrPresentPipeLayout);

	if (frameDescPool != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorPool(ctx.device, frameDescPool, nullptr); frameDescPool = VK_NULL_HANDLE; }
	ClearDescWriteCache();
	if (sceneSetLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, sceneSetLayout, nullptr); sceneSetLayout = VK_NULL_HANDLE; }
	if (rtSetLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, rtSetLayout, nullptr); rtSetLayout = VK_NULL_HANDLE; }
	if (svgfSetLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, svgfSetLayout, nullptr); svgfSetLayout = VK_NULL_HANDLE; }
	if (postSetLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, postSetLayout, nullptr); postSetLayout = VK_NULL_HANDLE; }
	if (depthResolveSetLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, depthResolveSetLayout, nullptr); depthResolveSetLayout = VK_NULL_HANDLE; }
	if (hdrPresentSetLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, hdrPresentSetLayout, nullptr); hdrPresentSetLayout = VK_NULL_HANDLE; }

	ctx.Destroy();
	initialized = false;
	zeroGlMode = false;
	cmdOpenThisFrame = false;
	presentImgHasWorld = false;
	cachedReadMapPtr = nullptr;
	mirroredVertCount = 0;
	mirroredIndxCount = 0;
	hasPrevFrame = false;
}

bool CVkRenderer::EnsureInitialized()
{
	if (initialized)
		return true;
	if (initFailed)
		return false;

	if (!ctx.Init(false)) {
		LOG_L(L_ERROR, "[Vulkan] Failed to initialize Vulkan context; falling back to OpenGL");
		initFailed = true;
		return false;
	}

	{
		const std::string writeDir = dataDirLocater.GetWriteDirPath();
		if (!writeDir.empty()) {
			std::error_code ec;
			const std::string cacheDir = writeDir + "cache";
			std::filesystem::create_directories(cacheDir, ec);
			ctx.LoadPipelineCache(cacheDir + "/vk_pipeline_cache.bin");
		}
	}

	if (!texCache.Init(ctx)) {
		LOG_L(L_ERROR, "[Vulkan] Failed to initialize bindless texture cache");
		ctx.Destroy();
		initFailed = true;
		return false;
	}

	screenDepthStencilFmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
	if (ctx.instance != VK_NULL_HANDLE && ctx.physicalDevice != VK_NULL_HANDLE && ctx.fn.vkGetInstanceProcAddr != nullptr) {
		auto pfnGetFmtProps = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
			ctx.fn.vkGetInstanceProcAddr(ctx.instance, "vkGetPhysicalDeviceFormatProperties"));
		if (pfnGetFmtProps != nullptr) {
			// They are equally precise in the far half of the depth range, and the first one takes less memory
			const VkFormat candidates[2] = { VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT };
			for (VkFormat cand : candidates) {
				VkFormatProperties fp{};
				pfnGetFmtProps(ctx.physicalDevice, cand, &fp);
				constexpr VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
				if ((fp.optimalTilingFeatures & needed) == needed) {
					screenDepthStencilFmt = cand;
					break;
				}
			}
		}
	}

	sceneDepthFmt = ctx.hasSeparateDepthStencilLayouts ? screenDepthStencilFmt : VK_FORMAT_D32_SFLOAT;
	sceneColorFmt = GetSceneColorFormat(rtxPathTracingConfig > 0 || rtxShadowsConfig || rtxGiConfig || dlssModeConfig > 0 || frameGenConfig || hdrConfig);
	if (!overlay.Init(ctx, texCache, screenDepthStencilFmt)) {
		LOG_L(L_ERROR, "[Vulkan] Failed to initialize native Vulkan UI/Overlay renderer");
		texCache.Destroy(ctx);
		ctx.Destroy();
		initFailed = true;
		return false;
	}

	if (dlssModeConfig > 0)
		dlss.Init(ctx, dataDirLocater.GetWriteDirPath() + "cache");
	rt.Init(ctx);
	if (!neuralTex.Init(ctx)) {
		LOG_L(L_ERROR, "[Vulkan] Failed to initialize neural texture cache");
		rt.Destroy(ctx);
		dlss.Destroy(ctx);
		overlay.Destroy(ctx);
		texCache.Destroy(ctx);
		ctx.Destroy();
		initFailed = true;
		return false;
	}

	if (!CreateDescriptorLayoutsAndPools() || !CreatePipelineLayouts() || !CreatePipelines()) {
		LOG_L(L_ERROR, "[Vulkan] Failed to create Vulkan pipelines/descriptors; falling back to OpenGL");
		initialized = true; // allow Kill() to clean partial state
		Kill();
		initFailed = true;
		return false;
	}

	// Allocate per-frame persistently mapped host-visible UBO/SSBO/Indirect buffers
	bool bufsOk = CreateBuffer(ctx, 4096 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, terrainSquareBuf);
	bufsOk = bufsOk && CreateBuffer(ctx, MAX_TERRAIN_PATCHES * sizeof(VkTerrainPatch), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, terrainPatchBuf);

	bufsOk = bufsOk && CreateBuffer(ctx, static_cast<VkDeviceSize>(GetFrameTransformBase(MAX_FRAMES_IN_FLIGHT)) * sizeof(VkTransformData),
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, transformBuf);
	changedTransforms.assign(1, { 0u, static_cast<uint32_t>(transformsMemStorage.GetSize()) });

	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT && bufsOk; ++i) {
		bufsOk &= CreateBuffer(ctx, sizeof(VkFrameUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, uboBufs[i]);
		bufsOk &= CreateBuffer(ctx, sizeof(VkFrameUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, fgUboBufs[i]);
		bufsOk &= CreateBuffer(ctx, sizeof(VkFrameUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, waterReflUboBufs[i]);
		bufsOk &= CreateBuffer(ctx, static_cast<VkDeviceSize>(MAX_INSTANCES) * sizeof(VkModelInstance),
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, instanceBufs[i]);
		bufsOk &= CreateBuffer(ctx, static_cast<VkDeviceSize>(MAX_INSTANCES + 1u) * sizeof(VkDrawIndexedIndirectCommand), // the last one: SMOKE_SHADOW_CMD
			VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, indirectBufs[i]);
		bufsOk &= CreateBuffer(ctx, static_cast<VkDeviceSize>(MAX_PARTICLE_VERTS) * sizeof(VA_TYPE_PROJ),
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, particleVertBufs[i]);
		bufsOk &= CreateBuffer(ctx, static_cast<VkDeviceSize>(MAX_PARTICLE_INDCS) * sizeof(uint32_t),
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, particleIndxBufs[i]);
		bufsOk &= CreateBuffer(ctx, static_cast<VkDeviceSize>(MAX_PARTICLE_VERTS) * sizeof(VA_TYPE_PROJ),
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, groundFlashVertBufs[i]);
		bufsOk &= CreateBuffer(ctx, static_cast<VkDeviceSize>(MAX_PARTICLE_INDCS) * sizeof(uint32_t),
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, groundFlashIndxBufs[i]);
		bufsOk &= CreateBuffer(ctx, static_cast<VkDeviceSize>(MAX_NANO_PARTICLES) * sizeof(VkNanoParticleInstance),
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, nanoInstBufs[i]);
		bufsOk &= CreateBuffer(ctx, static_cast<VkDeviceSize>(MAX_RECOILLIGHTS) * sizeof(VkDynamicLight),
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, dynLightBufs[i]);
		bufsOk &= CreateBuffer(ctx, static_cast<VkDeviceSize>(MAX_GROUND_DECALS) * 96u,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, decalBufs[i]);
	}

	{
		constexpr uint32_t PATCH_CELLS = 16u; // same as in vk_terrain_shadow.vert
		std::vector<uint16_t> patchIndcs;
		patchIndcs.reserve(PATCH_CELLS * PATCH_CELLS * 6u);
		for (uint32_t z = 0u; z < PATCH_CELLS; ++z) {
			for (uint32_t x = 0u; x < PATCH_CELLS; ++x) {
				const uint16_t tl = static_cast<uint16_t>(z * (PATCH_CELLS + 1u) + x);
				const uint16_t bl = static_cast<uint16_t>(tl + PATCH_CELLS + 1u);
				for (const int idx : { tl + 0, tl + 1, bl + 0, tl + 1, bl + 1, bl + 0 })
					patchIndcs.push_back(static_cast<uint16_t>(idx));
			}
		}
		bufsOk &= UploadBufferStaged(ctx, patchIndcs.data(), patchIndcs.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, terrainPatchIndxBuf);
	}

	if (!bufsOk) {
		LOG_L(L_ERROR, "[Vulkan] Failed to allocate per-frame GPU buffers");
		initialized = true;
		Kill();
		initFailed = true;
		return false;
	}

	// Create initial 1x1 placeholder shadow map & planar water reflection targets (sized dynamically by VulkanQuality in CreateRenderTargets)
	const VkImageUsageFlags reflColorUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	curShadowMapSize = 1u;
	curWaterReflSize = 1u;
	bool fixedImgsOk = CreateImage2D(ctx, { 1u, 1u }, VK_FORMAT_D32_SFLOAT,
			VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
			VK_IMAGE_ASPECT_DEPTH_BIT, shadowMap, false, 1);
	fixedImgsOk &= CreateImage2D(ctx, { 1u, 1u }, sceneColorFmt,
			reflColorUsage, VK_IMAGE_ASPECT_COLOR_BIT, waterReflColorImg, false, 1);
	fixedImgsOk &= CreateImage2D(ctx, { 1u, 1u }, VK_FORMAT_D32_SFLOAT,
			VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, waterReflDepthImg, false, 1);
	if (!fixedImgsOk)
	{
		LOG_L(L_ERROR, "[Vulkan] Failed to create shadow map or water reflection targets");
		initialized = true;
		Kill();
		initFailed = true;
		return false;
	}

	// Transition shadow map & water reflection color once into SHADER_READ_ONLY_OPTIMAL
	{
		VkCommandBuffer cmd = ctx.BeginOneShot();
		if (cmd != VK_NULL_HANDLE) {
			ctx.TransitionImage(cmd, shadowMap.image, VK_IMAGE_ASPECT_DEPTH_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 1, 1);
			ctx.TransitionImage(cmd, waterReflColorImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 1, 1);
			ctx.EndOneShot(cmd);
		}
	}

	// Populate static buffer bindings on sceneSets & waterReflSets (bindings 7/8/9/10 updated in CreateRenderTargets)
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		VkDescriptorBufferInfo uboInfo{ uboBufs[i].buffer, 0, sizeof(VkFrameUBO) };
		VkDescriptorBufferInfo reflUboInfo{ waterReflUboBufs[i].buffer, 0, sizeof(VkFrameUBO) };
		VkDescriptorBufferInfo traInfo{ transformBuf.buffer, 0, transformBuf.size };
		VkDescriptorBufferInfo instInfo{ instanceBufs[i].buffer, 0, instanceBufs[i].size };
		VkDescriptorBufferInfo sqInfo{ terrainSquareBuf.buffer, 0, terrainSquareBuf.size };
		VkDescriptorBufferInfo patchInfo{ terrainPatchBuf.buffer, 0, terrainPatchBuf.size };
		VkDescriptorImageInfo shInfo{ texCache.linearClampSampler, shadowMap.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		VkDescriptorBufferInfo ntcInfo{ neuralTex.materialBuf.buffer, 0, neuralTex.materialBuf.size };
		VkDescriptorBufferInfo nanoInfo{ nanoInstBufs[i].buffer, 0, nanoInstBufs[i].size };
		VkDescriptorBufferInfo decalInfo{ decalBufs[i].buffer, 0, decalBufs[i].size };
		VkDescriptorBufferInfo dynLightInfo{ dynLightBufs[i].buffer, 0, dynLightBufs[i].size };
		VkDescriptorImageInfo depthInitInfo{ texCache.nearestClampSampler, shadowMap.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		VkDescriptorImageInfo reflInitInfo{ texCache.linearClampSampler, waterReflColorImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

		auto writeSceneSet = [&](VkDescriptorSet dstSet, const VkDescriptorBufferInfo* uboPtr) {
			VkWriteDescriptorSet writes[14]{};
			writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[0].dstSet = dstSet; writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
			writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[0].pBufferInfo = uboPtr;

			writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[1].dstSet = dstSet; writes[1].dstBinding = 1; writes[1].descriptorCount = 1;
			writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[1].pBufferInfo = &traInfo;

			writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[2].dstSet = dstSet; writes[2].dstBinding = 2; writes[2].descriptorCount = 1;
			writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[2].pBufferInfo = &instInfo;

			writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[3].dstSet = dstSet; writes[3].dstBinding = 3; writes[3].descriptorCount = 1;
			writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[3].pBufferInfo = &sqInfo;

			writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[4].dstSet = dstSet; writes[4].dstBinding = 4; writes[4].descriptorCount = 1;
			writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[4].pImageInfo = &shInfo;

			writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[5].dstSet = dstSet; writes[5].dstBinding = 5; writes[5].descriptorCount = 1;
			writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[5].pBufferInfo = &ntcInfo;

			writes[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[6].dstSet = dstSet; writes[6].dstBinding = 6; writes[6].descriptorCount = 1;
			writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[6].pBufferInfo = &nanoInfo;

			writes[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[7].dstSet = dstSet; writes[7].dstBinding = 7; writes[7].descriptorCount = 1;
			writes[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[7].pImageInfo = &depthInitInfo;

			writes[8].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[8].dstSet = dstSet; writes[8].dstBinding = 8; writes[8].descriptorCount = 1;
			writes[8].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[8].pImageInfo = &reflInitInfo;

			writes[9].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[9].dstSet = dstSet; writes[9].dstBinding = 9; writes[9].descriptorCount = 1;
			writes[9].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[9].pImageInfo = &reflInitInfo;

			writes[10].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[10].dstSet = dstSet; writes[10].dstBinding = 10; writes[10].descriptorCount = 1;
			writes[10].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[10].pImageInfo = &depthInitInfo;

			writes[11].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[11].dstSet = dstSet; writes[11].dstBinding = 11; writes[11].descriptorCount = 1;
			writes[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[11].pBufferInfo = &decalInfo;

			writes[12].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[12].dstSet = dstSet; writes[12].dstBinding = 12; writes[12].descriptorCount = 1;
			writes[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[12].pBufferInfo = &dynLightInfo;

			writes[13].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[13].dstSet = dstSet; writes[13].dstBinding = 13; writes[13].descriptorCount = 1;
			writes[13].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[13].pBufferInfo = &patchInfo;

			ctx.fn.vkUpdateDescriptorSets(ctx.device, ctx.hasMeshShader ? 14 : 13, writes, 0, nullptr);
		};
		writeSceneSet(sceneSets[i], &uboInfo);
		writeSceneSet(waterReflSets[i], &reflUboInfo);

		if (depthResolveSets[i] != VK_NULL_HANDLE) {
			VkWriteDescriptorSet drWrites[4]{};
			drWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			drWrites[0].dstSet = depthResolveSets[i]; drWrites[0].dstBinding = 0; drWrites[0].descriptorCount = 1;
			drWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; drWrites[0].pBufferInfo = &uboInfo;
			drWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			drWrites[1].dstSet = depthResolveSets[i]; drWrites[1].dstBinding = 3; drWrites[1].descriptorCount = 1;
			drWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; drWrites[1].pImageInfo = &depthInitInfo;
			drWrites[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			drWrites[2].dstSet = depthResolveSets[i]; drWrites[2].dstBinding = 4; drWrites[2].descriptorCount = 1;
			drWrites[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; drWrites[2].pImageInfo = &depthInitInfo;
			drWrites[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			drWrites[3].dstSet = depthResolveSets[i]; drWrites[3].dstBinding = 5; drWrites[3].descriptorCount = 1;
			drWrites[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; drWrites[3].pImageInfo = &reflInitInfo;
			ctx.fn.vkUpdateDescriptorSets(ctx.device, 4, drWrites, 0, nullptr);
		}
	}

	UpdatePresentTargetDescriptors();

	cpuIndirectCmds.reserve(512);
	activeBatchIds.reserve(512);
	meshBatches.reserve(512);
	modelIdToBatch.reserve(2048);
	modelTexCache.reserve(1024);
	nanoPipelineReady = (nanoPipes[WATER_SIDE_BOTH] != VK_NULL_HANDLE);
	initialized = true;
	LOG("[Vulkan] SIMD acceleration: %s", RecoilSimd::ActiveSimdLevelName());
	LOG("[Vulkan] CVkRenderer ready on %s (Vulkan %u.%u, RT=%d, MeshTerrain=%d, DLSS=%s, FrameGen=%d)",
		ctx.deviceName.c_str(),
		VK_API_VERSION_MAJOR(ctx.apiVersion),
		VK_API_VERSION_MINOR(ctx.apiVersion),
		static_cast<int>(rt.supported),
		static_cast<int>(terrainMeshPipes[0][0][0] != VK_NULL_HANDLE),
		VkDlss::ModeName(static_cast<DlssMode>(dlssModeConfig)),
		static_cast<int>(frameGenConfig));
	return true;
}

bool CVkRenderer::CreateDescriptorLayoutsAndPools()
{
	// 1. Scene Graphics Set Layout (set 1)
	VkShaderStageFlags uboStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	if (ctx.hasMeshShader)
		uboStages |= VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;

	VkDescriptorSetLayoutBinding sceneBindings[15]{};
	sceneBindings[0]  = { 0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, uboStages, nullptr };
	sceneBindings[1]  = { 1,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[2]  = { 2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[3]  = { 3,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[4]  = { 4,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[5]  = { 5,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[6]  = { 6,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr };
	sceneBindings[7]  = { 7,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[8]  = { 8,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[9]  = { 9,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[10] = { 10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[11] = { 11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr };
	sceneBindings[12] = { 12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[13] = { 14, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	sceneBindings[14] = { 13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr };

	VkDescriptorSetLayoutCreateInfo dslCi{};
	dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	dslCi.bindingCount = ctx.hasMeshShader ? 15 : 14;
	dslCi.pBindings = sceneBindings;
	if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &dslCi, nullptr, &sceneSetLayout) != VK_SUCCESS)
		return false;

	// 2. Post/Denoise/TAAU/FrameGen Compute Set Layout (set 1)
	VkDescriptorSetLayoutBinding postBindings[10]{};
	postBindings[0] = { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
	for (uint32_t b = 1; b <= 5; ++b)
		postBindings[b] = { b, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
	for (uint32_t b = 6; b <= 9; ++b)
		postBindings[b] = { b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };

	dslCi.bindingCount = 10;
	dslCi.pBindings = postBindings;
	if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &dslCi, nullptr, &postSetLayout) != VK_SUCCESS)
		return false;

	// 2b. Display-res un-jittered PreUnit/PostUnit depth resolve set layout (set 1: binding 0 UBO, 3 uPreWaterDepthIn, 4 uDepthIn, 5 uNormalIn, 6 scene before the pre-unit overlays, 7 particle layer, 8 gl4DepthCopyImg, 9 hdrA, 10 gAlbedo, 11 gl4MapDepthImg, 12 rtxDiffPong = hdrA without particles, 13 groundFlashImg)
	VkDescriptorSetLayoutBinding drBindings[12]{};
	drBindings[0] = { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[1] = { 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[2] = { 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[3] = { 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[4] = { 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[5] = { 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[6] = { 8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[7] = { 9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[8] = { 10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[9] = { 11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[10] = { 12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	drBindings[11] = { 13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	dslCi.bindingCount = 12;
	dslCi.pBindings = drBindings;
	if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &dslCi, nullptr, &depthResolveSetLayout) != VK_SUCCESS)
		return false;

	// 2c. HDR swapchain present set layout (set 0: binding 0 uHdrWorld, binding 1 uHdrUi)
	VkDescriptorSetLayoutBinding hdrBindings[2]{};
	hdrBindings[0] = { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	hdrBindings[1] = { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
	dslCi.bindingCount = 2;
	dslCi.pBindings = hdrBindings;
	if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &dslCi, nullptr, &hdrPresentSetLayout) != VK_SUCCESS)
		return false;

	// 3. Hardware RT Compute Set Layout (set 1, only if RT supported)
	if (rt.supported) {
		VkDescriptorSetLayoutBinding rtBindings[20]{};
		rtBindings[0]  = { 0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[1]  = { 1,  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[2]  = { 2,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		for (uint32_t b = 3; b <= 8; ++b)
			rtBindings[b] = { b, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[9]  = { 9,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[10] = { 10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[11] = { 11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[12] = { 12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[13] = { 13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[14] = { 14, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[15] = { 15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[16] = { 16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[17] = { 17, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[18] = { 18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		rtBindings[19] = { 19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };

		dslCi.bindingCount = 20;
		dslCi.pBindings = rtBindings;
		if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &dslCi, nullptr, &rtSetLayout) != VK_SUCCESS)
			return false;

		// 4. SVGF Multi-Pass A-Trous Denoiser & Physical / DLSS-RR Guide Compositor Set Layout (set 1)
		VkDescriptorSetLayoutBinding svgfBindings[13]{};
		svgfBindings[0] = { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		for (uint32_t b = 1; b <= 7; ++b)
			svgfBindings[b] = { b, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		for (uint32_t b = 8; b <= 12; ++b)
			svgfBindings[b] = { b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };

		dslCi.bindingCount = 13;
		dslCi.pBindings = svgfBindings;
		if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &dslCi, nullptr, &svgfSetLayout) != VK_SUCCESS)
			return false;
	}

	// Descriptor Pool for all per-frame sets
	constexpr uint32_t NUM_BLOOM_SETS = MAX_FRAMES_IN_FLIGHT * (2u * BLOOM_STEPS + 2u);
	std::vector<VkDescriptorPoolSize> poolSizes = {
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         96 + NUM_BLOOM_SETS },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         104 },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 512 + NUM_BLOOM_SETS * 5 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          256 + NUM_BLOOM_SETS * 4 },
	};
	if (rt.supported)
		poolSizes.push_back({ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 16 });

	VkDescriptorPoolCreateInfo dpCi{};
	dpCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	dpCi.maxSets = 80 + NUM_BLOOM_SETS;
	dpCi.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
	dpCi.pPoolSizes = poolSizes.data();
	if (ctx.fn.vkCreateDescriptorPool(ctx.device, &dpCi, nullptr, &frameDescPool) != VK_SUCCESS)
		return false;

	auto allocSet = [&](VkDescriptorSetLayout layout, VkDescriptorSet& out) -> bool {
		VkDescriptorSetAllocateInfo ai{};
		ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		ai.descriptorPool = frameDescPool;
		ai.descriptorSetCount = 1;
		ai.pSetLayouts = &layout;
		return ctx.fn.vkAllocateDescriptorSets(ctx.device, &ai, &out) == VK_SUCCESS;
	};

	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		if (!allocSet(sceneSetLayout, sceneSets[i])
		 || !allocSet(sceneSetLayout, waterReflSets[i])
		 || !allocSet(postSetLayout,  denoiseSets[i])
		 || !allocSet(postSetLayout,  taauSets[i])
		 || !allocSet(postSetLayout,  postSets[i])
		 || !allocSet(postSetLayout,  frameGenSets[i])
		 || !allocSet(depthResolveSetLayout, depthResolveSets[i])
		 || !allocSet(hdrPresentSetLayout, hdrPresentSets[i]))
			return false;
		for (VkDescriptorSet& set : bloomSets[i]) {
			if (!allocSet(postSetLayout, set))
				return false;
		}
		if (rt.supported) {
			if (!allocSet(rtSetLayout, rtSets[i]))
				return false;
			for (uint32_t s = 0; s < 4u; ++s) {
				if (!allocSet(svgfSetLayout, svgfSets[i][s]))
					return false;
			}
		}
	}

	return true;
}

bool CVkRenderer::CreatePipelineLayouts()
{
	// Pipeline Layouts (all share Set 0 = bindless textures, Set 1 = pass-specific set)
	auto makePipeLayout = [&](VkDescriptorSetLayout set1, VkPipelineLayout& out, uint32_t computePushBytes = 0u) -> bool {
		VkDescriptorSetLayout sets[2] = { texCache.setLayout, set1 };
		const VkPushConstantRange pushRange{ VK_SHADER_STAGE_COMPUTE_BIT, 0, computePushBytes };
		VkPipelineLayoutCreateInfo ci{};
		ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		ci.setLayoutCount = 2;
		ci.pSetLayouts = sets;
		ci.pushConstantRangeCount = (computePushBytes > 0u) ? 1u : 0u;
		ci.pPushConstantRanges = &pushRange;
		return ctx.fn.vkCreatePipelineLayout(ctx.device, &ci, nullptr, &out) == VK_SUCCESS;
	};

	if (!makePipeLayout(sceneSetLayout, scenePipeLayout)
	 || !makePipeLayout(postSetLayout,  postPipeLayout, sizeof(LightGlowPC)))
		return false;
	{
		VkPushConstantRange hdrPc{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16u };
		VkPipelineLayoutCreateInfo hdrCi{};
		hdrCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		hdrCi.setLayoutCount = 1;
		hdrCi.pSetLayouts = &hdrPresentSetLayout;
		hdrCi.pushConstantRangeCount = 1;
		hdrCi.pPushConstantRanges = &hdrPc;
		if (ctx.fn.vkCreatePipelineLayout(ctx.device, &hdrCi, nullptr, &hdrPresentPipeLayout) != VK_SUCCESS)
			return false;
	}
	{
		VkDescriptorSetLayout drSetPair[2] = { texCache.setLayout, depthResolveSetLayout };
		VkPushConstantRange drPc{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DepthResolvePC) };
		VkPipelineLayoutCreateInfo drCi{};
		drCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		drCi.setLayoutCount = 2;
		drCi.pSetLayouts = drSetPair;
		drCi.pushConstantRangeCount = 1;
		drCi.pPushConstantRanges = &drPc;
		if (ctx.fn.vkCreatePipelineLayout(ctx.device, &drCi, nullptr, &depthResolvePipeLayout) != VK_SUCCESS)
			return false;
	}
	if (rt.supported) {
		if (!makePipeLayout(rtSetLayout, rtPipeLayout))
			return false;
		VkDescriptorSetLayout svgfSetPair[2] = { texCache.setLayout, svgfSetLayout };
		VkPushConstantRange svgfPc{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 16u };
		VkPipelineLayoutCreateInfo svgfCi{};
		svgfCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		svgfCi.setLayoutCount = 2;
		svgfCi.pSetLayouts = svgfSetPair;
		svgfCi.pushConstantRangeCount = 1;
		svgfCi.pPushConstantRanges = &svgfPc;
		if (ctx.fn.vkCreatePipelineLayout(ctx.device, &svgfCi, nullptr, &svgfPipeLayout) != VK_SUCCESS)
			return false;
	}
	return true;
}

// Those that don't wait for their first use
bool CVkRenderer::CreatePipelines()
{
	const VkFormat gbufFormats[4] = {
		sceneColorFmt, // outHdr
		VK_FORMAT_R8G8B8A8_UNORM,      // outAlbedoRough
		VK_FORMAT_R16G16B16A16_SFLOAT, // outNormalMetal
		VK_FORMAT_R16G16_SFLOAT        // outMotion
	};

	// Vertex input description for unified S3DModelVAO SVertexData
	VkVertexInputBindingDescription modelBind{};
	modelBind.binding = 0;
	modelBind.stride = sizeof(SVertexData);
	modelBind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription modelAttrs[7]{};
	modelAttrs[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(offsetof(SVertexData, pos)) };
	modelAttrs[1] = { 1, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(offsetof(SVertexData, normal)) };
	modelAttrs[2] = { 2, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(offsetof(SVertexData, sTangent)) };
	modelAttrs[3] = { 3, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(offsetof(SVertexData, tTangent)) };
	modelAttrs[4] = { 4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(SVertexData, texCoords[0])) };
	modelAttrs[5] = { 5, 0, VK_FORMAT_R32G32B32_UINT,      static_cast<uint32_t>(offsetof(SVertexData, boneIDsLow)) };
	modelAttrs[6] = { 6, 0, VK_FORMAT_R8G8B8A8_UNORM,      static_cast<uint32_t>(offsetof(SVertexData, color)) };

	auto makeGfxPipe = [&](
		const uint32_t* vsWords, size_t vsLen,
		const uint32_t* fsWords, size_t fsLen,
		bool hasModelVerts,
		bool depthTest, bool depthWrite, VkCompareOp depthOp,
		VkCullModeFlags cullMode,
		bool alphaBlendHdr,
		uint32_t colorAttCount,
		VkPipeline& outPipe,
		const VkSpecializationInfo* fsSpec = nullptr,
		const VkFormat* colorFormats = nullptr, // instead of the G-buffer's
		bool writeColors = true
	) -> bool {
		VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
		if (!CreateShaderModule(ctx, vsWords, vsLen, vs)
		 || (fsWords != nullptr && !CreateShaderModule(ctx, fsWords, fsLen, fs))) {
			if (vs) ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
			if (fs) ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
			return false;
		}

		VkPipelineShaderStageCreateInfo stages[2]{};
		stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
		stages[0].module = vs;
		stages[0].pName = "main";
		stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
		stages[1].module = fs;
		stages[1].pName = "main";
		stages[1].pSpecializationInfo = fsSpec;

		VkPipelineVertexInputStateCreateInfo vi{};
		vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
		if (hasModelVerts) {
			vi.vertexBindingDescriptionCount = 1;
			vi.pVertexBindingDescriptions = &modelBind;
			vi.vertexAttributeDescriptionCount = 7;
			vi.pVertexAttributeDescriptions = modelAttrs;
		}

		VkPipelineInputAssemblyStateCreateInfo ia{};
		ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
		ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

		VkPipelineViewportStateCreateInfo vp{};
		vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
		vp.viewportCount = 1;
		vp.scissorCount = 1;

		VkPipelineRasterizationStateCreateInfo rs{};
		rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
		rs.polygonMode = VK_POLYGON_MODE_FILL;
		rs.cullMode = cullMode;
		rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; // Vulkan Y-flip + Y-down viewport preserves CCW front winding
		rs.lineWidth = 1.0f;
		if (colorAttCount == 0u) {
			rs.depthBiasEnable = VK_TRUE;
			rs.depthBiasSlopeFactor = 1.0f; // for the lookups' filter
		}

		VkPipelineMultisampleStateCreateInfo ms{};
		ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
		ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

		VkPipelineDepthStencilStateCreateInfo ds{};
		ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
		ds.depthTestEnable = depthTest ? VK_TRUE : VK_FALSE;
		ds.depthWriteEnable = depthWrite ? VK_TRUE : VK_FALSE;
		ds.depthCompareOp = depthOp;

		VkPipelineColorBlendAttachmentState blends[4]{};
		for (int i = 0; writeColors && i < 4; ++i) {
			blends[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
		}
		if (alphaBlendHdr) {
			blends[0].blendEnable = VK_TRUE;
			blends[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
			blends[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
			blends[0].colorBlendOp = VK_BLEND_OP_ADD;
			blends[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
			blends[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
			blends[0].alphaBlendOp = VK_BLEND_OP_ADD;
		}

		VkPipelineColorBlendStateCreateInfo cb{};
		cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
		cb.attachmentCount = colorAttCount;
		cb.pAttachments = (colorAttCount == 0u) ? nullptr : blends;

		VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dyn{};
		dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
		dyn.dynamicStateCount = 2;
		dyn.pDynamicStates = dynStates;

		VkPipelineRenderingCreateInfo rendCi{};
		rendCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
		rendCi.colorAttachmentCount = colorAttCount;
		rendCi.pColorAttachmentFormats = (colorAttCount == 0u) ? nullptr : ((colorFormats != nullptr) ? colorFormats : gbufFormats);
		rendCi.depthAttachmentFormat = (colorAttCount == 0u) ? VK_FORMAT_D32_SFLOAT : sceneDepthFmt;

		VkGraphicsPipelineCreateInfo gpCi{};
		gpCi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
		gpCi.pNext = &rendCi;
		gpCi.stageCount = (fs != VK_NULL_HANDLE) ? 2u : 1u;
		gpCi.pStages = stages;
		gpCi.pVertexInputState = &vi;
		gpCi.pInputAssemblyState = &ia;
		gpCi.pViewportState = &vp;
		gpCi.pRasterizationState = &rs;
		gpCi.pMultisampleState = &ms;
		gpCi.pDepthStencilState = &ds;
		gpCi.pColorBlendState = &cb;
		gpCi.pDynamicState = &dyn;
		gpCi.layout = scenePipeLayout;

		const VkResult res = ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &outPipe);
		ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
		if (fs) ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
		return res == VK_SUCCESS;
	};

	auto makeCompPipe = [&](const uint32_t* csWords, size_t csLen, VkPipelineLayout layout, VkPipeline& outPipe) -> bool {
		VkShaderModule cs = VK_NULL_HANDLE;
		if (!CreateShaderModule(ctx, csWords, csLen, cs))
			return false;
		VkComputePipelineCreateInfo ci{};
		ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
		ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
		ci.stage.module = cs;
		ci.stage.pName = "main";
		ci.layout = layout;
		const VkResult res = ctx.fn.vkCreateComputePipelines(ctx.device, ctx.pipelineCache, 1, &ci, nullptr, &outPipe);
		ctx.fn.vkDestroyShaderModule(ctx.device, cs, nullptr);
		return res == VK_SUCCESS;
	};

	if (!makeGfxPipe(kVkShadowVertSpv, kVkShadowVertSpvWords, kVkShadowFragSpv, kVkShadowFragSpvWords,
			true, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_BACK_BIT, false, 0u, shadowPipe))
		return false;
	if (!makeGfxPipe(kVkShadowVertSpv, kVkShadowVertSpvWords, kVkShadowCutoutFragSpv, kVkShadowCutoutFragSpvWords,
			true, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_BACK_BIT, false, 0u, shadowCutoutPipe))
		return false;

	if (!makeGfxPipe(kVkTerrainShadowVertSpv, kVkTerrainShadowVertSpvWords, kVkShadowFragSpv, kVkShadowFragSpvWords,
			false, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_NONE, false, 0u, terrainShadowPipe))
		return false;

	if (!makeGfxPipe(kVkSkyVertSpv, kVkSkyVertSpvWords, kVkSkyFragSpv, kVkSkyFragSpvWords,
			false, true, false, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_NONE, false, 4u, skyPipe)
	 || !makeGfxPipe(kVkSkyVertSpv, kVkSkyVertSpvWords, kVkSkyFragSpv, kVkSkyFragSpvWords,
			false, true, false, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_NONE, false, 1u, skyPipe1))
		return false;

	constexpr uint32_t waterSides[WATER_SIDE_COUNT] = { WATER_SIDE_BOTH, WATER_SIDE_BELOW, WATER_SIDE_ABOVE };
	const VkSpecializationMapEntry firstConstantEntry{ 0u, 0u, sizeof(uint32_t) };
	const auto getWaterSideSpec = [&](uint32_t side) { return VkSpecializationInfo{ 1u, &firstConstantEntry, sizeof(uint32_t), &waterSides[side] }; };
	const VkSpecializationInfo belowWaterSpec = getWaterSideSpec(WATER_SIDE_BELOW);

	struct TerrainVariant {
		VkBool32 spec[2]; // holes, water reflection
		const uint32_t* fragSpv;
		size_t fragSpvWords;
	};
	const VkSpecializationMapEntry terrainSpecEntries[2] = { { 0u, 0u, sizeof(VkBool32) }, { 2u, sizeof(VkBool32), sizeof(VkBool32) } };
	const auto getTerrainVariant = [](uint32_t reflection, uint32_t holes, uint32_t plain) {
		return TerrainVariant{ { holes, reflection },
			(plain != 0u) ? kVkTerrainPlainFragSpv : kVkTerrainFragSpv, (plain != 0u) ? kVkTerrainPlainFragSpvWords : kVkTerrainFragSpvWords };
	};
	for (uint32_t i = 0u; i < 8u; ++i) {
		const uint32_t reflection = i >> 2u, holes = (i >> 1u) & 1u, plain = i & 1u;
		const TerrainVariant variant = getTerrainVariant(reflection, holes, plain);
		const VkSpecializationInfo spec{ 2u, terrainSpecEntries, sizeof(variant.spec), variant.spec };
		if (!makeGfxPipe(kVkTerrainVertSpv, kVkTerrainVertSpvWords, variant.fragSpv, variant.fragSpvWords,
				false, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_NONE, false, (reflection != 0u) ? 1u : 4u, terrainPipes[reflection][holes][plain], &spec))
			return false;
	}

	if (!makeGfxPipe(kVkMapBorderVertSpv, kVkMapBorderVertSpvWords, kVkMapBorderFragSpv, kVkMapBorderFragSpvWords,
			false, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_NONE, true, 4u, mapBorderPipe))
		return false;

	// The late pass for translucent units adds them to gNormal, which keeps ground overlays off them
	const VkFormat lateUnitFormats[3] = { gbufFormats[0], VK_FORMAT_UNDEFINED, gbufFormats[2] };
	// Backface culled like cus_gl4 does for units and features alike: leaf cards are one-sided.
	// The mirrored view of the water reflection flips the winding.
	const VkSpecializationMapEntry modelSpecEntries[3] = { { 1u, 0u, sizeof(VkBool32) }, { 2u, sizeof(VkBool32), sizeof(VkBool32) }, { 3u, 2u * sizeof(VkBool32), sizeof(VkBool32) } };
	for (uint32_t plain = 0u; plain < 2u; ++plain) {
		const uint32_t* vertSpv = (plain != 0u) ? kVkModelPlainVertSpv : kVkModelVertSpv;
		const size_t vertSpvWords = (plain != 0u) ? kVkModelPlainVertSpvWords : kVkModelVertSpvWords;
		const uint32_t* fragSpv = (plain != 0u) ? kVkModelPlainFragSpv : kVkModelFragSpv;
		const size_t fragSpvWords = (plain != 0u) ? kVkModelPlainFragSpvWords : kVkModelFragSpvWords;
		const auto makeModelPipe = [&](uint32_t kind, bool reflection, VkPipeline& pipe) {
			const bool depthKnown = !reflection && kind != MODEL_PIPE_TRANSLUCENT;
			const VkBool32 modelSpec[3] = { kind == MODEL_PIPE_SOLID_UNITS, reflection, depthKnown };
			const VkSpecializationInfo modelSpecInfo{ 3u, modelSpecEntries, sizeof(modelSpec), modelSpec };
			return makeGfxPipe(vertSpv, vertSpvWords, fragSpv, fragSpvWords,
				true, true, !depthKnown, depthKnown ? VK_COMPARE_OP_EQUAL : VK_COMPARE_OP_LESS_OR_EQUAL, reflection ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_BACK_BIT,
				kind == MODEL_PIPE_TRANSLUCENT, reflection ? 1u : 4u, pipe, &modelSpecInfo);
		};
		for (uint32_t kind = 0u; kind <= MODEL_PIPE_TRANSLUCENT; ++kind) {
			if (!makeModelPipe(kind, false, modelPipes[plain][kind]))
				return false;
			if (kind < MODEL_PIPE_TRANSLUCENT && !makeModelPipe(kind, true, modelReflectionPipes[plain][kind]))
				return false;
		}
		if (!makeGfxPipe(vertSpv, vertSpvWords, nullptr, 0u,
				true, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_BACK_BIT, false, 4u, modelPipes[plain][MODEL_PIPE_DEPTH_UNITS], nullptr, nullptr, false)
		 || !makeGfxPipe(vertSpv, vertSpvWords, kVkModelDepthFragSpv, kVkModelDepthFragSpvWords,
				true, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_BACK_BIT, false, 4u, modelPipes[plain][MODEL_PIPE_DEPTH_OTHER], nullptr, nullptr, false))
			return false;
	}
	const VkSpecializationMapEntry afterTracingEntry{ 4u, 0u, sizeof(VkBool32) };
	const VkBool32 afterTracing = VK_TRUE;
	const VkSpecializationInfo afterTracingSpec{ 1u, &afterTracingEntry, sizeof(VkBool32), &afterTracing };
	if (!makeGfxPipe(kVkModelVertSpv, kVkModelVertSpvWords, kVkModelFragSpv, kVkModelFragSpvWords,
			true, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_BACK_BIT, true, 3u, modelBuildPipe, &afterTracingSpec, lateUnitFormats)
	 || !makeGfxPipe(kVkModelVertSpv, kVkModelVertSpvWords, kVkModelFragSpv, kVkModelFragSpvWords,
			true, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_BACK_BIT, true, 3u, modelBuildWaterPipe, &belowWaterSpec, lateUnitFormats))
		return false;

	const VkBool32 colorOnly = VK_TRUE;
	const VkSpecializationInfo colorOnlySpec{ 1u, &firstConstantEntry, sizeof(colorOnly), &colorOnly };
	// Water composites screen-space refraction directly (alpha=1, blendEnable=false matching BumpWater.cpp)
	if (!makeGfxPipe(kVkWaterVertSpv, kVkWaterVertSpvWords, kVkWaterFragSpv, kVkWaterFragSpvWords,
			false, true, true, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_NONE, false, 4u, waterPipe)
	 || !makeGfxPipe(kVkWaterVertSpv, kVkWaterVertSpvWords, kVkWaterFragSpv, kVkWaterFragSpvWords,
			false, true, false, VK_COMPARE_OP_LESS_OR_EQUAL, VK_CULL_MODE_NONE, false, 1u, waterColorPipe, &colorOnlySpec))
		return false;

	// Hardware VK_EXT_mesh_shader GPU Terrain Pipeline (automatic fallback to terrainPipes if absent)
	if (ctx.hasMeshShader && ctx.fn.vkCmdDrawMeshTasksEXT != nullptr) {
		VkShaderModule ts = VK_NULL_HANDLE, msMod = VK_NULL_HANDLE, fs[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
		if (CreateShaderModule(ctx, kVkTerrainTaskSpv, kVkTerrainTaskSpvWords, ts)
		 && CreateShaderModule(ctx, kVkTerrainMeshSpv, kVkTerrainMeshSpvWords, msMod)
		 && CreateShaderModule(ctx, kVkTerrainFragSpv, kVkTerrainFragSpvWords, fs[0])
		 && CreateShaderModule(ctx, kVkTerrainPlainFragSpv, kVkTerrainPlainFragSpvWords, fs[1]))
		{
			VkPipelineShaderStageCreateInfo mStages[3]{};
			mStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			mStages[0].stage = VK_SHADER_STAGE_TASK_BIT_EXT; mStages[0].module = ts; mStages[0].pName = "main";
			mStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			mStages[1].stage = VK_SHADER_STAGE_MESH_BIT_EXT; mStages[1].module = msMod; mStages[1].pName = "main";
			mStages[2].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			mStages[2].stage = VK_SHADER_STAGE_FRAGMENT_BIT; mStages[2].pName = "main";

			VkPipelineViewportStateCreateInfo vp{}; vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
			vp.viewportCount = 1; vp.scissorCount = 1;

			VkPipelineRasterizationStateCreateInfo rs{}; rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
			rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE;
			rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;

			VkPipelineMultisampleStateCreateInfo msState{}; msState.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			msState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

			VkPipelineDepthStencilStateCreateInfo ds{}; ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
			ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

			VkPipelineColorBlendAttachmentState blends[4]{};
			for (int i = 0; i < 4; ++i)
				blends[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
			VkPipelineColorBlendStateCreateInfo cb{}; cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			cb.attachmentCount = 4; cb.pAttachments = blends;

			VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
			VkPipelineDynamicStateCreateInfo dyn{}; dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dyn.dynamicStateCount = 2; dyn.pDynamicStates = dynStates;

			VkPipelineRenderingCreateInfo rendCi{}; rendCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			rendCi.colorAttachmentCount = 4; rendCi.pColorAttachmentFormats = gbufFormats;
			rendCi.depthAttachmentFormat = sceneDepthFmt;

			VkGraphicsPipelineCreateInfo gpCi{};
			gpCi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			gpCi.pNext = &rendCi;
			gpCi.stageCount = 3;
			gpCi.pStages = mStages;
			gpCi.pViewportState = &vp;
			gpCi.pRasterizationState = &rs;
			gpCi.pMultisampleState = &msState;
			gpCi.pDepthStencilState = &ds;
			gpCi.pColorBlendState = &cb;
			gpCi.pDynamicState = &dyn;
			gpCi.layout = scenePipeLayout;

			for (uint32_t i = 0u; i < 8u; ++i) {
				const uint32_t reflection = i >> 2u, holes = (i >> 1u) & 1u, plain = i & 1u;
				const TerrainVariant variant = getTerrainVariant(reflection, holes, plain);
				const VkSpecializationInfo spec{ 2u, terrainSpecEntries, sizeof(variant.spec), variant.spec };
				mStages[2].module = fs[plain];
				mStages[2].pSpecializationInfo = &spec;
				cb.attachmentCount = (reflection != 0u) ? 1u : 4u;
				rendCi.colorAttachmentCount = cb.attachmentCount;
				if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &terrainMeshPipes[reflection][holes][plain]) != VK_SUCCESS) {
					LOG_L(L_WARNING, "[Vulkan] VK_EXT_mesh_shader terrain pipeline creation failed; using vertex-shader fallback");
					terrainMeshPipes[reflection][holes][plain] = VK_NULL_HANDLE;
				}
			}
		}
		if (ts) ctx.fn.vkDestroyShaderModule(ctx.device, ts, nullptr);
		if (msMod) ctx.fn.vkDestroyShaderModule(ctx.device, msMod, nullptr);
		for (VkShaderModule mod : fs)
			if (mod) ctx.fn.vkDestroyShaderModule(ctx.device, mod, nullptr);
	}

	// Display-resolution un-jittered PreUnit/PostUnit depth resolve pipeline
	{
		VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
		if (CreateShaderModule(ctx, kVkSkyVertSpv, kVkSkyVertSpvWords, vs)
		 && CreateShaderModule(ctx, kVkDepthResolveFragSpv, kVkDepthResolveFragSpvWords, fs))
		{
			VkPipelineShaderStageCreateInfo dStages[2]{};
			dStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			dStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; dStages[0].module = vs; dStages[0].pName = "main";
			dStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			dStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; dStages[1].module = fs; dStages[1].pName = "main";

			VkPipelineVertexInputStateCreateInfo vi{}; vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
			VkPipelineInputAssemblyStateCreateInfo ia{}; ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
			ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
			VkPipelineViewportStateCreateInfo vp{}; vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
			vp.viewportCount = 1; vp.scissorCount = 1;
			VkPipelineRasterizationStateCreateInfo rs{}; rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
			rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE;
			rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
			VkPipelineMultisampleStateCreateInfo msState{}; msState.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
			msState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			VkPipelineDepthStencilStateCreateInfo ds{}; ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
			ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
			VkPipelineColorBlendStateCreateInfo cb{}; cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
			VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
			VkPipelineDynamicStateCreateInfo dyn{}; dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
			dyn.dynamicStateCount = 2; dyn.pDynamicStates = dynStates;
			VkPipelineRenderingCreateInfo rendCi{}; rendCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			rendCi.depthAttachmentFormat = screenDepthStencilFmt;
			rendCi.stencilAttachmentFormat = screenDepthStencilFmt;

			VkGraphicsPipelineCreateInfo gpCi{};
			gpCi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			gpCi.pNext = &rendCi;
			gpCi.stageCount = 2;
			gpCi.pStages = dStages;
			gpCi.pVertexInputState = &vi;
			gpCi.pInputAssemblyState = &ia;
			gpCi.pViewportState = &vp;
			gpCi.pRasterizationState = &rs;
			gpCi.pMultisampleState = &msState;
			gpCi.pDepthStencilState = &ds;
			gpCi.pColorBlendState = &cb;
			gpCi.pDynamicState = &dyn;
			gpCi.layout = depthResolvePipeLayout;

			uint32_t resolveFlags = 0u;
			const VkSpecializationMapEntry flagsEntry{ 0u, 0u, sizeof(resolveFlags) };
			const VkSpecializationInfo flagsSpec{ 1u, &flagsEntry, sizeof(resolveFlags), &resolveFlags };
			dStages[1].pSpecializationInfo = &flagsSpec;
			const auto makeResolvePipe = [&](uint32_t flags, VkPipeline& pipe) {
				resolveFlags = flags;
				if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &pipe) != VK_SUCCESS) {
					LOG_L(L_WARNING, "[Vulkan] depth resolve pipeline creation failed (flags %u)", flags);
					pipe = VK_NULL_HANDLE;
				}
			};
			makeResolvePipe(DEPTH_RESOLVE_REUSE, depthResolvePipe);
			makeResolvePipe(DEPTH_RESOLVE_REUSE | DEPTH_RESOLVE_MODELS_NEAR, depthResolveOccluderPipe);
			makeResolvePipe(DEPTH_RESOLVE_REUSE | DEPTH_RESOLVE_MODELS_NEAR | DEPTH_RESOLVE_GRASS, depthResolveGrassPipe);
			rendCi.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
			rendCi.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
			makeResolvePipe(DEPTH_RESOLVE_FLIP_Y, gl4DepthResolvePipe);
			makeResolvePipe(DEPTH_RESOLVE_FLIP_Y | DEPTH_RESOLVE_REUSE | DEPTH_RESOLVE_MODELS_FAR, gl4MapDepthResolvePipe);
			makeResolvePipe(DEPTH_RESOLVE_FLIP_Y | DEPTH_RESOLVE_REUSE | DEPTH_RESOLVE_ONLY_MODELS, gl4ModelDepthResolvePipe);
			dStages[1].pSpecializationInfo = nullptr;

			VkShaderModule copyFs = VK_NULL_HANDLE;
			if (CreateShaderModule(ctx, kVkDepthCopyFragSpv, kVkDepthCopyFragSpvWords, copyFs)) {
				dStages[1].module = copyFs;
				if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &gl4MapDepthCopyPipe) != VK_SUCCESS) {
					LOG_L(L_WARNING, "[Vulkan] depth copy pipeline creation failed");
					gl4MapDepthCopyPipe = VK_NULL_HANDLE;
				}
				ctx.fn.vkDestroyShaderModule(ctx.device, copyFs, nullptr);
			}

			VkShaderModule extensionFs = VK_NULL_HANDLE;
			if (sceneDepthFmt == screenDepthStencilFmt && CreateShaderModule(ctx, kVkMapExtensionFragSpv, kVkMapExtensionFragSpvWords, extensionFs)) {
				dStages[1].module = extensionFs;
				VkPipelineDepthStencilStateCreateInfo markedOnly{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
				markedOnly.stencilTestEnable = VK_TRUE;
				markedOnly.front = { VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xFFu, 0u, 1u };
				markedOnly.back = markedOnly.front;
				VkPipelineColorBlendAttachmentState atts[3]{};
				for (VkPipelineColorBlendAttachmentState& att : atts)
					att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
				VkPipelineColorBlendStateCreateInfo colors = cb;
				colors.attachmentCount = 3; colors.pAttachments = atts;
				VkPipelineRenderingCreateInfo targets = rendCi;
				targets.colorAttachmentCount = 3;
				targets.pColorAttachmentFormats = gbufFormats + 1;
				targets.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
				targets.stencilAttachmentFormat = sceneDepthFmt;
				VkGraphicsPipelineCreateInfo extensionCi = gpCi;
				extensionCi.pNext = &targets;
				extensionCi.pDepthStencilState = &markedOnly;
				extensionCi.pColorBlendState = &colors;
				if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &extensionCi, nullptr, &mapExtensionPipe) != VK_SUCCESS)
					mapExtensionPipe = VK_NULL_HANDLE;
				ctx.fn.vkDestroyShaderModule(ctx.device, extensionFs, nullptr);
			}

			VkShaderModule coveredFs = VK_NULL_HANDLE;
			if (CreateShaderModule(ctx, kVkCoveredOverlayFragSpv, kVkCoveredOverlayFragSpvWords, coveredFs)) {
				dStages[1].module = coveredFs;
				ds.depthWriteEnable = VK_FALSE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
				VkPipelineColorBlendAttachmentState att{};
				att.blendEnable = VK_TRUE;
				att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
				att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
				att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
				cb.attachmentCount = 1; cb.pAttachments = &att;
				rendCi.depthAttachmentFormat = screenDepthStencilFmt;
				rendCi.stencilAttachmentFormat = screenDepthStencilFmt;
				rendCi.colorAttachmentCount = 1;
				for (uint32_t hdr = 0; hdr < 2u; ++hdr) {
					const VkFormat colorFmt = (hdr != 0u) ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
					rendCi.pColorAttachmentFormats = &colorFmt;
					if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &coveredOverlayPipes[hdr]) != VK_SUCCESS) {
						LOG_L(L_WARNING, "[Vulkan] coveredOverlayPipes creation failed");
						coveredOverlayPipes[hdr] = VK_NULL_HANDLE;
					}
				}
				ctx.fn.vkDestroyShaderModule(ctx.device, coveredFs, nullptr);

				VkShaderModule layerFs = VK_NULL_HANDLE;
				if (CreateShaderModule(ctx, kVkParticleLayerFragSpv, kVkParticleLayerFragSpvWords, layerFs)) {
					dStages[1].module = layerFs;
					ds.depthTestEnable = VK_FALSE;
					att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
					rendCi.pColorAttachmentFormats = &sceneColorFmt;
					rendCi.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
					rendCi.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
					if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &particleLayerPipe) != VK_SUCCESS)
						particleLayerPipe = VK_NULL_HANDLE;
					ctx.fn.vkDestroyShaderModule(ctx.device, layerFs, nullptr);
				}

				VkShaderModule flashFs = VK_NULL_HANDLE;
				if (CreateShaderModule(ctx, kVkFlashLayerFragSpv, kVkFlashLayerFragSpvWords, flashFs)) {
					dStages[1].module = flashFs;
					ds.depthTestEnable = VK_FALSE;
					att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
					att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
					rendCi.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
					rendCi.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
					for (uint32_t hdr = 0; hdr < 2u; ++hdr) {
						const VkFormat colorFmt = (hdr != 0u) ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
						rendCi.pColorAttachmentFormats = &colorFmt;
						if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &flashLayerPipes[hdr]) != VK_SUCCESS)
							flashLayerPipes[hdr] = VK_NULL_HANDLE;
					}
					ctx.fn.vkDestroyShaderModule(ctx.device, flashFs, nullptr);
				}
			}
		}
		if (vs) ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
		if (fs) ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
	}

	// Transparent HDR Pass 3.5 Pipelines (Premultiplied Alpha Particles & Instanced Nano-Spray)
	auto makeHdrAlphaPipe = [&](
		const uint32_t* vsWords, size_t vsLen,
		const uint32_t* fsWords, size_t fsLen,
		const VkPipelineVertexInputStateCreateInfo& viState,
		VkFormat colorFmt,
		VkPipeline& outPipe,
		const VkSpecializationInfo* fsSpec = nullptr,
		bool isSmokeShadow = false
	) -> bool {
		VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
		if (!CreateShaderModule(ctx, vsWords, vsLen, vs) || !CreateShaderModule(ctx, fsWords, fsLen, fs)) {
			if (vs) ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
			if (fs) ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
			return false;
		}
		VkPipelineShaderStageCreateInfo stages[2]{};
		stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "main";
		stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fs; stages[1].pName = "main";
		stages[1].pSpecializationInfo = fsSpec;

		VkPipelineInputAssemblyStateCreateInfo ia{}; ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
		ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

		VkPipelineViewportStateCreateInfo vp{}; vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
		vp.viewportCount = 1; vp.scissorCount = 1;

		VkPipelineRasterizationStateCreateInfo rs{}; rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
		rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE;
		rs.frontFace = VK_FRONT_FACE_CLOCKWISE; rs.lineWidth = 1.0f;

		VkPipelineMultisampleStateCreateInfo msState{}; msState.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
		msState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

		VkPipelineDepthStencilStateCreateInfo ds{}; ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
		ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_FALSE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

		VkPipelineColorBlendAttachmentState blend{};
		blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
		blend.blendEnable = VK_TRUE;
		blend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
		blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
		blend.colorBlendOp = VK_BLEND_OP_ADD;
		blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
		blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
		blend.alphaBlendOp = VK_BLEND_OP_ADD;
		if (isSmokeShadow) {
			ds.depthTestEnable = VK_FALSE;
			blend.srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
			blend.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
		}

		VkPipelineColorBlendStateCreateInfo cb{}; cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
		cb.attachmentCount = 1; cb.pAttachments = &blend;

		VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dyn{}; dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
		dyn.dynamicStateCount = 2; dyn.pDynamicStates = dynStates;

		VkPipelineRenderingCreateInfo rendCi{}; rendCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
		rendCi.colorAttachmentCount = 1; rendCi.pColorAttachmentFormats = &colorFmt;
		rendCi.depthAttachmentFormat = isSmokeShadow ? VK_FORMAT_UNDEFINED : sceneDepthFmt;

		VkGraphicsPipelineCreateInfo gpCi{};
		gpCi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
		gpCi.pNext = &rendCi;
		gpCi.stageCount = 2;
		gpCi.pStages = stages;
		gpCi.pVertexInputState = &viState;
		gpCi.pInputAssemblyState = &ia;
		gpCi.pViewportState = &vp;
		gpCi.pRasterizationState = &rs;
		gpCi.pMultisampleState = &msState;
		gpCi.pDepthStencilState = &ds;
		gpCi.pColorBlendState = &cb;
		gpCi.pDynamicState = &dyn;
		gpCi.layout = scenePipeLayout;

		const VkResult res = ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &outPipe);
		ctx.fn.vkDestroyShaderModule(ctx.device, vs, nullptr);
		ctx.fn.vkDestroyShaderModule(ctx.device, fs, nullptr);
		return res == VK_SUCCESS;
	};

	{
		VkVertexInputBindingDescription pBind{};
		pBind.binding = 0;
		pBind.stride = sizeof(VA_TYPE_PROJ);
		pBind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

		VkVertexInputAttributeDescription pAttrs[5]{};
		pAttrs[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(VA_TYPE_OFFSET(VA_TYPE_PROJ, pos))) };
		pAttrs[1] = { 1, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(VA_TYPE_OFFSET(VA_TYPE_PROJ, uvw))) };
		pAttrs[2] = { 2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(VA_TYPE_OFFSET(VA_TYPE_PROJ, uvInfo))) };
		pAttrs[3] = { 3, 0, VK_FORMAT_R32G32B32_SFLOAT,    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(VA_TYPE_OFFSET(VA_TYPE_PROJ, aparams))) };
		pAttrs[4] = { 4, 0, VK_FORMAT_R8G8B8A8_UNORM,      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(VA_TYPE_OFFSET(VA_TYPE_PROJ, c))) };

		VkPipelineVertexInputStateCreateInfo pVi{};
		pVi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
		pVi.vertexBindingDescriptionCount = 1; pVi.pVertexBindingDescriptions = &pBind;
		pVi.vertexAttributeDescriptionCount = 5; pVi.pVertexAttributeDescriptions = pAttrs;

		for (uint32_t side = 0u; side < WATER_SIDE_COUNT; ++side) {
			const VkSpecializationInfo spec = getWaterSideSpec(side);
			if (!makeHdrAlphaPipe(kVkParticleVertSpv, kVkParticleVertSpvWords, kVkParticleFragSpv, kVkParticleFragSpvWords, pVi, GetParticleLayerFormat(), particlePipes[side], &spec))
				return false;
		}

		if (!makeHdrAlphaPipe(kVkSmokeShadowVertSpv, kVkSmokeShadowVertSpvWords, kVkSmokeShadowFragSpv, kVkSmokeShadowFragSpvWords, pVi, SMOKE_SHADOW_FORMAT, smokeShadowPipe, nullptr, true))
			return false;

		const auto makeGroundFlashPipe = [&](const uint32_t* fragCode, size_t fragWords, VkPipeline& pipe) {
			VkShaderModule gvs = VK_NULL_HANDLE;
			VkShaderModule gfs = VK_NULL_HANDLE;
			if (!CreateShaderModule(ctx, kVkParticleVertSpv, kVkParticleVertSpvWords, gvs)
			 || !CreateShaderModule(ctx, fragCode, fragWords, gfs)) {
				if (gvs != VK_NULL_HANDLE) ctx.fn.vkDestroyShaderModule(ctx.device, gvs, nullptr);
				if (gfs != VK_NULL_HANDLE) ctx.fn.vkDestroyShaderModule(ctx.device, gfs, nullptr);
				return false;
			}
			VkPipelineShaderStageCreateInfo stages[2]{};
			stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = gvs; stages[0].pName = "main";
			stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = gfs; stages[1].pName = "main";
			VkPipelineInputAssemblyStateCreateInfo ia{}; ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO; ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
			VkPipelineViewportStateCreateInfo vp{}; vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO; vp.viewportCount = 1; vp.scissorCount = 1;
			VkPipelineRasterizationStateCreateInfo rs{}; rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
			rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
			VkPipelineMultisampleStateCreateInfo msState{}; msState.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO; msState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
			VkPipelineDepthStencilStateCreateInfo ds{}; ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
			VkPipelineColorBlendAttachmentState blend{};
			blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
			blend.blendEnable = VK_TRUE;
			blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE; blend.colorBlendOp = VK_BLEND_OP_ADD;
			blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE; blend.alphaBlendOp = VK_BLEND_OP_ADD;
			VkPipelineColorBlendStateCreateInfo cb{}; cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO; cb.attachmentCount = 1; cb.pAttachments = &blend;
			VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
			VkPipelineDynamicStateCreateInfo dyn{}; dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO; dyn.dynamicStateCount = 2; dyn.pDynamicStates = dynStates;
			VkPipelineRenderingCreateInfo rendCi{}; rendCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			rendCi.colorAttachmentCount = 1; rendCi.pColorAttachmentFormats = &sceneColorFmt; rendCi.depthAttachmentFormat = sceneDepthFmt;
			VkGraphicsPipelineCreateInfo gpCi{};
			gpCi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO; gpCi.pNext = &rendCi;
			gpCi.stageCount = 2; gpCi.pStages = stages; gpCi.pVertexInputState = &pVi; gpCi.pInputAssemblyState = &ia;
			gpCi.pViewportState = &vp; gpCi.pRasterizationState = &rs; gpCi.pMultisampleState = &msState;
			gpCi.pDepthStencilState = &ds; gpCi.pColorBlendState = &cb; gpCi.pDynamicState = &dyn; gpCi.layout = scenePipeLayout;
			const VkResult gfRes = ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &pipe);
			ctx.fn.vkDestroyShaderModule(ctx.device, gvs, nullptr);
			ctx.fn.vkDestroyShaderModule(ctx.device, gfs, nullptr);
			return gfRes == VK_SUCCESS;
		};
		if (!makeGroundFlashPipe(kVkGroundFlashFragSpv, kVkGroundFlashFragSpvWords, groundFlashPipe)
		 || !makeGroundFlashPipe(kVkLateGroundFlashFragSpv, kVkLateGroundFlashFragSpvWords, lateGroundFlashPipe))
			return false;

		VkPipelineVertexInputStateCreateInfo emptyVi{};
		emptyVi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
		for (uint32_t side = 0u; side < WATER_SIDE_COUNT; ++side) {
			const VkSpecializationInfo spec = getWaterSideSpec(side);
			if (!makeHdrAlphaPipe(kVkNanoVertSpv, kVkNanoVertSpvWords, kVkNanoFragSpv, kVkNanoFragSpvWords, emptyVi, GetParticleLayerFormat(), nanoPipes[side], &spec))
				return false;
		}
		if (!makeHdrAlphaPipe(kVkDecalVertSpv, kVkDecalVertSpvWords, kVkDecalFragSpv, kVkDecalFragSpvWords, emptyVi, sceneColorFmt, decalPipe))
			return false;
		const VkBool32 albedoOnly = VK_TRUE;
		const VkSpecializationInfo albedoOnlySpec{ 1u, &firstConstantEntry, sizeof(VkBool32), &albedoOnly };
		if (!makeHdrAlphaPipe(kVkDecalVertSpv, kVkDecalVertSpvWords, kVkDecalFragSpv, kVkDecalFragSpvWords, emptyVi, VK_FORMAT_R8G8B8A8_UNORM, decalAlbedoPipe, &albedoOnlySpec))
			return false;
	}

	// Only compile the core post-processing pipeline eagerly; RTX/SVGF/TAAU/FrameGen pipelines are created lazily on first use.
	if (!makeCompPipe(kVkPostCompSpv, kVkPostCompSpvWords, postPipeLayout, postPipe))
		return false;

	return true;
}

bool CVkRenderer::EnsureComputePipeline(const uint32_t* spvWords, size_t spvLen, VkPipelineLayout layout, VkPipeline& outPipe)
{
	if (outPipe != VK_NULL_HANDLE)
		return true;
	if (layout == VK_NULL_HANDLE || spvWords == nullptr || spvLen == 0)
		return false;

	VkShaderModule cs = VK_NULL_HANDLE;
	if (!CreateShaderModule(ctx, spvWords, spvLen, cs))
		return false;

	VkComputePipelineCreateInfo ci{};
	ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
	ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	ci.stage.module = cs;
	ci.stage.pName = "main";
	ci.layout = layout;
	const VkResult res = ctx.fn.vkCreateComputePipelines(ctx.device, ctx.pipelineCache, 1, &ci, nullptr, &outPipe);
	ctx.fn.vkDestroyShaderModule(ctx.device, cs, nullptr);
	if (res != VK_SUCCESS) {
		outPipe = VK_NULL_HANDLE;
		return false;
	}

	ctx.SavePipelineCache();
	return true;
}

void CVkRenderer::DestroyPipelines()
{
	auto destroyPipe = [&](VkPipeline& p) {
		if (p != VK_NULL_HANDLE) { ctx.fn.vkDestroyPipeline(ctx.device, p, nullptr); p = VK_NULL_HANDLE; }
	};
	destroyPipe(shadowPipe);
	destroyPipe(smokeShadowPipe);
	destroyPipe(shadowCutoutPipe);
	destroyPipe(terrainShadowPipe);
	destroyPipe(skyPipe);
	destroyPipe(skyPipe1);
	std::for_each_n(&terrainPipes[0][0][0], 8, destroyPipe);
	std::for_each_n(&terrainMeshPipes[0][0][0], 8, destroyPipe);
	for (auto& pipes : modelPipes)
		std::for_each(std::begin(pipes), std::end(pipes), destroyPipe);
	for (auto& pipes : modelReflectionPipes)
		std::for_each(std::begin(pipes), std::end(pipes), destroyPipe);
	destroyPipe(modelBuildPipe);
	destroyPipe(modelBuildWaterPipe);
	destroyPipe(mapBorderPipe);
	destroyPipe(waterPipe);
	destroyPipe(waterColorPipe);
	destroyPipe(depthResolvePipe);
	destroyPipe(depthResolveOccluderPipe);
	destroyPipe(depthResolveGrassPipe);
	destroyPipe(gl4MapDepthResolvePipe);
	destroyPipe(gl4ModelDepthResolvePipe);
	destroyPipe(gl4MapDepthCopyPipe);
	destroyPipe(gl4DepthResolvePipe);
	destroyPipe(mapExtensionPipe);
	destroyPipe(coveredOverlayPipes[0]);
	destroyPipe(coveredOverlayPipes[1]);
	std::for_each(std::begin(particlePipes), std::end(particlePipes), destroyPipe);
	std::for_each(std::begin(nanoPipes), std::end(nanoPipes), destroyPipe);
	destroyPipe(groundFlashPipe);
	destroyPipe(lateGroundFlashPipe);
	destroyPipe(particleLayerPipe);
	destroyPipe(flashLayerPipes[0]);
	destroyPipe(flashLayerPipes[1]);
	destroyPipe(decalPipe);
	destroyPipe(decalAlbedoPipe);
	destroyPipe(postPipe);
}

void CVkRenderer::DestroyRenderTargets()
{
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	DestroyImage(ctx, waterRefractImg);
	DestroyImage(ctx, waterDepthCopyImg);
	DestroyImage(ctx, gl4DepthCopyImg);
	DestroyImage(ctx, gl4MapDepthImg);
	DestroyImage(ctx, gl4ModelDepthImg);
	for (VkImageObj& img : widgetGbufferImgs)
		DestroyImage(ctx, img);
	DestroyImage(ctx, screenDepthStencilImg);
	DestroyImage(ctx, hdrA);
	DestroyImage(ctx, hdrB);
	DestroyImage(ctx, particleLayerImg);
	DestroyImage(ctx, gAlbedo);
	DestroyImage(ctx, gNormal);
	DestroyImage(ctx, gMotion);
	DestroyImage(ctx, gDepth);
	gDepthValid = false;
	for (int i = 0; i < 2; ++i) {
		DestroyImage(ctx, rtxHistory[i]);
		DestroyImage(ctx, rtxSpecHistory[i]);
		DestroyImage(ctx, rtxMoments[i]);
		DestroyImage(ctx, taauHistory[i]);
		DestroyImage(ctx, fgFrames[i]);
	}
	for (VkImageObj& img : bloomImgs)
		DestroyImage(ctx, img);
	DestroyImage(ctx, effectGlowImg);
	DestroyImage(ctx, lightGlowImg);
	DestroyImage(ctx, groundFlashImg);
	hasLightGlow = false;
	DestroyImage(ctx, rtxPrevNormal);
	DestroyImage(ctx, rtxDiffPing);
	DestroyImage(ctx, rtxDiffPong);
	DestroyImage(ctx, rtxSpecPing);
	DestroyImage(ctx, rtxSpecPong);
	DestroyImage(ctx, rtxMomPing);
	DestroyImage(ctx, rtxMomPong);
	DestroyImage(ctx, rtxSpecHitDist);
	DestroyBuffer(ctx, recoilLightTileBuf);
	recoilLightTileCapacity = 0u;
	dlss.RequestReset();
	curRenderExtent = { 0, 0 };
	curDisplayExtent = { 0, 0 };
	targetsInitialized = false;
	ClearDescWriteCache();
	curNeedRtxTargets = false;
	curNeedTaauTargets = false;
	curNeedBloomTargets = false;
	curNeedFgTargets = false;
	curNeedAuxGbufTargets = false;
	hasPrevFrame = false;
	fgHasTwoRealFrames = false;
	fgNextIsGenerated = false;
}

bool CVkRenderer::CreateRenderTargets(
	VkFormat colorFmt,
	VkExtent2D renderExt,
	VkExtent2D displayExt,
	bool needRtxTargets,
	bool needTaauTargets,
	bool needFgTargets,
	bool needAuxGbufTargets,
	bool needBloomTargets,
	uint32_t reqShadowSize,
	uint32_t reqWaterReflSize
)
{
	const uint32_t targetShadowSz = std::max(1u, reqShadowSize);
	const uint32_t targetReflSz   = std::max(1u, reqWaterReflSize);
	const VkExtent2D presentExt{
		(globalRendering != nullptr && globalRendering->winSizeX > 0) ? static_cast<uint32_t>(globalRendering->winSizeX) : displayExt.width,
		(globalRendering != nullptr && globalRendering->winSizeY > 0) ? static_cast<uint32_t>(globalRendering->winSizeY) : displayExt.height
	};
	if (targetsInitialized
		&& sceneColorFmt == colorFmt
		&& curRenderExtent.width == renderExt.width && curRenderExtent.height == renderExt.height
		&& curDisplayExtent.width == displayExt.width && curDisplayExtent.height == displayExt.height
		&& screenDepthStencilImg.extent.width == presentExt.width && screenDepthStencilImg.extent.height == presentExt.height
		&& curNeedRtxTargets == needRtxTargets
		&& curNeedTaauTargets == needTaauTargets
		&& curNeedFgTargets == needFgTargets
		&& curNeedAuxGbufTargets == needAuxGbufTargets
		&& curNeedBloomTargets == needBloomTargets
		&& (widgetGbufferImgs[0].extent.width > 1u) == HasWidgetGbuffer()
		&& curShadowMapSize == targetShadowSz
		&& curWaterReflSize == targetReflSz) {
		return EnsurePresentTarget(presentExt.width, presentExt.height);
	}

	const auto deferDestroy = [&](VkImageObj& img) {
		if (zeroGlMode && img.image != VK_NULL_HANDLE) {
			texCache.deferredDestroyImages[texCache.uploadRingFrame].push_back(img);
			img = {};
		}
	};
	deferDestroy(gl4DepthCopyImg);
	deferDestroy(gl4MapDepthImg);
	deferDestroy(gl4ModelDepthImg);
	for (VkImageObj& img : widgetGbufferImgs)
		deferDestroy(img);

	DestroyRenderTargets();
	if (sceneColorFmt != colorFmt) {
		sceneColorFmt = colorFmt;
		curWaterReflSize = 0u; // has that format too
		DestroyPipelines();
		if (!CreatePipelines())
			return false;
	}

	if (!EnsurePresentTarget(presentExt.width, presentExt.height))
		return false;

	const VkImageUsageFlags hdrUsage =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	const VkImageUsageFlags gbufUsage =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	const VkImageUsageFlags histUsage =
		VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	const VkImageUsageFlags fgUsage =
		VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	const VkImageUsageFlags reflColorUsage =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

	// Lazy 1x1 allocation for disabled RTX/DLSS/FrameGen/G-buffer passes saves ~280 MB VRAM at 1080p (~1.1 GB at 4K)!
	const VkExtent2D tinyExt{ 1u, 1u };
	const VkExtent2D hdrBExt = (needRtxTargets || needTaauTargets) ? renderExt : tinyExt;
	const VkExtent2D gbufExt = (needAuxGbufTargets || !zeroGlMode) ? renderExt : tinyExt;
	const VkExtent2D rtxExt  = needRtxTargets  ? renderExt  : tinyExt;
	const VkExtent2D taauExt = needTaauTargets ? displayExt : tinyExt;
	const VkExtent2D fgExt   = needFgTargets   ? displayExt : tinyExt;

	bool ok = true;
	bool shadowRecreated = false;
	bool reflRecreated   = false;
	if (curShadowMapSize != targetShadowSz || shadowMap.image == VK_NULL_HANDLE) {
		DestroyImage(ctx, shadowMap);
		ok &= CreateImage2D(ctx, { targetShadowSz, targetShadowSz }, VK_FORMAT_D32_SFLOAT,
			VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
			VK_IMAGE_ASPECT_DEPTH_BIT, shadowMap, false, 1);
		const uint32_t smokeShadowSize = GetSmokeShadowSize(targetShadowSz);
		DestroyImage(ctx, smokeShadowImg);
		ok &= CreateImage2D(ctx, { smokeShadowSize, smokeShadowSize }, SMOKE_SHADOW_FORMAT,
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, smokeShadowImg, false, 1);
		const uint32_t slot = texCache.BindExternalView(ctx, smokeShadowImg.view, (smokeShadowSlot != 0u) ? smokeShadowSlot : UINT32_MAX, false);
		smokeShadowSlot = (slot != UINT32_MAX) ? slot : 0u;
		smokeShadowValid = false;
		curShadowMapSize = ok ? targetShadowSz : 0u;
		shadowRecreated = true;
		shadowMapValid = false;
	}
	if (curWaterReflSize != targetReflSz || waterReflColorImg.image == VK_NULL_HANDLE) {
		DestroyImage(ctx, waterReflColorImg);
		DestroyImage(ctx, waterReflDepthImg);
		ok &= CreateImage2D(ctx, { targetReflSz, targetReflSz }, sceneColorFmt,
			reflColorUsage, VK_IMAGE_ASPECT_COLOR_BIT, waterReflColorImg, false, 1);
		ok &= CreateImage2D(ctx, { targetReflSz, targetReflSz }, sceneDepthFmt,
			VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, waterReflDepthImg, false, 1);
		curWaterReflSize = ok ? targetReflSz : 0u;
		reflRecreated = true;
	}

	ok &= CreateImage2D(ctx, renderExt, sceneColorFmt, hdrUsage, VK_IMAGE_ASPECT_COLOR_BIT, hdrA);
	ok &= CreateImage2D(ctx, hdrBExt,   VK_FORMAT_R16G16B16A16_SFLOAT, hdrUsage, VK_IMAGE_ASPECT_COLOR_BIT, hdrB);
	ok &= CreateImage2D(ctx, renderExt, GetParticleLayerFormat(),
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, particleLayerImg);
	particlesDrawnLastRender = false;
	const bool canDrawOverlaysInScene = !needRtxTargets && !needTaauTargets && !needFgTargets
		&& renderExt.width == presentExt.width && renderExt.height == presentExt.height;
	ok &= CreateImage2D(ctx, canDrawOverlaysInScene ? tinyExt : renderExt, sceneColorFmt,
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, groundFlashImg);
	hasFlashLayer = false;
	ok &= CreateImage2D(ctx, renderExt, sceneColorFmt,
		VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, waterRefractImg);
	ok &= CreateImage2D(ctx, renderExt, sceneDepthFmt,
		VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, waterDepthCopyImg);
	for (VkImageObj* img : { &gl4DepthCopyImg, &gl4MapDepthImg, &gl4ModelDepthImg }) {
		ok &= CreateImage2D(ctx, displayExt, VK_FORMAT_D32_SFLOAT,
			VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, *img);
	}
	for (uint32_t i = 0; i < WIDGET_GBUFFER_COUNT; ++i) {
		VkImageObj& img = widgetGbufferImgs[i];
		ok &= CreateImage2D(ctx, HasWidgetGbuffer() ? displayExt : tinyExt, VK_FORMAT_R8G8B8A8_UNORM,
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, img);
		const uint32_t slot = texCache.BindExternalView(ctx, img.view, (widgetGbufferSlots[i] != 0u) ? widgetGbufferSlots[i] : UINT32_MAX, false);
		widgetGbufferSlots[i] = (slot != UINT32_MAX) ? slot : 0u;
	}
	ok &= CreateImage2D(ctx, gbufExt,   VK_FORMAT_R8G8B8A8_UNORM,      gbufUsage, VK_IMAGE_ASPECT_COLOR_BIT, gAlbedo);
	ok &= CreateImage2D(ctx, gbufExt,   VK_FORMAT_R16G16B16A16_SFLOAT, gbufUsage, VK_IMAGE_ASPECT_COLOR_BIT, gNormal);
	ok &= CreateImage2D(ctx, gbufExt,   VK_FORMAT_R16G16_SFLOAT,       gbufUsage, VK_IMAGE_ASPECT_COLOR_BIT, gMotion);
	ok &= CreateImage2D(ctx, renderExt, sceneDepthFmt,
		VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, gDepth);
	ok &= CreateImage2D(ctx, presentExt, screenDepthStencilFmt,
		VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
		VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, screenDepthStencilImg);

	for (int i = 0; i < 2; ++i) {
		ok &= CreateImage2D(ctx, rtxExt,  VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxHistory[i]);
		ok &= CreateImage2D(ctx, rtxExt,  VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxSpecHistory[i]);
		ok &= CreateImage2D(ctx, rtxExt,  VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxMoments[i]);
		ok &= CreateImage2D(ctx, taauExt, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, taauHistory[i]);
		ok &= CreateImage2D(ctx, fgExt,   VK_FORMAT_R8G8B8A8_UNORM,      fgUsage,   VK_IMAGE_ASPECT_COLOR_BIT, fgFrames[i]);
	}
	for (uint32_t i = 0u; needBloomTargets && i < BLOOM_LEVELS; ++i) {
		const VkExtent2D ext{ std::max(displayExt.width >> (i + 1u), 1u), std::max(displayExt.height >> (i + 1u), 1u) };
		ok &= CreateImage2D(ctx, ext, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, bloomImgs[i]);
	}
	if (needBloomTargets) {
		ok &= CreateImage2D(ctx, displayExt, VK_FORMAT_R16G16B16A16_SFLOAT,
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, effectGlowImg);
		ok &= CreateImage2D(ctx, rtxExt, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, lightGlowImg);
	}
	ok &= CreateImage2D(ctx, rtxExt, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxPrevNormal);
	ok &= CreateImage2D(ctx, rtxExt, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxDiffPing);
	ok &= CreateImage2D(ctx, rtxExt, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxDiffPong);
	ok &= CreateImage2D(ctx, rtxExt, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxSpecPing);
	ok &= CreateImage2D(ctx, rtxExt, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxSpecPong);
	ok &= CreateImage2D(ctx, rtxExt, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxMomPing);
	ok &= CreateImage2D(ctx, rtxExt, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxMomPong);
	ok &= CreateImage2D(ctx, rtxExt, VK_FORMAT_R16_SFLOAT,          histUsage, VK_IMAGE_ASPECT_COLOR_BIT, rtxSpecHitDist);

	const uint32_t mlTilesX = (rtxExt.width + 15u) / 16u;
	const uint32_t mlTilesY = (rtxExt.height + 15u) / 16u;
	recoilLightTileCapacity = std::max(1u, mlTilesX * mlTilesY);
	ok &= CreateBuffer(
		ctx,
		static_cast<VkDeviceSize>(recoilLightTileCapacity) * sizeof(VkRecoilLightTile),
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
		false,
		recoilLightTileBuf
	);

	if (!ok) {
		DestroyRenderTargets();
		return false;
	}

	// Initialize history images to known layouts cleanly
	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd != VK_NULL_HANDLE) {
		auto initReadOnly = [&](VkImage img) {
			ctx.TransitionImage(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		};
		if (shadowRecreated) {
			ctx.TransitionImage(cmd, shadowMap.image, VK_IMAGE_ASPECT_DEPTH_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 1, 1);
		}
		if (reflRecreated) {
			initReadOnly(waterReflColorImg.image);
		}
		for (int i = 0; i < 2; ++i) {
			initReadOnly(rtxHistory[i].image);
			initReadOnly(rtxSpecHistory[i].image);
			initReadOnly(rtxMoments[i].image);
			initReadOnly(taauHistory[i].image);
			initReadOnly(fgFrames[i].image);
		}
		initReadOnly(rtxPrevNormal.image);
		initReadOnly(rtxDiffPing.image);
		initReadOnly(rtxDiffPong.image);
		initReadOnly(rtxSpecPing.image);
		initReadOnly(rtxSpecPong.image);
		initReadOnly(rtxMomPing.image);
		initReadOnly(rtxMomPong.image);
		initReadOnly(rtxSpecHitDist.image);
		initReadOnly(waterRefractImg.image);
		initReadOnly(particleLayerImg.image);
		initReadOnly(groundFlashImg.image);
		if (needBloomTargets)
			initReadOnly(lightGlowImg.image);
		for (const VkImageObj& img : widgetGbufferImgs) {
			ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
			const VkClearColorValue zero{};
			const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
			ctx.fn.vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1u, &range);
			ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		}
		ctx.TransitionImage(cmd, waterDepthCopyImg.image, VK_IMAGE_ASPECT_DEPTH_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		for (const VkImageObj* img : { &gl4DepthCopyImg, &gl4MapDepthImg, &gl4ModelDepthImg }) {
			ctx.TransitionImage(cmd, img->image, VK_IMAGE_ASPECT_DEPTH_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		}
		ctx.EndOneShot(cmd);
	}

	// Update sceneSets & waterReflSets bindings 4 (shadowMap), 7 (gDepth), 8 (waterRefract), 9 (waterReflect), 10 (waterDepthCopy), 14 (gNormal)
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		VkDescriptorImageInfo shInfo{ texCache.linearClampSampler, shadowMap.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		VkDescriptorImageInfo depthInfo{ texCache.nearestClampSampler, gDepth.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
		VkDescriptorImageInfo refrInfo{ texCache.linearClampSampler, waterRefractImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		VkDescriptorImageInfo reflInfo{ texCache.linearClampSampler, waterReflColorImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		VkDescriptorImageInfo wDepthInfo{ texCache.nearestClampSampler, waterDepthCopyImg.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
		VkDescriptorImageInfo normalInfo{ texCache.nearestClampSampler, gNormal.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		auto updateImgBindings = [&](VkDescriptorSet dstSet) {
			VkWriteDescriptorSet writes[6]{};
			writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[0].dstSet = dstSet; writes[0].dstBinding = 4; writes[0].descriptorCount = 1;
			writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[0].pImageInfo = &shInfo;

			writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[1].dstSet = dstSet; writes[1].dstBinding = 7; writes[1].descriptorCount = 1;
			writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[1].pImageInfo = &depthInfo;

			writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[2].dstSet = dstSet; writes[2].dstBinding = 8; writes[2].descriptorCount = 1;
			writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[2].pImageInfo = &refrInfo;

			writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[3].dstSet = dstSet; writes[3].dstBinding = 9; writes[3].descriptorCount = 1;
			writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[3].pImageInfo = &reflInfo;

			writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[4].dstSet = dstSet; writes[4].dstBinding = 10; writes[4].descriptorCount = 1;
			writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[4].pImageInfo = &wDepthInfo;

			writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[5].dstSet = dstSet; writes[5].dstBinding = 14; writes[5].descriptorCount = 1;
			writes[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[5].pImageInfo = &normalInfo;

			ctx.fn.vkUpdateDescriptorSets(ctx.device, 6, writes, 0, nullptr);
		};
		updateImgBindings(sceneSets[i]);
		updateImgBindings(waterReflSets[i]);

		if (depthResolveSets[i] != VK_NULL_HANDLE) {
			VkDescriptorImageInfo preWaterInfo{ texCache.nearestClampSampler,
				(waterDepthCopyImg.view != VK_NULL_HANDLE) ? waterDepthCopyImg.view : gDepth.view,
				VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
			VkDescriptorImageInfo normInfo{ texCache.nearestClampSampler, gNormal.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
			VkDescriptorImageInfo resolvedInfo{ texCache.nearestClampSampler, gl4DepthCopyImg.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
			VkDescriptorImageInfo particleInfo{ texCache.linearClampSampler, particleLayerImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
			const VkDescriptorImageInfo sceneInfo{ texCache.nearestClampSampler, hdrA.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
			const VkDescriptorImageInfo albedoInfo{ texCache.nearestClampSampler, gAlbedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
			const VkDescriptorImageInfo mapDepthInfo{ texCache.nearestClampSampler, gl4MapDepthImg.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
			const VkDescriptorImageInfo behindInfo{ texCache.nearestClampSampler, rtxDiffPong.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
			const VkDescriptorImageInfo flashInfo{ texCache.linearClampSampler, groundFlashImg.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
			VkWriteDescriptorSet drWrites[10]{};
			drWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			drWrites[0].dstSet = depthResolveSets[i]; drWrites[0].dstBinding = 3; drWrites[0].descriptorCount = 1;
			drWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; drWrites[0].pImageInfo = &preWaterInfo;
			drWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			drWrites[1].dstSet = depthResolveSets[i]; drWrites[1].dstBinding = 4; drWrites[1].descriptorCount = 1;
			drWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; drWrites[1].pImageInfo = &depthInfo;
			drWrites[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			drWrites[2].dstSet = depthResolveSets[i]; drWrites[2].dstBinding = 5; drWrites[2].descriptorCount = 1;
			drWrites[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; drWrites[2].pImageInfo = &normInfo;
			drWrites[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			drWrites[3].dstSet = depthResolveSets[i]; drWrites[3].dstBinding = 8; drWrites[3].descriptorCount = 1;
			drWrites[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; drWrites[3].pImageInfo = &resolvedInfo;
			drWrites[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			drWrites[4].dstSet = depthResolveSets[i]; drWrites[4].dstBinding = 7; drWrites[4].descriptorCount = 1;
			drWrites[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; drWrites[4].pImageInfo = &particleInfo;
			drWrites[5] = drWrites[4];
			drWrites[5].dstBinding = 9; drWrites[5].pImageInfo = &sceneInfo;
			drWrites[6] = drWrites[4];
			drWrites[6].dstBinding = 10; drWrites[6].pImageInfo = &albedoInfo;
			drWrites[7] = drWrites[4];
			drWrites[7].dstBinding = 11; drWrites[7].pImageInfo = &mapDepthInfo;
			drWrites[8] = drWrites[4];
			drWrites[8].dstBinding = 12; drWrites[8].pImageInfo = &behindInfo;
			drWrites[9] = drWrites[4];
			drWrites[9].dstBinding = 13; drWrites[9].pImageInfo = &flashInfo;
			ctx.fn.vkUpdateDescriptorSets(ctx.device, 10, drWrites, 0, nullptr);
		}
	}

	curRenderExtent = renderExt;
	curDisplayExtent = displayExt;
	curNeedRtxTargets = needRtxTargets;
	curNeedTaauTargets = needTaauTargets;
	curNeedBloomTargets = needBloomTargets;
	curNeedFgTargets = needFgTargets;
	curNeedAuxGbufTargets = needAuxGbufTargets;
	targetsInitialized = true;
	hasPrevFrame = false;
	fgHasTwoRealFrames = false;
	fgNextIsGenerated = false;
	lastFrameWasGenerated = false;
	nextFrameIsGenerated = false;
	return true;
}

void CVkRenderer::RefreshSlotCachesIfReallocated()
{
	if (texCache.slotReallocGeneration == cachedSlotReallocGen)
		return;
	cachedSlotReallocGen = texCache.slotReallocGeneration;
	modelTexCache.clear();
	cached3doValid = false;
	if (!luaSquareTexGlIds.empty() && terrainSquareBuf.mapped != nullptr) {
		bool anyChanged = false;
		const size_t n = std::min(luaSquareTexGlIds.size(), squareTexSlots.size());
		for (size_t idx = 0; idx < n; ++idx) {
			const uint32_t glId = luaSquareTexGlIds[idx];
			if (glId != 0u) {
				const uint32_t liveSlot = texCache.MirrorGLTexture(ctx, glId, true, true, minimapTexSlot);
				if (liveSlot != squareTexSlots[idx]) {
					squareTexSlots[idx] = liveSlot;
					anyChanged = true;
				}
			}
		}
		if (anyChanged) {
			const size_t copyCount = std::min<size_t>(squareTexSlots.size(), 4096u);
			std::memcpy(terrainSquareBuf.mapped, squareTexSlots.data(), copyCount * sizeof(uint32_t));
		}
	}
}

// The textures of the map other than its diffuse squares. Lua can replace them with Spring.SetMapShadingTexture.
void CVkRenderer::SyncMapTextureSlots()
{
	// Mirror SMF shading/detail/splat/specular/normals/blend-normals/splat-normals textures
	const GLuint normId     = readMap->GetTexture(MAP_BASE_NORMALS_TEX);
	const GLuint detId      = readMap->GetTexture(MAP_BASE_DETAIL_TEX);
	const GLuint shdId      = readMap->GetTexture(MAP_BASE_SHADING_TEX);
	const GLuint spcId      = readMap->GetTexture(MAP_SSMF_SPECULAR_TEX);
	const GLuint splD       = readMap->GetTexture(MAP_SSMF_SPLAT_DISTRIB_TEX);
	const GLuint splT       = readMap->GetTexture(MAP_SSMF_SPLAT_DETAIL_TEX);
	const GLuint blendNrmId = readMap->GetTexture(MAP_SSMF_NORMALS_TEX);
	const GLuint skyRefId   = readMap->GetTexture(MAP_SSMF_SKY_REFLECTION_TEX);
	const GLuint lightEmId  = readMap->GetTexture(MAP_SSMF_LIGHT_EMISSION_TEX);

	normalsTexSlot       = texCache.MirrorGLTexture(ctx, normId,     true,  false, VkTextureCache::FALLBACK_NORMAL);
	detailTexSlot        = texCache.MirrorGLTexture(ctx, detId,      false, true,  VkTextureCache::FALLBACK_GREY);
	shadingTexSlot       = texCache.MirrorGLTexture(ctx, shdId,      true,  false, VkTextureCache::FALLBACK_WHITE);
	specularTexSlot      = texCache.MirrorGLTexture(ctx, spcId,      true,  false, VkTextureCache::FALLBACK_BLACK);
	splatDistrTexSlot    = texCache.MirrorGLTexture(ctx, splD,       true,  false, VkTextureCache::FALLBACK_BLACK);
	splatDetailTexSlot   = texCache.MirrorGLTexture(ctx, splT,       false, true,  VkTextureCache::FALLBACK_GREY);
	blendNormalsTexSlot  = texCache.MirrorGLTexture(ctx, blendNrmId, true,  true,  VkTextureCache::FALLBACK_NORMAL);
	skyReflectModTexSlot = texCache.MirrorGLTexture(ctx, skyRefId,   true,  true,  VkTextureCache::FALLBACK_BLACK);
	lightEmissionTexSlot = texCache.MirrorGLTexture(ctx, lightEmId,  true,  true,  VkTextureCache::FALLBACK_BLACK);

	bool anySplatNorm = false;
	for (uint32_t k = 0; k < 4u; ++k) {
		const GLuint snId = readMap->GetTexture(MAP_SSMF_SPLAT_NORMAL_TEX, k);
		splatNormalTexSlots[k] = texCache.MirrorGLTexture(ctx, snId, false, true, VkTextureCache::FALLBACK_NORMAL);
		if (snId != 0 && splatNormalTexSlots[k] >= VkTextureCache::FIRST_DYNAMIC_SLOT)
			anySplatNorm = true;
	}

	hasNormalsTexture       = (normId != 0 && normalsTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT);
	hasSpecularTexture      = (spcId  != 0 && specularTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT);
	hasBlendNormalsTexture  = (blendNrmId != 0 && blendNormalsTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT);
	hasSkyReflectModTexture = (skyRefId != 0 && skyReflectModTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT);
	hasLightEmissionTexture = (lightEmId != 0 && lightEmissionTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT);
	hasSplatNormalTextures  = (splD != 0 && splatDistrTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT && anySplatNorm);
	splatNormalDiffuseAlpha = (mapRendering != nullptr && mapRendering->splatDetailNormalDiffuseAlpha);
	hasSplatTextures        = (splD != 0 && splT != 0
		&& splatDistrTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT
		&& splatDetailTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT);
	mapTextureSlotsDirty = false;
}

void CVkRenderer::SyncMapResources()
{
	if (readMap == nullptr)
		return;
	RefreshSlotCachesIfReallocated();

	if (cachedReadMapPtr != readMap || syncedNeuralTexMode != neuralTexModeConfig) {
		const bool mapChanged = (cachedReadMapPtr != readMap);
		if (mapChanged) {
			if (cachedReadMapPtr != nullptr)
				OnMapChanged();
			cachedReadMapPtr = readMap;

			// Upload exact R32F heightmap into bindless texture cache
			const float* hm = readMap->GetCornerHeightMapUnsynced();
			const int hmW = mapDims.mapxp1;
			const int hmH = mapDims.mapyp1;
			if (hm != nullptr && hmW > 1 && hmH > 1) {
				heightTexSlot = texCache.UploadRawTexture(
					ctx, hm,
					static_cast<uint32_t>(hmW), static_cast<uint32_t>(hmH),
					sizeof(float), VK_FORMAT_R32_SFLOAT,
					true, false, UINT32_MAX
				);
				UpdateTerrainPatches(0, 0, mapDims.mapx, mapDims.mapy);
				// Defer Terrain RT BLAS construction until an RTX pass is actually enabled
				if (rt.supported) {
					terrainBlasDirty = true;
					terrainBlasBuilt = false;
				}
			}
		}

		const NeuralTexMode ntcMode = static_cast<NeuralTexMode>(std::clamp(neuralTexModeConfig, 0, 3));
		const NeuralTexMode prevNtcMode = static_cast<NeuralTexMode>(std::clamp(syncedNeuralTexMode, 0, 3));
		const bool useNtcCompression = (ntcMode == NeuralTexMode::Balanced || ntcMode == NeuralTexMode::HighCompression);
		const bool prevUseNtcCompression = (prevNtcMode == NeuralTexMode::Balanced || prevNtcMode == NeuralTexMode::HighCompression);
		// Switching between Off (0) and Enhanced (3) keeps the same BC1 map squares; skip re-uploading!
		if (!mapChanged && !useNtcCompression && !prevUseNtcCompression && !squareTexSlots.empty()) {
			syncedNeuralTexMode = neuralTexModeConfig;
			return;
		}

		// Mirror or Neural-Compress map diffuse big squares!
		minimapTexSlot = texCache.MirrorGLTexture(ctx, readMap->GetMiniMapTexture(), true, true, VkTextureCache::FALLBACK_GREY);

		const CSMFReadMap* smf = dynamic_cast<const CSMFReadMap*>(readMap);
		CBaseGroundDrawer* gd = readMap->GetGroundDrawer();
		CBaseGroundTextures* gt = (gd != nullptr) ? gd->GetGroundTextures() : nullptr;

		// Release only slots owned directly by UploadBC1Mips (never release MirrorGLTexture slots owned by live GL textures).
		for (uint32_t oldSlot : ownedBc1SquareSlots) {
			if (oldSlot != UINT32_MAX && oldSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) {
				texCache.ReleaseSlot(ctx, oldSlot);
			}
		}
		ownedBc1SquareSlots.clear();
		squareTexSlots.clear();
		if (smf != nullptr && gt != nullptr && smf->numBigTexX > 0 && smf->numBigTexY > 0) {
			numBigTexX = static_cast<uint32_t>(smf->numBigTexX);
			numBigTexY = static_cast<uint32_t>(smf->numBigTexY);
			const uint32_t totalSq = numBigTexX * numBigTexY;
			squareTexSlots.resize(totalSq, minimapTexSlot);
			ownedBc1SquareSlots.assign(totalSq, UINT32_MAX);
			luaSquareTexGlIds.assign(totalSq, 0u);
			const CSMFGroundTextures* smfGt = dynamic_cast<const CSMFGroundTextures*>(gt);
			const bool directBC1 = (!useNtcCompression && smfGt != nullptr && smfGt->CanExtractBC1() && smf->bigTexSize == 1024);
			if (directBC1) {
				uint32_t bc1Sizes[4]{};
				uint32_t bc1Offs[4]{};
				uint32_t bytesPerSq = 0u;
				for (int m = 0; m < 4; ++m) {
					const uint32_t dim = static_cast<uint32_t>(smf->bigTexSize >> m);
					bc1Offs[m] = bytesPerSq;
					bc1Sizes[m] = (dim * dim) / 2u;
					bytesPerSq += bc1Sizes[m];
				}
				std::vector<uint8_t> hasLuaSq(totalSq, 0u);
				for (uint32_t idx = 0; idx < totalSq; ++idx) {
					const int sx = static_cast<int>(idx % numBigTexX);
					const int sy = static_cast<int>(idx / numBigTexX);
					if (smfGt->HasSquareLuaTexture(sx, sy))
						hasLuaSq[idx] = 1u;
				}
				std::vector<uint8_t> allBc1(static_cast<size_t>(totalSq) * bytesPerSq);
				auto extractSq = [&](int idx) {
					if (hasLuaSq[static_cast<size_t>(idx)] != 0u)
						return;
					const int sx = idx % static_cast<int>(numBigTexX);
					const int sy = idx / static_cast<int>(numBigTexX);
					uint8_t* sqBase = allBc1.data() + static_cast<size_t>(idx) * bytesPerSq;
					for (int m = 0; m < 4; ++m)
						smfGt->ExtractSquareTilesBC1(sx, sy, m, sqBase + bc1Offs[m]);
				};
				if (totalSq >= 4u && ThreadPool::HasThreads() && !ThreadPool::IsInMultiThreadedSection()) {
					for_mt(0, static_cast<int>(totalSq), extractSq);
				} else {
					for (int idx = 0; idx < static_cast<int>(totalSq); ++idx)
						extractSq(idx);
				}
				for (uint32_t idx = 0; idx < totalSq; ++idx) {
					if (hasLuaSq[idx] != 0u) {
						const int sx = static_cast<int>(idx % numBigTexX);
						const int sy = static_cast<int>(idx / numBigTexX);
						const unsigned int glId = gt->GetSquareTextureID(sx, sy);
						luaSquareTexGlIds[idx] = glId;
						squareTexSlots[idx] = (glId != 0u)
							? texCache.MirrorGLTexture(ctx, glId, true, true, minimapTexSlot)
							: minimapTexSlot;
						continue;
					}
					const uint8_t* sqBase = allBc1.data() + static_cast<size_t>(idx) * bytesPerSq;
					const void* bc1Ptrs[4] = {
						sqBase + bc1Offs[0], sqBase + bc1Offs[1],
						sqBase + bc1Offs[2], sqBase + bc1Offs[3]
					};
					const uint32_t bc1Slot = texCache.UploadBC1Mips(
						ctx, bc1Ptrs, bc1Sizes, 4u,
						static_cast<uint32_t>(smf->bigTexSize), static_cast<uint32_t>(smf->bigTexSize),
						true, UINT32_MAX, true
					);
					squareTexSlots[idx] = bc1Slot;
					if (bc1Slot >= VkTextureCache::FIRST_DYNAMIC_SLOT)
						ownedBc1SquareSlots[idx] = bc1Slot;
				}
			} else {
				for (uint32_t y = 0; y < numBigTexY; ++y) {
					for (uint32_t x = 0; x < numBigTexX; ++x) {
						const unsigned int glId = gt->GetSquareTextureID(static_cast<int>(x), static_cast<int>(y));
						if (glId != 0) {
							luaSquareTexGlIds[y * numBigTexX + x] = glId;
							if (useNtcCompression) {
								const uint32_t ntcId = neuralTex.EncodeGLTexture(ctx, texCache, glId, ntcMode, true, false);
								if (ntcId != 0) {
									squareTexSlots[y * numBigTexX + x] = 0x80000000u | (ntcId - 1u);
									continue;
								}
							}
							squareTexSlots[y * numBigTexX + x] = texCache.MirrorGLTexture(ctx, glId, true, true, minimapTexSlot);
						}
					}
				}
			}
			if (directBC1 && texCache.HasPendingUploads())
				texCache.FlushPendingUploadsNow(ctx);
			const size_t copyCount = std::min<size_t>(squareTexSlots.size(), 4096u);
			std::memcpy(terrainSquareBuf.mapped, squareTexSlots.data(), copyCount * sizeof(uint32_t));
		} else {
			numBigTexX = 1;
			numBigTexY = 1;
			squareTexSlots.push_back(minimapTexSlot);
			std::memcpy(terrainSquareBuf.mapped, squareTexSlots.data(), sizeof(uint32_t));
		}

		if (useNtcCompression)
			neuralTex.LogSummary();

		syncedNeuralTexMode = neuralTexModeConfig;

		if (!mapChanged)
			return;

		SyncMapTextureSlots();
		SyncMapNormalsAndShading();
		shadingTexDirty = false;

		// Upload SMF grass density byte map once per map load for Path Tracing grass micro-shadows
		grassDensityTexSlot = VkTextureCache::FALLBACK_BLACK;
	nuclearAfterglows.clear();
		{
			MapBitmapInfo bmInfo{};
			unsigned char* grassData = readMap->GetInfoMap("grass", &bmInfo);
			if (grassData != nullptr && bmInfo.width > 0 && bmInfo.height > 0) {
				const uint32_t slot = texCache.UploadRawTexture(
					ctx, grassData,
					static_cast<uint32_t>(bmInfo.width), static_cast<uint32_t>(bmInfo.height),
					1u, VK_FORMAT_R8_UNORM,
					true, false, UINT32_MAX
				);
				if (slot >= VkTextureCache::FIRST_DYNAMIC_SLOT)
					grassDensityTexSlot = slot;
			}
			if (grassData != nullptr)
				readMap->FreeInfoMap("grass", grassData);
		}

		// Only load the 35 water/caustic textures + coastmap when the map actually has visible water (loaded lazily if terraforming exposes water)
		waterTexturesLoaded = false;
		waterCausticSlots.clear();
		if (readMap->HasVisibleWater()) {
			SyncWaterTextures();
		}

		LOG("[Vulkan] Map synced: %ux%u heightmap, %ux%u diffuse squares, blendNorm=%d, splatNorm=%d(diffA=%d), splat=%d, spec=%d, grass=%d, waterCaustics=%zu",
			mapDims.mapxp1, mapDims.mapyp1, numBigTexX, numBigTexY,
			static_cast<int>(hasBlendNormalsTexture),
			static_cast<int>(hasSplatNormalTextures),
			static_cast<int>(splatNormalDiffuseAlpha),
			static_cast<int>(hasSplatTextures),
			static_cast<int>(hasSpecularTexture),
			static_cast<int>(grassDensityTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT),
			waterCausticSlots.size());
	}

	if (mapTextureSlotsDirty)
		SyncMapTextureSlots();

	// Refresh Vulkan heightmap incrementally (zero-stall async ring upload) when explosions/terraforming create craters
	if (heightMapDirty && heightTexSlot != UINT32_MAX) {
		const float* hm = readMap->GetCornerHeightMapUnsynced();
		const int hmW = mapDims.mapxp1;
		const int hmH = mapDims.mapyp1;
		const bool canInPlace = (heightTexSlot < texCache.slots.size()
			&& texCache.slots[heightTexSlot].inUse
			&& texCache.slots[heightTexSlot].image.format == VK_FORMAT_R32_SFLOAT
			&& texCache.slots[heightTexSlot].image.extent.width == static_cast<uint32_t>(hmW)
			&& texCache.slots[heightTexSlot].image.extent.height == static_cast<uint32_t>(hmH));
		if (hm != nullptr && hmW > 1 && hmH > 1) {
			if (canInPlace && hasDirtyHmRect) {
				const uint32_t rx = static_cast<uint32_t>(std::clamp(dirtyHmX1, 0, hmW - 1));
				const uint32_t rz = static_cast<uint32_t>(std::clamp(dirtyHmZ1, 0, hmH - 1));
				const uint32_t rx2 = static_cast<uint32_t>(std::clamp(dirtyHmX2, static_cast<int>(rx), hmW - 1));
				const uint32_t rz2 = static_cast<uint32_t>(std::clamp(dirtyHmZ2, static_cast<int>(rz), hmH - 1));
				const uint32_t rw = rx2 - rx + 1u;
				const uint32_t rh = rz2 - rz + 1u;
				scratchHmPatch.resize(static_cast<size_t>(rw) * static_cast<size_t>(rh));
				for (uint32_t row = 0; row < rh; ++row) {
					std::memcpy(
						scratchHmPatch.data() + static_cast<size_t>(row) * rw,
						hm + static_cast<size_t>(rz + row) * static_cast<size_t>(hmW) + rx,
						static_cast<size_t>(rw) * sizeof(float)
					);
				}
				if (!texCache.QueueSubImageUpload(ctx, heightTexSlot, rx, rz, rw, rh, 0u, scratchHmPatch.data(), sizeof(float)))
					texCache.UploadSubImage2D(ctx, heightTexSlot, rx, rz, rw, rh, 0u, scratchHmPatch.data(), sizeof(float));
			} else if (canInPlace) {
				if (!texCache.QueueSubImageUpload(ctx, heightTexSlot, 0u, 0u, static_cast<uint32_t>(hmW), static_cast<uint32_t>(hmH), 0u, hm, sizeof(float)))
					texCache.UploadSubImage2D(ctx, heightTexSlot, 0u, 0u, static_cast<uint32_t>(hmW), static_cast<uint32_t>(hmH), 0u, hm, sizeof(float));
			} else {
				texCache.UploadRawTexture(
					ctx, hm,
					static_cast<uint32_t>(hmW), static_cast<uint32_t>(hmH),
					sizeof(float), VK_FORMAT_R32_SFLOAT,
					true, false, heightTexSlot
				);
			}
		}
		if (hasDirtyHmRect)
			UpdateTerrainPatches(dirtyHmX1, dirtyHmZ1, dirtyHmX2, dirtyHmZ2);
		else
			UpdateTerrainPatches(0, 0, mapDims.mapx, mapDims.mapy);
		const bool doPartialNorm = hasDirtyHmRect && !shadingTexDirty;
		const int px1 = dirtyHmX1, pz1 = dirtyHmZ1, px2 = dirtyHmX2, pz2 = dirtyHmZ2;
		heightMapDirty = false;
		hasDirtyHmRect = false;
		SyncMapNormalsAndShading(doPartialNorm, px1, pz1, px2, pz2);
		shadingTexDirty = false;
	} else if (shadingTexDirty && cachedReadMapPtr != nullptr) {
		SyncMapNormalsAndShading(false);
		shadingTexDirty = false;
	}
	if (!waterTexturesLoaded && readMap->HasVisibleWater()) {
		SyncWaterTextures();
		waterCoastDirty = false;
		lastWaterCoastFrame = frameCounter;
	} else if (waterCoastDirty && readMap->HasVisibleWater()
	 && (waterCoastSlot == UINT32_MAX || frameCounter >= lastWaterCoastFrame + 15u)) {
		SyncWaterCoastmap();
		waterCoastDirty = false;
		lastWaterCoastFrame = frameCounter;
	}
	const bool anyRtxActive = (rtxPathTracingConfig > 0 || rtxShadowsConfig || rtxGiConfig) && rt.supported;
	if (!terrainBlasBuilt && terrainBlasDirty && anyRtxActive
	 && (lastTerrainBlasFrame == 0u || frameCounter >= lastTerrainBlasFrame + 120u || frameCounter < lastTerrainBlasFrame)) {
		const float* hm = readMap->GetCornerHeightMapUnsynced();
		const int hmW = mapDims.mapxp1;
		const int hmH = mapDims.mapyp1;
		if (hm != nullptr && hmW > 1 && hmH > 1) {
			if (rt.BuildTerrainBlas(ctx, hm, hmW, hmH, static_cast<float>(SQUARE_SIZE))) {
				terrainBlasBuilt = true;
				terrainBlasDirty = false;
				hasDirtyBlasRect = false;
				lastTerrainBlasFrame = frameCounter;
			} else {
				hasDirtyBlasRect = false;
				lastTerrainBlasFrame = frameCounter;
			}
		}
	}

	// Lazily mirror map's real $reflection skybox+terrain cubemap (skipped in Pure Zero-GL mode)

	// Lazily mirror projectile particle texture atlas (supports both GL_TEXTURE_2D and GL_TEXTURE_2D_ARRAY).
	// In Zero-GL mode re-query live shim layer slots so /reloadtextures resizing an existing GL ID updates immediately.
	if (projectileDrawer != nullptr && projectileDrawer->textureAtlas != nullptr) {
		const GLuint atlasGl = projectileDrawer->textureAtlas->GetTexID();
		if (atlasGl != 0) {
			if (VkGLShim::IsActive()) {
				std::vector<uint32_t> liveSlots;
				if (VkGLShim::GetLayerBindlessSlots(atlasGl, liveSlots) && !liveSlots.empty()) {
					if (atlasGl != cachedParticleAtlasGlId || liveSlots != particleAtlasSlots) {
						particleAtlasSlots = std::move(liveSlots);
						cachedParticleAtlasGlId = atlasGl;
						particleAtlasReady = true;
						LOG("[Vulkan] Synced projectile particle atlas: %zu page(s) (glId=%u)",
							particleAtlasSlots.size(), atlasGl);
					}
				}
			} else if (atlasGl != cachedParticleAtlasGlId) {
				const GLenum target = projectileDrawer->textureAtlas->GetTexTarget();
				const uint32_t pages = std::max<uint32_t>(1u, projectileDrawer->textureAtlas->GetNumPages());
				if (texCache.MirrorGLTextureArrayPages(ctx, atlasGl, target, pages, true, true, particleAtlasSlots)) {
					cachedParticleAtlasGlId = atlasGl;
					particleAtlasReady = !particleAtlasSlots.empty();
					LOG("[Vulkan] Mirrored projectile particle atlas: %zu page(s) (glId=%u)",
						particleAtlasSlots.size(), atlasGl);
				}
			}
		}
	}
	if (projectileDrawer != nullptr && projectileDrawer->groundFXAtlas != nullptr) {
		const GLuint gfxGl = projectileDrawer->groundFXAtlas->GetTexID();
		if (gfxGl != 0) {
			if (VkGLShim::IsActive()) {
				std::vector<uint32_t> liveSlots;
				if (VkGLShim::GetLayerBindlessSlots(gfxGl, liveSlots) && !liveSlots.empty()) {
					if (gfxGl != cachedGroundFxAtlasGlId || liveSlots != groundFxAtlasSlots) {
						groundFxAtlasSlots = std::move(liveSlots);
						cachedGroundFxAtlasGlId = gfxGl;
						LOG("[Vulkan] Synced groundFX atlas: %zu page(s) (glId=%u)",
							groundFxAtlasSlots.size(), gfxGl);
					}
				}
			} else if (gfxGl != cachedGroundFxAtlasGlId) {
				const GLenum target = projectileDrawer->groundFXAtlas->GetTexTarget();
				const uint32_t pages = std::max<uint32_t>(1u, projectileDrawer->groundFXAtlas->GetNumPages());
				if (texCache.MirrorGLTextureArrayPages(ctx, gfxGl, target, pages, true, true, groundFxAtlasSlots)) {
					cachedGroundFxAtlasGlId = gfxGl;
					LOG("[Vulkan] Mirrored groundFX atlas: %zu page(s) (glId=%u)",
						groundFxAtlasSlots.size(), gfxGl);
				}
			}
		}
	}
}

static uint16_t FloatToHalfBits(float v)
{
	uint32_t f = 0;
	std::memcpy(&f, &v, sizeof(f));
	const uint32_t sign = (f >> 16u) & 0x8000u;
	const uint32_t expBits = (f >> 23u) & 0xFFu;
	const uint32_t mant = f & 0x007FFFFFu;
	if (expBits == 255u) {
		return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? (0x0200u | (mant >> 13u)) : 0u));
	}
	const int32_t exp = static_cast<int32_t>(expBits) - 127 + 15;
	if (exp >= 31) {
		return static_cast<uint16_t>(sign | 0x7C00u);
	}
	if (exp <= 0) {
		if (exp < -10) return static_cast<uint16_t>(sign);
		const uint32_t sub = (mant | 0x00800000u) >> static_cast<uint32_t>(13 - exp);
		return static_cast<uint16_t>(sign | ((sub + 1u) >> 1u));
	}
	return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exp) << 10u) + ((mant + 0x00001000u) >> 13u)));
}

void CVkRenderer::SyncMapNormalsAndShading(bool partialRect, int x1, int z1, int x2, int z2)
{
	if (readMap == nullptr)
		return;
	const float* hm = readMap->GetCornerHeightMapUnsynced();
	const int w = mapDims.mapxp1;
	const int h = mapDims.mapyp1;
	if (hm == nullptr || w < 2 || h < 2)
		return;

	const auto& sky = ISky::GetSky();
	const float inv2Sq = 1.0f / (2.0f * static_cast<float>(SQUARE_SIZE));
	const float3 sunDir = (sky != nullptr && sky->GetLight() != nullptr)
		? float3(sky->GetLight()->GetLightDir().x, sky->GetLight()->GetLightDir().y, sky->GetLight()->GetLightDir().z)
		: float3(0.0f, 1.0f, 0.0f);
	const float3 ambCol = (sunLighting != nullptr) ? sunLighting->groundAmbientColor : float3(0.4f, 0.4f, 0.4f);
	const float3 difCol = (sunLighting != nullptr) ? sunLighting->groundDiffuseColor : float3(0.8f, 0.8f, 0.8f);

	const GLuint normGl = readMap->GetTexture(MAP_BASE_NORMALS_TEX);
	const uint32_t normGlSlot = (normGl != 0) ? VkGLShim::GetBindlessSlot(normGl, UINT32_MAX) : UINT32_MAX;
	auto isSlotReady = [&](uint32_t slot, VkFormat fmt) -> bool {
		return slot >= VkTextureCache::FIRST_DYNAMIC_SLOT && slot < texCache.slots.size()
			&& texCache.slots[slot].inUse
			&& texCache.slots[slot].image.format == fmt
			&& texCache.slots[slot].image.extent.width == static_cast<uint32_t>(w)
			&& texCache.slots[slot].image.extent.height == static_cast<uint32_t>(h);
	};

	const uint32_t normInPlaceSlot = isSlotReady(normGlSlot, VK_FORMAT_R16G16B16A16_SFLOAT)
		? normGlSlot
		: (isSlotReady(normalsTexSlot, VK_FORMAT_R16G16B16A16_SFLOAT) ? normalsTexSlot : UINT32_MAX);
	const GLuint shdGl = readMap->GetTexture(MAP_BASE_SHADING_TEX);
	const uint32_t shdGlSlot = (shdGl != 0) ? VkGLShim::GetBindlessSlot(shdGl, UINT32_MAX) : UINT32_MAX;
	const uint32_t shdInPlaceSlot = isSlotReady(shdGlSlot, VK_FORMAT_R8G8B8A8_UNORM) ? shdGlSlot : UINT32_MAX;

	const bool usePartial = partialRect && (normInPlaceSlot != UINT32_MAX);
	const int rx0 = usePartial ? std::clamp(x1 - 1, 0, w - 1) : 0;
	const int rz0 = usePartial ? std::clamp(z1 - 1, 0, h - 1) : 0;
	const int rx1 = usePartial ? std::clamp(x2 + 1, rx0, w - 1) : (w - 1);
	const int rz1 = usePartial ? std::clamp(z2 + 1, rz0, h - 1) : (h - 1);
	const uint32_t rw = static_cast<uint32_t>(rx1 - rx0 + 1);
	const uint32_t rh = static_cast<uint32_t>(rz1 - rz0 + 1);

	const size_t totalPx = static_cast<size_t>(rw) * static_cast<size_t>(rh);
	scratchNormHalf.resize(totalPx * 4u);
	const bool needShad = (shdInPlaceSlot != UINT32_MAX);
	if (needShad)
		scratchShadRgba.resize(totalPx * 4u);

	constexpr float SMF_INTENSITY_MULT = 210.0f / 255.0f;
	const float waterLevel = CGround::GetWaterPlaneLevel();

	auto computeRow = [&](int localZ) {
		const int z = rz0 + localZ;
		const int zm = std::max(0, z - 1);
		const int zp = std::min(h - 1, z + 1);
		const float invZ = (z > 0 && z < h - 1) ? inv2Sq : (inv2Sq * 2.0f);
		const float* rowC = hm + static_cast<size_t>(z) * static_cast<size_t>(w);
		const float* rowM = hm + static_cast<size_t>(zm) * static_cast<size_t>(w);
		const float* rowP = hm + static_cast<size_t>(zp) * static_cast<size_t>(w);
		uint16_t* dstNorm = scratchNormHalf.data() + static_cast<size_t>(localZ) * static_cast<size_t>(rw) * 4u;
		uint8_t* dstShad = needShad ? (scratchShadRgba.data() + static_cast<size_t>(localZ) * static_cast<size_t>(rw) * 4u) : nullptr;
		for (uint32_t localX = 0; localX < rw; ++localX) {
			const int x = rx0 + static_cast<int>(localX);
			const int xm = std::max(0, x - 1);
			const int xp = std::min(w - 1, x + 1);
			// Sum of the eight adjacent triangles' normals, as in SMFShadingTextureFragProg.glsl
			const float dhdx = ((rowM[xp] - rowM[xm]) + 2.0f * (rowC[xp] - rowC[xm]) + (rowP[xp] - rowP[xm]))
				* 0.25f * ((x > 0 && x < w - 1) ? inv2Sq : (inv2Sq * 2.0f));
			const float dhdz = ((rowP[xm] - rowM[xm]) + 2.0f * (rowP[x] - rowM[x]) + (rowP[xp] - rowM[xp])) * 0.25f * invZ;
			const float invLen = 1.0f / std::max(1e-6f, std::sqrt(dhdx * dhdx + 1.0f + dhdz * dhdz));
			const float nx = -dhdx * invLen;
			const float ny = invLen;
			const float nz = -dhdz * invLen;

			const size_t o = static_cast<size_t>(localX) * 4u;
			const uint16_t hx = FloatToHalfBits(nx);
			const uint16_t hz = FloatToHalfBits(nz);
			dstNorm[o + 0u] = hx;
			dstNorm[o + 1u] = hz;
			dstNorm[o + 2u] = hz;
			dstNorm[o + 3u] = hz;

			if (dstShad != nullptr) {
				const float ndl = std::max(0.0f, nx * sunDir.x + ny * sunDir.y + nz * sunDir.z);
				float3 shade{
					std::min((ambCol.x + difCol.x * ndl) * SMF_INTENSITY_MULT, 1.0f),
					std::min((ambCol.y + difCol.y * ndl) * SMF_INTENSITY_MULT, 1.0f),
					std::min((ambCol.z + difCol.z * ndl) * SMF_INTENSITY_MULT, 1.0f)
				};
				float alpha = 1.0f;

				const float relH = waterLevel - rowC[x];
				if (relH > 0.0f) {
					const float shallow = std::min(relH * 0.1f, 1.0f);
					const float light = std::min((ndl + 0.2f) * 2.0f, 1.0f) * shallow;
					const float absorbH = std::min(relH, 1024.0f);
					for (int c = 0; c < 3; ++c) {
						const float waterCol = std::clamp(waterRendering->baseColor[c] - waterRendering->absorb[c] * absorbH, waterRendering->minColor[c], 1.0f);
						shade[c] = waterCol * light + shade[c] * (1.0f - shallow);
					}
					alpha = (255.0f - 10.0f * relH) / 255.0f;
				}

				for (int c = 0; c < 3; ++c)
					dstShad[o + c] = static_cast<uint8_t>(std::clamp(shade[c], 0.0f, 1.0f) * 255.0f + 0.5f);
				dstShad[o + 3u] = static_cast<uint8_t>(std::clamp(alpha, 0.0f, 1.0f) * 255.0f + 0.5f);
			}
		}
	};

	if (rh >= 64u && totalPx >= 65536u && ThreadPool::HasThreads() && !ThreadPool::IsInMultiThreadedSection()) {
		for_mt(0, static_cast<int>(rh), computeRow);
	} else {
		for (int lz = 0; lz < static_cast<int>(rh); ++lz)
			computeRow(lz);
	}

	auto uploadSubInPlace = [&](uint32_t slot, uint32_t ux, uint32_t uz, uint32_t uw, uint32_t uh, const void* data, uint32_t bpp) {
		if (!texCache.QueueSubImageUpload(ctx, slot, ux, uz, uw, uh, 0u, data, bpp))
			texCache.UploadSubImage2D(ctx, slot, ux, uz, uw, uh, 0u, data, bpp);
		if (slot < texCache.slots.size() && texCache.slots[slot].image.mipLevels > 1u)
			texCache.QueueMipGen(slot);
	};

	if (normInPlaceSlot != UINT32_MAX) {
		uploadSubInPlace(normInPlaceSlot, static_cast<uint32_t>(rx0), static_cast<uint32_t>(rz0), rw, rh, scratchNormHalf.data(), 8u);
		normalsTexSlot = normInPlaceSlot;
		hasNormalsTexture = true;
	} else {
		const uint32_t targetNormSlot = (normGlSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT && normGlSlot != UINT32_MAX) ? normGlSlot
			: ((normalsTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT && normalsTexSlot != UINT32_MAX) ? normalsTexSlot : UINT32_MAX);
		const uint32_t upNormSlot = texCache.UploadRawTexture(
			ctx, scratchNormHalf.data(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
			8u, VK_FORMAT_R16G16B16A16_SFLOAT, true, false, targetNormSlot);
		if (upNormSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) {
			normalsTexSlot = upNormSlot;
			hasNormalsTexture = true;
		}
	}

	if (shdInPlaceSlot != UINT32_MAX) {
		uploadSubInPlace(shdInPlaceSlot, static_cast<uint32_t>(rx0), static_cast<uint32_t>(rz0), rw, rh, scratchShadRgba.data(), 4u);
		shadingTexSlot = shdInPlaceSlot;
	}
}

void CVkRenderer::SyncInfoTextures()
{
	if (infoTextureHandler == nullptr || losHandler == nullptr || readMap == nullptr || gu == nullptr || gs == nullptr)
		return;

	const CBaseGroundDrawer* gd = readMap->GetGroundDrawer();
	const int allyTeam = std::clamp(gu->myAllyTeam, 0, MAX_TEAMS - 1);
	const bool globalLos = losHandler->GetGlobalLOS(allyTeam);
	const bool fullView = gu->spectatingFullView || globalLos;

	const bool changed = (gs->frameNum != lastInfoSimFrame)
		|| (allyTeam != lastInfoAllyTeam)
		|| (fullView != lastInfoFullView);
	if (!changed)
		return;

	lastInfoSimFrame = gs->frameNum;
	lastInfoAllyTeam = allyTeam;
	lastInfoFullView = fullView;

	const int jamTeam = modInfo.separateJammers ? allyTeam : 0;

	auto uploadInPlace = [&](uint32_t slot, uint32_t imgW, uint32_t imgH, const void* data, uint32_t bpp) {
		if (!texCache.QueueSubImageUpload(ctx, slot, 0u, 0u, imgW, imgH, 0u, data, bpp))
			texCache.UploadSubImage2D(ctx, slot, 0u, 0u, imgW, imgH, 0u, data, bpp);
		if (slot < texCache.slots.size() && texCache.slots[slot].image.mipLevels > 1u)
			texCache.QueueMipGen(slot);
	};

	auto uploadSingleChannel = [&](const char* name, const ILosType& lt, bool forceFull) {
		CInfoTexture* it = infoTextureHandler->GetInfoTexture(name);
		if (it == nullptr || lt.size.x <= 0 || lt.size.y <= 0)
			return;
		const GLuint texId = it->GetTexture();
		if (texId == 0)
			return;
		const uint32_t glSlot = VkGLShim::GetBindlessSlot(texId, UINT32_MAX);
		if (glSlot < VkTextureCache::FIRST_DYNAMIC_SLOT || glSlot >= texCache.slots.size() || !texCache.slots[glSlot].inUse)
			return;
		const auto& img = texCache.slots[glSlot].image;
		if (img.format != VK_FORMAT_R8_UNORM
		 || img.extent.width != static_cast<uint32_t>(lt.size.x)
		 || img.extent.height != static_cast<uint32_t>(lt.size.y))
			return;
		const size_t total = static_cast<size_t>(lt.size.x) * static_cast<size_t>(lt.size.y);
		scratchInfoU8.resize(total);
		uint8_t* dst = scratchInfoU8.data();
		if (forceFull) {
			std::memset(dst, 255, total);
		} else if (allyTeam >= 0 && static_cast<size_t>(allyTeam) < lt.losMaps.size()) {
			const auto& vec = lt.losMaps[allyTeam].GetLosMap();
			const size_t n = std::min(total, vec.size());
			const uint16_t* src = vec.data();
			for (size_t i = 0; i < n; ++i)
				dst[i] = (src[i] != 0u) ? 255u : 0u;
			if (n < total)
				std::memset(dst + n, 0, total - n);
		} else {
			std::memset(dst, 0, total);
		}
		uploadInPlace(glSlot, static_cast<uint32_t>(lt.size.x), static_cast<uint32_t>(lt.size.y), dst, 1u);
	};

	uploadSingleChannel("los", losHandler->los, fullView);
	uploadSingleChannel("airlos", losHandler->airLos, fullView);

	// "$info:radar": R8G8_UNORM = { inRadar, inLos && inJammer }
	if (CInfoTexture* rit = infoTextureHandler->GetInfoTexture("radar")) {
		const GLuint rTex = rit->GetTexture();
		const uint32_t rSlot = (rTex != 0) ? VkGLShim::GetBindlessSlot(rTex, UINT32_MAX) : UINT32_MAX;
		const int rw = losHandler->radar.size.x;
		const int rh = losHandler->radar.size.y;
		if (rSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT && rSlot < texCache.slots.size()
		 && texCache.slots[rSlot].inUse
		 && texCache.slots[rSlot].image.format == VK_FORMAT_R8G8_UNORM
		 && texCache.slots[rSlot].image.extent.width == static_cast<uint32_t>(rw)
		 && texCache.slots[rSlot].image.extent.height == static_cast<uint32_t>(rh)
		 && rw > 0 && rh > 0) {
			const size_t total = static_cast<size_t>(rw) * static_cast<size_t>(rh);
			scratchInfoU8.resize(total * 2u);
			uint8_t* rg = scratchInfoU8.data();
			if (globalLos) {
				for (size_t i = 0; i < total; ++i) {
					rg[i * 2u + 0u] = 255u;
					rg[i * 2u + 1u] = 0u;
				}
			} else {
				const auto* radVec = (allyTeam >= 0 && static_cast<size_t>(allyTeam) < losHandler->radar.losMaps.size())
					? &losHandler->radar.losMaps[allyTeam].GetLosMap() : nullptr;
				const auto* jamVec = (jamTeam >= 0 && static_cast<size_t>(jamTeam) < losHandler->jammer.losMaps.size())
					? &losHandler->jammer.losMaps[jamTeam].GetLosMap() : nullptr;
				const auto* losVec = (!fullView && allyTeam >= 0 && static_cast<size_t>(allyTeam) < losHandler->los.losMaps.size())
					? &losHandler->los.losMaps[allyTeam].GetLosMap() : nullptr;
				const int lw = losHandler->los.size.x;
				const int lh = losHandler->los.size.y;
				const float invRw = 1.0f / static_cast<float>(rw);
				const float invRh = 1.0f / static_cast<float>(rh);
				for (int z = 0; z < rh; ++z) {
					const int lz = std::clamp(static_cast<int>((static_cast<float>(z) + 0.5f) * invRh * static_cast<float>(lh)), 0, std::max(0, lh - 1));
					const size_t losRow = static_cast<size_t>(lz) * static_cast<size_t>(lw);
					const size_t radRow = static_cast<size_t>(z) * static_cast<size_t>(rw);
					for (int x = 0; x < rw; ++x) {
						const size_t ri = radRow + static_cast<size_t>(x);
						const bool inRadar = (radVec != nullptr && ri < radVec->size() && (*radVec)[ri] != 0u);
						const bool inJam = (jamVec != nullptr && ri < jamVec->size() && (*jamVec)[ri] != 0u);
						bool inLos = fullView;
						if (!inLos && inJam && losVec != nullptr) {
							const int lx = std::clamp(static_cast<int>((static_cast<float>(x) + 0.5f) * invRw * static_cast<float>(lw)), 0, std::max(0, lw - 1));
							const size_t li = losRow + static_cast<size_t>(lx);
							inLos = (li < losVec->size() && (*losVec)[li] != 0u);
						}
						rg[ri * 2u + 0u] = inRadar ? 255u : 0u;
						rg[ri * 2u + 1u] = (inLos && inJam) ? 255u : 0u;
					}
				}
			}
			uploadInPlace(rSlot, static_cast<uint32_t>(rw), static_cast<uint32_t>(rh), rg, 2u);
		}
	}

	// "$info:metalextraction": R32_SFLOAT = extraction * 800.0 * inLos (matches CMetalExtractionTexture::Update)
	if (CInfoTexture* mit = infoTextureHandler->GetInfoTexture("metalextraction")) {
		const GLuint mTex = mit->GetTexture();
		const uint32_t mSlot = (mTex != 0) ? VkGLShim::GetBindlessSlot(mTex, UINT32_MAX) : UINT32_MAX;
		const float* em = metalMap.GetExtractionMap();
		const int mw = metalMap.GetSizeX();
		const int mz = metalMap.GetSizeZ();
		if (em != nullptr && mw > 0 && mz > 0
		 && mSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT && mSlot < texCache.slots.size()
		 && texCache.slots[mSlot].inUse
		 && texCache.slots[mSlot].image.format == VK_FORMAT_R32_SFLOAT
		 && texCache.slots[mSlot].image.extent.width == static_cast<uint32_t>(mw)
		 && texCache.slots[mSlot].image.extent.height == static_cast<uint32_t>(mz)) {
			const size_t total = static_cast<size_t>(mw) * static_cast<size_t>(mz);
			scratchInfoF32.resize(total);
			float* extBuf = scratchInfoF32.data();
			if (fullView) {
				for (size_t i = 0; i < total; ++i)
					extBuf[i] = em[i] * 800.0f;
			} else {
				const auto* losVec = (allyTeam >= 0 && static_cast<size_t>(allyTeam) < losHandler->los.losMaps.size())
					? &losHandler->los.losMaps[allyTeam].GetLosMap() : nullptr;
				const int lw = losHandler->los.size.x;
				const int lh = losHandler->los.size.y;
				const float invMw = 1.0f / static_cast<float>(mw);
				const float invMz = 1.0f / static_cast<float>(mz);
				for (int z = 0; z < mz; ++z) {
					const int lz = std::clamp(static_cast<int>((static_cast<float>(z) + 0.5f) * invMz * static_cast<float>(lh)), 0, std::max(0, lh - 1));
					const size_t losRow = static_cast<size_t>(lz) * static_cast<size_t>(lw);
					const size_t mRow = static_cast<size_t>(z) * static_cast<size_t>(mw);
					for (int x = 0; x < mw; ++x) {
						const size_t idx = mRow + static_cast<size_t>(x);
						if (em[idx] == 0.0f || losVec == nullptr) {
							extBuf[idx] = 0.0f;
						} else {
							const int lx = std::clamp(static_cast<int>((static_cast<float>(x) + 0.5f) * invMw * static_cast<float>(lw)), 0, std::max(0, lw - 1));
							const size_t li = losRow + static_cast<size_t>(lx);
							extBuf[idx] = (li < losVec->size() && (*losVec)[li] != 0u) ? (em[idx] * 800.0f) : 0.0f;
						}
					}
				}
			}
			uploadInPlace(mSlot, static_cast<uint32_t>(mw), static_cast<uint32_t>(mz), extBuf, sizeof(float));
		}
	}

}

// areTracedLights: they light the scene as well, so the large ones only show faintly
size_t CVkRenderer::GatherGroundFlashes(uint32_t frameIdx, bool areTracedLights)
{
	if (groundFlashVertBufs[frameIdx].mapped == nullptr || groundFlashIndxBufs[frameIdx].mapped == nullptr
	 || projectileDrawer == nullptr || projectileDrawer->groundFXAtlas == nullptr
	 || projectileHandler.groundFlashes.empty() || groundFxAtlasSlots.empty())
		return 0u;

	auto& rb = CExpGenSpawnable::GetPrimaryRenderBuffer();
	auto& elems = rb.GetElems();
	auto& indcs = rb.GetIndcs();
	const size_t savedElems = elems.size();
	const size_t savedIndcs = indcs.size();

	const bool fullSpec = gu->spectatingFullView;
	const int myAlly = gu->myAllyTeam;
	for (CGroundFlash* gf : projectileHandler.groundFlashes) {
		if (gf == nullptr)
			continue;
		if (!gf->alwaysVisible && !fullSpec && losHandler != nullptr && !losHandler->InAirLos(gf, myAlly))
			continue;
		if (camera != nullptr && !camera->InView(gf->pos, std::max(gf->size * 2.0f, 32.0f)))
			continue;
		const size_t beforeGf = elems.size();
		gf->Draw();
		if (areTracedLights && elems.size() > beforeGf) {
			float3 lCol;
			float lRad = 0.0f;
			float lInt = 0.0f;
			if (gf->GetLightParams(lCol, lRad, lInt) && lRad > 65.0f) {
				const float dim = std::clamp(1.0f - (lRad - 65.0f) / 100.0f, 0.03f, 1.0f);
				for (size_t ei = beforeGf; ei < elems.size(); ++ei) {
					SColor& c = elems[ei].c;
					c.r = static_cast<uint8_t>(static_cast<float>(c.r) * dim + 0.5f);
					c.g = static_cast<uint8_t>(static_cast<float>(c.g) * dim + 0.5f);
					c.b = static_cast<uint8_t>(static_cast<float>(c.b) * dim + 0.5f);
					c.a = static_cast<uint8_t>(static_cast<float>(c.a) * dim + 0.5f);
				}
			}
		}
	}

	const size_t addedElems = elems.size() - savedElems;
	const size_t addedIndcs = indcs.size() - savedIndcs;
	size_t copiedIndcs = 0u;

	if (addedElems > 0u && addedIndcs > 0u) {
		const size_t maxV = static_cast<size_t>(MAX_PARTICLE_VERTS);
		const size_t maxI = static_cast<size_t>(MAX_PARTICLE_INDCS);
		const size_t copyV = std::min(addedElems, maxV);
		auto* dstV = static_cast<VA_TYPE_PROJ*>(groundFlashVertBufs[frameIdx].mapped);
		auto* dstI = static_cast<uint32_t*>(groundFlashIndxBufs[frameIdx].mapped);
		for (size_t i = 0; i < copyV; ++i) {
			dstV[i] = elems[savedElems + i];
		}
		const uint32_t baseElem = static_cast<uint32_t>(savedElems);
		for (size_t i = 0; i < addedIndcs && copiedIndcs < maxI; ++i) {
			const uint32_t rel = indcs[savedIndcs + i] - baseElem;
			if (rel < copyV) {
				dstI[copiedIndcs++] = rel;
			}
		}
	}

	elems.resize(savedElems);
	indcs.resize(savedIndcs);
	return copiedIndcs;
}

void CVkRenderer::SyncWaterTextures()
{
	if (waterTexturesLoaded || waterRendering == nullptr)
		return;
	waterTexturesLoaded = true;

	std::vector<VkTextureCache::VfsBatchReq> reqs;
	reqs.reserve(3u + waterRendering->causticTextures.size());
	reqs.push_back({ waterRendering->normalTexture, false, true, VkTextureCache::FALLBACK_NORMAL });
	reqs.push_back({ waterRendering->foamTexture,   false, true, VkTextureCache::FALLBACK_BLACK });
	reqs.push_back({ "bitmaps/shorewaverand.png",   false, true, VkTextureCache::FALLBACK_WHITE });
	for (const std::string& cPath : waterRendering->causticTextures) {
		reqs.push_back({ cPath, false, true, VkTextureCache::FALLBACK_BLACK });
	}

	std::vector<uint32_t> slotsOut;
	texCache.LoadVfsTexturesBatch(ctx, reqs, slotsOut);

	waterNormalSlot   = (slotsOut.size() > 0u) ? slotsOut[0] : VkTextureCache::FALLBACK_NORMAL;
	waterFoamSlot     = (slotsOut.size() > 1u) ? slotsOut[1] : VkTextureCache::FALLBACK_BLACK;
	waterWaveRandSlot = (slotsOut.size() > 2u) ? slotsOut[2] : VkTextureCache::FALLBACK_WHITE;
	waterCausticSlots.clear();
	for (size_t i = 3u; i < slotsOut.size(); ++i) {
		waterCausticSlots.push_back(slotsOut[i]);
	}
	SyncWaterCoastmap();
}

static void Edt1DSquared(const float* f, float* d, int* v, float* z, int n)
{
	int k = 0;
	v[0] = 0;
	z[0] = -1e20f;
	z[1] =  1e20f;
	for (int q = 1; q < n; ++q) {
		float s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k])))
			/ static_cast<float>(2 * q - 2 * v[k]);
		while (s <= z[k]) {
			--k;
			s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k])))
				/ static_cast<float>(2 * q - 2 * v[k]);
		}
		++k;
		v[k] = q;
		z[k] = s;
		z[k + 1] = 1e20f;
	}
	k = 0;
	for (int q = 0; q < n; ++q) {
		while (z[k + 1] < static_cast<float>(q))
			++k;
		const float dq = static_cast<float>(q - v[k]);
		d[q] = dq * dq + f[v[k]];
	}
}

void CVkRenderer::SyncWaterCoastmap()
{
	if (readMap == nullptr || !readMap->HasVisibleWater())
		return;
	const float* hm = readMap->GetCornerHeightMapUnsynced();
	const int W = mapDims.mapx;
	const int H = mapDims.mapy;
	if (hm == nullptr || W <= 0 || H <= 0)
		return;

	const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
	scratchCoastR0.resize(N);
	scratchCoastR1.resize(N);
	scratchCoastB.resize(N);
	scratchCoastDist.resize(N);
	scratchCoastG0.resize(N);
	scratchCoastG1.resize(N);
	scratchCoastRgba.resize(N * 4u);

	float* r0 = scratchCoastR0.data();
	float* r1 = scratchCoastR1.data();
	float* bCh = scratchCoastB.data();
	float* distField = scratchCoastDist.data();
	float* g0 = scratchCoastG0.data();
	float* g1 = scratchCoastG1.data();
	uint8_t* rgba = scratchCoastRgba.data();

	const bool useMt = (H >= 64 && N >= 65536u && ThreadPool::HasThreads() && !ThreadPool::IsInMultiThreadedSection());
	std::atomic<uint32_t> anyLandAtomic{ 0u };

	auto initRow = [&](int y) {
		const float* hmRow = hm + static_cast<size_t>(y) * static_cast<size_t>(mapDims.mapxp1);
		const size_t rowOut = static_cast<size_t>(y) * static_cast<size_t>(W);
		bool rowLand = false;
		for (int x = 0; x < W; ++x) {
			const float h = hmRow[x];
			const bool isLand = (h > 0.0f);
			rowLand |= isLand;
			r0[rowOut + x] = (h > 10.0f) ? 1.0f : 0.0f;
			bCh[rowOut + x] = (h < 0.0f) ? (static_cast<float>(CReadMap::EncodeHeight(h)) / 255.0f) : 1.0f;
			distField[rowOut + x] = isLand ? 0.0f : 1e6f;
		}
		if (rowLand)
			anyLandAtomic.store(1u, std::memory_order_relaxed);
	};
	if (useMt) {
		for_mt(0, H, initRow);
	} else {
		for (int y = 0; y < H; ++y) initRow(y);
	}

	if (anyLandAtomic.load(std::memory_order_relaxed) != 0u) {
		// Horizontal EDT pass
		auto edtHoriz = [&](int y) {
			thread_local std::vector<float> tlD, tlZ;
			thread_local std::vector<int> tlV;
			if (static_cast<int>(tlD.size()) < W) {
				tlD.resize(W);
				tlV.resize(W);
				tlZ.resize(W + 1);
			}
			float* row = distField + static_cast<size_t>(y) * static_cast<size_t>(W);
			Edt1DSquared(row, tlD.data(), tlV.data(), tlZ.data(), W);
			std::memcpy(row, tlD.data(), static_cast<size_t>(W) * sizeof(float));
		};
		if (useMt) {
			for_mt(0, H, edtHoriz);
		} else {
			for (int y = 0; y < H; ++y) edtHoriz(y);
		}

		// Vertical EDT pass -> exact Euclidean distance transform matching BumpWaterCoastBlurFS (res = 15.0)
		auto edtVert = [&](int x) {
			thread_local std::vector<float> tlF, tlD, tlZ;
			thread_local std::vector<int> tlV;
			if (static_cast<int>(tlF.size()) < H) {
				tlF.resize(H);
				tlD.resize(H);
				tlV.resize(H);
				tlZ.resize(H + 1);
			}
			for (int y = 0; y < H; ++y)
				tlF[y] = distField[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)];
			Edt1DSquared(tlF.data(), tlD.data(), tlV.data(), tlZ.data(), H);
			for (int y = 0; y < H; ++y) {
				const float dist = std::sqrt(std::max(0.0f, tlD[y]));
				const float fDist = 1.0f - std::min(15.0f, dist) / 15.0f;
				g0[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] = fDist * fDist * fDist;
			}
		};
		if (useMt) {
			for_mt(0, W, edtVert);
		} else {
			for (int x = 0; x < W; ++x) edtVert(x);
		}
	} else {
		std::memset(g0, 0, N * sizeof(float));
	}

	// Pass 9 & Pass 10 matching BumpWaterCoastBlurFS.glsl lines 104-133
	auto pass9Row = [&](int y) {
		const size_t y0 = static_cast<size_t>(y) * static_cast<size_t>(W);
		const size_t ym = static_cast<size_t>(std::max(0, y - 1)) * static_cast<size_t>(W);
		const size_t yp = static_cast<size_t>(std::min(H - 1, y + 1)) * static_cast<size_t>(W);
		for (int x = 0; x < W; ++x) {
			const int xm = std::max(0, x - 1);
			const int xp = std::min(W - 1, x + 1);
			const size_t c = y0 + static_cast<size_t>(x);
			const size_t d0 = yp + static_cast<size_t>(xp);
			const size_t d1 = yp + static_cast<size_t>(xm);
			const size_t d2 = ym + static_cast<size_t>(xm);
			const size_t d3 = ym + static_cast<size_t>(xp);
			const float sumR = r0[c] + r0[d0] + r0[d1] + r0[d2] + r0[d3];
			r1[c] = (sumR >= 5.0f) ? 1.0f : 0.0f;
			const float avgG = (g0[d0] + g0[d1] + g0[d2] + g0[d3]) * 0.25f;
			g1[c] = g0[c] * 0.6f + avgG * 0.4f;
		}
	};
	auto pass10Row = [&](int y) {
		const size_t y0 = static_cast<size_t>(y) * static_cast<size_t>(W);
		const size_t ym = static_cast<size_t>(std::max(0, y - 1)) * static_cast<size_t>(W);
		const size_t yp = static_cast<size_t>(std::min(H - 1, y + 1)) * static_cast<size_t>(W);
		for (int x = 0; x < W; ++x) {
			const int xm = std::max(0, x - 1);
			const int xp = std::min(W - 1, x + 1);
			const size_t c = y0 + static_cast<size_t>(x);
			const size_t d0 = yp + static_cast<size_t>(xp);
			const size_t d1 = yp + static_cast<size_t>(xm);
			const size_t d2 = ym + static_cast<size_t>(xm);
			const size_t d3 = ym + static_cast<size_t>(xp);
			const float sumR1 = r1[c] + r1[d0] + r1[d1] + r1[d2] + r1[d3];
			const float sumB  = bCh[c] + bCh[d0] + bCh[d1] + bCh[d2] + bCh[d3];
			const float rFinal = (sumR1 == 5.0f) ? 1.0f : std::clamp(0.93f - sumB * 0.2f, 0.0f, 1.0f);
			rgba[c * 4u + 0u] = static_cast<uint8_t>(std::clamp(rFinal, 0.0f, 1.0f) * 255.0f + 0.5f);
			rgba[c * 4u + 1u] = static_cast<uint8_t>(std::clamp(g1[c],  0.0f, 1.0f) * 255.0f + 0.5f);
			rgba[c * 4u + 2u] = static_cast<uint8_t>(std::clamp(bCh[c], 0.0f, 1.0f) * 255.0f + 0.5f);
			rgba[c * 4u + 3u] = 255u;
		}
	};
	if (useMt) {
		for_mt(0, H, pass9Row);
		for_mt(0, H, pass10Row);
	} else {
		for (int y = 0; y < H; ++y) pass9Row(y);
		for (int y = 0; y < H; ++y) pass10Row(y);
	}

	const bool canInPlace = (waterCoastSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT
		&& waterCoastSlot < texCache.slots.size()
		&& texCache.slots[waterCoastSlot].inUse
		&& texCache.slots[waterCoastSlot].image.format == VK_FORMAT_R8G8B8A8_UNORM
		&& texCache.slots[waterCoastSlot].image.extent.width == static_cast<uint32_t>(W)
		&& texCache.slots[waterCoastSlot].image.extent.height == static_cast<uint32_t>(H));
	if (canInPlace) {
		if (!texCache.QueueSubImageUpload(ctx, waterCoastSlot, 0u, 0u, static_cast<uint32_t>(W), static_cast<uint32_t>(H), 0u, rgba, 4u))
			texCache.UploadSubImage2D(ctx, waterCoastSlot, 0u, 0u, static_cast<uint32_t>(W), static_cast<uint32_t>(H), 0u, rgba, 4u);
		if (texCache.slots[waterCoastSlot].image.mipLevels > 1u)
			texCache.QueueMipGen(waterCoastSlot);
	} else {
		waterCoastSlot = texCache.UploadRawTexture(
			ctx, rgba,
			static_cast<uint32_t>(W), static_cast<uint32_t>(H),
			4u, VK_FORMAT_R8G8B8A8_UNORM,
			true, true, waterCoastSlot
		);
	}
}

void CVkRenderer::SyncModelBuffers()
{
	if (!S3DModelVAO::IsValid())
		return;

	auto& modelVao = S3DModelVAO::GetInstance();
	const size_t vertCount = modelVao.GetVertElemCount();
	const size_t indxCount = modelVao.GetIndxElemCount();
	if (vertCount == 0 || indxCount == 0)
		return;
	const bool needCpuRtCopy = rt.supported && (rtxPathTracingConfig > 0 || rtxShadowsConfig || rtxGiConfig);
	if (vertCount == mirroredVertCount && indxCount == mirroredIndxCount) {
		if (needCpuRtCopy && (cpuModelVerts.empty() || cpuModelIndcs.empty())) {
			const GLuint glVertId = modelVao.GetVertVBO()->GetIdRaw();
			const GLuint glIndxId = modelVao.GetIndxVBO()->GetIdRaw();
			const size_t vertBytes = vertCount * sizeof(SVertexData);
			const size_t indxBytes = indxCount * sizeof(uint32_t);
			if (glVertId != 0 && glIndxId != 0) {
				if (VkGLShim::IsActive()) {
					const auto* vVec = VkGLShim::GetBufferCpuData(glVertId);
					const auto* iVec = VkGLShim::GetBufferCpuData(glIndxId);
					if (vVec != nullptr && vVec->size() >= vertBytes && iVec != nullptr && iVec->size() >= indxBytes) {
						cpuModelVerts.assign(vVec->begin(), vVec->begin() + vertBytes);
						cpuModelIndcs.resize(indxCount);
						std::memcpy(cpuModelIndcs.data(), iVec->data(), indxBytes);
						return;
					}
				}
				cpuModelVerts.resize(vertBytes);
				cpuModelIndcs.resize(indxCount);
				GLint prevArrayBuf = 0, prevElemBuf = 0;
				glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevArrayBuf);
				glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &prevElemBuf);
				glBindBuffer(GL_ARRAY_BUFFER, glVertId);
				glGetBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(vertBytes), cpuModelVerts.data());
				glBindBuffer(GL_ARRAY_BUFFER, static_cast<GLuint>(prevArrayBuf));
				glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, glIndxId);
				glGetBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(indxBytes), cpuModelIndcs.data());
				glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLuint>(prevElemBuf));
			}
		}
		return;
	}

	const GLuint glVertId = modelVao.GetVertVBO()->GetIdRaw();
	const GLuint glIndxId = modelVao.GetIndxVBO()->GetIdRaw();
	if (glVertId == 0 || glIndxId == 0)
		return;

	// Read unified S3DModelVAO geometry — zero-copy from VkGLShim in Zero-GL mode!
	const size_t vertBytes = vertCount * sizeof(SVertexData);
	const size_t indxBytes = indxCount * sizeof(uint32_t);

	std::vector<uint8_t> vCpuTmp;
	std::vector<uint8_t> iCpuTmp;
	const void* vSrcPtr = nullptr;
	const void* iSrcPtr = nullptr;

	if (VkGLShim::IsActive()) {
		const auto* vVec = VkGLShim::GetBufferCpuData(glVertId);
		const auto* iVec = VkGLShim::GetBufferCpuData(glIndxId);
		if (vVec != nullptr && vVec->size() >= vertBytes && iVec != nullptr && iVec->size() >= indxBytes) {
			vSrcPtr = vVec->data();
			iSrcPtr = iVec->data();
		}
	}
	if (vSrcPtr == nullptr || iSrcPtr == nullptr) {
		vCpuTmp.resize(vertBytes);
		iCpuTmp.resize(indxBytes);

		GLint prevArrayBuf = 0, prevElemBuf = 0;
		glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevArrayBuf);
		glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &prevElemBuf);

		glBindBuffer(GL_ARRAY_BUFFER, glVertId);
		glGetBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(vertBytes), vCpuTmp.data());
		glBindBuffer(GL_ARRAY_BUFFER, static_cast<GLuint>(prevArrayBuf));

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, glIndxId);
		glGetBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(indxBytes), iCpuTmp.data());
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLuint>(prevElemBuf));

		vSrcPtr = vCpuTmp.data();
		iSrcPtr = iCpuTmp.data();
	}

	ctx.fn.vkDeviceWaitIdle(ctx.device);
	DestroyBuffer(ctx, modelVertBuf);
	DestroyBuffer(ctx, modelIndxBuf);

	// Clear stale model BLASes since model buffer addresses changed
	if (rt.supported) {
		for (auto& kv : rt.modelBlases) {
			if (kv.second.handle != VK_NULL_HANDLE)
				ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, kv.second.handle, nullptr);
			DestroyBuffer(ctx, kv.second.buffer);
			DestroyBuffer(ctx, kv.second.bakedVertBuf);
		}
		rt.modelBlases.clear();
		for (auto& kv : rt.modelPieceBlases) {
			for (auto& pb : kv.second) {
				if (pb.blas.handle != VK_NULL_HANDLE)
					ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, pb.blas.handle, nullptr);
				DestroyBuffer(ctx, pb.blas.buffer);
				DestroyBuffer(ctx, pb.blas.bakedVertBuf);
			}
		}
		rt.modelPieceBlases.clear();
	}

	// Upload BOTH vertex and index buffers in a SINGLE staging allocation + SINGLE vkQueueSubmit
	const VkDeviceSize vAligned = (static_cast<VkDeviceSize>(vertBytes) + 15u) & ~VkDeviceSize(15u);
	const VkDeviceSize totalStaging = vAligned + static_cast<VkDeviceSize>(indxBytes);
	VkBufferObj staging{};
	bool uploaded = false;
	if (CreateBuffer(ctx, totalStaging, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, staging)
	 && CreateBuffer(ctx, vertBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, modelVertBuf)
	 && CreateBuffer(ctx, indxBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, modelIndxBuf))
	{
		std::memcpy(staging.mapped, vSrcPtr, vertBytes);
		std::memcpy(static_cast<uint8_t*>(staging.mapped) + vAligned, iSrcPtr, indxBytes);
		VkCommandBuffer cmd = ctx.BeginOneShot();
		if (cmd != VK_NULL_HANDLE) {
			VkBufferCopy vc{ 0, 0, vertBytes };
			VkBufferCopy ic{ vAligned, 0, indxBytes };
			ctx.fn.vkCmdCopyBuffer(cmd, staging.buffer, modelVertBuf.buffer, 1, &vc);
			ctx.fn.vkCmdCopyBuffer(cmd, staging.buffer, modelIndxBuf.buffer, 1, &ic);
			uploaded = ctx.EndOneShot(cmd);
		}
	}
	DestroyBuffer(ctx, staging);

	if (uploaded) {
		if (needCpuRtCopy) {
			if (!vCpuTmp.empty()) {
				cpuModelVerts = std::move(vCpuTmp);
			} else {
				cpuModelVerts.resize(vertBytes);
				std::memcpy(cpuModelVerts.data(), vSrcPtr, vertBytes);
			}
			cpuModelIndcs.resize(indxCount);
			std::memcpy(cpuModelIndcs.data(), iSrcPtr, indxBytes);
		} else {
			cpuModelVerts.clear();
			cpuModelIndcs.clear();
		}
		mirroredVertCount = vertCount;
		mirroredIndxCount = indxCount;
		LOG("[Vulkan] Synced S3DModelVAO: %zu verts (%.1f MB), %zu indices (%.1f MB)",
			vertCount, static_cast<double>(vertBytes) / (1024.0 * 1024.0),
			indxCount, static_cast<double>(indxBytes) / (1024.0 * 1024.0));
	}
}

// Mirrors how cus_gl4.lua assigns features to its "tree", "feature" and "wreck"/"featurepbr" materials
RecoilVk::VkFeatureKind CVkRenderer::GetFeatureKind(const FeatureDef* def)
{
	if (def == nullptr || def->id < 0)
		return VK_FEATURE_PLAIN;
	if (featureDefKinds.empty()) {
		knownTreeNames.clear();
		CFileHandler treeList("modelmaterials_gl4/known_feature_trees.lua", SPRING_VFS_ZIP);
		std::string text;
		treeList.LoadStringData(text);
		std::istringstream lines(text);
		for (std::string line; std::getline(lines, line); ) {
			// name = "material", or ["name"] = "material",
			const size_t begin = line.find_first_not_of(" \t[\"'");
			const size_t end = line.find_first_of(" \t]\"'=", begin);
			if (begin != std::string::npos && end != std::string::npos && line.find('=', end) != std::string::npos)
				knownTreeNames.emplace(line.substr(begin, end - begin));
		}
	}
	const size_t id = static_cast<size_t>(def->id);
	if (id >= featureDefKinds.size())
		featureDefKinds.resize(id + 128u, UINT8_MAX);
	if (featureDefKinds[id] != UINT8_MAX)
		return static_cast<VkFeatureKind>(featureDefKinds[id]);

	const auto hasParam = [&](const char* key) { return def->customParams.find(key) != def->customParams.end(); };
	const auto treeParam = def->customParams.find("treeshader");
	VkFeatureKind kind = VK_FEATURE_PLAIN;
	if (def->name.find("raptor_egg") != std::string::npos)
		kind = VK_FEATURE_WRECK;
	else if ((treeParam != def->customParams.end() && treeParam->second == "yes") || knownTreeNames.count(def->name) != 0)
		kind = VK_FEATURE_TREE;
	else if (GetCrystalGlow(def).size > 0.0f)
		kind = VK_FEATURE_CRYSTAL;
	else if (def->name.find("_dead") != std::string::npos || def->name.find("_heap") != std::string::npos)
		kind = VK_FEATURE_WRECK;
	else if (def->name.find("pilha_crystal") != std::string::npos || hasParam("cuspbr"))
		kind = VK_FEATURE_PBR;
	featureDefKinds[id] = kind;
	return kind;
}

// The unit bins and wreck textures of BAR's luarules/gadgets/cus_gl4.lua
const CVkRenderer::UnitDefMaterial& CVkRenderer::GetUnitMaterial(const UnitDef* def, const S3DModel* model)
{
	static const UnitDefMaterial noMaterial{};
	if (def == nullptr || def->id < 0 || model == nullptr)
		return noMaterial;
	const size_t id = static_cast<size_t>(def->id);
	if (id >= unitDefMaterials.size())
		unitDefMaterials.resize(id + 128u);
	UnitDefMaterial& mat = unitDefMaterials[id];
	if (mat.resolved)
		return mat;
	mat.resolved = true;

	const auto getParam = [&](const char* key) {
		const auto it = def->customParams.find(key);
		return (it != def->customParams.end()) ? StringToLower(it->second) : std::string();
	};
	if (!getParam("useskinning").empty())
		return mat;

	const std::string tex1 = StringToLower(model->texs[0]);
	const std::string tex2 = StringToLower(model->texs[1]);
	const std::string normalTex = getParam("normaltex");
	const auto loadWreck = [&](const char* path) { return texCache.LoadVfsTexture(ctx, path, false, true, 0u); };

	if (damageNoiseSlot == 0u)
		damageNoiseSlot = texCache.LoadVfsTexture(ctx, "LuaUI/images/noisetextures/noise64_cube_3.dds", false, false, 0u);

	if (!getParam("israptor").empty()) {
		mat.kind = VK_UNIT_RAPTOR;
		mat.wreck[2] = loadWreck("luaui/images/lavadistortion.png");
		return mat;
	}

	struct FactionTextures {
		const char *prefix, *tex1, *tex2, *normalTex, *wreckTex1, *wreckTex2, *wreckNormalTex;
	};
	static constexpr FactionTextures factions[] = {
		{ "arm", "arm_color", "arm_other",  "arm_normal", "unittextures/Arm_wreck_color.dds", "unittextures/Arm_wreck_other.dds",  "unittextures/Arm_wreck_color_normal.dds" },
		{ "cor", "cor_color", "cor_other",  "cor_normal", "unittextures/cor_color_wreck.dds", "unittextures/cor_other_wreck.dds",  "unittextures/cor_color_wreck_normal.dds" },
		{ "leg", "leg_color", "leg_shader", "leg_normal", "unittextures/leg_wreck_color.dds", "unittextures/leg_wreck_shader.dds", "unittextures/leg_wreck_normal.dds" },
	};
	for (uint32_t i = 0; i < std::size(factions); ++i) {
		const FactionTextures& f = factions[i];
		if (tex1.compare(0, 3, f.prefix) != 0)
			continue;
		mat.kind = (VK_UNIT_ARM + i) | (getParam("isscavenger").empty() ? 0u : (1u << 4u));
		if (tex1.find(f.tex1) != std::string::npos && tex2.find(f.tex2) != std::string::npos) {
			mat.wreck[0] = loadWreck(f.wreckTex1);
			mat.wreck[1] = loadWreck(f.wreckTex2);
			if (normalTex.find(f.normalTex) != std::string::npos)
				mat.wreck[2] = loadWreck(f.wreckNormalTex);
		}
		break;
	}
	return mat;
}

// What cus_gl4.lua and widgets put into the units' and features' userDefined uniforms, as cus_gl4's vertex shader reads it
static float GetCloakedness(const CUnit* u)
{
	if (!u->isCloaked && !u->unitDef->canCloak)
		return 0.0f;
	const float cloakFrame = std::as_const(modelUniformsStorage).GetObjUniformsArray(u).userDefined[12];
	if (std::fabs(cloakFrame) <= 0.5f)
		return u->isCloaked ? 1.0f : 0.0f;
	const float fade = std::clamp((static_cast<float>(gs->frameNum) - std::fabs(cloakFrame)) / 15.0f, 0.0f, 1.0f);
	return (cloakFrame > 0.0f) ? fade : (1.0f - fade);
}

static float GetHighlight(const ModelUniformData& uni)
{
	const float selfdEnd = uni.userDefined[13];
	if (selfdEnd > 0.0f) {
		constexpr float pulseRate = 1.5f, fastPulseRate = 3.0f, fastSeconds = 3.0f, startStrength = 0.2f;
		const float simFrame = static_cast<float>(gs->frameNum) + globalRendering->timeOffset;
		const float left = std::max(selfdEnd - simFrame, 0.0f) / GAME_SPEED;
		const float cycles = std::min(left, fastSeconds) * fastPulseRate + std::max(left - fastSeconds, 0.0f) * pulseRate;
		const float done = std::clamp(1.0f - left / std::max(uni.userDefined[15], 0.001f), 0.0f, 1.0f);
		return 2.0f + mix(startStrength, 1.0f, done) * (0.5f + 0.5f * std::cos(cycles * math::TWOPI));
	}
	const float jammedSince = uni.userDefined[7];
	if (jammedSince == 0.0f)
		return 0.0f;
	const float drawSeconds = spring_tomsecs(globalRendering->grTime) * 0.001f;
	const float fade = std::clamp((drawSeconds - std::fabs(jammedSince)) / 0.3f, 0.0f, 1.0f);
	return (jammedSince > 0.0f) ? fade : (1.0f - fade);
}

static bool IsUnderConstruction(const CUnit* u) { return u->beingBuilt && u->buildProgress < 0.999f; }

int CVkRenderer::GatherVisibleModels(
	const std::vector<VisibleModel>* units,
	uint32_t numUnitSlices,
	const std::vector<VisibleModel>* features,
	uint32_t numFeatureSlices,
	uint32_t frameIdx
)
{
	for (uint32_t bId : activeBatchIds) {
		meshBatches[bId].instanceCount = 0;
	}
	activeBatchIds.clear();
	cpuIndirectCmds.clear();
	modelItems.clear();
	tracedProjectiles.clear();

	if (mirroredVertCount == 0 || mirroredIndxCount == 0)
		return 0;

	const NeuralTexMode ntcMode = static_cast<NeuralTexMode>(std::clamp(neuralTexModeConfig, 0, 3));
	const bool useNtcCompression = (ntcMode == NeuralTexMode::Balanced || ntcMode == NeuralTexMode::HighCompression);
	auto resolveModelTextures = [&](const S3DModel* model, uint32_t& outTex1, uint32_t& outTex2, uint32_t& outNtcId) {
		if (model == nullptr) {
			outTex1 = VkTextureCache::FALLBACK_WHITE;
			outTex2 = VkTextureCache::FALLBACK_BLACK;
			outNtcId = 0;
			return;
		}
		if (model->textureType == 0) {
			if (!cached3doValid) {
				const GLuint glT1 = textureHandler3DO.GetAtlasTex1ID();
				cached3doNtcId = (useNtcCompression && glT1 != 0)
					? neuralTex.EncodeGLTexture(ctx, texCache, glT1, ntcMode, false, true)
					: 0u;
				cached3doTex1 = (cached3doNtcId == 0)
					? texCache.MirrorGLTexture(ctx, glT1, false, true, VkTextureCache::FALLBACK_WHITE)
					: VkTextureCache::FALLBACK_WHITE;
				cached3doTex2 = texCache.MirrorGLTexture(ctx, textureHandler3DO.GetAtlasTex2ID(), false, true, VkTextureCache::FALLBACK_BLACK);
				cached3doValid = true;
			}
			outTex1 = cached3doTex1;
			outTex2 = cached3doTex2;
			outNtcId = cached3doNtcId;
			return;
		}

		const uint32_t tt = static_cast<uint32_t>(model->textureType);
		if (tt >= modelTexCache.size())
			modelTexCache.resize(tt + 64u);

		ModelTexCacheEntry& entry = modelTexCache[tt];
		if (!entry.valid) {
			entry.tex1 = VkTextureCache::FALLBACK_WHITE;
			entry.tex2 = VkTextureCache::FALLBACK_BLACK;
			entry.ntcId = 0;
			const auto* texMat = textureHandlerS3O.GetTexture(tt);
			if (texMat != nullptr) {
				if (useNtcCompression && texMat->tex1 != 0)
					entry.ntcId = neuralTex.EncodeGLTexture(ctx, texCache, texMat->tex1, ntcMode, false, true);
				if (entry.ntcId == 0)
					entry.tex1 = texCache.MirrorGLTexture(ctx, texMat->tex1, false, true, VkTextureCache::FALLBACK_WHITE);
				entry.tex2 = texCache.MirrorGLTexture(ctx, texMat->tex2, false, true, VkTextureCache::FALLBACK_BLACK);
			}
			entry.valid = true;
		}
		outTex1 = entry.tex1;
		outTex2 = entry.tex2;
		outNtcId = entry.ntcId;
	};

	const auto& traDataRef = transformsMemStorage.GetData();
	const size_t totalTraCount = transformsMemStorage.GetSize();
	const uint32_t frameTransformBase = GetFrameTransformBase(frameIdx);
	auto* dstTra = static_cast<Transform*>(transformBuf.mapped) + frameTransformBase;
	uint32_t packedTraCursor = 0u;
	const bool useStoredCopy = (totalTraCount <= MAX_STORED_TRANSFORMS);
	static std::vector<uint32_t> batchPackedBpose;
	if (batchPackedBpose.size() < meshBatches.size())
		batchPackedBpose.resize(meshBatches.size() + 128u, UINT32_MAX);

	teamColors.resize(std::min<int>(teamHandler.ActiveTeams(), MAX_TEAMS));
	for (size_t t = 0; t < teamColors.size(); ++t)
		teamColors[t] = CModelDrawerHelper::GetTeamColor(static_cast<int>(t), 1.0f);

	auto resolveNormalTex = [&](const SolidObjectDef* def, std::vector<uint32_t>& cache) -> uint32_t {
		if (def == nullptr || def->id < 0)
			return VkTextureCache::FALLBACK_NORMAL;
		const uint32_t id = static_cast<uint32_t>(def->id);
		if (id >= cache.size())
			cache.resize(id + 128u, UINT32_MAX);
		if (cache[id] != UINT32_MAX)
			return cache[id];

		uint32_t slot = VkTextureCache::FALLBACK_NORMAL;
		if (auto it = def->customParams.find("normaltex"); it != def->customParams.end() && !it->second.empty()) {
			slot = texCache.LoadVfsTexture(ctx, it->second, false, true, VkTextureCache::FALLBACK_NORMAL);
		}
		cache[id] = slot;
		return slot;
	};

	const bool treesSway = (configHandler->GetIntSafe("TreeWind", 1) != 0);
	const auto pushObject = [&](const VisibleModel& vis, bool isFeature, std::vector<uint32_t>& normalCache, VkFeatureKind featureKind = VK_FEATURE_PLAIN) {
		if (modelItems.size() >= (MAX_INSTANCES - MAX_GHOSTS))
			return;

		const uint32_t normalSlot = resolveNormalTex(vis.def, normalCache);

		const S3DModel* model = vis.model;
		if (model->indxCount == 0 || model->indxStart == ~0u || model->id < 0)
			return;

		const size_t bposeOff = transformsUploader.GetElemOffset(model);
		const size_t nPieces = static_cast<size_t>(std::max(1, model->numPieces));
		const size_t objTraCount = 2u * (1u + nPieces);
		if (bposeOff == TransformsMemStorage::INVALID_INDEX || bposeOff + nPieces > totalTraCount || vis.srcTransform + objTraCount > totalTraCount)
			return;

		// O(1) bucket by model->id so all instances of the same model draw in 1 instanced indirect command!
		// Translucent units (under construction or cloaked) use a separate batch map so they never merge with solid instances.
		std::vector<uint32_t>& batchMap = vis.translucent ? buildModelIdToBatch : modelIdToBatch;
		const uint32_t mid = static_cast<uint32_t>(model->id);
		if (mid >= batchMap.size())
			batchMap.resize(mid + 128u, UINT32_MAX);
		uint32_t bId = batchMap[mid];
		if (bId == UINT32_MAX) {
			bId = static_cast<uint32_t>(meshBatches.size());
			batchMap[mid] = bId;
			MeshBatch nb{};
			nb.firstIndex = model->indxStart;
			nb.indexCount = model->indxCount;
			meshBatches.emplace_back(std::move(nb));
			if (bId >= batchPackedBpose.size())
				batchPackedBpose.resize(bId + 128u, UINT32_MAX);
		} else {
			meshBatches[bId].firstIndex = model->indxStart;
			meshBatches[bId].indexCount = model->indxCount;
		}
		MeshBatch& batch = meshBatches[bId];
		const bool firstInBatch = (batch.instanceCount == 0u);
		const bool packPose = firstInBatch && !useStoredCopy;
		const bool packTransforms = !vis.inMainView || !useStoredCopy; // ModelDrawerData updates only what has a draw flag
		const size_t neededTra = (packTransforms ? objTraCount : 0u) + (packPose ? nPieces : 0u);
		if (packedTraCursor + neededTra > (MAX_TRANSFORMS - GHOST_TRA_RESERVE))
			return;

		if (firstInBatch) {
			batchPackedBpose[bId] = static_cast<uint32_t>(bposeOff);
			activeBatchIds.push_back(bId);
		}
		if (packPose) {
			batchPackedBpose[bId] = frameTransformBase + packedTraCursor;
			std::memcpy(dstTra + packedTraCursor, traDataRef.data() + bposeOff, nPieces * sizeof(Transform));
			packedTraCursor += static_cast<uint32_t>(nPieces);
		}
		ModelItem& item = modelItems.emplace_back();
		item.object = vis.object;
		item.model = model;
		item.srcTransform = vis.srcTransform;
		item.packedTransform = packTransforms ? packedTraCursor : UINT32_MAX;
		item.batchId = bId;
		item.indexInBatch = batch.instanceCount++;
		item.featureKind = featureKind;
		item.isFeature = isFeature;
		item.inMainView = vis.inMainView;

		VkModelInstance& inst = item.instance;
		inst.matOffset = packTransforms ? (frameTransformBase + packedTraCursor) : static_cast<uint32_t>(vis.srcTransform);
		inst.bposeOffset = batchPackedBpose[bId];
		resolveModelTextures(model, inst.tex1Slot, inst.tex2Slot, inst.ntcMatId);
		inst.flags = isFeature ? (1u | ((static_cast<uint32_t>(featureKind) & 3u) << 4u) | ((featureKind == VK_FEATURE_WRECK) ? 0x1000000u : 0u)) : 0u;
		if (isFeature && featureKind == VK_FEATURE_TREE && treesSway)
			inst.flags |= 0x40u;
		inst.normalTexSlot = normalSlot;
		if (!isFeature) {
			const UnitDefMaterial& mat = GetUnitMaterial(static_cast<const UnitDef*>(vis.def), model);
			std::copy(std::begin(mat.wreck), std::end(mat.wreck), inst.wreck);
			inst.wreck[3] = mat.kind << 16u;
		}
		if (packTransforms)
			packedTraCursor += static_cast<uint32_t>(objTraCount);
	};

	static std::vector<const VisibleModel*> translucentUnits;
	static std::vector<const VisibleModel*> trees;
	translucentUnits.clear();
	trees.clear();
	for (uint32_t s = 0; s < numUnitSlices; ++s) {
		for (const VisibleModel& vis : units[s]) {
			if (vis.translucent)
				translucentUnits.push_back(&vis);
			else
				pushObject(vis, false, unitDefNormalSlots);
		}
	}
	unitIndirectCmdCount = static_cast<uint32_t>(activeBatchIds.size());
	for (uint32_t s = 0; s < numFeatureSlices; ++s) {
		for (const VisibleModel& vis : features[s]) {
			const VkFeatureKind kind = GetFeatureKind(static_cast<const FeatureDef*>(vis.def));
			if (kind == VK_FEATURE_TREE)
				trees.push_back(&vis);
			else
				pushObject(vis, true, featureDefNormalSlots, kind);
		}
	}
	// Missiles, bombs, torpedoes and the pieces that fly off dying units, like CProjectileDrawer::DrawOpaque
	uint32_t identityPose = UINT32_MAX;
	const auto pushProjectileModel = [&](const S3DModel* model, const S3DModelPiece* piece, uint32_t teamID, const Transform& prev, const Transform& curr) {
		const uint32_t firstIndex = (piece != nullptr) ? piece->indxStart : model->indxStart;
		const uint32_t indexCount = (piece != nullptr) ? piece->indxCount : model->indxCount;
		if (indexCount == 0u || firstIndex == ~0u || model->id < 0 || static_cast<size_t>(firstIndex) + indexCount > mirroredIndxCount)
			return;
		constexpr size_t MAX_POSE = 256u;
		const size_t nPieces = static_cast<size_t>(std::max(1, model->numPieces));
		if (modelItems.size() >= (MAX_INSTANCES - MAX_GHOSTS) || packedTraCursor + nPieces + MAX_POSE + 2u > (MAX_TRANSFORMS - GHOST_TRA_RESERVE))
			return;

		uint32_t* batchId = nullptr;
		if (piece != nullptr) {
			batchId = &pieceToBatch.emplace(firstIndex, UINT32_MAX).first->second;
		} else {
			if (static_cast<size_t>(model->id) >= modelIdToBatch.size())
				modelIdToBatch.resize(model->id + 128u, UINT32_MAX);
			batchId = &modelIdToBatch[model->id];
		}
		if (*batchId == UINT32_MAX) {
			*batchId = static_cast<uint32_t>(meshBatches.size());
			meshBatches.emplace_back();
			if (*batchId >= batchPackedBpose.size())
				batchPackedBpose.resize(*batchId + 128u, UINT32_MAX);
		}
		MeshBatch& batch = meshBatches[*batchId];
		if (batch.instanceCount == 0u) {
			uint32_t pose = packedTraCursor;
			if (piece == nullptr) {
				const size_t bposeOff = transformsUploader.GetElemOffset(model);
				if (bposeOff == TransformsMemStorage::INVALID_INDEX || bposeOff + nPieces > totalTraCount)
					return;
				std::memcpy(dstTra + pose, traDataRef.data() + bposeOff, nPieces * sizeof(Transform));
				packedTraCursor += static_cast<uint32_t>(nPieces);
			} else {
				if (nPieces > MAX_POSE)
					return;
				if (identityPose == UINT32_MAX) {
					std::fill_n(dstTra + pose, MAX_POSE, Transform{});
					identityPose = pose;
					packedTraCursor += static_cast<uint32_t>(MAX_POSE);
				}
				pose = identityPose;
			}
			batch.firstIndex = firstIndex;
			batch.indexCount = indexCount;
			batchPackedBpose[*batchId] = frameTransformBase + pose;
			activeBatchIds.push_back(*batchId);
		}

		ModelItem& item = modelItems.emplace_back();
		item.batchId = *batchId;
		item.indexInBatch = batch.instanceCount++;

		VkModelInstance& inst = item.instance;
		inst.matOffset = frameTransformBase + packedTraCursor;
		dstTra[packedTraCursor++] = prev;
		dstTra[packedTraCursor++] = curr;
		inst.bposeOffset = batchPackedBpose[*batchId];
		resolveModelTextures(model, inst.tex1Slot, inst.tex2Slot, inst.ntcMatId);
		const float4 teamCol = (teamID < teamColors.size()) ? teamColors[teamID] : float4(1.0f, 1.0f, 1.0f, 1.0f);
		std::copy(&teamCol.x, &teamCol.x + 3, inst.teamColor);
		inst.teamColor[3] = std::max(1.0f, model->maxs.y);
		inst.flags = 2u | 4u | 128u | (255u << 8u) | (255u << 16u);
		inst.buildProgress = -1.0f;
		inst.normalTexSlot = VkTextureCache::FALLBACK_NORMAL;
		if (rtxPathTracingConfig > 0)
			tracedProjectiles.push_back({ static_cast<uint32_t>(modelItems.size() - 1), model, piece, Transform::Lerp(prev, curr, globalRendering->timeOffset) });
	};
	const auto pushFlyingPiece = [&](const auto& self, const CPieceProjectile* pp, const S3DModelPiece* piece, const Transform& prev, const Transform& curr) -> void {
		const Transform& bpose = piece->bposeTransform;
		const Transform relative{ bpose.r, bpose.t - pp->omp->bposeTransform.t, bpose.s };
		pushProjectileModel(pp->model, piece, pp->GetTeamID(), prev * relative, curr * relative);
		if ((pp->explFlags & PF_Recursive) == 0)
			return;
		for (const S3DModelPiece* child : piece->children)
			self(self, pp, child, prev, curr);
	};
	if (projectileDrawer != nullptr) {
		for (const auto& modelRenderer : projectileDrawer->GetModelRenderers()) {
			for (uint32_t i = 0; i < modelRenderer.GetNumObjectBins(); ++i) {
				for (const CProjectile* p : modelRenderer.GetObjectBin(i)) {
					if (p->model == nullptr || !p->HasDrawFlag(DrawFlags::SO_OPAQUE_FLAG))
						continue;
					const float3 prevPos = p->preFrameTra.t;
					if (p->piece) {
						const auto* pp = static_cast<const CPieceProjectile*>(p);
						if (pp->omp == nullptr)
							continue;
						const auto rotated = [&](const float3& pos, float angle) {
							return Transform{ CQuaternion::MakeFrom(angle * math::DEG_TO_RAD, pp->spinVec), pos };
						};
						pushFlyingPiece(pushFlyingPiece, pp, pp->omp, rotated(prevPos, pp->spinAngle), rotated(p->pos, pp->spinAngle + pp->spinSpeed));
					} else if (p->weapon) {
						const auto* wp = static_cast<const CWeaponProjectile*>(p);
						CMatrix44f m = wp->GetTransformMatrix(wp->GetProjectileType() == WEAPON_MISSILE_PROJECTILE);
						const float3 offset = m.GetPos() - wp->drawPos;
						m.SetPos(prevPos + offset);
						Transform prev = Transform::FromMatrix(m);
						Transform curr = prev;
						curr.t = p->pos + offset;
						pushProjectileModel(p->model, nullptr, wp->GetTeamID(), prev, curr);
					}
				}
			}
		}
	}
	treeIndirectCmdStart = static_cast<uint32_t>(activeBatchIds.size());
	for (const VisibleModel* vis : trees)
		pushObject(*vis, true, featureDefNormalSlots, VK_FEATURE_TREE);
	buildIndirectCmdStart = static_cast<uint32_t>(activeBatchIds.size());
	translucentBelowWater = false;
	for (const VisibleModel* vis : translucentUnits) {
		translucentBelowWater |= (vis->object->drawPos.y < vis->object->GetDrawRadius());
		pushObject(*vis, false, unitDefNormalSlots);
	}
	buildIndirectCmdCount = static_cast<uint32_t>(activeBatchIds.size()) - buildIndirectCmdStart;

	uint32_t numInstances = 0;
	for (uint32_t bId : activeBatchIds) {
		MeshBatch& b = meshBatches[bId];
		b.firstInstance = numInstances;
		numInstances += b.instanceCount;

		VkDrawIndexedIndirectCommand cmd{};
		cmd.indexCount = b.indexCount;
		cmd.instanceCount = b.instanceCount;
		cmd.firstIndex = b.firstIndex;
		cmd.vertexOffset = 0;
		cmd.firstInstance = b.firstInstance;
		cpuIndirectCmds.push_back(cmd);
	}
	if (!cpuIndirectCmds.empty())
		std::memcpy(indirectBufs[frameIdx].mapped, cpuIndirectCmds.data(), cpuIndirectCmds.size() * sizeof(VkDrawIndexedIndirectCommand));

	return static_cast<int>((modelItems.size() + MODEL_ITEMS_PER_BLOCK - 1u) / MODEL_ITEMS_PER_BLOCK);
}

void CVkRenderer::NotifyTransformsChanged()
{
	if (!initialized || initFailed)
		return;
	// The world may not be drawn for a long time
	if (changedTransforms.size() > 65536u)
		changedTransforms.assign(1, { 0u, static_cast<uint32_t>(transformsMemStorage.GetSize()) });
	transformsMemStorage.GetUpdateList().ForEachUpdated([this](size_t first, size_t count) {
		changedTransforms.emplace_back(static_cast<uint32_t>(first), static_cast<uint32_t>(first + count));
	});
}

int CVkRenderer::PrepareTransformCopies(uint32_t frameIdx)
{
	transformCopies.clear();
	if (changedTransforms.empty())
		return 0;

	std::sort(changedTransforms.begin(), changedTransforms.end());
	// Copying a few unchanged transforms in between is cheaper than another region
	constexpr uint32_t MAX_GAP = 32u;
	size_t numRanges = 1;
	for (const auto& range : changedTransforms) {
		auto& last = changedTransforms[numRanges - 1u];
		if (range.first <= last.second + MAX_GAP)
			last.second = std::max(last.second, range.second);
		else
			changedTransforms[numRanges++] = range;
	}
	changedTransforms.resize(numRanges);

	const uint32_t numStored = static_cast<uint32_t>(std::min<size_t>(transformsMemStorage.GetSize(), MAX_STORED_TRANSFORMS));
	VkDeviceSize stagingSize = 0;
	for (const auto& [first, rangeEnd] : changedTransforms) {
		const VkDeviceSize end = std::min(rangeEnd, numStored) * sizeof(Transform);
		for (VkDeviceSize begin = first * sizeof(Transform); begin < end; ) {
			const VkDeviceSize size = std::min(end - begin, TRANSFORM_COPY_SIZE);
			transformCopies.push_back(VkBufferCopy{ stagingSize, begin, size });
			stagingSize += size;
			begin += size;
		}
	}

	VkBufferObj& staging = transformStagingBufs[frameIdx];
	if (staging.size < stagingSize) {
		DestroyBuffer(ctx, staging);
		if (!CreateBuffer(ctx, std::max<VkDeviceSize>(stagingSize + stagingSize / 2u, 1u << 20u), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, staging)) {
			transformCopies.clear();
			return 0;
		}
	}
	changedTransforms.clear();
	return static_cast<int>(transformCopies.size());
}

void CVkRenderer::FillTransformCopy(uint32_t frameIdx, int copy)
{
	const VkBufferCopy& region = transformCopies[copy];
	const auto* src = reinterpret_cast<const uint8_t*>(transformsMemStorage.GetData().data());
	std::memcpy(static_cast<uint8_t*>(transformStagingBufs[frameIdx].mapped) + region.srcOffset, src + region.dstOffset, region.size);
}

void CVkRenderer::RecordTransformCopies(VkCommandBuffer cmd, uint32_t frameIdx)
{
	if (transformCopies.empty())
		return;

	VkMemoryBarrier2 barrier{};
	barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
	barrier.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
	barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	VkDependencyInfo dep{};
	dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
	dep.memoryBarrierCount = 1;
	dep.pMemoryBarriers = &barrier;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

	ctx.fn.vkCmdCopyBuffer(cmd, transformStagingBufs[frameIdx].buffer, transformBuf.buffer, static_cast<uint32_t>(transformCopies.size()), transformCopies.data());

	barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
	barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	barrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
}

void CVkRenderer::FillModelItems(uint32_t frameIdx, int block)
{
	const auto& srcTra = transformsMemStorage.GetData();
	auto* dstTra = static_cast<Transform*>(transformBuf.mapped) + GetFrameTransformBase(frameIdx);
	auto* dstInst = static_cast<VkModelInstance*>(instanceBufs[frameIdx].mapped);

	const size_t begin = static_cast<size_t>(block) * MODEL_ITEMS_PER_BLOCK;
	const size_t end = std::min(begin + MODEL_ITEMS_PER_BLOCK, modelItems.size());
	for (size_t i = begin; i < end; ++i) {
		ModelItem& item = modelItems[i];
		VkModelInstance& inst = item.instance;
		const uint32_t instanceIndex = meshBatches[item.batchId].firstInstance + item.indexInBatch;
		if (item.object == nullptr) {
			std::memcpy(dstInst + instanceIndex, &inst, sizeof(inst));
			continue;
		}

		const CSolidObject* obj = item.object;
		const CUnit* unit = item.isFeature ? nullptr : static_cast<const CUnit*>(obj);
		const CFeature* feature = item.isFeature ? static_cast<const CFeature*>(obj) : nullptr;
		const S3DModel* model = item.model;
		if (item.packedTransform != UINT32_MAX) {
			const size_t nPieces = static_cast<size_t>(std::max(1, model->numPieces));
			Transform* objTra = dstTra + item.packedTransform;
			std::memcpy(objTra, srcTra.data() + item.srcTransform, 2u * (1u + nPieces) * sizeof(Transform));
			if (!item.inMainView) {
				// ModelDrawerData does not update the transforms of objects without a draw flag
				objTra[0] = obj->preFrameTra;
				objTra[1] = Transform::FromMatrix(obj->GetTransformMatrix(true));
				const size_t pieceCount = std::min(nPieces, obj->localModel.pieces.size());
				for (size_t p = 0; p < pieceCount; ++p) {
					const LocalModelPiece& lmp = obj->localModel.pieces[p];
					const bool visible = lmp.GetScriptVisible();
					objTra[2u * (1u + p) + 0u] = visible ? lmp.GetEffectivePrevModelSpaceTransform() : Transform::Zero();
					objTra[2u * (1u + p) + 1u] = visible ? lmp.GetModelSpaceTransform() : Transform::Zero();
				}
			}
		}

		const float4 teamCol = (obj->team >= 0 && static_cast<size_t>(obj->team) < teamColors.size())
			? teamColors[obj->team]
			: CModelDrawerHelper::GetTeamColor(obj->team, 1.0f);
		std::copy(&teamCol.x, &teamCol.x + 3, inst.teamColor);
		inst.teamColor[3] = std::max(1.0f, model->maxs.y);

		const auto toByte = [](float f) { return static_cast<uint32_t>(std::clamp(f, 0.0f, 1.0f) * 255.0f + 0.5f); };
		const ModelUniformData& uni = std::as_const(modelUniformsStorage).GetObjUniformsArray(obj);
		uint32_t healthByte = 255u;
		uint32_t alphaByte = 255u;
		inst.effects[0] = uni.userDefined[6];
		if (item.isFeature) {
			alphaByte = toByte(feature->drawAlpha);
			if (feature->maxHealth > 0.0f)
				healthByte = toByte(feature->health / feature->maxHealth);
			inst.buildProgress = -1.0f - static_cast<float>(feature->id);
			inst.effects[3] = uni.userDefined[14];
			if (item.featureKind == VK_FEATURE_CRYSTAL) {
				const CrystalGlow& glow = GetCrystalGlow(feature->def);
				const float3 lightPos = obj->drawPos + float3(0.0f, (glow.size + 1.5f) * 12.0f, 0.0f);
				const float scale = glow.intensity * GetCrystalPulse(glow) * 2.0f * 255.0f;
				inst.wreck[0] = static_cast<uint32_t>(glow.color[0] * scale + 0.5f)
					| (static_cast<uint32_t>(glow.color[1] * scale + 0.5f) << 8u)
					| (static_cast<uint32_t>(glow.color[2] * scale + 0.5f) << 16u)
					| (static_cast<uint32_t>(glow.size) << 24u);
				inst.wreck[1] = std::bit_cast<uint32_t>(lightPos.x);
				inst.wreck[2] = std::bit_cast<uint32_t>(lightPos.z);
				inst.wreck[3] = static_cast<uint32_t>(std::clamp((lightPos.y + 8192.0f) * 4.0f, 0.0f, 65535.0f));
			}
		} else {
			const UnitDef* shownDef = unit->unitDef;
			const bool isEnemy = !gu->spectatingFullView && !teamHandler.AlliedAllyTeams(gu->myAllyTeam, unit->allyteam);
			if (isEnemy && shownDef->decoyDef != nullptr)
				shownDef = shownDef->decoyDef;
			if (!(isEnemy && shownDef->hideDamage) && unit->maxHealth > 0.0f)
				healthByte = toByte(unit->health / unit->maxHealth);
			inst.buildProgress = IsUnderConstruction(unit) ? std::clamp(unit->buildProgress, 0.0f, 0.999f) : -1.0f;
			inst.effects[1] = GetHighlight(uni);
			inst.effects[2] = GetCloakedness(unit);
			inst.effects[3] = obj->speed.w;
			inst.wreck[3] |= static_cast<uint32_t>(obj->id) & 0xFFFFu;
		}
		inst.flags |= (healthByte << 8u) | (alphaByte << 16u);
		std::memcpy(dstInst + instanceIndex, &inst, sizeof(inst));
	}
}

// How far the wind bends the crown of a tree in ApplyTreeVariation() of vk_common.glsl
static float3 GetTreeSway(float featureID, float simFrame)
{
	const auto fract = [](float f) { return f - std::floor(f); };
	const auto smooth = [](float f) { return f * f * (3.0f - 2.0f * f); };
	const float period = simFrame * 0.001333f;
	const auto wind = [&](float offset) {
		const float cur  = std::sin(offset + std::floor(period) * 5.0f) * 10.0f;
		const float next = std::sin(offset + (std::floor(period) + 1.0f) * 5.0f) * 10.0f;
		return mix(cur, next, smooth(fract(period)));
	};
	float3 p3 = { fract(featureID * 0.1031f), fract(featureID * 0.1030f), fract(featureID * 0.0973f) };
	p3 += float3(p3.dot(float3(p3.y, p3.z, p3.x) + 19.19f));
	const float seedX = std::clamp(fract(16.0f * fract((p3.x + p3.y) * p3.z)), 0.4f, 1.0f);
	const float seedZ = std::clamp(fract(16.0f * fract((p3.y + p3.z) * p3.x)), 0.4f, 1.0f);
	const float wave = smooth(std::abs(fract(0.02f * simFrame * seedZ / 3.0f + seedX + 0.5f) * 2.0f - 1.0f));
	return float3(wind(0.0f), 0.0f, wind(1.56f)) * (wave * 0.2f);
}

// Live animated per-piece BLASes (units) or bind-pose BLAS (features) for the hardware RT TLAS
void CVkRenderer::AddModelItemsToTlas()
{
	if (!rt.supported || cpuModelVerts.empty() || cpuModelIndcs.empty())
		return;

	const auto& traDataRef = transformsMemStorage.GetData();
	const size_t totalTraCount = transformsMemStorage.GetSize();
	const float alpha = globalRendering->timeOffset;
	// Quality PT samples real bindless tex1/tex2 and blends exact teamCol via tex1.a; Fast PT uses flat rtAlb
	const bool qualPt = (rtxPathTracingConfig >= 2);
	for (const ModelItem& item : modelItems) {
		const VkModelInstance& inst = item.instance;
		// Cloaked units cast no shadow in cus_gl4 either
		if (item.object == nullptr || (!item.isFeature && inst.effects[2] > 0.0f))
			continue;

		const CSolidObject* obj = item.object;
		const S3DModel* model = item.model;
		const float rtAlb[4] = {
			qualPt ? inst.teamColor[0] : (0.35f + 0.55f * inst.teamColor[0]),
			qualPt ? inst.teamColor[1] : (0.35f + 0.55f * inst.teamColor[1]),
			qualPt ? inst.teamColor[2] : (0.35f + 0.55f * inst.teamColor[2]),
			item.isFeature ? 0.0f : 0.08f
		};
		if (!item.isFeature) {
			// Per-piece local-space BLAS + live interpolated piece transforms -> rotating wind blades, turrets & legs animate in RT!
			const auto* pieceBlases = rt.GetOrBuildModelPieceBlases(
				ctx,
				cpuModelVerts.data(), static_cast<uint32_t>(mirroredVertCount),
				cpuModelIndcs.data(), static_cast<uint32_t>(mirroredIndxCount),
				model->indxStart, model->indxCount
			);
			if (pieceBlases == nullptr || pieceBlases->empty())
				continue;
			// Read transforms from cached CPU RAM (never read back from the uncached write-combined GPU memory!)
			const Transform worldTx = item.inMainView
				? Transform::Lerp(traDataRef[item.srcTransform + 0u], traDataRef[item.srcTransform + 1u], alpha)
				: Transform::Lerp(obj->preFrameTra, Transform::FromMatrix(obj->GetTransformMatrix(true)), alpha);
			const size_t pieceCnt = obj->localModel.pieces.size();
			for (const auto& pb : *pieceBlases) {
				if (pb.blas.deviceAddress == 0)
					continue;
				Transform pieceTx{};
				if (item.inMainView) {
					const size_t srcPOff = item.srcTransform + 2u * (1u + static_cast<size_t>(pb.pieceIdx));
					if (srcPOff + 1u >= totalTraCount)
						continue;
					pieceTx = Transform::Lerp(traDataRef[srcPOff + 0u], traDataRef[srcPOff + 1u], alpha);
				} else {
					if (pb.pieceIdx >= pieceCnt)
						continue;
					const LocalModelPiece& lmp = obj->localModel.pieces[pb.pieceIdx];
					if (!lmp.GetScriptVisible())
						continue;
					pieceTx = Transform::Lerp(lmp.GetEffectivePrevModelSpaceTransform(), lmp.GetModelSpaceTransform(), alpha);
				}
				if (pieceTx.s <= 0.0f)
					continue; // Hidden piece (e.g. retracted pop-up turret)
				const Transform fullTx = worldTx * pieceTx;
				const CMatrix44f m = fullTx.ToMatrix();
				const float mat3x4[12] = {
					m.m[0], m.m[4], m.m[8],  m.m[12],
					m.m[1], m.m[5], m.m[9],  m.m[13],
					m.m[2], m.m[6], m.m[10], m.m[14],
				};
				rt.AddInstance(
					pb.blas.deviceAddress, mat3x4, rtAlb, 0.4f, 0.5f,
					inst.tex1Slot, inst.tex2Slot, pb.blas.vertAttrBase, inst.normalTexSlot, false, static_cast<uint32_t>(obj->id + 1)
				);
			}
		} else {
			uint32_t attrBase = 0u;
			const VkDeviceAddress blasAddr = rt.GetOrBuildModelBlas(
				ctx,
				cpuModelVerts.data(), static_cast<uint32_t>(mirroredVertCount),
				cpuModelIndcs.data(), static_cast<uint32_t>(mirroredIndxCount),
				traDataRef.data(), totalTraCount, transformsUploader.GetElemOffset(model),
				model->indxStart, model->indxCount, &attrBase
			);
			if (blasAddr == 0)
				continue;
			const CMatrix44f m = obj->GetTransformMatrix(false);
			float scale = (inst.effects[3] > 0.0f) ? inst.effects[3] : 1.0f;
			float3 pos = m.GetPos();
			if (item.featureKind == VK_FEATURE_TREE) {
				if ((inst.flags & 0x40u) != 0u)
					pos = m * (GetTreeSway(static_cast<float>(obj->id), static_cast<float>(gs->frameNum) + alpha) * scale);
				const float tree = static_cast<float>(obj->id) * 0.01f;
				scale *= (tree - std::floor(tree)) * 0.2f + 0.9f; // ApplyTreeVariation in vk_common.glsl
			}
			const float mat3x4[12] = {
				m.m[0] * scale, m.m[4] * scale, m.m[8] * scale,  pos.x,
				m.m[1] * scale, m.m[5] * scale, m.m[9] * scale,  pos.y,
				m.m[2] * scale, m.m[6] * scale, m.m[10] * scale, pos.z,
			};
			rt.AddInstance(
				blasAddr, mat3x4, rtAlb, 0.8f, 0.1f,
				inst.tex1Slot, inst.tex2Slot, attrBase, inst.normalTexSlot, item.featureKind == VK_FEATURE_TREE
			);
		}
	}

	constexpr uint32_t UNOWNED = 0xFFFFFFu; // no light belongs to them
	for (const TracedProjectile& projectile : tracedProjectiles) {
		const VkModelInstance& inst = modelItems[projectile.item].instance;
		const S3DModel* model = projectile.model;
		VkDeviceAddress blasAddr = 0;
		uint32_t attrBase = 0u;
		if (projectile.piece != nullptr) {
			const auto* pieceBlases = rt.GetOrBuildModelPieceBlases(
				ctx,
				cpuModelVerts.data(), static_cast<uint32_t>(mirroredVertCount),
				cpuModelIndcs.data(), static_cast<uint32_t>(mirroredIndxCount),
				model->indxStart, model->indxCount
			);
			if (pieceBlases == nullptr)
				continue;
			const SVertexData& vert = reinterpret_cast<const SVertexData*>(cpuModelVerts.data())[cpuModelIndcs[projectile.piece->indxStart]];
			const uint32_t pieceIdx = static_cast<uint32_t>(vert.boneIDsLow[0]) + (static_cast<uint32_t>(vert.boneIDsHigh[0]) << 8u);
			const auto it = std::find_if(pieceBlases->begin(), pieceBlases->end(), [&](const VkPieceBlas& pb) { return pb.pieceIdx == pieceIdx; });
			if (it == pieceBlases->end())
				continue;
			blasAddr = it->blas.deviceAddress;
			attrBase = it->blas.vertAttrBase;
		} else {
			blasAddr = rt.GetOrBuildModelBlas(
				ctx,
				cpuModelVerts.data(), static_cast<uint32_t>(mirroredVertCount),
				cpuModelIndcs.data(), static_cast<uint32_t>(mirroredIndxCount),
				traDataRef.data(), totalTraCount, transformsUploader.GetElemOffset(model),
				model->indxStart, model->indxCount, &attrBase
			);
		}
		if (blasAddr == 0)
			continue;
		const CMatrix44f m = projectile.transform.ToMatrix();
		const float mat3x4[12] = {
			m.m[0], m.m[4], m.m[8],  m.m[12],
			m.m[1], m.m[5], m.m[9],  m.m[13],
			m.m[2], m.m[6], m.m[10], m.m[14],
		};
		const float albedo[4] = { inst.teamColor[0], inst.teamColor[1], inst.teamColor[2], 0.0f };
		rt.AddInstance(
			blasAddr, mat3x4, albedo, 0.4f, 0.5f, inst.tex1Slot, inst.tex2Slot, attrBase, inst.normalTexSlot,
			false, UNOWNED, VK_RT_MASK_PROJECTILE
		);
	}
}

bool CVkRenderer::IsDescCacheHit(VkDescriptorSet set, const uint64_t* handles, uint32_t count)
{
	for (CachedDescKey& entry : descWriteCache) {
		if (entry.set == set) {
			if (entry.count == count && std::memcmp(entry.handles, handles, count * sizeof(uint64_t)) == 0)
				return true;
			entry.count = count;
			std::memcpy(entry.handles, handles, count * sizeof(uint64_t));
			return false;
		}
	}
	CachedDescKey ne{};
	ne.set = set;
	ne.count = count;
	std::memcpy(ne.handles, handles, count * sizeof(uint64_t));
	descWriteCache.push_back(ne);
	return false;
}

void CVkRenderer::WriteComputeSet(
	VkDescriptorSet dstSet,
	VkBuffer uboBuf,
	VkImageView in0, VkImageView in1, VkImageView in2, VkImageView in3, VkImageView in4,
	VkImageView outHdr, VkImageView outLdr, VkImageView outDepth, VkImageView outNormal
)
{
	const uint64_t key[12] = {
		reinterpret_cast<uint64_t>(uboBuf),
		reinterpret_cast<uint64_t>(texCache.linearClampSampler),
		reinterpret_cast<uint64_t>(texCache.nearestClampSampler),
		reinterpret_cast<uint64_t>(in0), reinterpret_cast<uint64_t>(in1), reinterpret_cast<uint64_t>(in2),
		reinterpret_cast<uint64_t>(in3), reinterpret_cast<uint64_t>(in4),
		reinterpret_cast<uint64_t>(outHdr), reinterpret_cast<uint64_t>(outLdr),
		reinterpret_cast<uint64_t>(outDepth), reinterpret_cast<uint64_t>(outNormal)
	};
	if (IsDescCacheHit(dstSet, key, 12u))
		return;
	VkDescriptorBufferInfo uboInfo{ uboBuf, 0, sizeof(VkFrameUBO) };
	VkDescriptorImageInfo inInfos[5] = {
		{ texCache.linearClampSampler,  in0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.linearClampSampler,  in1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.linearClampSampler,  in2, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, in3, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, in4, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
	};
	VkDescriptorImageInfo outInfos[4] = {
		{ VK_NULL_HANDLE, outHdr,    VK_IMAGE_LAYOUT_GENERAL },
		{ VK_NULL_HANDLE, outLdr,    VK_IMAGE_LAYOUT_GENERAL },
		{ VK_NULL_HANDLE, outDepth,  VK_IMAGE_LAYOUT_GENERAL },
		{ VK_NULL_HANDLE, outNormal, VK_IMAGE_LAYOUT_GENERAL },
	};

	VkWriteDescriptorSet writes[10]{};
	writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[0].dstSet = dstSet; writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
	writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[0].pBufferInfo = &uboInfo;

	for (uint32_t i = 0; i < 5; ++i) {
		writes[1 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[1 + i].dstSet = dstSet; writes[1 + i].dstBinding = 1 + i; writes[1 + i].descriptorCount = 1;
		writes[1 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[1 + i].pImageInfo = &inInfos[i];
	}
	for (uint32_t i = 0; i < 4; ++i) {
		writes[6 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[6 + i].dstSet = dstSet; writes[6 + i].dstBinding = 6 + i; writes[6 + i].descriptorCount = 1;
		writes[6 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[6 + i].pImageInfo = &outInfos[i];
	}
	ctx.fn.vkUpdateDescriptorSets(ctx.device, 10, writes, 0, nullptr);
}

VkImageView CVkRenderer::RecordBloom(VkCommandBuffer cmd, uint32_t frameIdx, VkImageView source, bool ofEffects)
{
	uint32_t numSteps = ofEffects ? BLOOM_STEPS : 0u;
	const auto runStep = [&](VkImageView from, const VkImageObj& target, VkImageLayout targetLayout) {
		VkDescriptorSet set = bloomSets[frameIdx][numSteps++];
		WriteComputeSet(
			set, uboBufs[frameIdx].buffer,
			from, from, from, gDepth.view, from,
			target.view, target.view, target.view, target.view
		);
		constexpr VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		ctx.TransitionImage(cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT,
			targetLayout, VK_IMAGE_LAYOUT_GENERAL,
			stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			stage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		const VkDescriptorSet sets[2] = { texCache.bindlessSet, set };
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 2, sets, 0, nullptr);
		ctx.fn.vkCmdDispatch(cmd, (target.extent.width + 7u) / 8u, (target.extent.height + 7u) / 8u, 1u);
		ctx.TransitionImage(cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	};

	ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ofEffects ? effectGlowPipe : bloomPipe);
	runStep(source, bloomImgs[0], VK_IMAGE_LAYOUT_UNDEFINED);
	if (ofEffects)
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPipe);
	for (uint32_t i = 1u; i < BLOOM_LEVELS; ++i)
		runStep(bloomImgs[i - 1u].view, bloomImgs[i], VK_IMAGE_LAYOUT_UNDEFINED);
	for (uint32_t i = BLOOM_LEVELS - 1u; i-- > 0u; )
		runStep(bloomImgs[i + 1u].view, bloomImgs[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	return bloomImgs[0].view;
}

// The game draws beams, plasma and fire over the finished image, in colours that end at white. This adds the glow that
// such bright things have in the rest of the scene.
void CVkRenderer::RecordEffectGlow(VkCommandBuffer cmd, uint32_t frameIdx, const VkImageObj& screen, const std::vector<int32_t>& draws)
{
	constexpr VkPipelineStageFlags2 compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	constexpr VkPipelineStageFlags2 colorOutput = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	constexpr VkPipelineStageFlags2 depthTests = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	constexpr VkAccessFlags2 colorAccess = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	constexpr VkAccessFlags2 storageAccess = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

	ctx.TransitionImage(cmd, effectGlowImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		compute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, colorOutput, colorAccess);
	ctx.TransitionImage(cmd, screenDepthStencilImg.image, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		depthTests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		depthTests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

	VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	colorAtt.imageView = effectGlowImg.view;
	colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingAttachmentInfo depthAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	depthAtt.imageView = screenDepthStencilImg.view;
	depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
	ri.renderArea = { {0, 0}, effectGlowImg.extent };
	ri.layerCount = 1u;
	ri.colorAttachmentCount = 1u;
	ri.pColorAttachments = &colorAtt;
	ri.pDepthAttachment = &depthAtt;
	ri.pStencilAttachment = &depthAtt;
	ctx.fn.vkCmdBeginRendering(cmd, &ri);
	for (const int32_t drawIdx : draws)
		gl4Runtime.RecordDraw(ctx, cmd, drawIdx, effectGlowImg.format, screenDepthStencilFmt, effectGlowImg.extent, false, false, true);
	ctx.fn.vkCmdEndRendering(cmd);

	ctx.TransitionImage(cmd, effectGlowImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		colorOutput, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, compute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	const VkImageView glow = RecordBloom(cmd, frameIdx, effectGlowImg.view, true);

	ctx.TransitionImage(cmd, screen.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
		colorOutput, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, compute, storageAccess);
	VkDescriptorSet set = bloomSets[frameIdx][2u * BLOOM_STEPS];
	WriteComputeSet(
		set, uboBufs[frameIdx].buffer,
		glow, glow, glow, gDepth.view, glow,
		presentHdrImgs[frameIdx].view, presentColorImgs[frameIdx].view, glow, glow
	);
	const VkDescriptorSet sets[2] = { texCache.bindlessSet, set };
	ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, effectGlowPipe);
	ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 2, sets, 0, nullptr);
	ctx.fn.vkCmdDispatch(cmd, (screen.extent.width + 7u) / 8u, (screen.extent.height + 7u) / 8u, 1u);
	ctx.TransitionImage(cmd, screen.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, colorOutput, colorAccess);
}

void CVkRenderer::RecordLightGlow(VkCommandBuffer cmd, uint32_t frameIdx, const VkImageObj& screen)
{
	lightGlowPending = false;
	const LightGlowPC pc{ { worldViewRect.offset.x, worldViewRect.offset.y }, lastFrameWasGenerated, particlesDrawnLastRender, hasFlashLayer };
	constexpr VkPipelineStageFlags2 compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	constexpr VkPipelineStageFlags2 colorOutput = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	ctx.TransitionImage(cmd, screen.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
		colorOutput, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		compute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	constexpr VkPipelineStageFlags2 depthTests = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	ctx.TransitionImage(cmd, screenDepthStencilImg.image, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		depthTests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		depthTests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
	const VkImageView before = coveredOverlayImg.view;
	const VkImageView light = lightGlowImg.view;
	VkDescriptorSet set = bloomSets[frameIdx][2u * BLOOM_STEPS + 1u];
	WriteComputeSet(
		set, (lastFrameWasGenerated ? fgUboBufs : uboBufs)[frameIdx].buffer,
		before, particleLayerImg.view, groundFlashImg.view, gDepth.view, light,
		presentHdrImgs[frameIdx].view, presentColorImgs[frameIdx].view, light, light
	);
	const VkDescriptorSet sets[2] = { texCache.bindlessSet, set };
	ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lightGlowPipe);
	ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 2, sets, 0, nullptr);
	ctx.fn.vkCmdPushConstants(cmd, postPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
	ctx.fn.vkCmdDispatch(cmd, (worldViewRect.extent.width + 7u) / 8u, (worldViewRect.extent.height + 7u) / 8u, 1u);
	ctx.TransitionImage(cmd, screen.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		colorOutput, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
}

// The crystal lights of BAR's luaui/configs/DeferredLightsGL4config.lua
const CVkRenderer::CrystalGlow& CVkRenderer::GetCrystalGlow(const FeatureDef* def)
{
	static constexpr std::string_view PREFIX = "pilha_crystal";
	static constexpr struct { std::string_view name; float color[3]; float alpha; } COLORS[] = {
		{ "",          { 0.78f, 0.46f, 0.94f }, 0.11f  },
		{ "_violet",   { 0.8f,  0.5f,  0.95f }, 0.33f  },
		{ "_blue",     { 0.1f,  0.2f,  0.9f  }, 0.33f  },
		{ "_green",    { 0.1f,  0.8f,  0.1f  }, 0.15f  },
		{ "_lime",     { 0.4f,  1.0f,  0.2f  }, 0.15f  },
		{ "_obsidian", { 0.3f,  0.2f,  0.2f  }, 0.33f  },
		{ "_quartz",   { 0.3f,  0.3f,  0.5f  }, 0.33f  },
		{ "_orange",   { 1.0f,  0.5f,  0.0f  }, 0.11f  },
		{ "_red",      { 1.0f,  0.2f,  0.2f  }, 0.067f },
		{ "_teal",     { 0.0f,  1.0f,  1.0f  }, 0.15f  },
		{ "_team",     { 1.0f,  1.0f,  1.0f  }, 0.15f  },
	};
	static const CrystalGlow noGlow{};
	if (def == nullptr || def->id < 0)
		return noGlow;
	const size_t id = static_cast<size_t>(def->id);
	if (id < crystalGlows.size() && crystalGlows[id].size > 0.0f)
		return crystalGlows[id];

	const std::string_view name = def->name;
	if (name.size() <= PREFIX.size() || name.substr(0, PREFIX.size()) != PREFIX || name.back() < '1' || name.back() > '3')
		return noGlow;
	const std::string_view colorName = name.substr(PREFIX.size(), name.size() - PREFIX.size() - 1u);
	for (const auto& c : COLORS) {
		if (colorName != c.name)
			continue;
		if (id >= crystalGlows.size())
			crystalGlows.resize(id + 1u);
		CrystalGlow& glow = crystalGlows[id];
		std::copy(std::begin(c.color), std::end(c.color), glow.color);
		glow.intensity = c.alpha;
		glow.size = static_cast<float>(name.back() - '0');
		glow.pulseRate = (0.002f + 0.01f / glow.size) * math::TWOPI;
		return glow;
	}
	return noGlow;
}

float CVkRenderer::GetCrystalPulse(const CrystalGlow& glow)
{
	const float simFrame = static_cast<float>(std::max(0, gs->frameNum)) + globalRendering->timeOffset;
	return 0.8f + 0.2f * std::cos(simFrame * glow.pulseRate);
}

// VkDynamicLight::params[3] for vk_rtx_pathtrace_quality.comp, instead of a unit that the light belongs to
static constexpr float LIGHT_WITHOUT_SOURCE = -1.0f;

// Many lamps of units end within the unit in OpenGL. The path tracer lets their light fall on what is around it.
static constexpr float MIN_LAMP_RANGE = 60.0f;

// Moves and fades the lights like deferred_lights_gl4.vert.glsl, for vk_rtx_pathtrace_quality.comp
void CVkRenderer::AddWidgetLights()
{
	// The widget draws after the world, so these are the lights of the last frame. It draws nothing without lights.
	if (globalRendering->drawFrame - widgetLightsFrame > 1u)
		return;

	constexpr float TWO_PI = 6.2831853f;
	const float now = static_cast<float>(gs->frameNum) + globalRendering->timeOffset;
	const float moveTime = now - static_cast<float>(widgetLightsSimFrame);
	const float alpha = std::clamp(globalRendering->timeOffset, 0.0f, 1.0f);
	const float3 camPos = camera->GetPos();
	const float pixelsPerRadian = static_cast<float>(globalRendering->viewSizeY) / (2.0f * std::max(camera->GetTanHalfFov(), 0.01f));
	const auto& transforms = transformsMemStorage.GetData();
	const size_t numTransforms = transformsMemStorage.GetSize();
	const auto& uniforms = modelUniformsStorage.GetData();

	size_t first = 0;
	for (const WidgetLightGroup& group : widgetLightGroups) {
		const std::span<const WidgetLight> lights(widgetLights.data() + first, group.count);
		first += group.count;
		for (const WidgetLight& wl : lights) {
			const float radius = wl.posRadius[3] * group.radiusScale;
			float strength = wl.color[3] * group.intensityScale;
			if (!(radius > 1.0f) || !(strength > 0.0f))
				continue;

			float3 color(wl.color[0], wl.color[1], wl.color[2]);
			float3 color2(wl.color2[0], wl.color2[1], wl.color2[2]);
			Transform toWorld;
			uint32_t unitID = 0u;
			if (group.onUnits) {
				const size_t base = wl.instData[0];
				if (base + 1u >= numTransforms || wl.instData[1] >= uniforms.size() || (uniforms[wl.instData[1]].drawFlag & 0x1Fu) == 0u)
					continue;
				unitID = uniforms[wl.instData[1]].id;
				toWorld = Transform::Lerp(transforms[base], transforms[base + 1u], alpha);
				if (toWorld.t.distance(camPos) > pixelsPerRadian * radius)
					continue;
				if (wl.piece > 0u) {
					const size_t piece = base + 2u * static_cast<size_t>(wl.piece);
					if (piece + 1u >= numTransforms)
						continue;
					const Transform pieceTra = Transform::Lerp(transforms[piece], transforms[piece + 1u], alpha);
					if (pieceTra.s <= 0.0f)
						continue;
					toWorld = toWorld * pieceTra;
				}
				const CTeam* team = teamHandler.IsValidTeam(wl.instData[2] & 0xFFu) ? teamHandler.Team(wl.instData[2] & 0xFFu) : nullptr;
				if (team != nullptr) {
					const float3 teamColor(team->color[0] / 255.0f, team->color[1] / 255.0f, team->color[2] / 255.0f);
					if (std::min({ color.x, color.y, color.z }) < -0.01f) color = teamColor;
					if (std::min({ color2.x, color2.y, color2.z }) < -99.0f) color2 = teamColor;
				}
			}

			const float age = now - wl.timing[0];
			const float lifeTime = wl.timing[1];
			const float sustain = wl.timing[2];
			if (lifeTime > 0.0f) {
				strength *= (sustain > 1.0f)
					? std::clamp((lifeTime - age) / ((lifeTime == sustain) ? 0.001f : lifeTime - sustain), 0.0f, 1.0f)
					: std::clamp(std::exp(-100.0f * sustain * age), 0.0f, 1.0f);
			}

			const float colorTime = wl.color2[3];
			float share2 = 0.0f;
			if (group.onUnits) {
				if (colorTime > 0.5f) {
					share2 = 0.5f - 0.5f * std::cos(age * TWO_PI / colorTime);
				} else if (colorTime <= -1.0f) {
					const float pulse = std::max(-0.2f, std::sin(now * (2.0f / 30.0f) + static_cast<float>(unitID) * 0.1f)) + 0.2f;
					share2 = (pulse - 1.0f) / colorTime;
				}
			} else if (colorTime > 1.0f) {
				share2 = std::clamp(age / colorTime, 0.0f, 1.0f);
			} else if (colorTime > 0.0f) {
				share2 = 0.5f + 0.5f * std::cos(age * TWO_PI * colorTime);
			}
			color += (color2 - color) * share2;
			color = float3(std::max(color.x, 0.0f), std::max(color.y, 0.0f), std::max(color.z, 0.0f));
			const float peak = std::max({ color.x, color.y, color.z });

			// What OpenGL adds to a gamma encoded grey surface next to the light, and linear light that looks as bright.
			const bool blast = !group.onUnits && lifeTime > 0.0f && group.shape == WIDGET_LIGHT_POINT;
			const float glow = 1.8f * strength * peak;
			if (glow < 0.02f)
				continue;
			float irradiance = 5.0f * std::pow(glow, (group.onUnits || glow < 1.0f) ? 1.4f : 2.2f);
			irradiance /= 1.0f + irradiance * (blast ? 1.0f / 600.0f : 1.0f / 150.0f);
			const float intensity = irradiance / 4.5f; // DYNAMIC_LIGHT_GAIN in vk_linear_light.glsl

			float3 pos(wl.posRadius[0], wl.posRadius[1], wl.posRadius[2]);
			const float3 vec2(wl.posRadius2[0], wl.posRadius2[1], wl.posRadius2[2]);
			float3 dirOrEnd;
			float shape = 0.0f;
			float cosInner = 0.0f;
			if (group.shape == WIDGET_LIGHT_POINT) {
				const float mode = wl.posRadius2[3];
				if (mode == 0.0f) {
					pos += vec2 * moveTime;
				} else if (mode < 0.0f) {
					const float3 phase = vec2 * (age * 0.2094395f);
					pos += float3(std::sin(phase.x), std::sin(phase.y), std::sin(phase.z)) * -mode;
				} else {
					pos += vec2 * (age + age * age * (mode - 1.0f));
				}
			} else if (group.shape == WIDGET_LIGHT_BEAM) {
				dirOrEnd = toWorld * vec2;
			} else {
				if (!group.onUnits)
					pos += vec2 * moveTime;
				dirOrEnd = toWorld.r.Rotate(vec2);
				if (dirOrEnd.SqLength() < 1e-6f)
					continue;
				dirOrEnd.ANormalize();
				shape = std::clamp(std::cos(wl.posRadius2[3]), 0.01f, 0.9995f);
				cosInner = 1.0f - (1.0f - shape) * 0.35f;
			}
			pos = toWorld * pos;

			float3 center = pos;
			float viewRadius = std::max(radius * 1.15f, group.onUnits ? MIN_LAMP_RANGE : 0.0f);
			if (group.shape == WIDGET_LIGHT_BEAM) {
				center = (pos + dirOrEnd) * 0.5f;
				viewRadius += pos.distance(center);
			}
			const float dist = std::max(center.distance(camPos) - viewRadius, 1.0f);
			const float pixels = radius * pixelsPerRadian / dist;
			if (!(pixels > 1.5f) || !camera->InView(center, viewRadius))
				continue;

			float emitter = std::clamp(radius * 0.02f, 1.5f, 8.0f);
			if (blast)
				emitter = std::clamp(radius * 0.08f, 3.0f, 60.0f);
			if (group.shape == WIDGET_LIGHT_BEAM) {
				emitter = std::clamp(radius * 0.05f, 1.0f, 4.0f);
				shape = -emitter;
			}

			RankedLight rl{};
			VkDynamicLight& light = rl.light;
			light.posRadius[0] = pos.x;
			light.posRadius[1] = pos.y;
			light.posRadius[2] = pos.z;
			light.posRadius[3] = radius * 1.15f;
			light.colorIntensity[0] = color.x / peak;
			light.colorIntensity[1] = color.y / peak;
			light.colorIntensity[2] = color.z / peak;
			light.colorIntensity[3] = intensity * std::min((pixels - 1.5f) * 0.5f, 1.0f);
			light.dirSpot[0] = dirOrEnd.x;
			light.dirSpot[1] = dirOrEnd.y;
			light.dirSpot[2] = dirOrEnd.z;
			light.dirSpot[3] = shape;
			light.params[0] = emitter;
			// The widget lights models more, or not at all
			light.params[1] = (group.shape == WIDGET_LIGHT_CONE) ? cosInner : std::min(std::pow(std::max(1.0f + 2.0f * wl.factors[0], 0.0f), 2.2f) * (1.0f / 2.1f), 5.0f);
			light.params[2] = std::clamp(wl.factors[2], 0.0f, 4.0f);
			if (!group.onUnits || group.shape == WIDGET_LIGHT_CONE) {
				// The factors of deferred_lights_gl4.frag.glsl
				light.encoded[0] = 1.8f * strength * color.x;
				light.encoded[1] = 1.8f * strength * color.y;
				light.encoded[2] = 1.8f * strength * color.z;
				light.encoded[3] = light.params[2] * (0.2f / 1.8f);
				if (group.shape != WIDGET_LIGHT_CONE)
					light.posRadius[3] = radius;
			}
			light.params[3] = group.onUnits ? static_cast<float>(unitID + 1u) : 0.0f;
			rl.priority = light.colorIntensity[3] * light.posRadius[3] / (1.0f + dist * 0.0018f);
			if (group.onUnits && group.shape == WIDGET_LIGHT_POINT) {
				light.dirSpot[0] = light.posRadius[3]; // see GameRange()
				light.posRadius[3] = std::max(light.posRadius[3], MIN_LAMP_RANGE);
			}
			if (!std::isfinite(rl.priority + pos.x + pos.y + pos.z + dirOrEnd.x + dirOrEnd.y + dirOrEnd.z))
				continue;
			rankedLights.push_back(rl);

			// Muzzle flashes have a shorter sustain, and only what burns leaves embers
			if (blast && radius >= 160.0f && sustain >= 3.0f && glow > 0.5f && color.x >= std::max(color.y, color.z) && embers.size() < 64u
			 && CGround::GetHeightReal(pos.x, pos.z, false) > 0.0f
			 && std::none_of(embers.begin(), embers.end(), [&](const Ember& ember) { return ember.startFrame == wl.timing[0] && ember.pos.SqDistance2D(pos) < 100.0f; }))
				embers.push_back({ pos, radius, wl.timing[0] });
		}
	}
}

static bool IsProjectileVisible(const CProjectile* p)
{
	if (p->alwaysVisible || gu->spectatingFullView)
		return true;
	const int allyTeam = p->GetAllyteamID();
	if (teamHandler.IsValidAllyTeam(allyTeam) && teamHandler.Ally(allyTeam, gu->myAllyTeam))
		return true;
	return (losHandler != nullptr) && losHandler->InLos(p, gu->myAllyTeam);
}

void CVkRenderer::AddFlame(const float3& origin, const float3& pos, float strength)
{
	constexpr float CELL_SIZE = 80.0f;
	const auto cell = [](float coor) { return static_cast<uint64_t>(static_cast<int64_t>(std::floor(coor / CELL_SIZE)) & 0xFFFFF); };
	Fire& fire = fires[cell(origin.x) | (cell(origin.y * 0.5f) << 20u) | (cell(origin.z) << 40u)];
	fire.posSum += pos * strength;
	fire.strength += strength;
}

void CVkRenderer::QueueFire(float fireType, const FireParticle* particles, uint32_t count)
{
	const float now = static_cast<float>(gs->frameNum) + globalRendering->timeOffset;
	for (const FireParticle& p : std::span(particles, count)) {
		const float age = now - p.posBirth[3];
		if (p.type != fireType || age < 0.0f || age >= p.velLife[3])
			continue;
		// About what the vertex shaders of both effects do
		const float t = age / p.velLife[3];
		const float moved = (1.0f - std::exp(-0.12f * age)) / 0.12f;
		const float3 origin(p.posBirth);
		const float size = p.size * (1.0f + t);
		const float alpha = p.tintAlpha[3] * std::min(t * 8.0f, 1.0f) * std::min((1.0f - t) * 2.5f, 1.0f);
		AddFlame(origin, origin + float3(p.velLife) * moved, alpha * size * size);
	}
}

void CVkRenderer::AddFireLights()
{
	// The engine's own effects show fire with few textures
	if (fireTextures.empty() && projectileDrawer != nullptr && projectileDrawer->textureAtlas != nullptr) {
		for (const auto& [name, entry] : projectileDrawer->textureAtlas->GetTextures()) {
			const std::string lowerName = StringToLower(name);
			if (lowerName.find("flame") != std::string::npos || lowerName.find("fire") != std::string::npos)
				fireTextures.push_back(projectileDrawer->textureAtlas->GetTexturePtr(name));
		}
	}

	for (const CProjectile* p : projectileHandler.GetActiveProjectiles(false)) {
		if (p == nullptr || p->deleteMe || p->GetClass() != CSimpleParticleSystem::StaticClass())
			continue;
		const auto* particles = static_cast<const CSimpleParticleSystem*>(p);
		if (std::find(fireTextures.begin(), fireTextures.end(), particles->GetParticleTexture()) == fireTextures.end() || !IsProjectileVisible(p))
			continue;
		float3 center;
		const float brightness = particles->GetBrightness(center);
		if (brightness > 0.0f)
			AddFlame(center, center, brightness);
	}

	const float now = static_cast<float>(gs->frameNum) + globalRendering->timeOffset;
	for (const auto& [cell, fire] : fires) {
		const float phase = static_cast<float>(cell % 6283u) * 0.001f;
		const float flicker = 1.0f + 0.12f * std::sin(now * 0.9f + phase) + 0.08f * std::sin(now * 2.3f + 2.0f * phase);
		const float strength = 0.6f * fire.strength * flicker;
		const float range = std::clamp(3.5f * std::sqrt(strength), 60.0f, 450.0f);
		const float3 pos = fire.posSum / fire.strength;
		if (strength < 20.0f || !camera->InView(pos, range))
			continue;
		RankedLight rl{};
		rl.light.posRadius[0] = pos.x;
		rl.light.posRadius[1] = pos.y;
		rl.light.posRadius[2] = pos.z;
		rl.light.posRadius[3] = range;
		rl.light.colorIntensity[0] = 1.0f;
		rl.light.colorIntensity[1] = 0.52f;
		rl.light.colorIntensity[2] = 0.17f;
		const float core = range * 0.23f; // see GetLightCore()
		rl.light.colorIntensity[3] = std::min(strength / (4.5f * core * core), 0.6f);
		rl.light.params[0] = std::clamp(range * 0.1f, 6.0f, 40.0f);
		rl.light.params[1] = 1.0f;
		rl.light.params[2] = 1.0f;
		for (int i = 0; i < 3; ++i)
			rl.light.encoded[i] = 0.4f * rl.light.colorIntensity[3] * rl.light.colorIntensity[i];
		rl.light.encoded[3] = 0.3f;
		rl.light.params[3] = LIGHT_WITHOUT_SOURCE;
		rl.priority = rl.light.colorIntensity[3] * range / (1.0f + pos.distance(camera->GetPos()) * 0.0018f);
		rankedLights.push_back(rl);
	}

	// The lights above end close to their flames. All flames of an area together light what is further away.
	constexpr uint64_t GROUP_CELLS = 12u;
	for (const auto& [cell, fire] : fires) {
		Fire& group = fireGroups[((cell & 0xFFFFFu) / GROUP_CELLS) | (((cell >> 40u) / GROUP_CELLS) << 32u)];
		group.posSum += fire.posSum;
		group.strength += fire.strength;
	}
	for (const auto& [cell, group] : fireGroups) {
		const float phase = static_cast<float>(cell % 6283u) * 0.001f;
		const float strength = 0.6f * group.strength * (1.0f + 0.05f * std::sin(now * 0.7f + phase) + 0.04f * std::sin(now * 1.9f + 2.0f * phase));
		if (strength < 20.0f)
			continue;
		const float range = std::min(10.0f * std::sqrt(strength), 2000.0f);
		// Above the crowns of burning trees, which would keep most of the light to themselves
		const float3 pos = group.posSum / group.strength + float3(0.0f, range * 0.06f, 0.0f);
		if (!camera->InView(pos, range))
			continue;
		RankedLight rl{};
		rl.light.posRadius[0] = pos.x;
		rl.light.posRadius[1] = pos.y;
		rl.light.posRadius[2] = pos.z;
		rl.light.posRadius[3] = range;
		rl.light.colorIntensity[0] = 1.0f;
		rl.light.colorIntensity[1] = 0.52f;
		rl.light.colorIntensity[2] = 0.17f;
		const float core = range * 0.23f; // see GetLightCore()
		rl.light.colorIntensity[3] = 1.4f * std::pow(lastRealFrameUbo.linearSunMap[3], 1.5f) * strength / (4.5f * core * core);
		rl.light.params[0] = range * 0.06f;
		rl.light.params[1] = 1.0f;
		rl.light.params[2] = 0.4f;
		rl.light.params[3] = LIGHT_WITHOUT_SOURCE;
		rl.priority = rl.light.colorIntensity[3] * range / (1.0f + pos.distance(camera->GetPos()) * 0.0018f);
		rankedLights.push_back(rl);
	}
	fireGroups.clear();
	fires.clear();
}

void CVkRenderer::AddEmberLights()
{
	const float now = static_cast<float>(gs->frameNum) + globalRendering->timeOffset;
	const auto lifeTime = [](const Ember& ember) { return std::clamp(10.0f + ember.radius * 0.11f, 24.0f, 75.0f); };
	std::erase_if(embers, [&](const Ember& ember) { return now < ember.startFrame - 1.0f || now >= ember.startFrame + lifeTime(ember); });

	for (const Ember& ember : embers) {
		const float age = std::clamp((now - ember.startFrame) / lifeTime(ember), 0.0f, 1.0f);
		const float3 pos = ember.pos + float3(0.0f, ember.radius * 0.1f * (age - 1.0f), 0.0f);
		if (!camera->InView(pos, ember.radius))
			continue;
		RankedLight rl{};
		rl.light.posRadius[0] = pos.x;
		rl.light.posRadius[1] = pos.y;
		rl.light.posRadius[2] = pos.z;
		rl.light.posRadius[3] = ember.radius * 0.85f;
		rl.light.colorIntensity[0] = 1.0f;
		rl.light.colorIntensity[1] = mix(0.55f, 0.24f, std::sqrt(age));
		rl.light.colorIntensity[2] = mix(0.20f, 0.04f, std::sqrt(age));
		rl.light.colorIntensity[3] = 0.9f * std::exp(-3.0f * age) * (1.0f - age);
		rl.light.params[0] = std::clamp(ember.radius * 0.06f, 4.0f, 50.0f);
		rl.light.params[1] = 1.7f;
		rl.light.params[2] = 0.5f;
		rl.light.params[3] = LIGHT_WITHOUT_SOURCE;
		rl.priority = rl.light.colorIntensity[3] * rl.light.posRadius[3] / (1.0f + pos.distance(camera->GetPos()) * 0.0018f);
		rankedLights.push_back(rl);
	}
}

uint32_t CVkRenderer::GatherDynamicLights(uint32_t frameIdx, bool includeUnitLights, bool highRecoilLights, bool linearLight, uint32_t* outSpotCount)
{
	if (outSpotCount != nullptr)
		*outSpotCount = 0u;
	if (dynLightBufs[frameIdx].mapped == nullptr || camera == nullptr)
		return 0u;

	std::vector<RankedLight>& candidates = rankedLights;
	candidates.clear();
	candidates.reserve(2048);

	const float3 camPos = camera->GetPos();
	const float rangeScale = includeUnitLights ? (highRecoilLights ? 0.95f : 0.85f) : 1.0f;
	const float intScale   = includeUnitLights ? (highRecoilLights ? 0.65f : 0.48f) : 0.40f;
	float owner = 0.0f; // of the next light in linear mode, which doesn't cast shadows of it
	float unitLightScale = 1.0f;

	const auto addLight = [&](
		const float3& posA, float radius, const float3& col, float intensity, float prioBoost,
		const float3& dirOrPosB, float typeW, float areaEmitR, float cosInner, float volStr, float bounceBoost
	) {
		const float effRadius = (radius >= 140.0f) ? radius : (radius * rangeScale);
		const float effInt    = intensity * intScale * unitLightScale;
		if (effInt <= 0.02f || effRadius <= 5.0f)
			return;
		float3 cullCenter = posA;
		float cullRadius  = effRadius * 1.25f;
		if (typeW < -1e-4f) {
			cullCenter = (posA + dirOrPosB) * 0.5f;
			cullRadius = effRadius + posA.distance(dirOrPosB) * 0.55f;
		}
		if (effRadius >= 450.0f) {
			cullRadius = std::max(cullRadius, std::max(radius * 1.6f, 3200.0f));
		}
		if (!camera->InView(cullCenter, cullRadius))
			return;

		const float dist = cullCenter.distance(camPos);
		const float prio = (effInt * effRadius * prioBoost) / (1.0f + dist * 0.0018f);
		RankedLight rl{};
		rl.light.posRadius[0] = posA.x;
		rl.light.posRadius[1] = posA.y;
		rl.light.posRadius[2] = posA.z;
		rl.light.posRadius[3] = effRadius;
		rl.light.colorIntensity[0] = std::clamp(col.x, 0.0f, 3.0f);
		rl.light.colorIntensity[1] = std::clamp(col.y, 0.0f, 3.0f);
		rl.light.colorIntensity[2] = std::clamp(col.z, 0.0f, 3.0f);
		rl.light.colorIntensity[3] = std::clamp(effInt, 0.0f, linearLight ? 200.0f : 24.0f);
		rl.light.dirSpot[0] = dirOrPosB.x;
		rl.light.dirSpot[1] = dirOrPosB.y;
		rl.light.dirSpot[2] = dirOrPosB.z;
		rl.light.dirSpot[3] = typeW;
		rl.light.params[0]  = std::clamp(areaEmitR, 2.5f, linearLight ? 160.0f : 18.0f);
		rl.light.params[1]  = (linearLight && typeW <= 1e-4f) ? 1.0f : cosInner;
		rl.light.params[2]  = std::clamp(volStr, 0.0f, 3.0f);
		rl.light.params[3]  = linearLight ? owner : std::clamp(bounceBoost, 0.5f, 3.0f);
		rl.priority = prio;
		candidates.push_back(rl);
	};

	const auto tryAddPoint = [&](const float3& pos, float radius, const float3& col, float intensity, float prioBoost,
		float volStr = 1.0f, float bounceBoost = 1.15f) {
		addLight(pos, radius, col, intensity, prioBoost, float3(0.0f, 0.0f, 0.0f), 0.0f,
			std::clamp(radius * 0.045f, 2.5f, 9.0f), 0.0f, volStr, bounceBoost);
	};

	const auto tryAddSpot = [&](const float3& pos, const float3& dir, float cosOuter, float cosInner,
		float radius, const float3& col, float intensity, float prioBoost, float volStr = 1.15f) {
		float3 d = dir;
		const float lenSq = d.SqLength();
		if (lenSq < 1e-4f)
			return;
		d /= std::sqrt(lenSq);
		addLight(pos, radius, col, intensity, prioBoost, d, cosOuter,
			std::clamp(radius * 0.045f, 3.0f, 9.0f), cosInner, volStr, 1.20f);
	};

	const auto tryAddCapsule = [&](const float3& posA, const float3& posB, float capsuleR,
		float radius, const float3& col, float intensity, float prioBoost, float volStr = 1.45f) {
		addLight(posA, radius, col, intensity, prioBoost, posB, -std::clamp(capsuleR, 3.0f, 14.0f),
			std::clamp(capsuleR, 3.0f, 14.0f), 0.0f, volStr, 1.45f);
	};

	// The widget has better ones for explosions, projectiles and units
	const bool useWidgetLights = linearLight && widgetLightsActive;
	if (useWidgetLights) {
		AddWidgetLights();
		AddEmberLights();
	}
	if (linearLight)
		AddFireLights();
	if (!useWidgetLights) {
		// 1. All active Ground Flashes (explosions, muzzle flashes, nukes, plasma impacts, seismic rings!)
		const double nowSecs = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
		for (const CGroundFlash* gf : projectileHandler.groundFlashes) {
			if (gf == nullptr)
				continue;
			if (!gf->alwaysVisible && !gu->spectatingFullView
			 && (losHandler == nullptr || !losHandler->InAirLos(gf, gu->myAllyTeam)))
				continue;
			float3 col;
			float radius = 0.0f;
			float intensity = 0.0f;
			if (gf->GetLightParams(col, radius, intensity)) {
				const float blastBoost = std::clamp(radius / 140.0f, 1.0f, 6.5f);
				const float flashInt = (intensity * 2.4f * blastBoost) / std::max(intScale, 0.25f);
				const float3 liftPos = gf->pos + float3(0.0f, std::clamp(radius * 0.045f, 16.0f, 44.0f), 0.0f);
				if (radius >= 450.0f) {
					// Record/refresh 500ms cubic-out nuclear afterglow (Commander death / Nuke)
					bool merged = false;
					for (NuclearAfterglow& ag : nuclearAfterglows) {
						const float dx = gf->pos.x - ag.pos[0];
						const float dy = gf->pos.y - ag.pos[1];
						const float dz = gf->pos.z - ag.pos[2];
						if (dx * dx + dy * dy + dz * dz < 140.0f * 140.0f) {
							if (radius > ag.radius) ag.radius = radius;
							if (flashInt >= ag.peakIntensity * 0.65f) {
								ag.peakIntensity = std::max(ag.peakIntensity, flashInt);
								ag.color[0] = col.x; ag.color[1] = col.y; ag.color[2] = col.z;
								ag.startSecs = nowSecs;
							}
							merged = true;
							break;
						}
					}
					if (!merged && nuclearAfterglows.size() < 8u) {
						NuclearAfterglow ag{};
						ag.pos[0] = gf->pos.x; ag.pos[1] = gf->pos.y; ag.pos[2] = gf->pos.z;
						ag.radius = radius;
						ag.color[0] = col.x; ag.color[1] = col.y; ag.color[2] = col.z;
						ag.peakIntensity = flashInt;
						ag.startSecs = nowSecs;
						nuclearAfterglows.push_back(ag);
					}
					continue;
				}
				addLight(
					liftPos,
					radius * 1.45f, col, flashInt, 4.5f,
					float3(0.0f, 0.0f, 0.0f), 0.0f,
					std::clamp(radius * 0.006f, 2.5f, 5.5f), 0.0f, 2.0f, 1.9f
				);
			}
		}
		for (size_t i = 0; i < nuclearAfterglows.size(); ) {
			const NuclearAfterglow& ag = nuclearAfterglows[i];
			const double age = nowSecs - ag.startSecs;
			if (age >= 0.50 || age < -0.50 || ag.radius <= 1.0f) {
				nuclearAfterglows[i] = nuclearAfterglows.back();
				nuclearAfterglows.pop_back();
				continue;
			}
			const float u = std::clamp(static_cast<float>(age / 0.50), 0.0f, 1.0f);
			const float inv = 1.0f - u;
			const float decay = inv * inv * inv; // smooth cubic-out over 500ms
			const float3 agPos(ag.pos[0], ag.pos[1] + std::clamp(ag.radius * 0.045f, 16.0f, 44.0f), ag.pos[2]);
			const float agRad = std::max(ag.radius * 2.0f, 3000.0f);
			addLight(
				agPos, agRad, float3(ag.color[0], ag.color[1], ag.color[2]), ag.peakIntensity * decay, 5.0f,
				float3(0.0f, 0.0f, 0.0f), 0.0f,
				std::clamp(ag.radius * 0.006f, 2.5f, 5.5f), 0.0f, 2.0f, 1.9f
			);
			++i;
		}

		// 2. All active Weapon Projectiles (TRUE CAPSULE beamlasers & lightning bolts + bright plasma, missiles, flames & D-Gun!)
		const auto& projs = projectileHandler.GetSyncedProjectiles();
		for (const CProjectile* p : projs) {
			if (p == nullptr || !p->weapon || p->deleteMe || !IsProjectileVisible(p))
				continue;
			const auto* wp = static_cast<const CWeaponProjectile*>(p);
			const WeaponDef* wd = wp->GetWeaponDef();
			if (wd == nullptr)
				continue;

			float3 col = wd->visuals.color;
			if (col.SqLength() < 0.01f)
				col = float3(1.0f, 0.72f, 0.30f);

			const uint32_t pType = p->GetProjectileType();
			const float baseIntensity = std::clamp(wd->intensity, 0.55f, 2.8f) * 1.35f;
			const float flare = std::max(wd->visuals.laserflaresize, wd->visuals.thickness);

			if (pType == WEAPON_LIGHTNING_PROJECTILE) {
				// Full start->target glowing electric lightning capsule!
				const float rad = std::clamp(115.0f + flare * 14.0f, 115.0f, 220.0f);
				tryAddCapsule(
					wp->GetStartPos() + float3(0.0f, 8.0f, 0.0f),
					wp->GetTargetPos() + float3(0.0f, 10.0f, 0.0f),
					6.0f, rad, col * 1.15f, baseIntensity * 1.35f, 2.8f, 1.70f
				);
			} else if (pType == WEAPON_BEAMLASER_PROJECTILE || pType == WEAPON_LARGEBEAMLASER_PROJECTILE) {
				// Full start->target continuous glowing laser beam capsule illuminating everything underneath!
				const float rad = std::clamp(105.0f + flare * 12.0f + (wd->largeBeamLaser ? 95.0f : 0.0f), 105.0f, 290.0f);
				const float boost = wd->largeBeamLaser ? 1.85f : 1.25f;
				tryAddCapsule(
					wp->GetStartPos() + float3(0.0f, 6.0f, 0.0f),
					wp->GetTargetPos() + float3(0.0f, 8.0f, 0.0f),
					wd->largeBeamLaser ? 10.0f : 5.5f, rad, col, baseIntensity * boost, 2.7f, 1.80f
				);
			} else if (pType == WEAPON_LASER_PROJECTILE) {
				const float rad = std::clamp(95.0f + flare * 11.0f, 95.0f, 210.0f);
				tryAddPoint(p->drawPos + float3(0.0f, 9.0f, 0.0f), rad, col, baseIntensity * 1.25f, 2.3f, 1.30f, 1.35f);
			} else if (pType == WEAPON_FIREBALL_PROJECTILE || pType == WEAPON_FLAME_PROJECTILE) {
				tryAddPoint(p->drawPos + float3(0.0f, 12.0f, 0.0f), 125.0f, float3(1.15f, 0.50f, 0.12f), 1.35f, 2.2f, 1.55f, 1.50f);
			} else {
				const float rad = std::clamp(88.0f + flare * 9.0f + (wd->targetable ? 115.0f : 0.0f), 88.0f, 240.0f);
				tryAddPoint(p->drawPos + float3(0.0f, 9.0f, 0.0f), rad, col, baseIntensity * 1.15f, 2.2f, 1.25f, 1.30f);
			}
		}

		// 2b. Unsynced CBitmapMuzzleFlame emitters (Commander spawn beam/burst, explosion flares, muzzle flashes)
		{
			uint32_t unsyncedEmitted = 0u;
			const auto& uProjs = projectileHandler.GetActiveProjectiles(false);
			for (const CProjectile* p : uProjs) {
				if (unsyncedEmitted >= 256u)
					break;
				if (p == nullptr || p->deleteMe || !IsProjectileVisible(p))
					continue;
				float3 posA, posB, col;
				float rad = 0.0f, inten = 0.0f;
				bool isCap = false;
				if (!p->GetDynamicLightParams(posA, posB, col, rad, inten, isCap))
					continue;
				const float effI = (inten * 1.45f) / std::max(intScale, 0.30f);
				if (isCap) {
					tryAddCapsule(posA, posB, std::clamp(rad * 0.008f, 3.0f, 5.5f), rad, col, effI, 3.6f, 1.85f);
				} else {
					addLight(posA, rad, col, effI, 3.2f, float3(0.0f, 0.0f, 0.0f), 0.0f,
						std::clamp(rad * 0.03f, 2.5f, 7.0f), 0.0f, 1.65f, 1.60f);
				}
				++unsyncedEmitted;
			}
		}
	}

	// 3. RecoilLights Unit & Building Emitters + Always-On Commander Spotlights
	{
		const float simSecs = (static_cast<float>(std::max(0, gs->frameNum)) + globalRendering->timeOffset) / static_cast<float>(GAME_SPEED);
		const float headDistSq = highRecoilLights ? (2200.0f * 2200.0f) : (1650.0f * 1650.0f);
		// Meant for gamma encoded colours. Next to a building, this is about as bright as sunlight in linear ones.
		if (linearLight)
			unitLightScale = 0.06f;

		float3 lightTeamCols[MAX_TEAMS];
		const int nTeams = std::min<int>(teamHandler.ActiveTeams(), MAX_TEAMS);
		for (int t = 0; t < nTeams; ++t) {
			float3 tc(0.35f, 0.78f, 1.0f);
			if (const CTeam* tm = teamHandler.Team(t)) {
				tc = float3(tm->color[0] / 255.0f, tm->color[1] / 255.0f, tm->color[2] / 255.0f);
				const float peak = std::max(tc.x, std::max(tc.y, tc.z));
				if (peak < 0.45f)
					tc = tc * 0.6f + float3(0.28f, 0.55f, 0.85f);
			}
			lightTeamCols[t] = tc;
		}

		for (const CUnit* u : CUnitDrawer::GetUnsortedUnits()) {
			if (u == nullptr || u->isDead)
				continue;
			if ((u->drawFlag & (DrawFlags::SO_OPAQUE_FLAG | DrawFlags::SO_ALPHAF_FLAG)) == 0)
				continue;
			const UnitDef* ud = u->unitDef;
			if (ud == nullptr)
				continue;
			// Match tooltip/Lua/AI decoy and hideDamage masking for non-allied enemy units.
			const bool isEnemy = !gu->spectatingFullView && !teamHandler.AlliedAllyTeams(gu->myAllyTeam, u->allyteam);
			if (isEnemy && ud->decoyDef != nullptr)
				ud = ud->decoyDef;
			const bool hideDmg = isEnemy && ud->hideDamage;

			bool isCommander = false;
			if (ud->id >= 0) {
				const size_t uid = static_cast<size_t>(ud->id);
				if (uid >= unitDefIsCommander.size())
					unitDefIsCommander.resize(uid + 128u, 2u);
				if (unitDefIsCommander[uid] == 2u)
					unitDefIsCommander[uid] = (ud->customParams.find("iscommander") != ud->customParams.end()) ? 1u : 0u;
				isCommander = (unitDefIsCommander[uid] != 0u);
			} else {
				isCommander = (ud->customParams.find("iscommander") != ud->customParams.end());
			}
			if (!includeUnitLights && !isCommander)
				continue;
			if (useWidgetLights && isCommander)
				continue;
			owner = static_cast<float>(u->id + 1);

			const float3 mid = u->drawMidPos;
			const float uRad = std::max(u->radius, 12.0f);
			const float3 upVec = (u->updir.SqLength() > 0.01f) ? float3(u->updir.x, u->updir.y, u->updir.z) : float3(0.0f, 1.0f, 0.0f);
			const float3 fwdVec = (u->frontdir.SqLength() > 0.01f) ? float3(u->frontdir.x, u->frontdir.y, u->frontdir.z) : float3(0.0f, 0.0f, 1.0f);

			const float3 teamCol = (u->team >= 0 && u->team < nTeams) ? lightTeamCols[u->team] : float3(0.35f, 0.78f, 1.0f);

			if (isCommander) {
				float3 spotPos = mid + upVec * (uRad * 0.55f) + fwdVec * (uRad * 0.50f);
				float3 spotFwd = fwdVec;
				if (u->script != nullptr) {
					const LocalModelPiece* headPiece = nullptr;
					const LocalModelPiece* torsoPiece = nullptr;
					for (const LocalModelPiece* lmp : u->script->pieces) {
						if (lmp == nullptr || lmp->original == nullptr)
							continue;
						if (lmp->original->name == "head") {
							headPiece = lmp;
							break;
						}
						if (lmp->original->name == "torso" && torsoPiece == nullptr) {
							torsoPiece = lmp;
						}
					}
					const LocalModelPiece* usePiece = headPiece ? headPiece : torsoPiece;
					if (usePiece != nullptr) {
						const CMatrix44f worldMat = u->GetTransformMatrix(false) * usePiece->GetModelSpaceMatrix();
						spotPos = worldMat * float3(0.0f, 2.2f, 0.0f);
						float3 pieceFwd = worldMat.Mul(float3(0.0f, 0.0f, 1.0f)) - worldMat.GetPos();
						if (pieceFwd.SqLength() > 1e-4f)
							spotFwd = pieceFwd.ANormalize();
					}
				}
				float3 spotDir = spotFwd - upVec * 0.38f;
				if (spotDir.SqLength() > 1e-4f)
					spotDir.ANormalize();
				// Modest forward offset from head piece so spotlight illuminates ground & cone clearly without clipping into armcom
				spotPos += spotDir * std::max(8.0f, uRad * 0.35f);
				const float cmdSpotBaseInt = 2.4f / std::max(intScale, 0.25f);
				const float cmdSpotBaseRad = 260.0f / std::max(rangeScale, 0.5f);
				const float3 heroCol = teamCol * 0.35f + float3(0.82f, 0.88f, 0.96f);
				tryAddSpot(spotPos, spotDir, 0.913f, 0.974f, cmdSpotBaseRad,
					heroCol, cmdSpotBaseInt, 4.0f, 1.25f);
				if (!includeUnitLights)
					continue;
				tryAddPoint(mid + upVec * (uRad * 0.68f), std::clamp(115.0f + uRad * 1.2f, 115.0f, 200.0f),
					heroCol, 0.65f, 1.80f, 0.45f, 1.05f);
				continue;
			}

			// Under-construction holographic emerald build glow
			if (u->beingBuilt && u->buildProgress < 0.99f) {
				const float pulse = 0.82f + 0.18f * std::sin(simSecs * 5.2f + static_cast<float>(u->id) * 1.7f);
				tryAddPoint(mid + upVec * (uRad * 0.48f), std::clamp(95.0f + uRad * 1.85f, 95.0f, 250.0f),
					float3(0.20f, 1.35f, 0.92f), 0.92f * pulse, 1.45f, 0.80f, 1.15f);
				continue;
			}

			// Burning / heavily damaged unit flickering fire light (suppressed when hideDamage hides enemy health)
			if (!hideDmg && u->maxHealth > 1.0f && u->health > 0.0f && u->health < u->maxHealth * 0.45f) {
				const float dmgFrac = 1.0f - (u->health / (u->maxHealth * 0.45f));
				const float flicker = 0.72f + 0.28f * std::sin(simSecs * 13.7f + static_cast<float>(u->id) * 3.1f)
					* std::cos(simSecs * 8.3f + static_cast<float>(u->id));
				tryAddPoint(mid + upVec * (uRad * 0.58f), std::clamp(88.0f + uRad * 1.65f, 88.0f, 230.0f),
					float3(1.55f, 0.50f, 0.10f), (0.62f + 0.62f * dmgFrac) * flicker, 1.75f, 0.90f, 1.15f);
			}

			const float energyOut = ud->resourceMake.energy + ud->makesResources.energy;
			const bool isFusion = (energyOut >= 450.0f);
			const bool isEnergyConv = (ud->makesResources.metal > 0.05f && ud->upkeep.energy > 10.0f);
			const bool isEnergyStore = (ud->storage.energy >= 1000.0f && ud->IsImmobileUnit());
			const bool isHero = (ud->cost.metal >= 2400.0f);
			if (useWidgetLights && !isFusion && !ud->needGeo)
				continue;

			if (isFusion) {
				const float scale = std::clamp(std::sqrt(energyOut / 1000.0f), 0.75f, 2.1f);
				const float pulse = 0.90f + 0.10f * std::sin(simSecs * 2.6f + static_cast<float>(u->id));
				const float3 coreCol = (energyOut >= 2000.0f)
					? float3(0.30f, 0.90f, 1.85f)
					: float3(0.26f, 1.08f, 1.55f);
				tryAddPoint(mid + upVec * (uRad * 0.65f), std::clamp(165.0f + 65.0f * scale, 165.0f, 300.0f),
					coreCol, (1.85f + 0.70f * scale) * pulse, 2.20f, 1.10f, 1.30f);
			} else if (ud->needGeo) {
				const float pulse = 0.88f + 0.12f * std::sin(simSecs * 3.1f + static_cast<float>(u->id));
				tryAddPoint(mid + upVec * (uRad * 0.65f), std::clamp(155.0f + uRad * 1.45f, 155.0f, 250.0f),
					float3(1.55f, 0.72f, 0.20f), 1.30f * pulse, 1.95f, 0.95f, 1.25f);
			} else if (ud->IsFactoryUnit()) {
				const float bayRad = std::clamp(155.0f + uRad * 1.65f, 155.0f, 280.0f);
				tryAddSpot(mid + upVec * (uRad * 0.85f), -upVec, 0.22f, 0.62f, bayRad,
					float3(1.38f, 0.88f, 0.42f), 1.18f, 1.90f, 0.85f);
				if (u->inBuildStance) {
					const float pulse = 0.82f + 0.18f * std::sin(simSecs * 6.5f + static_cast<float>(u->id));
					tryAddPoint(mid + fwdVec * (uRad * 0.35f) + upVec * (uRad * 0.40f), bayRad * 0.90f,
						float3(0.20f, 1.48f, 0.95f), 1.15f * pulse, 2.00f, 0.85f, 1.20f);
				}
			} else if (isEnergyConv) {
				const float pulse = 0.85f + 0.15f * std::sin(simSecs * 4.2f + static_cast<float>(u->id) * 0.9f);
				tryAddPoint(mid + upVec * (uRad * 0.68f), std::clamp(105.0f + uRad * 1.55f, 105.0f, 200.0f),
					float3(0.45f, 0.82f, 1.65f), (ud->cost.metal >= 300.0f ? 1.02f : 0.72f) * pulse, 1.55f, 0.75f, 1.15f);
			} else if (ud->IsBuilderUnit()) {
				if (u->inBuildStance) {
					const float pulse = 0.80f + 0.20f * std::sin(simSecs * 7.4f + static_cast<float>(u->id));
					const float3 nozzle = mid + upVec * (uRad * 0.70f) + fwdVec * (uRad * 0.45f);
					const float beamLen = std::clamp(ud->buildDistance * 0.55f, 55.0f, 180.0f);
					tryAddCapsule(nozzle, nozzle + fwdVec * beamLen - upVec * (uRad * 0.25f), 5.0f,
						std::clamp(100.0f + uRad * 1.4f, 100.0f, 175.0f),
						float3(0.20f, 1.52f, 0.90f), 0.98f * pulse, 1.80f, 0.85f);
				} else if (ud->IsStaticBuilderUnit()) {
					tryAddPoint(mid + upVec * (uRad * 0.72f), 78.0f, float3(0.25f, 1.15f, 0.72f), 0.52f, 1.05f, 0.55f, 1.05f);
				}
			} else if (isHero) {
				const float3 heroCol = teamCol * 0.72f + float3(0.48f, 0.58f, 0.68f);
				tryAddPoint(mid + upVec * (uRad * 0.68f), std::clamp(155.0f + uRad * 2.0f, 155.0f, 290.0f),
					heroCol, 1.80f, 2.10f, 1.00f, 1.30f);
				tryAddSpot(mid + upVec * (uRad * 0.55f) + fwdVec * (uRad * 0.50f),
					fwdVec - upVec * 0.34f, 0.55f, 0.82f, std::clamp(190.0f + uRad * 2.4f, 190.0f, 340.0f),
					heroCol * 1.10f, 2.10f, 2.05f, 1.05f);
			} else if (ud->radarRadius > 0 || ud->jammerRadius > 0) {
				const float pulse = 0.55f + 0.45f * std::sin(simSecs * 3.8f + static_cast<float>(u->id) * 1.3f);
				const float3 bCol = (ud->jammerRadius > 0)
					? float3(0.95f, 0.42f, 1.65f)
					: float3(0.28f, 1.28f, 1.55f);
				tryAddPoint(mid + upVec * (uRad * 0.95f), std::clamp(100.0f + uRad * 1.5f, 100.0f, 190.0f),
					bCol, 0.82f * pulse, 1.45f, 0.75f, 1.10f);
			} else if (ud->IsImmobileUnit() && ud->HasWeapons()) {
				const float tier = std::clamp(std::sqrt(std::max(ud->cost.metal, 50.0f) / 350.0f), 0.65f, 2.2f);
				const float3 tCol = (ud->cost.metal >= 1200.0f)
					? float3(0.42f, 1.05f, 1.65f)
					: (teamCol * 0.55f + float3(0.75f, 0.52f, 0.25f));
				tryAddPoint(mid + upVec * (uRad * 0.72f) + fwdVec * (uRad * 0.40f), std::clamp(90.0f + 45.0f * tier, 90.0f, 220.0f),
					tCol, 0.68f * tier, 1.45f, 0.65f, 1.10f);
			} else if (ud->IsExtractorUnit()) {
				const float3 mCol = teamCol * 0.45f + float3(0.85f, 0.56f, 0.20f);
				tryAddPoint(mid + upVec * (uRad * 0.64f), std::clamp(85.0f + uRad * 1.35f, 85.0f, 160.0f),
					mCol, (ud->cost.metal >= 400.0f ? 0.82f : 0.56f), 1.25f, 0.60f, 1.10f);
			} else if (isEnergyStore || energyOut > 10.0f || ud->windGenerator.energy > 0.0f || ud->tidalGenerator.energy > 0.0f) {
				const float3 eCol = isEnergyStore ? float3(0.32f, 1.05f, 1.45f) : (teamCol * 0.55f + float3(0.48f, 0.62f, 0.78f));
				tryAddPoint(mid + upVec * (uRad * 0.72f), std::clamp(78.0f + uRad * 1.25f, 78.0f, 145.0f),
					eCol, isEnergyStore ? 0.72f : 0.46f, 1.00f, 0.50f, 1.05f);
			} else if (ud->IsAirUnit()) {
				tryAddPoint(mid - fwdVec * (uRad * 0.55f), std::clamp(95.0f + uRad * 1.45f, 95.0f, 175.0f),
					float3(0.45f, 1.00f, 1.55f), 0.68f, 1.10f, 0.70f, 1.10f);
			} else {
				const float dSq = (mid - camPos).SqLength();
				if (dSq < headDistSq) {
					const float3 headCol = teamCol * 0.42f + float3(0.92f, 0.84f, 0.66f);
					tryAddSpot(mid + fwdVec * (uRad * 0.72f) + upVec * (uRad * 0.42f),
						fwdVec - upVec * 0.32f, 0.58f, 0.84f, std::clamp(88.0f + uRad * 1.9f, 88.0f, 175.0f),
						headCol, 0.72f, 0.95f, 0.65f);
				}
			}
		}
	}

	owner = LIGHT_WITHOUT_SOURCE;
	unitLightScale = 1.0f;

	// 4. Light of crystals on the ground around them (vk_model.frag adds their own glow)
	if (includeUnitLights && !useWidgetLights) {
		// Maps can have thousands of features, so the crystals among them are only looked up now and then
		if (frameCounter >= nextCrystalScanFrame) {
			nextCrystalScanFrame = frameCounter + 60u;
			crystalFeatures.clear();
			for (const CFeature* f : CFeatureDrawer::GetUnsortedFeatures()) {
				if (f != nullptr && GetFeatureKind(f->def) == VK_FEATURE_CRYSTAL)
					crystalFeatures.emplace_back(f->id, f->def->id);
			}
		}
		for (const auto& [featureID, featureDefID] : crystalFeatures) {
			const CFeature* f = featureHandler.GetFeature(featureID);
			if (f == nullptr || f->def == nullptr || f->def->id != featureDefID)
				continue;
			const CrystalGlow& glow = GetCrystalGlow(f->def);
			// Well above the crystal, as a light inside it would be shadowed by it
			const float height = std::max((glow.size + 1.5f) * 12.0f, (f->model != nullptr) ? f->model->maxs.y + 30.0f : 0.0f);
			const float radius = std::max((glow.size + 0.2f) * 43.2f, height * 2.0f);
			// Compensates for the steeper falloff compared to the widget
			addLight(f->drawPos + float3(0.0f, height, 0.0f), radius,
				float3(glow.color[0], glow.color[1], glow.color[2]), glow.intensity * 13.0f * GetCrystalPulse(glow), 0.5f,
				float3(0.0f, 0.0f, 0.0f), 0.0f, 18.0f, 0.0f, 0.3f, 1.0f);
		}
	}

	if (candidates.empty())
		return 0u;

	const uint32_t maxLights = includeUnitLights ? MAX_RECOILLIGHTS : 64u;
	if (candidates.size() > maxLights) {
		std::partial_sort(candidates.begin(), candidates.begin() + maxLights, candidates.end(),
			[](const RankedLight& a, const RankedLight& b) { return a.priority > b.priority; });
		candidates.resize(maxLights);
	} else if (linearLight) {
		// vk_rtx_pathtrace_quality.comp expects the strongest ones first
		std::sort(candidates.begin(), candidates.end(), [](const RankedLight& a, const RankedLight& b) { return a.priority > b.priority; });
	}

	// In raster mode (!includeUnitLights), only Commander spotlights are emitted, so partitioning them
	// to the front gives O(spotCount) volumetric beam checks without displacing RecoilLights priority order.
	const uint32_t count = static_cast<uint32_t>(candidates.size());
	if (!includeUnitLights) {
		const auto spotEnd = std::stable_partition(candidates.begin(), candidates.end(),
			[](const RankedLight& rl) { return rl.light.dirSpot[3] > 1e-4f; });
		if (outSpotCount != nullptr)
			*outSpotCount = static_cast<uint32_t>(std::distance(candidates.begin(), spotEnd));
	} else if (outSpotCount != nullptr) {
		*outSpotCount = std::min(count, 64u);
	}

	auto* dst = static_cast<VkDynamicLight*>(dynLightBufs[frameIdx].mapped);
	for (uint32_t i = 0; i < count; ++i) {
		dst[i] = candidates[i].light;
	}
	return count;
}

void CVkRenderer::WriteRtSet(
	uint32_t frameIdx,
	VkDescriptorSet dstSet,
	VkBuffer uboBuf,
	VkBuffer dynLightBuf,
	VkImageView gDepthView, VkImageView gAlbedoView, VkImageView gNormalView,
	VkImageView gMotionView, VkImageView rtxHistView, VkImageView hdrInView,
	VkImageView rtxOutView, VkImageView hdrOutView,
	VkImageView rtxSpecHistView, VkImageView rtxMomHistView, VkImageView prevNrmDepthView,
	VkImageView rtxSpecOutView, VkImageView rtxMomOutView
)
{
	const uint32_t rtSlot = frameIdx % MAX_FRAMES_IN_FLIGHT;
	const uint64_t key[22] = {
		reinterpret_cast<uint64_t>(uboBuf),
		reinterpret_cast<uint64_t>(rt.tlas[rtSlot]),
		reinterpret_cast<uint64_t>(rt.rtMetaBuf[rtSlot].buffer),
		reinterpret_cast<uint64_t>(dynLightBuf),
		reinterpret_cast<uint64_t>(rt.rtVertAttrBuf.buffer),
		reinterpret_cast<uint64_t>(recoilLightTileBuf.buffer),
		reinterpret_cast<uint64_t>(texCache.linearClampSampler),
		reinterpret_cast<uint64_t>(texCache.nearestClampSampler),
		reinterpret_cast<uint64_t>(gDepthView), reinterpret_cast<uint64_t>(gAlbedoView),
		reinterpret_cast<uint64_t>(gNormalView), reinterpret_cast<uint64_t>(gMotionView),
		reinterpret_cast<uint64_t>(rtxHistView), reinterpret_cast<uint64_t>(hdrInView),
		reinterpret_cast<uint64_t>(rtxOutView), reinterpret_cast<uint64_t>(hdrOutView),
		reinterpret_cast<uint64_t>(rtxSpecHistView), reinterpret_cast<uint64_t>(rtxMomHistView),
		reinterpret_cast<uint64_t>(prevNrmDepthView), reinterpret_cast<uint64_t>(rtxSpecOutView),
		reinterpret_cast<uint64_t>(rtxMomOutView), reinterpret_cast<uint64_t>(lightGlowImg.view)
	};
	if (IsDescCacheHit(dstSet, key, 22u))
		return;

	VkDescriptorBufferInfo uboInfo{ uboBuf, 0, sizeof(VkFrameUBO) };
	VkWriteDescriptorSetAccelerationStructureKHR asWrite{};
	asWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
	asWrite.accelerationStructureCount = 1;
	asWrite.pAccelerationStructures = &rt.tlas[rtSlot];

	VkDescriptorBufferInfo metaInfo{ rt.rtMetaBuf[rtSlot].buffer, 0, rt.rtMetaBuf[rtSlot].size };
	VkDescriptorBufferInfo dynLightInfo{ dynLightBuf, 0, static_cast<VkDeviceSize>(MAX_RECOILLIGHTS) * sizeof(VkDynamicLight) };
	VkDescriptorBufferInfo attrInfo{ rt.rtVertAttrBuf.buffer, 0, rt.rtVertAttrBuf.size };
	VkDescriptorBufferInfo rlTileInfo{ recoilLightTileBuf.buffer, 0, recoilLightTileBuf.size };
	VkDescriptorImageInfo imgs[6] = {
		{ texCache.nearestClampSampler, gDepthView,  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, gAlbedoView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, gNormalView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.linearClampSampler,  gMotionView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.linearClampSampler,  rtxHistView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, hdrInView,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
	};
	VkDescriptorImageInfo outs[2] = {
		{ VK_NULL_HANDLE, rtxOutView, VK_IMAGE_LAYOUT_GENERAL },
		{ VK_NULL_HANDLE, hdrOutView, VK_IMAGE_LAYOUT_GENERAL },
	};
	VkDescriptorImageInfo qImgs[3] = {
		{ texCache.linearClampSampler,  rtxSpecHistView,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.linearClampSampler,  rtxMomHistView,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, prevNrmDepthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
	};
	VkDescriptorImageInfo qOuts[2] = {
		{ VK_NULL_HANDLE, rtxSpecOutView, VK_IMAGE_LAYOUT_GENERAL },
		{ VK_NULL_HANDLE, rtxMomOutView,  VK_IMAGE_LAYOUT_GENERAL },
	};
	VkDescriptorImageInfo lightGlowInfo{ VK_NULL_HANDLE, lightGlowImg.view, VK_IMAGE_LAYOUT_GENERAL };

	VkWriteDescriptorSet writes[20]{};
	writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[0].dstSet = dstSet; writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
	writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[0].pBufferInfo = &uboInfo;

	writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[1].pNext = &asWrite;
	writes[1].dstSet = dstSet; writes[1].dstBinding = 1; writes[1].descriptorCount = 1;
	writes[1].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;

	writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[2].dstSet = dstSet; writes[2].dstBinding = 2; writes[2].descriptorCount = 1;
	writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[2].pBufferInfo = &metaInfo;

	for (uint32_t i = 0; i < 6; ++i) {
		writes[3 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[3 + i].dstSet = dstSet; writes[3 + i].dstBinding = 3 + i; writes[3 + i].descriptorCount = 1;
		writes[3 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[3 + i].pImageInfo = &imgs[i];
	}
	for (uint32_t i = 0; i < 2; ++i) {
		writes[9 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[9 + i].dstSet = dstSet; writes[9 + i].dstBinding = 9 + i; writes[9 + i].descriptorCount = 1;
		writes[9 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[9 + i].pImageInfo = &outs[i];
	}
	writes[11].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[11].dstSet = dstSet; writes[11].dstBinding = 11; writes[11].descriptorCount = 1;
	writes[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[11].pBufferInfo = &dynLightInfo;

	writes[12].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[12].dstSet = dstSet; writes[12].dstBinding = 12; writes[12].descriptorCount = 1;
	writes[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[12].pBufferInfo = &attrInfo;

	for (uint32_t i = 0; i < 3; ++i) {
		writes[13 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[13 + i].dstSet = dstSet; writes[13 + i].dstBinding = 13 + i; writes[13 + i].descriptorCount = 1;
		writes[13 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[13 + i].pImageInfo = &qImgs[i];
	}
	for (uint32_t i = 0; i < 2; ++i) {
		writes[16 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[16 + i].dstSet = dstSet; writes[16 + i].dstBinding = 16 + i; writes[16 + i].descriptorCount = 1;
		writes[16 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[16 + i].pImageInfo = &qOuts[i];
	}
	writes[18].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[18].dstSet = dstSet; writes[18].dstBinding = 18; writes[18].descriptorCount = 1;
	writes[18].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[18].pBufferInfo = &rlTileInfo;

	writes[19].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[19].dstSet = dstSet; writes[19].dstBinding = 19; writes[19].descriptorCount = 1;
	writes[19].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[19].pImageInfo = &lightGlowInfo;

	ctx.fn.vkUpdateDescriptorSets(ctx.device, (lightGlowImg.view != VK_NULL_HANDLE) ? 20u : 19u, writes, 0, nullptr);
}

void CVkRenderer::WriteSvgfSet(
	VkDescriptorSet dstSet,
	VkBuffer uboBuf,
	VkImageView diffIn, VkImageView specIn, VkImageView momIn,
	VkImageView gNormalView, VkImageView gAlbedoView, VkImageView gDepthView, VkImageView directIn,
	VkImageView out0, VkImageView out1, VkImageView out2,
	VkImageView out3, VkImageView out4
)
{
	if (out3 == VK_NULL_HANDLE) out3 = out2;
	if (out4 == VK_NULL_HANDLE) out4 = rtxSpecHitDist.view;
	const uint64_t key[14] = {
		reinterpret_cast<uint64_t>(uboBuf),
		reinterpret_cast<uint64_t>(texCache.nearestClampSampler),
		reinterpret_cast<uint64_t>(diffIn), reinterpret_cast<uint64_t>(specIn), reinterpret_cast<uint64_t>(momIn),
		reinterpret_cast<uint64_t>(gNormalView), reinterpret_cast<uint64_t>(gAlbedoView),
		reinterpret_cast<uint64_t>(gDepthView), reinterpret_cast<uint64_t>(directIn),
		reinterpret_cast<uint64_t>(out0), reinterpret_cast<uint64_t>(out1), reinterpret_cast<uint64_t>(out2),
		reinterpret_cast<uint64_t>(out3), reinterpret_cast<uint64_t>(out4)
	};
	if (IsDescCacheHit(dstSet, key, 14u))
		return;
	VkDescriptorBufferInfo uboInfo{ uboBuf, 0, sizeof(VkFrameUBO) };
	VkDescriptorImageInfo imgs[7] = {
		{ texCache.nearestClampSampler, diffIn,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, specIn,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, momIn,       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, gNormalView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, gAlbedoView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, gDepthView,  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL },
		{ texCache.nearestClampSampler, directIn,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
	};
	VkDescriptorImageInfo outs[5] = {
		{ VK_NULL_HANDLE, out0, VK_IMAGE_LAYOUT_GENERAL },
		{ VK_NULL_HANDLE, out1, VK_IMAGE_LAYOUT_GENERAL },
		{ VK_NULL_HANDLE, out2, VK_IMAGE_LAYOUT_GENERAL },
		{ VK_NULL_HANDLE, out3, VK_IMAGE_LAYOUT_GENERAL },
		{ VK_NULL_HANDLE, out4, VK_IMAGE_LAYOUT_GENERAL },
	};
	VkWriteDescriptorSet writes[13]{};
	writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[0].dstSet = dstSet; writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
	writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[0].pBufferInfo = &uboInfo;
	for (uint32_t i = 0; i < 7; ++i) {
		writes[1 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[1 + i].dstSet = dstSet; writes[1 + i].dstBinding = 1 + i; writes[1 + i].descriptorCount = 1;
		writes[1 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[1 + i].pImageInfo = &imgs[i];
	}
	for (uint32_t i = 0; i < 5; ++i) {
		writes[8 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[8 + i].dstSet = dstSet; writes[8 + i].dstBinding = 8 + i; writes[8 + i].descriptorCount = 1;
		writes[8 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[8 + i].pImageInfo = &outs[i];
	}
	ctx.fn.vkUpdateDescriptorSets(ctx.device, 13, writes, 0, nullptr);
}

bool CVkRenderer::RenderFrameGenIntermediate()
{
	CloseOpenFrameBeforeWorld();

	const uint32_t fi = ctx.frameIndex;
	VkFrameSlot& slot = ctx.frames[fi];

	ctx.fn.vkWaitForFences(ctx.device, 1, &slot.inFlight, VK_TRUE, UINT64_MAX);
	ctx.fn.vkResetFences(ctx.device, 1, &slot.inFlight);
	ctx.fn.vkResetCommandPool(ctx.device, slot.cmdPool, 0);

	// Populate THIS slot's UBO with exact current camera VP + last real frame VP so forward reprojection is 100% locked!
	const CMatrix44f& viewMat = camera->GetViewMatrix();
	const CMatrix44f& glProj  = camera->GetProjectionMatrix();
	const CMatrix44f vkProjUnjit = BuildVulkanProjMatrix(glProj, 0.0f, 0.0f);
	const CMatrix44f vpCurr = vkProjUnjit * viewMat;
	const CMatrix44f invVpCurr = InvertPrecise(vpCurr);

	CMatrix44f lastRealVp;
	std::memcpy(&lastRealVp.m[0], prevViewProjMat, sizeof(prevViewProjMat));
	const CMatrix44f invLastRealVp = InvertPrecise(lastRealVp);

	VkFrameUBO fgUbo{};
	CopyMat4(fgUbo.unjitteredViewProj, vpCurr);
	CopyMat4(fgUbo.invViewProj, ReprojectionMatrix(lastRealVp, vpCurr));
	CopyMat4(fgUbo.prevViewProj, lastRealVp);
	CopyMat4(fgUbo.viewProj, invLastRealVp);
	std::memcpy(fgUbo.jitterParams, lastRealFrameUbo.jitterParams, sizeof(fgUbo.jitterParams));
	std::memcpy(fgUbo.shadowViewProj, prevPrevViewProjMat, sizeof(prevPrevViewProjMat));
	fgUbo.renderParams[0] = static_cast<float>(curRenderExtent.width);
	fgUbo.renderParams[1] = static_cast<float>(curRenderExtent.height);
	fgUbo.renderParams[2] = static_cast<float>(curDisplayExtent.width);
	fgUbo.renderParams[3] = static_cast<float>(curDisplayExtent.height);
	std::memcpy(fgUboBufs[fi].mapped, &fgUbo, sizeof(VkFrameUBO));

	// Keep sceneSets[fi]'s UBO valid (sun/lighting/camera) so ghost models drawn on generated frames shade cleanly.
	if (hasLastRealFrameUbo) {
		VkFrameUBO sceneUbo = lastRealFrameUbo;
		CopyMat4(sceneUbo.viewProj, vpCurr);
		CopyMat4(sceneUbo.unjitteredViewProj, vpCurr);
		CopyMat4(sceneUbo.invViewProj, invVpCurr);
		const float3 camPos = camera->GetPos();
		sceneUbo.cameraPos[0] = camPos.x;
		sceneUbo.cameraPos[1] = camPos.y;
		sceneUbo.cameraPos[2] = camPos.z;
		std::memcpy(uboBufs[fi].mapped, &sceneUbo, sizeof(VkFrameUBO));
	}

	// Prev real frame is fgFrames[fgFrameIdx ^ 1], latest real frame is fgFrames[fgFrameIdx]
	const uint32_t prevFg = fgFrameIdx ^ 1u;
	const uint32_t currFg = fgFrameIdx;
	VkImage     outColorImg  = presentColorImgs[fi].image;
	VkImageView outColorView = presentColorImgs[fi].view;
	VkImageView outDepthView = dummyZeroGlDepthImg.view;
	VkImageView outNormView  = dummyZeroGlNormImg.view;

	WriteComputeSet(
		frameGenSets[fi], fgUboBufs[fi].buffer,
		fgFrames[prevFg].view, fgFrames[currFg].view, gMotion.view, gDepth.view, gNormal.view,
		presentHdrImgs[fi].view, outColorView, outDepthView, outNormView
	);

	VkCommandBufferBeginInfo bi{};
	bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	ctx.fn.vkBeginCommandBuffer(slot.cmdBuf, &bi);

	ctx.TransitionImage(slot.cmdBuf, outColorImg, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

	VkDescriptorSet sets[2] = { texCache.bindlessSet, frameGenSets[fi] };
	ctx.fn.vkCmdBindPipeline(slot.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, frameGenPipe);
	ctx.fn.vkCmdBindDescriptorSets(slot.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 2, sets, 0, nullptr);
	ctx.fn.vkCmdDispatch(slot.cmdBuf, (curDisplayExtent.width + 7u) / 8u, (curDisplayExtent.height + 7u) / 8u, 1u);

	lastFrameWasGenerated = true;
	nextFrameIsGenerated = false;

	overlay.ClearPendingClear();
	cmdOpenThisFrame = true;
	openFrameIdx = fi;
	presentImgHasWorld = true;
	return true;
}

namespace {

void RecordDrawModelsIndirect(
	const RecoilVk::VkContext& ctx,
	VkCommandBuffer cmd,
	VkBuffer indirectBuf,
	uint32_t drawCount,
	uint32_t firstDraw = 0u
)
{
	if (drawCount == 0u)
		return;
	constexpr uint32_t kStride = sizeof(VkDrawIndexedIndirectCommand);
	const VkDeviceSize baseOff = static_cast<VkDeviceSize>(firstDraw) * kStride;
	if (ctx.hasMultiDrawIndirect || drawCount == 1u) {
		ctx.fn.vkCmdDrawIndexedIndirect(cmd, indirectBuf, baseOff, drawCount, kStride);
	} else {
		for (uint32_t i = 0; i < drawCount; ++i)
			ctx.fn.vkCmdDrawIndexedIndirect(cmd, indirectBuf, baseOff + static_cast<VkDeviceSize>(i) * kStride, 1u, kStride);
	}
}

} // namespace

bool CVkRenderer::RenderWorld()
{
	if (!zeroGlMode || !enabledConfig || initFailed)
		return false;
	if (!EnsureInitialized())
		return false;
	if (camera == nullptr || readMap == nullptr)
		return false;

	const VkQualityProfile qp = GetQualityProfile(qualityConfig);
	texCache.SetAnisotropyTier(ctx, qp.anisoTier);

	const uint32_t winW  = static_cast<uint32_t>(std::max(1, globalRendering->winSizeX));
	const uint32_t winH  = static_cast<uint32_t>(std::max(1, globalRendering->winSizeY));
	const uint32_t dispW = static_cast<uint32_t>(std::clamp(globalRendering->viewSizeX, 1, static_cast<int>(winW)));
	const uint32_t dispH = static_cast<uint32_t>(std::clamp(globalRendering->viewSizeY, 1, static_cast<int>(winH)));
	const int32_t vkViewOffX = std::clamp(globalRendering->viewPosX, 0, static_cast<int32_t>(winW - dispW));
	const int32_t vkViewOffY = std::clamp(
		static_cast<int32_t>(winH) - (globalRendering->viewPosY + static_cast<int32_t>(dispH)),
		0, static_cast<int32_t>(winH - dispH)
	);
	const bool isSubViewport = (dispW != winW || dispH != winH || vkViewOffX != 0 || vkViewOffY != 0);
	worldViewRect = { { vkViewOffX, vkViewOffY }, { dispW, dispH } };
	const VkExtent2D displayExt{ dispW, dispH };
	swapchain.SetHdrConfig(ctx, hdrConfig, hdrPeakNitsConfig, hdrUiNitsConfig);
	swapchain.SyncHdrState(ctx, winW, winH, configHandler->GetInt("VSync"));
	const bool hdrActive = swapchain.IsHdrActive();
	frameHdrActive = hdrActive;
	if (!EnsurePresentTarget(winW, winH))
		return false;
	if (isSubViewport && !EnsureSubViewTargets(dispW, dispH))
		return false;
	if (hdrActive)
		EnsureHdrPresentPipeline(swapchain.swapFormat);
	EnsureGhostPipeline(hdrActive ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM);
	DlssMode activeDlss = static_cast<DlssMode>(std::clamp(dlssModeConfig, 0, 4));
	if (activeDlss != DlssMode::Off && !dlss.initAttempted)
		dlss.Init(ctx, dataDirLocater.GetWriteDirPath() + "cache");
	if (activeDlss != DlssMode::Off && !dlss.IsNgxActive() && !EnsureComputePipeline(kVkTaauCompSpv, kVkTaauCompSpvWords, postPipeLayout, taauPipe))
		activeDlss = DlssMode::Off;

	// Determine effective RTX & FrameGen modes (disabled on Low/Medium presets; FrameGen deferred when HDR or DualScreenMode active)
	bool effFrameGen          = qp.allowExtraEffects && frameGenConfig && !hdrActive && !isSubViewport;
	bool wantPathTrace        = qp.allowExtraEffects && (rtxPathTracingConfig > 0) && rt.supported;
	bool wantPathTraceQuality = qp.allowExtraEffects && (rtxPathTracingConfig >= 2) && rt.supported;
	bool wantRtxShadows       = qp.allowExtraEffects && (rtxShadowsConfig || wantPathTrace) && rt.supported;
	bool wantRtxGi            = qp.allowExtraEffects && (rtxGiConfig && !wantPathTrace) && rt.supported;

	// Lazily compile optional compute pipelines only when enabled
	if (effFrameGen && !EnsureComputePipeline(kVkFrameGenCompSpv, kVkFrameGenCompSpvWords, postPipeLayout, frameGenPipe))
		effFrameGen = false;
	if (wantPathTraceQuality) {
		if (!EnsureComputePipeline(kVkRtxRecoilLightsCullCompSpv, kVkRtxRecoilLightsCullCompSpvWords, rtPipeLayout, rtxRecoilLightsCullPipe)
		 || !EnsureComputePipeline(kVkRtxPathQualityCompSpv, kVkRtxPathQualityCompSpvWords, rtPipeLayout, rtxPathQualityPipe)
		 || !EnsureComputePipeline(kVkRtxSvgfAtrousCompSpv, kVkRtxSvgfAtrousCompSpvWords, svgfPipeLayout, rtxSvgfAtrousPipe)
		 || !EnsureComputePipeline(kVkRtxQualityCompositeCompSpv, kVkRtxQualityCompositeCompSpvWords, svgfPipeLayout, rtxQualityCompositePipe)
		 || !EnsureComputePipeline(kVkBloomCompSpv, kVkBloomCompSpvWords, postPipeLayout, bloomPipe)
		 || !EnsureComputePipeline(kVkEffectGlowCompSpv, kVkEffectGlowCompSpvWords, postPipeLayout, effectGlowPipe)
		 || !EnsureComputePipeline(kVkLightGlowCompSpv, kVkLightGlowCompSpvWords, postPipeLayout, lightGlowPipe)) {
			wantPathTraceQuality = false;
			wantPathTrace = false;
		}
	} else if (wantPathTrace) {
		if (!EnsureComputePipeline(kVkRtxRecoilLightsCullCompSpv, kVkRtxRecoilLightsCullCompSpvWords, rtPipeLayout, rtxRecoilLightsCullPipe)
		 || !EnsureComputePipeline(kVkRtxPathCompSpv, kVkRtxPathCompSpvWords, rtPipeLayout, rtxPathPipe)
		 || !EnsureComputePipeline(kVkRtxDenoiseCompSpv, kVkRtxDenoiseCompSpvWords, postPipeLayout, rtxDenoisePipe)
		 || !EnsureComputePipeline(kVkRtxSvgfCompositeCompSpv, kVkRtxSvgfCompositeCompSpvWords, svgfPipeLayout, rtxSvgfCompositePipe)) {
			wantPathTrace = false;
		}
	} else {
		if (wantRtxShadows && !EnsureComputePipeline(kVkRtxShadowsCompSpv, kVkRtxShadowsCompSpvWords, rtPipeLayout, rtxShadowsPipe))
			wantRtxShadows = false;
		if (wantRtxGi && (!EnsureComputePipeline(kVkRtxGiCompSpv, kVkRtxGiCompSpvWords, rtPipeLayout, rtxGiPipe)
		 || !EnsureComputePipeline(kVkRtxDenoiseCompSpv, kVkRtxDenoiseCompSpvWords, postPipeLayout, rtxDenoisePipe)))
			wantRtxGi = false;
	}

	const bool wantDlssRr = wantPathTrace && (activeDlss != DlssMode::Off) && dlssRrConfig && dlss.IsNgxRrActive();
	dlss.Configure(displayExt, activeDlss, wantDlssRr, wantPathTraceQuality);

	VkExtent2D renderExt = dlss.renderExtent;
	if (activeDlss == DlssMode::Off && qp.renderScale < 0.999f) {
		renderExt.width  = std::max(320u, (static_cast<uint32_t>(static_cast<float>(dispW) * qp.renderScale) + 1u) & ~1u);
		renderExt.height = std::max(180u, (static_cast<uint32_t>(static_cast<float>(dispH) * qp.renderScale) + 1u) & ~1u);
	}
	const int  effRecoilLights        = (wantPathTrace && recoilLightsConfig > 0) ? recoilLightsConfig : 0;
	const bool gatherUnitLights     = wantPathTraceQuality || (effRecoilLights > 0);
	const bool highRecoilLights       = (effRecoilLights >= 2);
	const bool gatherLights         = wantPathTrace || wantRtxGi; // otherwise gfx_deferred_rendering_GL4.lua draws them like in OpenGL
	const bool anyRtx               = wantPathTrace || wantRtxShadows || wantRtxGi;
	const bool wantShadowMap        = (qp.shadowMapSize > 0u) && (shadowHandler.shadowConfig > 0);
	const bool useShadowMap         = wantShadowMap && !wantRtxShadows && !wantPathTrace;
	const bool needShadowMapPass    = useShadowMap || (zeroGlMode && wantShadowMap);
	// With ray traced shadows only the widgets read it
	const uint32_t shadowMapSize    = std::clamp(static_cast<uint32_t>(shadowHandler.shadowMapSize), 1024u, useShadowMap ? qp.shadowMapSize : 2048u);
	// Always allocate/store gNormal in Zero-GL mode so PreUnit/PostUnit un-jittered depth resolve can mask opaque models
	const bool needAuxGbuf          = anyRtx || (activeDlss != DlssMode::Off) || effFrameGen || zeroGlMode;

	const VkFormat colorFmt = GetSceneColorFormat(anyRtx || activeDlss != DlssMode::Off || effFrameGen || hdrActive);
	if (!CreateRenderTargets(
		colorFmt, renderExt, displayExt,
		anyRtx, (activeDlss != DlssMode::Off), effFrameGen, needAuxGbuf, wantPathTraceQuality,
		needShadowMapPass ? shadowMapSize : 0u, qp.waterReflSize))
		return false;

	// 2x Frame Generation cadence: alternate between full Vulkan render and ~0.25 ms compute interpolated frame!
	if (effFrameGen && fgHasTwoRealFrames && fgNextIsGenerated) {
		fgNextIsGenerated = false;
		fires.clear(); // the widgets queue their particles in every frame
		return RenderFrameGenIntermediate();
	}
	lastFrameWasGenerated = false;
	hasLightGlow = false;

	SyncMapResources();
	SyncInfoTextures();
	SyncModelBuffers();

	CloseOpenFrameBeforeWorld();

	const uint32_t fi = ctx.frameIndex;
	VkFrameSlot& slot = ctx.frames[fi];

	ctx.fn.vkWaitForFences(ctx.device, 1, &slot.inFlight, VK_TRUE, UINT64_MAX);
	ctx.fn.vkResetFences(ctx.device, 1, &slot.inFlight);
	ctx.fn.vkResetCommandPool(ctx.device, slot.cmdPool, 0);
	slot.cmdBuf = slot.cmdBufs[0];
	slot.numFinishedCmdBufs = 0u;

	overlaysInScene = !anyRtx && activeDlss == DlssMode::Off && !effFrameGen && !isSubViewport
		&& curRenderExtent.width == winW && curRenderExtent.height == winH
		&& sceneDepthFmt == screenDepthStencilFmt && gl4MapDepthCopyPipe != VK_NULL_HANDLE;
	sceneStencilCleared = false;

	// Ensure ground decal atlas is built once on the main thread before parallel gather
	if (zeroGlMode && qp.maxDecals > 0u && !triedBuildDecalAtlas && groundDecals != nullptr && IGroundDecalDrawer::GetDrawDecals()
	 && !groundDecals->GetAllDecals().empty() && groundDecals->GetTexID() == 0) {
		triedBuildDecalAtlas = true;
		groundDecals->Draw();
	}

	uint32_t decalCount = 0u;
	size_t particleVertCount = 0;
	size_t particleIndxCount = 0;
	size_t nanoInstCount = 0;
	AABB nanoBounds;
	particleBounds.Reset();
	uint32_t numDynLights = 0u;
	uint32_t numSpotLights = 0u;

	const size_t maxPVerts = std::min(static_cast<size_t>(MAX_PARTICLE_VERTS), qp.maxParticleVerts);
	const size_t maxPIndcs = std::min(static_cast<size_t>(MAX_PARTICLE_INDCS), qp.maxParticleIndcs);
	const size_t maxNanos  = std::min(static_cast<size_t>(MAX_NANO_PARTICLES), qp.maxNanoParticles);

	const bool wantAlphaParticles = (particleAtlasReady && particlePipes[WATER_SIDE_BOTH] != VK_NULL_HANDLE && particleLayerPipe != VK_NULL_HANDLE && projectileDrawer != nullptr);
	const bool wantNanoParticles  = (nanoPipes[WATER_SIDE_BOTH] != VK_NULL_HANDLE && particleLayerPipe != VK_NULL_HANDLE);
	const bool wantDecals         = zeroGlMode && (qp.maxDecals > 0u) && (groundDecals != nullptr) && IGroundDecalDrawer::GetDrawDecals();
	// Resolve decal bindless slots on the main thread before any worker fan-out so workers never read VkGLShim maps concurrently with LoadVfsTexture.
	uint32_t decalBaseSlot = UINT32_MAX;
	std::vector<uint32_t> decalLayerSlots;
	if (wantDecals) {
		const GLuint atlasGl = groundDecals->GetTexID();
		if (atlasGl != 0u) {
			decalBaseSlot = VkGLShim::GetBindlessSlot(atlasGl, UINT32_MAX);
			if (decalBaseSlot != UINT32_MAX)
				VkGLShim::GetLayerBindlessSlots(atlasGl, decalLayerSlots);
		}
	}
	const bool needShadowCasters = needShadowMapPass || anyRtx;
	const auto& allUnits = CUnitDrawer::GetUnsortedUnits();
	const auto& allFeatures = CFeatureDrawer::GetUnsortedFeatures();
	const size_t totalSceneObjs = allUnits.size() + allFeatures.size();
	const bool heavyDecals = wantDecals && (groundDecals->GetAllDecals().size() >= 128u);
	// Avoid ThreadPool wakeup/futex latency on small scenes where sequential gather runs in <50 us
	const bool runParallelGather = ThreadPool::HasThreads() && !ThreadPool::IsInMultiThreadedSection()
		&& (anyRtx || totalSceneObjs >= 256u || heavyDecals);
	const uint32_t numParticleSlices = wantAlphaParticles ? projectileDrawer->BeginAlphaSlices() : 0u;
	const size_t maxParticleQuads = std::min(maxPVerts / 4u, maxPIndcs / 6u);

	float cullPlanes[6][4];
	for (int p = 0; p < 6; ++p) {
		const auto& plane = camera->GetFrustum().planes[p];
		cullPlanes[p][0] = plane.x;
		cullPlanes[p][1] = plane.y;
		cullPlanes[p][2] = plane.z;
		cullPlanes[p][3] = plane.w;
	}

	static constexpr uint32_t MAX_U_SLICES = 8u;
	static constexpr uint32_t MAX_F_SLICES = 4u;
	static std::vector<VisibleModel> unitSlices[MAX_U_SLICES];
	static std::vector<VisibleModel> featSlices[MAX_F_SLICES];
	const uint32_t numUSlices = runParallelGather ? std::min<uint32_t>(MAX_U_SLICES, static_cast<uint32_t>((allUnits.size() + 127u) / 128u)) : 1u;
	const uint32_t numFSlices = runParallelGather ? std::min<uint32_t>(MAX_F_SLICES, static_cast<uint32_t>((allFeatures.size() + 255u) / 256u)) : 1u;

	// The objects in view, then nearby off-screen shadow casters (not tiny pebbles/rocks that never cast visible shadows)
	const auto collectVisible = [&](const auto& objects, uint32_t slice, uint32_t numSlices, std::vector<VisibleModel>& out, const auto& getDef, const auto& isTranslucent, const auto& castsShadow) {
		out.clear();
		const std::remove_pointer_t<std::remove_cvref_t<decltype(objects[0])>>* cands[8];
		float cx[8], cy[8], cz[8], rad[8];
		uint32_t candN = 0u;
		const auto addModel = [&](const auto* o, bool inMainView) {
			const size_t srcTransform = transformsUploader.GetElemOffset(o);
			if (srcTransform != TransformsMemStorage::INVALID_INDEX)
				out.push_back(VisibleModel{ o, o->model, getDef(o), srcTransform, inMainView, isTranslucent(o) });
		};
		const auto flushCands = [&]() {
			if (candN == 0u) return;
			for (uint32_t k = candN; k < 8u; ++k) { cx[k] = cx[0]; cy[k] = cy[0]; cz[k] = cz[0]; rad[k] = -1e9f; }
			const uint32_t mask = RecoilSimd::CullSpheres8(cx, cy, cz, rad, cullPlanes);
			for (uint32_t k = 0; k < candN; ++k) {
				const auto* o = cands[k];
				// What is on screen without a draw flag was culled by the engine
				if ((mask & (1u << k)) != 0u && !camera->InView(o->drawMidPos, o->GetDrawRadius()))
					addModel(o, false);
			}
			candN = 0u;
		};
		const size_t end = (objects.size() * (slice + 1u)) / numSlices;
		for (size_t i = (objects.size() * slice) / numSlices; i < end; ++i) {
			const auto* o = objects[i];
			if (o == nullptr || o->model == nullptr)
				continue;
			// Zero-GL has no legacy alpha pass, so fading (alpha-flagged) objects are drawn natively as opaque
			if (o->HasDrawFlag(DrawFlags::SO_OPAQUE_FLAG) || (zeroGlMode && o->HasDrawFlag(DrawFlags::SO_ALPHAF_FLAG))) {
				addModel(o, true);
				continue;
			}
			if (!needShadowCasters || o->noDraw || o->IsInVoid() || !castsShadow(o))
				continue;
			cands[candN] = o;
			cx[candN] = o->drawMidPos.x;
			cy[candN] = o->drawMidPos.y;
			cz[candN] = o->drawMidPos.z;
			rad[candN] = o->GetDrawRadius() + 900.0f;
			if (++candN == 8u) flushCands();
		}
		flushCands();
	};
	const auto collectUnits = [&](uint32_t slice) {
		collectVisible(allUnits, slice, numUSlices, unitSlices[slice],
			[](const CUnit* u) { return u->unitDef; },
			[](const CUnit* u) { return IsUnderConstruction(u) || GetCloakedness(u) > 0.0f; },
			// Zoomed-out icon units stop updating GPU transforms (UnitDrawerData.cpp:435) — never draw stale meshes!
			[](const CUnit* u) { return !u->GetIsIcon() && (gu->spectatingFullView || (u->losStatus[gu->myAllyTeam] & LOS_INLOS) != 0); });
	};
	const auto collectFeatures = [&](uint32_t slice) {
		collectVisible(allFeatures, slice, numFSlices, featSlices[slice],
			[](const CFeature* f) { return f->def; },
			[](const CFeature*) { return false; },
			[](const CFeature* f) { return f->drawAlpha > 0.01f && f->GetDrawRadius() >= 35.0f && (gu->spectatingFullView || f->IsInLosForAllyTeam(gu->myAllyTeam)); });
	};

	const int firstUnitJob = 3;
	const int firstFeatureJob = firstUnitJob + static_cast<int>(numUSlices);
	const int firstParticleJob = firstFeatureJob + static_cast<int>(numFSlices);
	const int numGatherJobs = firstParticleJob + static_cast<int>(numParticleSlices);
	const auto gatherJob = [&](int job) {
		if (job == 0) {
			if (wantNanoParticles)
				nanoInstCount = NanoParticles::CollectForVulkan(nanoInstBufs[fi].mapped, maxNanos, nanoBounds);
		} else if (job == 1) {
			numDynLights = gatherLights ? GatherDynamicLights(fi, gatherUnitLights, highRecoilLights, wantPathTraceQuality, &numSpotLights) : 0u;
		} else if (job == 2) {
			if (wantDecals && decalBaseSlot != UINT32_MAX)
				decalCount = GatherGroundDecals(fi, qp.maxDecals, decalBaseSlot, decalLayerSlots);
		} else if (job < firstFeatureJob) {
			collectUnits(static_cast<uint32_t>(job - firstUnitJob));
		} else if (job < firstParticleJob) {
			collectFeatures(static_cast<uint32_t>(job - firstFeatureJob));
		} else {
			projectileDrawer->CollectAlphaSlice(static_cast<uint32_t>(job - firstParticleJob), numParticleSlices);
		}
	};
	int numParticleChunks = 0;
	const auto prepareParticles = [&](int) {
		numParticleChunks = projectileDrawer->PrepareAlphaChunks(numParticleSlices, maxParticleQuads);
	};
	int numModelBlocks = 0;
	const int numTransformCopies = PrepareTransformCopies(fi);
	const auto fillJob = [&](int job) {
		if (job < numTransformCopies)
			FillTransformCopy(fi, job);
		else if (job < numTransformCopies + numModelBlocks)
			FillModelItems(fi, job - numTransformCopies);
		else
			projectileDrawer->FillAlphaChunk(job - numTransformCopies - numModelBlocks, true);
	};
	// The workers fill the buffers while this thread records the passes before the particles
	std::shared_ptr<ITaskGroup> fillTask;
	const auto waitForFillJobs = [&fillTask]() {
		if (fillTask != nullptr)
			wait_for_mt_background(std::exchange(fillTask, nullptr));
	};
	if (runParallelGather) {
		for_mt(0, numGatherJobs, gatherJob);
		// Sort the particles on a worker while this thread sorts the models into draw batches
		auto bgParticles = for_mt_background(0, wantAlphaParticles ? 1 : 0, prepareParticles);
		numModelBlocks = GatherVisibleModels(unitSlices, numUSlices, featSlices, numFSlices, fi);
		if (wantAlphaParticles) {
			wait_for_mt_background(bgParticles);
			projectileDrawer->ReserveFillBuffers();
		}
		fillTask = for_mt_background(0, numTransformCopies + numModelBlocks + numParticleChunks, fillJob);
	} else {
		for (int job = 0; job < numGatherJobs; ++job)
			gatherJob(job);
		numModelBlocks = GatherVisibleModels(unitSlices, numUSlices, featSlices, numFSlices, fi);
		if (wantAlphaParticles) {
			prepareParticles(0);
			projectileDrawer->ReserveFillBuffers();
		}
		for (int job = 0; job < numTransformCopies + numModelBlocks + numParticleChunks; ++job)
			fillJob(job);
	}
	if (anyRtx) {
		waitForFillJobs();
		rt.BeginFrameInstances(0.36f, 0.35f, 0.30f);
		AddModelItemsToTlas();
	}

	const size_t groundFlashIndxCount = GatherGroundFlashes(fi, wantPathTrace && !(wantPathTraceQuality && widgetLightsActive));

	// Build Vulkan camera matrices + Halton sub-pixel jitter
	float jx = 0.0f, jy = 0.0f;
	dlss.AdvanceJitter(jx, jy);

	const CMatrix44f& viewMat = camera->GetViewMatrix();
	const CMatrix44f& glProj  = camera->GetProjectionMatrix();
	const CMatrix44f vkProjUnjit = BuildVulkanProjMatrix(glProj, 0.0f, 0.0f);
	const CMatrix44f vkProjJit   = BuildVulkanProjMatrix(glProj, jx, jy);

	const CMatrix44f vpUnjit = vkProjUnjit * viewMat;
	const CMatrix44f vpJit   = vkProjJit * viewMat;
	// gDepth is rasterized with vpJit, so unprojecting ray origins must invert vpJit to avoid Halton jitter shake
	const CMatrix44f invVp   = InvertPrecise(vpJit);

	const auto& sky = ISky::GetSky();
	const float4 sunDir4 = (sky != nullptr && sky->GetLight() != nullptr)
		? sky->GetLight()->GetLightDir()
		: float4(0.4f, 0.8f, 0.4f, 1.0f);
	const float3 sunDir3 = float3(sunDir4.x, sunDir4.y, sunDir4.z).SafeNormalize();
	const bool renderShadowThisFrame = needShadowMapPass && (!qp.shadowEvery2ndFrame || !shadowMapValid || ((frameCounter & 1u) == 0u));
	const uint32_t activeShadowSize = std::max(1u, curShadowMapSize);
	const ShadowFit shadowFit = FitShadowMap(camera, sunDir3, activeShadowSize);
	const CMatrix44f& shadowVP = shadowFit.viewProj;

	// Nothing of the last frame is of use after a jump, such as by a click on the minimap
	if (wantPathTraceQuality && hasPrevFrame) {
		const float height = camera->GetPos().y - CGround::GetHeightReal(camera->GetPos().x, camera->GetPos().z, false);
		if (camera->GetPos().distance(prevCameraPos) > std::max(height, 200.0f) * 0.5f || camera->GetDir().dot(prevCameraDir) < 0.87f) {
			hasPrevFrame = false;
			dlss.RequestReset();
		}
	}
	prevCameraPos = camera->GetPos();
	prevCameraDir = camera->GetDir();

	// Populate FrameUBO
	VkFrameUBO ubo{};
	CopyMat4(ubo.viewProj, vpJit);
	CopyMat4(ubo.unjitteredViewProj, vpUnjit);
	CopyMat4(ubo.invViewProj, invVp);
	if (hasPrevFrame) {
		std::memcpy(ubo.prevViewProj, prevViewProjMat, sizeof(prevViewProjMat));
	} else {
		CopyMat4(ubo.prevViewProj, vpUnjit);
	}
	if (renderShadowThisFrame) {
		CopyMat4(ubo.shadowViewProj, shadowVP);
		CopyMat4(cachedShadowVP, shadowVP);
		shadowMapValid = true;
	} else if (shadowMapValid) {
		std::memcpy(ubo.shadowViewProj, cachedShadowVP, sizeof(cachedShadowVP));
	} else {
		CopyMat4(ubo.shadowViewProj, shadowVP);
	}

	const float3 camPos = camera->GetPos();
	ubo.cameraPos[0] = camPos.x; ubo.cameraPos[1] = camPos.y; ubo.cameraPos[2] = camPos.z;
	ubo.cameraPos[3] = camera->GetNearPlaneDist();

	ubo.sunDir[0] = sunDir3.x; ubo.sunDir[1] = sunDir3.y; ubo.sunDir[2] = sunDir3.z;
	ubo.sunDir[3] = camera->GetFarPlaneDist();

	ubo.sunDiffuseMap[0] = sunLighting->groundDiffuseColor.x;
	ubo.sunDiffuseMap[1] = sunLighting->groundDiffuseColor.y;
	ubo.sunDiffuseMap[2] = sunLighting->groundDiffuseColor.z;
	ubo.sunDiffuseMap[3] = sunLighting->groundShadowDensity;

	ubo.sunAmbientMap[0] = sunLighting->groundAmbientColor.x;
	ubo.sunAmbientMap[1] = sunLighting->groundAmbientColor.y;
	ubo.sunAmbientMap[2] = sunLighting->groundAmbientColor.z;
	ubo.sunAmbientMap[3] = sunLighting->modelShadowDensity;

	ubo.sunSpecularMap[0] = sunLighting->groundSpecularColor.x;
	ubo.sunSpecularMap[1] = sunLighting->groundSpecularColor.y;
	ubo.sunSpecularMap[2] = sunLighting->groundSpecularColor.z;
	ubo.sunSpecularMap[3] = std::max(sunLighting->specularExponent, 0.0f);

	const float drawSecs = static_cast<float>(globalRendering->drawFrame) / 60.0f;
	ubo.sunDiffuseModel[0] = sunLighting->modelDiffuseColor.x;
	ubo.sunDiffuseModel[1] = sunLighting->modelDiffuseColor.y;
	ubo.sunDiffuseModel[2] = sunLighting->modelDiffuseColor.z;
	ubo.sunDiffuseModel[3] = drawSecs;

	ubo.sunAmbientModel[0] = sunLighting->modelAmbientColor.x;
	ubo.sunAmbientModel[1] = sunLighting->modelAmbientColor.y;
	ubo.sunAmbientModel[2] = sunLighting->modelAmbientColor.z;
	ubo.sunAmbientModel[3] = std::max(globalRendering->timeOffset, 0.0f);

	ubo.sunSpecularModel[0] = sunLighting->modelSpecularColor.x;
	ubo.sunSpecularModel[1] = sunLighting->modelSpecularColor.y;
	ubo.sunSpecularModel[2] = sunLighting->modelSpecularColor.z;
	// Relative to the poses of the current simulation frame
	ubo.sunSpecularModel[3] = hasPrevFrame
		? std::max(prevFrameTimeOffset, 0.0f) - static_cast<float>(std::clamp(gs->frameNum - prevDrawnSimFrame, 0, 3)) : ubo.sunAmbientModel[3];

	const bool drawWater = globalRendering->drawWater && readMap->HasVisibleWater() && MayWaterBeOnScreen();
	waterDrawnLastRender = drawWater;
	// "$info": the overlay CInfoTextureCombiner draws for the active mode (LOS, metal, height, path, Lua shaders)
	const uint32_t infoTexSlot = (infoTextureHandler != nullptr && infoTextureHandler->IsEnabled())
		? VkGLShim::GetBindlessSlot(infoTextureHandler->GetCurrentInfoTexture(), UINT32_MAX)
		: UINT32_MAX;
	const bool hasInfoTex = (infoTexSlot != UINT32_MAX) && (infoTexSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT);

	if (sky != nullptr) {
		ubo.skyColor[0] = sky->skyColor.x; ubo.skyColor[1] = sky->skyColor.y; ubo.skyColor[2] = sky->skyColor.z;
		ubo.skyColor[3] = drawWater ? 1.0f : 0.0f;
		ubo.sunColor[0] = sky->sunColor.x; ubo.sunColor[1] = sky->sunColor.y; ubo.sunColor[2] = sky->sunColor.z;
		ubo.sunColor[3] = hasInfoTex ? 1.0f : 0.0f;
		ubo.fogColor[0] = sky->fogColor.x; ubo.fogColor[1] = sky->fogColor.y; ubo.fogColor[2] = sky->fogColor.z;
		ubo.fogColor[3] = globalRendering->drawFog ? 1.0f : 0.0f;

		const float farDist = std::max(camera->GetFarPlaneDist(), 100.0f);
		const float fogS = sky->fogStart * farDist;
		const float fogE = sky->fogEnd * farDist;
		ubo.fogParams[0] = fogS;
		ubo.fogParams[1] = fogE;
		ubo.fogParams[2] = 1.0f / std::max(1.0f, fogE - fogS);
		ubo.fogParams[3] = sky->cloudDensity;

		const uint32_t skyBoxSlot = VkGLShim::GetBindlessSlot(sky->GetSkyBoxTexture(), 0u);
		const float4& skyAxisAngle = sky->GetSkyAxisAngle();
		CMatrix44f skyBoxMat;
		skyBoxMat.Rotate(skyAxisAngle.w, float3{ skyAxisAngle.x, skyAxisAngle.y, skyAxisAngle.z });
		for (int i = 0; i < 3; ++i) {
			for (int j = 0; j < 3; ++j)
				ubo.skyBoxRot[i][j] = skyBoxMat.m[i * 4 + j];
		}
		ubo.skyBoxRot[0][3] = static_cast<float>(skyBoxSlot);
		ubo.skyBoxRot[1][3] = (skyBoxSlot < VkTextureCache::FIRST_DYNAMIC_SLOT) ? 0.0f : (sky->IsSkyBoxFlat() ? 2.0f : 1.0f);
		ubo.skyBoxRot[2][3] = sky->GetLight()->GetLightDir().w;
		ubo.skyPlaneColor[0] = waterRendering->planeColor.x;
		ubo.skyPlaneColor[1] = waterRendering->planeColor.y;
		ubo.skyPlaneColor[2] = waterRendering->planeColor.z;
		ubo.skyPlaneColor[3] = (waterRendering->hasWaterPlane && !globalRendering->drawDebugCubeMap) ? 1.0f : 0.0f;
		ubo.skyCloudColor[0] = sky->cloudColor.x;
		ubo.skyCloudColor[1] = sky->cloudColor.y;
		ubo.skyCloudColor[2] = sky->cloudColor.z;
		ubo.skyCloudColor[3] = (static_cast<float>(gs->frameNum) + globalRendering->timeOffset) * 0.005f;
	}
	ubo.voidParams[0] = mapRendering->voidGround ? 1.0f : 0.0f;
	ubo.voidParams[1] = mapRendering->voidWater ? 1.0f : 0.0f;
	ubo.voidParams[2] = mapInfo->map.voidAlphaMin;
	ubo.voidParams[3] = static_cast<float>(damageNoiseSlot);
	ubo.linearAmbientModel[3] = featureBrightnessConfig;

	ubo.waterBaseColor[0] = waterRendering->baseColor.x;
	ubo.waterBaseColor[1] = waterRendering->baseColor.y;
	ubo.waterBaseColor[2] = waterRendering->baseColor.z;
	ubo.waterBaseColor[3] = waterRendering->surfaceAlpha;

	ubo.waterMinColor[0] = waterRendering->minColor.x;
	ubo.waterMinColor[1] = waterRendering->minColor.y;
	ubo.waterMinColor[2] = waterRendering->minColor.z;
	ubo.waterMinColor[3] = waterRendering->fresnelMin;

	ubo.waterAbsorbColor[0] = waterRendering->absorb.x;
	ubo.waterAbsorbColor[1] = waterRendering->absorb.y;
	ubo.waterAbsorbColor[2] = waterRendering->absorb.z;
	ubo.waterAbsorbColor[3] = waterRendering->fresnelMax;

	ubo.waterSurfaceColor[0] = waterRendering->surfaceColor.x;
	ubo.waterSurfaceColor[1] = waterRendering->surfaceColor.y;
	ubo.waterSurfaceColor[2] = waterRendering->surfaceColor.z;
	ubo.waterSurfaceColor[3] = waterRendering->fresnelPower;

	ubo.mapSize[0] = static_cast<float>(mapDims.mapx * SQUARE_SIZE);
	ubo.mapSize[1] = static_cast<float>(mapDims.mapy * SQUARE_SIZE);
	ubo.mapSize[2] = static_cast<float>(numBigTexX);
	ubo.mapSize[3] = static_cast<float>(numBigTexY);

	ubo.renderParams[0] = static_cast<float>(curRenderExtent.width);
	ubo.renderParams[1] = static_cast<float>(curRenderExtent.height);
	ubo.renderParams[2] = static_cast<float>(curDisplayExtent.width);
	ubo.renderParams[3] = static_cast<float>(curDisplayExtent.height);

	// Exact 1:1 heightmap patch counts for fallback vertex terrain & full-resolution terrain shadow pass
	const uint32_t terrainFallbackPatchesX = (static_cast<uint32_t>(std::max(1, mapDims.mapx)) + 15u) / 16u;
	const uint32_t terrainFallbackPatchesZ = (static_cast<uint32_t>(std::max(1, mapDims.mapy)) + 15u) / 16u;
	ubo.jitterParams[0] = jx;
	ubo.jitterParams[1] = jy;
	ubo.jitterParams[2] = static_cast<float>(dlssModeConfig);
	ubo.jitterParams[3] = static_cast<float>(terrainFallbackPatchesX);

	uint32_t flags = 0;
	uint32_t widgetGbufferOutputs = 0u;
	for (uint32_t i = 0; HasWidgetGbuffer() && i < WIDGET_GBUFFER_COUNT; ++i) {
		if (frameCounter - widgetGbufferUseFrame[i] <= 2u)
			widgetGbufferOutputs |= 1u << i;
	}
	if (widgetGbufferOutputs != 0u && !anyRtx) flags |= VK_FLAG_WIDGET_GBUFFER;
	if (wantRtxShadows)       flags |= VK_FLAG_RTX_SHADOWS;
	if (wantRtxGi)            flags |= VK_FLAG_RTX_GI;
	if (wantPathTrace)        flags |= VK_FLAG_RTX_PATHTRACING;
	if (wantPathTraceQuality) flags |= VK_FLAG_RTX_PATHTRACING_QUALITY | VK_FLAG_LINEAR_LIGHT;
	if (effRecoilLights >= 1)   flags |= VK_FLAG_RECOILLIGHTS;
	if (effRecoilLights >= 2)   flags |= VK_FLAG_RECOILLIGHTS_HIGH;
	if (useShadowMap)         flags |= VK_FLAG_USE_SHADOWMAP;
	if (anyRtx)               flags |= VK_FLAG_HAS_TLAS;
	if (activeDlss != DlssMode::Off) flags |= VK_FLAG_DLSS_ACTIVE;
	renderedJittered = (activeDlss != DlssMode::Off);
	if (effFrameGen)          flags |= VK_FLAG_FRAMEGEN_ACTIVE;
	if (hasPrevFrame)         flags |= VK_FLAG_HISTORY_VALID;
	if (hasSplatTextures)     flags |= VK_FLAG_HAS_SPLAT;
	if (hasSpecularTexture) flags |= VK_FLAG_HAS_SPECULAR_MAP;
	if (qp.terrainNormals && hasNormalsTexture)  flags |= VK_FLAG_HAS_NORMALS_MAP;
	if (neuralTexModeConfig > 0) flags |= VK_FLAG_NEURAL_TEXTURES;
	if (qp.terrainFullDetail && hasBlendNormalsTexture)  flags |= VK_FLAG_HAS_BLEND_NORMALS;
	if (qp.terrainFullDetail && hasSplatNormalTextures)  flags |= VK_FLAG_HAS_SPLAT_NORMALS;
	const bool liveSplatDiffAlpha = (mapRendering != nullptr) ? mapRendering->splatDetailNormalDiffuseAlpha : splatNormalDiffuseAlpha;
	if (qp.terrainFullDetail && liveSplatDiffAlpha) flags |= VK_FLAG_SPLAT_NORMAL_DIFFUSE_ALPHA;
	if (qp.terrainFullDetail && hasSkyReflectModTexture) flags |= VK_FLAG_HAS_SKY_REFLECT_MOD;
	if (hasLightEmissionTexture)                         flags |= VK_FLAG_HAS_LIGHT_EMISSION;
	if (qp.allowExtraEffects && neuralTexModeConfig == 3) flags |= VK_FLAG_NEURAL_SUPERDET;
	if (zeroGlMode)               flags |= VK_FLAG_ZERO_GL;
	if (qualityConfig == 0)       flags |= VK_FLAG_SKIP_FXAA;
	if (activeDlss != DlssMode::Off && dlss.IsNgxActive()) flags |= VK_FLAG_NGX_DLSS;
	if (hdrActive)                flags |= VK_FLAG_HDR_OUTPUT;
	if (!anyRtx && !hdrActive)    flags |= VK_FLAG_CLAMP_OUTPUT;
	if (frameCounter - widgetSharpenFrame <= 2u) flags |= VK_FLAG_WIDGET_SHARPEN;

	// Without Ray Reconstruction, which needs new noise in every frame, a frozen seed keeps a paused image still
	bool camUnchanged = hasPrevFrame;
	if (camUnchanged) {
		for (int mi = 0; mi < 16; ++mi) {
			if (std::fabs(vpUnjit.m[mi] - prevViewProjMat[mi]) > 1e-5f) {
				camUnchanged = false;
				break;
			}
		}
	}
	uint32_t rtSeedFrame = frameCounter;
	if (gs != nullptr && gs->paused && camUnchanged && !(wantDlssRr && wantPathTraceQuality)) {
		if (!pausedSeedValid) {
			pausedSeedFrame = frameCounter;
			pausedSeedValid = true;
		}
		rtSeedFrame = pausedSeedFrame;
	} else {
		pausedSeedValid = false;
	}

	ubo.featureFlags[0] = flags;
	ubo.featureFlags[1] = rtSeedFrame;
	ubo.featureFlags[2] = (heightTexSlot != UINT32_MAX) ? heightTexSlot : VkTextureCache::FALLBACK_BLACK;
	ubo.featureFlags[3] = minimapTexSlot;

	ubo.mapTexSlots0[0] = normalsTexSlot;
	ubo.mapTexSlots0[1] = detailTexSlot;
	ubo.mapTexSlots0[2] = shadingTexSlot;
	ubo.mapTexSlots0[3] = specularTexSlot;

	ubo.mapTexSlots1[0] = splatDistrTexSlot;
	ubo.mapTexSlots1[1] = splatDetailTexSlot;
	ubo.mapTexSlots1[2] = hasInfoTex ? infoTexSlot : VkTextureCache::FALLBACK_WHITE;
	ubo.mapTexSlots1[3] = static_cast<uint32_t>(squareTexSlots.size());

	ubo.mapTexSlots2[0] = splatNormalTexSlots[0];
	ubo.mapTexSlots2[1] = splatNormalTexSlots[1];
	ubo.mapTexSlots2[2] = splatNormalTexSlots[2];
	ubo.mapTexSlots2[3] = splatNormalTexSlots[3];

	ubo.mapTexSlots3[0] = blendNormalsTexSlot;
	ubo.mapTexSlots3[1] = skyReflectModTexSlot;
	ubo.mapTexSlots3[2] = lightEmissionTexSlot;
	ubo.mapTexSlots3[3] = grassDensityTexSlot;

	// Use live mapRendering splat scales/mults (gadgets update these at runtime, matching SMFRenderState.cpp)
	const float4 splatScalesLive = (mapRendering != nullptr) ? mapRendering->splatTexScales : mapInfo->splats.texScales;
	const float4 splatMultsLive  = (mapRendering != nullptr) ? mapRendering->splatTexMults  : mapInfo->splats.texMults;
	ubo.splatScales[0] = splatScalesLive.x;
	ubo.splatScales[1] = splatScalesLive.y;
	ubo.splatScales[2] = splatScalesLive.z;
	ubo.splatScales[3] = splatScalesLive.w;

	ubo.splatMults[0] = splatMultsLive.x;
	ubo.splatMults[1] = splatMultsLive.y;
	ubo.splatMults[2] = splatMultsLive.z;
	ubo.splatMults[3] = splatMultsLive.w;

	// Exact SMFRenderState.cpp infoTex UV scale (pwr2map) and intensity multiplier (1.0=LOS/etc, 2.0=Metal map!)
	const float infoTexMul = (hasInfoTex && infoTextureHandler != nullptr)
		? (infoTextureHandler->InMetalMode() ? 2.0f : 1.0f)
		: 0.0f;
	ubo.infoTexParams[0] = 1.0f / static_cast<float>(std::max(1, mapDims.pwr2mapx) * SQUARE_SIZE);
	ubo.infoTexParams[1] = 1.0f / static_cast<float>(std::max(1, mapDims.pwr2mapy) * SQUARE_SIZE);
	ubo.infoTexParams[2] = infoTexMul;
	ubo.infoTexParams[3] = (envCubeSlot != UINT32_MAX && envCubeSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT)
		? static_cast<float>(envCubeSlot) : 0.0f;

	// Frustum planes + height bounds for VK_EXT_mesh_shader terrain culling & Vulkan nano-particles
	const auto& frustum = camera->GetFrustum();
	for (int p = 0; p < 6; ++p) {
		ubo.frustumPlanes[p][0] = frustum.planes[p].x;
		ubo.frustumPlanes[p][1] = frustum.planes[p].y;
		ubo.frustumPlanes[p][2] = frustum.planes[p].z;
		ubo.frustumPlanes[p][3] = frustum.planes[p].w;
	}
	ubo.heightBounds[0] = readMap->GetCurrMinHeight() - 32.0f;
	ubo.heightBounds[1] = readMap->GetCurrMaxHeight() + 32.0f;
	ubo.heightBounds[2] = (projectileDrawer != nullptr && projectileDrawer->GetWantSoften() > 0)
		? CProjectileDrawer::GetSoftenThreshold() : 0.0f;
	ubo.heightBounds[3] = CProjectileDrawer::GetSoftenExponent();

	const float3& camRight = camera->GetRight();
	const float3& camUp    = camera->GetUp();
	ubo.cameraRight[0] = camRight.x; ubo.cameraRight[1] = camRight.y; ubo.cameraRight[2] = camRight.z;
	ubo.cameraRight[3] = static_cast<float>(gs->frameNum) + globalRendering->timeOffset;
	ubo.cameraUp[0] = camUp.x; ubo.cameraUp[1] = camUp.y; ubo.cameraUp[2] = camUp.z;
	ubo.cameraUp[3] = static_cast<float>(std::max<size_t>(1u, particleAtlasSlots.size()));

	for (uint32_t k = 0; k < 4u; ++k) {
		ubo.particleAtlas0[k] = (k < particleAtlasSlots.size()) ? particleAtlasSlots[k] : VkTextureCache::FALLBACK_BLACK;
		ubo.particleAtlas1[k] = !groundFxAtlasSlots.empty()
			? ((k < groundFxAtlasSlots.size()) ? groundFxAtlasSlots[k] : VkTextureCache::FALLBACK_BLACK)
			: ((k + 4u < particleAtlasSlots.size()) ? particleAtlasSlots[k + 4u] : VkTextureCache::FALLBACK_BLACK);
	}

	const auto& ap = NanoParticles::GetConfig().appearance;
	ubo.nanoParams0[0] = ap.drawRadius;     ubo.nanoParams0[1] = ap.sizeVariation;  ubo.nanoParams0[2] = ap.baseAlpha;            ubo.nanoParams0[3] = ap.alphaVariation;
	ubo.nanoParams1[0] = ap.glowScale;      ubo.nanoParams1[1] = ap.glowIntensity;  ubo.nanoParams1[2] = ap.glowFalloff;          ubo.nanoParams1[3] = ap.colorEqualize;
	ubo.nanoParams2[0] = ap.colorTargetLuma;ubo.nanoParams2[1] = ap.hueJitter;      ubo.nanoParams2[2] = ap.coreBoost;            ubo.nanoParams2[3] = ap.showInside;
	ubo.nanoParams3[0] = ap.noiseAmount;    ubo.nanoParams3[1] = ap.noiseScale;     ubo.nanoParams3[2] = ap.whiteHotspot;         ubo.nanoParams3[3] = ap.whiteHotspotThreshold;
	ubo.nanoParams4[0] = ap.rotationRange;  ubo.nanoParams4[1] = ap.rotationRate / GAME_SPEED; ubo.nanoParams4[2] = ap.noiseSpeed / GAME_SPEED; ubo.nanoParams4[3] = static_cast<float>(numDynLights);

	// Exact BumpWater parameters (matching BumpWater.cpp:417-501 verbatim), scaled cleanly by VulkanQuality
	const bool bwShoreWaves   = qp.waterShore && configHandler->GetBool("BumpWaterShoreWaves") && waterRendering->shoreWaves && (waterCoastSlot != UINT32_MAX);
	const int  rawBwRefl      = configHandler->GetInt("BumpWaterReflection");
	const int  bwReflection   = (qp.waterReflSize > 0u) ? (qp.waterReflTerrain ? rawBwRefl : std::min(rawBwRefl, 1)) : 0;
	const bool bwRefraction   = qp.waterRefractDistort && (configHandler->GetInt("BumpWaterRefraction") > 0);
	const bool bwBlurRefl     = qp.waterBlurRefl && configHandler->GetBool("BumpWaterBlurReflection");
	const bool bwEndlessOcean = configHandler->GetBool("BumpWaterEndlessOcean") && waterRendering->hasWaterPlane
		&& (readMap->HasVisibleWater() || waterRendering->forceRendering);

	const float mapWorldX = static_cast<float>(mapDims.mapx * SQUARE_SIZE);
	const float mapWorldZ = static_cast<float>(mapDims.mapy * SQUARE_SIZE);
	const float bwScaleX = (mapWorldX > mapWorldZ)
		? (static_cast<float>(mapDims.mapy >> 6) / 16.0f) * (mapWorldX / mapWorldZ)
		: (static_cast<float>(mapDims.mapx >> 6) / 16.0f);
	const float bwScaleZ = (mapWorldX > mapWorldZ)
		? (static_cast<float>(mapDims.mapy >> 6) / 16.0f)
		: (static_cast<float>(mapDims.mapx >> 6) / 16.0f) * (mapWorldZ / mapWorldX);

	ubo.waterDiffuseSpec[0] = waterRendering->diffuseColor.x;
	ubo.waterDiffuseSpec[1] = waterRendering->diffuseColor.y;
	ubo.waterDiffuseSpec[2] = waterRendering->diffuseColor.z;
	ubo.waterDiffuseSpec[3] = waterRendering->diffuseFactor * 15.0f;

	ubo.waterSpecParams[0] = waterRendering->specularColor.x;
	ubo.waterSpecParams[1] = waterRendering->specularColor.y;
	ubo.waterSpecParams[2] = waterRendering->specularColor.z;
	ubo.waterSpecParams[3] = waterRendering->specularPower;

	ubo.waterLighting[0] = waterRendering->specularFactor;
	ubo.waterLighting[1] = waterRendering->ambientFactor;
	ubo.waterLighting[2] = waterRendering->reflDistortion;
	ubo.waterLighting[3] = (static_cast<float>(gs->frameNum) + globalRendering->timeOffset) / 15000.0f;

	ubo.waterPerlin[0] = waterRendering->perlinStartFreq;
	ubo.waterPerlin[1] = waterRendering->perlinLacunarity;
	ubo.waterPerlin[2] = waterRendering->perlinAmplitude;
	ubo.waterPerlin[3] = waterRendering->waveOffsetFactor;

	ubo.waterShore[0] = std::max(waterRendering->waveLength, 0.001f);
	ubo.waterShore[1] = waterRendering->waveFoamDistortion;
	ubo.waterShore[2] = waterRendering->waveFoamIntensity;
	ubo.waterShore[3] = waterRendering->causticsResolution;

	ubo.waterMisc[0] = waterRendering->causticsStrength;
	ubo.waterMisc[1] = waterRendering->blurBase;
	ubo.waterMisc[2] = waterRendering->blurExponent;
	ubo.waterMisc[3] = bwEndlessOcean ? 1.0f : 0.0f;

	ubo.waterTexGenPlane[0] = 1.0f / std::max(1.0f, mapWorldX);
	ubo.waterTexGenPlane[1] = 1.0f / std::max(1.0f, mapWorldZ);
	ubo.waterTexGenPlane[2] = bwScaleX / std::max(1.0f, mapWorldX);
	ubo.waterTexGenPlane[3] = bwScaleZ / std::max(1.0f, mapWorldZ);

	ubo.waterProjParams[0] = vkProjUnjit.m[14]; // pm14 in Vulkan [0,1] clip space
	ubo.waterProjParams[1] = vkProjUnjit.m[10]; // pm10 in Vulkan [0,1] clip space
	ubo.waterProjParams[2] = 15.0f;
	ubo.waterProjParams[3] = 15.0f;

	ubo.waterClipPlane[0] = 0.0f;
	ubo.waterClipPlane[1] = 0.0f;
	ubo.waterClipPlane[2] = 0.0f;
	ubo.waterClipPlane[3] = 0.0f;

	const uint32_t curCausticSlot = !waterCausticSlots.empty()
		? waterCausticSlots[static_cast<size_t>(std::max(0, gs->frameNum)) % waterCausticSlots.size()]
		: VkTextureCache::FALLBACK_BLACK;
	uint32_t waterFlags = 0u;
	if (bwShoreWaves)   waterFlags |= (1u << 0);
	if (bwRefraction)   waterFlags |= (1u << 1);
	if (bwReflection > 0) waterFlags |= (1u << 2);
	if (bwBlurRefl)     waterFlags |= (1u << 3);
	if (bwEndlessOcean) waterFlags |= (1u << 4);

	// The patches of the terrain shadow pass. Their quads grow with the shadow map's texels.
	const uint32_t shLod = (shadowFit.texelSize < 1.5f) ? 0u : ((shadowFit.texelSize < 3.0f) ? 1u : 2u);
	const uint32_t shPatchSquares = 32u << shLod;
	const float invShPatchSize = 1.0f / static_cast<float>(shPatchSquares * SQUARE_SIZE);
	const int lastShPatchX = (std::max(1, mapDims.mapx) - 1) / static_cast<int>(shPatchSquares);
	const int lastShPatchZ = (std::max(1, mapDims.mapy) - 1) / static_cast<int>(shPatchSquares);
	const uint32_t shMinPX = std::clamp(static_cast<int>(shadowFit.casterMins.x * invShPatchSize), 0, lastShPatchX);
	const uint32_t shMaxPX = std::clamp(static_cast<int>(shadowFit.casterMaxs.x * invShPatchSize), 0, lastShPatchX);
	const uint32_t shMinPZ = std::clamp(static_cast<int>(shadowFit.casterMins.y * invShPatchSize), 0, lastShPatchZ);
	const uint32_t shMaxPZ = std::clamp(static_cast<int>(shadowFit.casterMaxs.y * invShPatchSize), 0, lastShPatchZ);
	const uint32_t shCountX = (shMaxPX - shMinPX) + 1u;
	const uint32_t shCountZ = (shMaxPZ - shMinPZ) + 1u;

	// Compute tight frustum-visible patch bounds + LOD step for non-mesh-shader fallback terrain (10x-40x fewer verts on old GPUs!)
	const uint32_t fallbackLodStep = (qualityConfig <= 1) ? 2u : 1u;
	auto computeFallbackTerrainBounds = [&](const float frustPlanes[6][4], uint32_t lodStep, uint32_t& outPacked, uint32_t& outDrawCount) {
		const uint32_t cellSpan = 16u * lodStep;
		const uint32_t totalPX = std::max(1u, (static_cast<uint32_t>(std::max(1, mapDims.mapx)) + cellSpan - 1u) / cellSpan);
		const uint32_t totalPZ = std::max(1u, (static_cast<uint32_t>(std::max(1, mapDims.mapy)) + cellSpan - 1u) / cellSpan);
		if (totalPX > 255u || totalPZ > 255u) {
			outPacked = (lodStep << 24u);
			outDrawCount = totalPX * totalPZ;
			return;
		}
		const float pWorld = static_cast<float>(cellSpan * SQUARE_SIZE);
		const float minH = readMap->GetCurrMinHeight() - 32.0f;
		const float maxH = readMap->GetCurrMaxHeight() + 32.0f;
		uint32_t minPX = totalPX, maxPX = 0u, minPZ = totalPZ, maxPZ = 0u;
		for (uint32_t pz = 0; pz < totalPZ; ++pz) {
			const float z0 = static_cast<float>(pz) * pWorld;
			const float z1 = z0 + pWorld;
			for (uint32_t px = 0; px < totalPX; ++px) {
				const float x0 = static_cast<float>(px) * pWorld;
				const float x1 = x0 + pWorld;
				bool vis = true;
				for (int pl = 0; pl < 6; ++pl) {
					const float nx = frustPlanes[pl][0];
					const float ny = frustPlanes[pl][1];
					const float nz = frustPlanes[pl][2];
					const float d  = frustPlanes[pl][3];
					const float vx = (nx >= 0.0f) ? x1 : x0;
					const float vy = (ny >= 0.0f) ? maxH : minH;
					const float vz = (nz >= 0.0f) ? z1 : z0;
					if (nx * vx + ny * vy + nz * vz + d < 0.0f) {
						vis = false;
						break;
					}
				}
				if (vis) {
					if (px < minPX) minPX = px;
					if (px > maxPX) maxPX = px;
					if (pz < minPZ) minPZ = pz;
					if (pz > maxPZ) maxPZ = pz;
				}
			}
		}
		if (minPX > maxPX || minPZ > maxPZ) {
			outPacked = (lodStep << 24u) | (1u << 16u);
			outDrawCount = 0u;
			return;
		}
		const uint32_t cntX = (maxPX - minPX) + 1u;
		const uint32_t cntZ = (maxPZ - minPZ) + 1u;
		outPacked = (minPX & 0xFFu) | ((minPZ & 0xFFu) << 8u) | ((cntX & 0xFFu) << 16u) | ((lodStep & 0xFu) << 24u);
		outDrawCount = cntX * cntZ;
	};

	// The seabed of a map with void water isn't drawn, so there is nothing left of one that is all below sea level
	const bool drawGround = globalRendering->drawGround && !readMap->HasOnlyVoidWater();
	const bool terrainHasHoles = mapRendering->voidGround || mapRendering->voidWater;
	const bool needFullGbuf = anyRtx || (activeDlss != DlssMode::Off) || effFrameGen;
	const bool plainSurfaces = !needFullGbuf && (static_cast<NeuralTexMode>(neuralTexModeConfig) == NeuralTexMode::Off);
	const bool useFallbackTerrCpuCull = (terrainMeshPipes[0][terrainHasHoles][plainSurfaces] == VK_NULL_HANDLE || ctx.fn.vkCmdDrawMeshTasksEXT == nullptr);
	uint32_t mainTerrPacked = (fallbackLodStep << 24u);
	uint32_t mainTerrDrawCount = terrainFallbackPatchesX * terrainFallbackPatchesZ;
	if (useFallbackTerrCpuCull) {
		computeFallbackTerrainBounds(ubo.frustumPlanes, fallbackLodStep, mainTerrPacked, mainTerrDrawCount);
	}

	ubo.waterTexSlots[0]  = waterNormalSlot;
	ubo.waterTexSlots[1]  = waterFoamSlot;
	ubo.waterTexSlots[2]  = waterWaveRandSlot;
	ubo.waterTexSlots[3]  = (waterCoastSlot != UINT32_MAX) ? waterCoastSlot : VkTextureCache::FALLBACK_BLACK;
	ubo.waterTexSlots2[0] = curCausticSlot;
	ubo.waterTexSlots2[1] = waterFlags;
	ubo.waterTexSlots2[2] = (shMinPX & 0xFFu) | ((shMinPZ & 0xFFu) << 8u) | ((shCountX & 0xFFu) << 16u)
		| ((std::min(numSpotLights, 64u) & 0xFFu) << 24u);
	ubo.waterTexSlots2[3] = mainTerrPacked;
	const float hdrPeak = std::clamp(swapchain.hdrPeakNits, 300.0f, 4000.0f);
	const float hdrUi   = std::clamp(swapchain.hdrUiNits, 80.0f, std::min(1000.0f, hdrPeak));
	ubo.hdrParams[0] = hdrPeak;
	ubo.hdrParams[1] = hdrUi;
	ubo.hdrParams[2] = hdrActive ? std::pow(std::max(1.0f, hdrPeak / hdrUi), 1.0f / 2.2f) : 1.0f;
	ubo.hdrParams[3] = hdrActive ? static_cast<float>(swapchain.activeHdrMode) : 0.0f;

	// Build planar reflection UBO (mirrored across y = 0 plane via viewMat * diag(1,-1,1,1))
	const uint32_t activeReflSize = std::max(1u, curWaterReflSize);
	const bool doWaterReflPass = drawWater && (bwReflection > 0) && (qp.waterReflSize > 0u) && !wantPathTraceQuality;
	uint32_t reflTerrDrawCount = mainTerrDrawCount;
	if (doWaterReflPass) {
		VkFrameUBO reflUbo = ubo;
		CMatrix44f viewRefl = viewMat;
		viewRefl.m[4] = -viewRefl.m[4];
		viewRefl.m[5] = -viewRefl.m[5];
		viewRefl.m[6] = -viewRefl.m[6];
		viewRefl.m[7] = -viewRefl.m[7];
		const CMatrix44f vpRefl = vkProjUnjit * viewRefl;
		const CMatrix44f invVpRefl = vpRefl.Invert();
		CopyMat4(reflUbo.viewProj, vpRefl);
		CopyMat4(reflUbo.unjitteredViewProj, vpRefl);
		CopyMat4(reflUbo.invViewProj, invVpRefl);
		CopyMat4(reflUbo.prevViewProj, vpRefl);
		reflUbo.cameraPos[1] = -camPos.y;
		for (int p = 0; p < 6; ++p)
			reflUbo.frustumPlanes[p][1] = -ubo.frustumPlanes[p][1];
		if (useFallbackTerrCpuCull && bwReflection >= 2) {
			uint32_t reflTerrPacked = (2u << 24u);
			computeFallbackTerrainBounds(reflUbo.frustumPlanes, 2u, reflTerrPacked, reflTerrDrawCount);
			reflUbo.waterTexSlots2[3] = reflTerrPacked;
		}
		reflUbo.renderParams[0] = static_cast<float>(activeReflSize);
		reflUbo.renderParams[1] = static_cast<float>(activeReflSize);
		reflUbo.jitterParams[0] = 0.0f;
		reflUbo.jitterParams[1] = 0.0f;
		reflUbo.waterClipPlane[0] = 0.0f;
		reflUbo.waterClipPlane[1] = 1.0f;
		reflUbo.waterClipPlane[2] = 0.0f;
		reflUbo.waterClipPlane[3] = 5.0f; // hide shoreline cracks matching BumpWater.cpp:1031
		reflUbo.featureFlags[0] &= ~VK_FLAG_USE_SHADOWMAP;
		std::memcpy(waterReflUboBufs[fi].mapped, &reflUbo, sizeof(VkFrameUBO));
	}

	// Record complete Vulkan 1.4 frame in a single command buffer submission!
	VkCommandBuffer cmd = slot.cmdBuf;
	VkCommandBufferBeginInfo bi{};
	bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	ctx.fn.vkBeginCommandBuffer(cmd, &bi);

	RecordTransformCopies(cmd, fi);

	const bool activeDlssRr = wantDlssRr && dlss.EnsureFeatureRR(ctx, cmd, curRenderExtent, curDisplayExtent, activeDlss);
	if (activeDlssRr) {
		ubo.featureFlags[0] |= VK_FLAG_DLSS_RR_ACTIVE;
	} else {
		ubo.featureFlags[0] &= ~VK_FLAG_DLSS_RR_ACTIVE;
	}
	// How many particles cast a shadow in this frame is known when their geometry is ready
	const bool renderSmokeShadow = renderShadowThisFrame && wantAlphaParticles && (smokeShadowSlot != 0u) && (smokeShadowIndxCount > 0u);
	if (renderShadowThisFrame)
		smokeShadowValid = renderSmokeShadow;
	ubo.smokeShadow[0] = smokeShadowValid ? smokeShadowSlot : 0u;
	ubo.smokeShadow[1] = (shadowHandler.shadowColorMode > 0) ? 0u : 1u;
	std::memcpy(&ubo.smokeShadow[2], &particleVertBufs[fi].deviceAddress, sizeof(VkDeviceAddress));

	SetLinearLight(ubo);
	std::memcpy(uboBufs[fi].mapped, &ubo, sizeof(VkFrameUBO));
	lastRealFrameUbo = ubo;
	hasLastRealFrameUbo = true;

	if (zeroGlMode) {
		texCache.RecordPendingUploads(ctx, cmd);
		overlay.RecordOffscreenPasses(ctx, texCache, cmd, &gl4Runtime);
	}

	VkDescriptorSet sceneBind[2] = { texCache.bindlessSet, sceneSets[fi] };

	// === PASS 1: Shadow Map OR Dynamic RT TLAS Build ===
	if (renderShadowThisFrame) {
		ctx.TransitionImage(cmd, shadowMap.image, VK_IMAGE_ASPECT_DEPTH_BIT,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

		VkRenderingAttachmentInfo shDepthAtt{};
		shDepthAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		shDepthAtt.imageView = shadowMap.view;
		shDepthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
		shDepthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		shDepthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		shDepthAtt.clearValue.depthStencil = { 1.0f, 0 };

		VkRenderingInfo shRend{};
		shRend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		shRend.renderArea = { {0, 0}, { activeShadowSize, activeShadowSize } };
		shRend.layerCount = 1;
		shRend.pDepthAttachment = &shDepthAtt;

		ctx.fn.vkCmdBeginRendering(cmd, &shRend);
		VkViewport svp{ 0.0f, 0.0f, static_cast<float>(activeShadowSize), static_cast<float>(activeShadowSize), 0.0f, 1.0f };
		VkRect2D ssc{ {0, 0}, { activeShadowSize, activeShadowSize } };
		ctx.fn.vkCmdSetViewport(cmd, 0, 1, &svp);
		ctx.fn.vkCmdSetScissor(cmd, 0, 1, &ssc);

		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipeLayout, 0, 2, sceneBind, 0, nullptr);

		if (drawGround && terrainShadowPipe != VK_NULL_HANDLE) {
			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, terrainShadowPipe);
			ctx.fn.vkCmdBindIndexBuffer(cmd, terrainPatchIndxBuf.buffer, 0, VK_INDEX_TYPE_UINT16);
			// Of each row the patches from the first to the last that may be in the shadow map
			CMatrix44f shadowVp;
			std::memcpy(&shadowVp.m[0], ubo.shadowViewProj, sizeof(ubo.shadowViewProj));
			const float patchSize = static_cast<float>(shPatchSquares * SQUARE_SIZE);
			const auto isPatchInShadowMap = [&](uint32_t px, uint32_t pz) {
				uint32_t outside = ~0u;
				for (uint32_t corner = 0u; corner < 8u; ++corner) {
					const float4 clip = shadowVp * float4(
						static_cast<float>(shMinPX + px + (corner & 1u)) * patchSize,
						ubo.heightBounds[(corner >> 1u) & 1u],
						static_cast<float>(shMinPZ + pz + (corner >> 2u)) * patchSize, 1.0f);
					outside &= GetOutsideMask(clip.x, clip.y, clip.w);
				}
				return outside == 0u;
			};
			for (uint32_t pz = 0u; pz < shCountZ; ++pz) {
				uint32_t first = 0u, last = shCountX;
				while (first < last && !isPatchInShadowMap(first, pz))
					++first;
				while (last > first && !isPatchInShadowMap(last - 1u, pz))
					--last;
				if (last > first)
					ctx.fn.vkCmdDrawIndexed(cmd, 16u * 16u * 6u, last - first, 0, 0, (shLod << 24u) | (pz * shCountX + first));
			}
		}

		// Units and features; vk_shadow.vert leaves out the translucent units that cast no shadow
		const uint32_t totalCmds = static_cast<uint32_t>(cpuIndirectCmds.size());
		const uint32_t treeEnd = std::min(buildIndirectCmdStart, totalCmds);
		const uint32_t treeStart = std::min(treeIndirectCmdStart, treeEnd);
		if (totalCmds > 0u && modelVertBuf.buffer != VK_NULL_HANDLE) {
			VkDeviceSize zeroOff = 0;
			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipe);
			ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &modelVertBuf.buffer, &zeroOff);
			ctx.fn.vkCmdBindIndexBuffer(cmd, modelIndxBuf.buffer, 0, VK_INDEX_TYPE_UINT32);
			if (treeStart > 0u)
				RecordDrawModelsIndirect(ctx, cmd, indirectBufs[fi].buffer, treeStart);
			if (totalCmds > treeEnd)
				RecordDrawModelsIndirect(ctx, cmd, indirectBufs[fi].buffer, totalCmds - treeEnd, treeEnd);
			if (treeEnd > treeStart) {
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowCutoutPipe);
				RecordDrawModelsIndirect(ctx, cmd, indirectBufs[fi].buffer, treeEnd - treeStart, treeStart);
			}
		}
		ctx.fn.vkCmdEndRendering(cmd);

		ctx.TransitionImage(cmd, shadowMap.image, VK_IMAGE_ASPECT_DEPTH_BIT,
			VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

		if (renderSmokeShadow)
			RecordSmokeShadow(cmd, fi, sceneBind);
	}
	if (anyRtx) {
		if (terrainBlasBuilt && terrainBlasDirty
		 && (frameCounter >= lastTerrainBlasFrame + 8u || frameCounter < lastTerrainBlasFrame)) {
			const float* hm = readMap->GetCornerHeightMapUnsynced();
			const int hmW = mapDims.mapxp1;
			const int hmH = mapDims.mapyp1;
			if (rt.RecordUpdateTerrainBlas(
					ctx, cmd, fi, hm, hmW, hmH,
					hasDirtyBlasRect, dirtyBlasX1, dirtyBlasZ1, dirtyBlasX2, dirtyBlasZ2)) {
				terrainBlasDirty = false;
				hasDirtyBlasRect = false;
				lastTerrainBlasFrame = frameCounter;
			} else {
				hasDirtyBlasRect = false;
				if (rt.terrainBlas.handle == VK_NULL_HANDLE)
					terrainBlasBuilt = false;
			}
		}
		rt.RecordBuildTlas(ctx, cmd, fi);
	}

	// === PASS 1.5: Fast Planar Water Reflection Pass (Sky + Terrain + Units above y=0) ===
	if (doWaterReflPass) {
		ctx.TransitionImage(cmd, waterReflColorImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		// Single-attachment reflection pass (8 B/px vs 24 B/px — skips 3 unused G-buffer MRTs!)
		ctx.TransitionImage(cmd, waterReflDepthImg.image, VK_IMAGE_ASPECT_DEPTH_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

		VkRenderingAttachmentInfo reflColorAtt{};
		reflColorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		reflColorAtt.imageView = waterReflColorImg.view;
		reflColorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		reflColorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		reflColorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

		VkRenderingAttachmentInfo reflDepthAtt{};
		reflDepthAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		reflDepthAtt.imageView = waterReflDepthImg.view;
		reflDepthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
		reflDepthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		reflDepthAtt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
		reflDepthAtt.clearValue.depthStencil = { 1.0f, 0 };

		VkRenderingInfo reflRend{};
		reflRend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		reflRend.renderArea = { {0, 0}, { activeReflSize, activeReflSize } };
		reflRend.layerCount = 1;
		reflRend.colorAttachmentCount = 1;
		reflRend.pColorAttachments = &reflColorAtt;
		reflRend.pDepthAttachment = &reflDepthAtt;

		ctx.fn.vkCmdBeginRendering(cmd, &reflRend);
		VkViewport fvp{ 0.0f, 0.0f, static_cast<float>(activeReflSize), static_cast<float>(activeReflSize), 0.0f, 1.0f };
		VkRect2D fsc{ {0, 0}, { activeReflSize, activeReflSize } };
		ctx.fn.vkCmdSetViewport(cmd, 0, 1, &fvp);
		ctx.fn.vkCmdSetScissor(cmd, 0, 1, &fsc);

		VkDescriptorSet reflBind[2] = { texCache.bindlessSet, waterReflSets[fi] };
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipeLayout, 0, 2, reflBind, 0, nullptr);

		// Sky reflection
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, skyPipe1);
		ctx.fn.vkCmdDraw(cmd, 3, 1, 0, 0);

		// Terrain reflection (matches OpenGL BumpWater.cpp:1042: only render terrain in reflection when BumpWaterReflection >= 2!)
		if (drawGround && bwReflection >= 2) {
			const VkPipeline reflMeshPipe = terrainMeshPipes[1][terrainHasHoles][plainSurfaces];
			if (reflMeshPipe != VK_NULL_HANDLE && ctx.fn.vkCmdDrawMeshTasksEXT != nullptr) {
				const uint32_t patchSpanQuads = 8u;
				const uint32_t patchesX = (static_cast<uint32_t>(std::max(1, mapDims.mapx)) + patchSpanQuads - 1u) / patchSpanQuads;
				const uint32_t patchesZ = (static_cast<uint32_t>(std::max(1, mapDims.mapy)) + patchSpanQuads - 1u) / patchSpanQuads;
				const uint32_t groupsX = (patchesX + 31u) / 32u;
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, reflMeshPipe);
				ctx.fn.vkCmdDrawMeshTasksEXT(cmd, groupsX, patchesZ, 1u);
			} else if (reflTerrDrawCount > 0u) {
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, terrainPipes[1][terrainHasHoles][plainSurfaces]);
				const uint32_t vertsPerPatch = 16u * 16u * 6u;
				ctx.fn.vkCmdDraw(cmd, vertsPerPatch, reflTerrDrawCount, 0, 0);
			}
		}

		// Unit reflections (plus features when BumpWaterReflection >= 2, matching OpenGL BumpWater!)
		const uint32_t totalReflCmds = std::min(buildIndirectCmdStart, static_cast<uint32_t>(cpuIndirectCmds.size()));
		const uint32_t reflUnitCount = std::min(unitIndirectCmdCount, totalReflCmds);
		const uint32_t reflCmdCount = (bwReflection >= 2) ? totalReflCmds : reflUnitCount;
		if (reflCmdCount > 0u && modelVertBuf.buffer != VK_NULL_HANDLE) {
			VkDeviceSize zeroOff = 0;
			ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &modelVertBuf.buffer, &zeroOff);
			ctx.fn.vkCmdBindIndexBuffer(cmd, modelIndxBuf.buffer, 0, VK_INDEX_TYPE_UINT32);
			if (reflUnitCount > 0u) {
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, modelReflectionPipes[plainSurfaces][MODEL_PIPE_SOLID_UNITS]);
				RecordDrawModelsIndirect(ctx, cmd, indirectBufs[fi].buffer, reflUnitCount, 0u);
			}
			if (reflCmdCount > reflUnitCount) {
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, modelReflectionPipes[plainSurfaces][MODEL_PIPE_OTHER]);
				RecordDrawModelsIndirect(ctx, cmd, indirectBufs[fi].buffer, reflCmdCount - reflUnitCount, reflUnitCount);
			}
		}

		ctx.fn.vkCmdEndRendering(cmd);

		ctx.TransitionImage(cmd, waterReflColorImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	}

	// === PASS 2: Unified Dynamic Rendering G-Buffer + Direct Lit HDR Pass (Sky + Terrain + Models) ===
	// Batch Pass 2 start transitions into a single vkCmdPipelineBarrier2 with exact stage masks (no ALL_COMMANDS stall!)
	{
		VkImageMemoryBarrier2 p2Bars[6]{};
		uint32_t bCnt = 0u;
		auto pushBar = [&](VkImage img, VkImageAspectFlags aspect, VkImageLayout newLay,
			VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
			VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
		{
			VkImageMemoryBarrier2& b = p2Bars[bCnt++];
			b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			b.srcStageMask = srcStage;
			b.srcAccessMask = srcAccess;
			b.dstStageMask = dstStage;
			b.dstAccessMask = dstAccess;
			b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			b.newLayout = newLay;
			b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			b.image = img;
			b.subresourceRange = { aspect, 0u, 1u, 0u, 1u };
		};

		const VkPipelineStageFlags2 prevColorReadStages =
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
			| VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		const VkAccessFlags2 prevColorAccess =
			VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
			| VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

		pushBar(hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			prevColorReadStages, prevColorAccess,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

		pushBar(gAlbedo.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			prevColorReadStages, prevColorAccess,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		pushBar(gNormal.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			prevColorReadStages, prevColorAccess,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		pushBar(gMotion.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			prevColorReadStages, prevColorAccess,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		pushBar(gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
			| VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
			VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
			| VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
		if (overlaysInScene) {
			constexpr VkPipelineStageFlags2 testStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
			pushBar(gDepth.image, VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
				testStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
				testStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
		}

		VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dep.imageMemoryBarrierCount = bCnt;
		dep.pImageMemoryBarriers = p2Bars;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
	}

	VkRenderingAttachmentInfo colorAtts[4]{};
	VkImageView gbufViews[4] = { hdrA.view, gAlbedo.view, gNormal.view, gMotion.view };
	for (uint32_t i = 0; i < 4u; ++i) {
		const bool attNeeded = (i == 0 || i == 2 || needFullGbuf || (i == 1 && widgetGbufferOutputs != 0u));
		colorAtts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		colorAtts[i].imageView = (attNeeded || !ctx.hasUnusedAttachments) ? gbufViews[i] : VK_NULL_HANDLE;
		colorAtts[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		colorAtts[i].loadOp = attNeeded ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		colorAtts[i].storeOp = attNeeded ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
	}
	VkRenderingAttachmentInfo depthAtt{};
	depthAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	depthAtt.imageView = gDepth.view;
	depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
	depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	depthAtt.clearValue.depthStencil = { 1.0f, 0 };

	VkRenderingInfo mainRend{};
	mainRend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	mainRend.renderArea = { {0, 0}, curRenderExtent };
	mainRend.layerCount = 1;
	mainRend.colorAttachmentCount = 4u;
	mainRend.pColorAttachments = colorAtts;
	mainRend.pDepthAttachment = &depthAtt;

	VkViewport rvp{ 0.0f, 0.0f, static_cast<float>(curRenderExtent.width), static_cast<float>(curRenderExtent.height), 0.0f, 1.0f };
	VkRect2D rsc{ {0, 0}, curRenderExtent };
	const auto beginScenePass = [&](const VkRenderingInfo& rend) {
		ctx.fn.vkCmdBeginRendering(cmd, &rend);
		ctx.fn.vkCmdSetViewport(cmd, 0, 1, &rvp);
		ctx.fn.vkCmdSetScissor(cmd, 0, 1, &rsc);
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipeLayout, 0, 2, sceneBind, 0, nullptr);
	};
	// Between passes that draw to the same images
	const auto waitForAttachment = [&](const VkImageObj& img) {
		ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	};
	const auto changeDepthLayout = [&](VkImageLayout from, VkImageLayout to) {
		constexpr VkPipelineStageFlags2 testStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		const bool wasRead = (from == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
		const bool isRead = (to == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
		ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT, from, to,
			wasRead ? (testStages | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) : testStages, wasRead ? 0 : VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			isRead ? (testStages | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) : testStages,
			VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | (isRead ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT));
	};

	// 2a. Visible Opaque Units/Buildings followed by Features
	const auto drawSolidModels = [&]() {
		if (cpuIndirectCmds.empty() || modelVertBuf.buffer == VK_NULL_HANDLE)
			return;
		VkDeviceSize zeroOff = 0;
		ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &modelVertBuf.buffer, &zeroOff);
		ctx.fn.vkCmdBindIndexBuffer(cmd, modelIndxBuf.buffer, 0, VK_INDEX_TYPE_UINT32);
		const uint32_t solidCmds = std::min(buildIndirectCmdStart, static_cast<uint32_t>(cpuIndirectCmds.size()));
		const uint32_t unitCmds = std::min(unitIndirectCmdCount, solidCmds);
		const auto drawPass = [&](ModelPipeKind unitPipe, ModelPipeKind otherPipe) {
			if (unitCmds > 0u) {
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, modelPipes[plainSurfaces][unitPipe]);
				RecordDrawModelsIndirect(ctx, cmd, indirectBufs[fi].buffer, unitCmds, 0u);
			}
			if (solidCmds > unitCmds) {
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, modelPipes[plainSurfaces][otherPipe]);
				RecordDrawModelsIndirect(ctx, cmd, indirectBufs[fi].buffer, solidCmds - unitCmds, unitCmds);
			}
		};
		// Transforming the vertices twice costs far less than shading the surfaces hidden behind others
		drawPass(MODEL_PIPE_DEPTH_UNITS, MODEL_PIPE_DEPTH_OTHER);
		drawPass(MODEL_PIPE_SOLID_UNITS, MODEL_PIPE_OTHER);
	};
	// Cloaked units and those under construction, blended into the opaque pass like cus_gl4 does.
	// The RTX passes light the G-buffer anew, so with them these units follow later.
	const bool translucentUnitsLate = (buildIndirectCmdCount > 0u) && anyRtx;
	const auto drawTranslucentModels = [&]() {
		if (buildIndirectCmdCount == 0u || translucentUnitsLate || modelVertBuf.buffer == VK_NULL_HANDLE)
			return;
		VkDeviceSize zeroOff = 0;
		ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &modelVertBuf.buffer, &zeroOff);
		ctx.fn.vkCmdBindIndexBuffer(cmd, modelIndxBuf.buffer, 0, VK_INDEX_TYPE_UINT32);
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, modelPipes[plainSurfaces][MODEL_PIPE_TRANSLUCENT]);
		RecordDrawModelsIndirect(ctx, cmd, indirectBufs[fi].buffer, buildIndirectCmdCount, buildIndirectCmdStart);
	};

	beginScenePass(mainRend);
	if (!overlaysInScene)
		drawSolidModels(); // before the terrain that they hide

	// 2b. Terrain: full 1:1 heightmap resolution (8 elmos/vert)
	if (drawGround) {
		const VkPipeline activeMeshPipe = terrainMeshPipes[0][terrainHasHoles][plainSurfaces];
		const VkPipeline activeTerrPipe = terrainPipes[0][terrainHasHoles][plainSurfaces];
		if (activeMeshPipe != VK_NULL_HANDLE && ctx.fn.vkCmdDrawMeshTasksEXT != nullptr) {
			const uint32_t patchSpanQuads = 8u;
			const uint32_t patchesX = (static_cast<uint32_t>(std::max(1, mapDims.mapx)) + patchSpanQuads - 1u) / patchSpanQuads;
			const uint32_t patchesZ = (static_cast<uint32_t>(std::max(1, mapDims.mapy)) + patchSpanQuads - 1u) / patchSpanQuads;
			const uint32_t groupsX = (patchesX + 31u) / 32u;
			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, activeMeshPipe);
			ctx.fn.vkCmdDrawMeshTasksEXT(cmd, groupsX, patchesZ, 1u);
		} else if (mainTerrDrawCount > 0u) {
			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, activeTerrPipe);
			const uint32_t vertsPerPatch = 16u * 16u * 6u;
			ctx.fn.vkCmdDraw(cmd, vertsPerPatch, mainTerrDrawCount, 0, 0);
		}
	}

	// 2c. Sky fullscreen triangle at the far plane, behind everything opaque
	ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, skyPipe);
	ctx.fn.vkCmdDraw(cmd, 3, 1, 0, 0);

	// 2c.1 The walls below the map edges (CSMFGroundDrawer::DrawBorder), each only visible from outside its edge
	if (const CBaseGroundDrawer* gd = readMap->GetGroundDrawer(); drawGround && gd != nullptr && gd->DrawMapEdges()) {
		const float3 camPos = camera->GetPos();
		const uint32_t mapx = static_cast<uint32_t>(mapDims.mapx);
		const uint32_t mapy = static_cast<uint32_t>(mapDims.mapy);
		const bool edgeVisible[4] = {
			camPos.x < 0.0f, camPos.x > static_cast<float>(mapx * SQUARE_SIZE),
			camPos.z < 0.0f, camPos.z > static_cast<float>(mapy * SQUARE_SIZE),
		};
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mapBorderPipe);
		for (uint32_t edge = 0; edge < 4u; ++edge) {
			if (edgeVisible[edge])
				ctx.fn.vkCmdDraw(cmd, 6u * ((edge < 2u) ? mapy : mapx), 1u, 0u, edge);
		}
	}

	ctx.fn.vkCmdEndRendering(cmd);

	// See RecordGroundOverlays() for what comes in between
	const auto beginNextCmdBuf = [&]() {
		ctx.fn.vkEndCommandBuffer(cmd);
		slot.finishedCmdBufs[slot.numFinishedCmdBufs++] = cmd;
		cmd = slot.cmdBuf = slot.cmdBufs[VkFrameSlot::MAX_CMD_BUFS - 1u];
		ctx.fn.vkBeginCommandBuffer(cmd, &bi);

		for (VkRenderingAttachmentInfo& att : colorAtts) {
			if (att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)
				att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
		}
		depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	};

	// For the ground decals (building plates, explosion craters, unit tracks) and the ground flashes
	const auto beginBlendPass = [&](const VkImageObj& target, VkImageLayout depthLayout, VkAttachmentLoadOp loadOp = VK_ATTACHMENT_LOAD_OP_LOAD) {
		VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
		colorAtt.imageView = target.view;
		colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		colorAtt.loadOp = loadOp;
		colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		VkRenderingAttachmentInfo testAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
		testAtt.imageView = gDepth.view;
		testAtt.imageLayout = depthLayout;
		testAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
		testAtt.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
		VkRenderingInfo rend{ VK_STRUCTURE_TYPE_RENDERING_INFO };
		rend.renderArea = rsc;
		rend.layerCount = 1;
		rend.colorAttachmentCount = 1;
		rend.pColorAttachments = &colorAtt;
		rend.pDepthAttachment = &testAtt;
		beginScenePass(rend);
	};
	const bool hasDecals = (decalCount > 0u && decalPipe != VK_NULL_HANDLE);
	const auto drawDecals = [&](VkPipeline pipe) {
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
		ctx.fn.vkCmdDraw(cmd, 96u, decalCount, 0u, 0u);
	};
	const bool hasGroundFlashes = (groundFlashIndxCount > 0 && groundFlashPipe != VK_NULL_HANDLE);
	constexpr VkImageLayout depthWriteLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
	constexpr VkImageLayout depthReadLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

	if (overlaysInScene) {
		const bool sceneDepthWanted = (frameCounter - sceneDepthUseFrame <= 2u);
		const bool mapDepthWanted = sceneDepthWanted || (frameCounter - mapDepthUseFrame <= 2u);
		if (mapDepthWanted) {
			changeDepthLayout(depthWriteLayout, depthReadLayout);
			ResolveWidgetDepth(cmd, fi, gl4MapDepthImg, gl4MapDepthCopyPipe, 0u);
		}
		changeDepthLayout(mapDepthWanted ? depthReadLayout : depthWriteLayout, depthWriteLayout);
		pendingGroundDecals = hasDecals ? decalCount : 0u;
		pendingGroundFlashIndices = hasGroundFlashes ? static_cast<uint32_t>(groundFlashIndxCount) : 0u;
		for (const VkImageObj* img : { &hdrA, &gAlbedo, &gNormal, &gMotion })
			waitForAttachment(*img);
		beginNextCmdBuf();
		beginScenePass(mainRend);
		drawSolidModels();
		drawTranslucentModels();
		ctx.fn.vkCmdEndRendering(cmd);

		// Nothing writes the scene's depth from here on
		changeDepthLayout(depthWriteLayout, depthReadLayout);
		const bool modelDepthWanted = (frameCounter - modelDepthUseFrame <= 2u);
		if (sceneDepthWanted)
			RunWidgetGbufferPass(cmd, fi, (modelDepthWanted ? 0u : widgetGbufferOutputs) | (1u << WIDGET_GBUFFER_COUNT));
		if (modelDepthWanted)
			RunWidgetGbufferPass(cmd, fi, widgetGbufferOutputs | (2u << WIDGET_GBUFFER_COUNT));
		else if (!sceneDepthWanted && widgetGbufferOutputs != 0u)
			RunWidgetGbufferPass(cmd, fi, widgetGbufferOutputs);
	} else {
		beginNextCmdBuf();
		// Later passes depth-test against, copy or sample what the opaque pass just wrote
		changeDepthLayout(depthWriteLayout, depthWriteLayout);
		if (buildIndirectCmdCount > 0u && !translucentUnitsLate) {
			for (const VkImageObj* img : { &hdrA, &gAlbedo, &gNormal, &gMotion })
				waitForAttachment(*img);
			beginScenePass(mainRend);
			drawTranslucentModels();
			ctx.fn.vkCmdEndRendering(cmd);
			changeDepthLayout(depthWriteLayout, depthWriteLayout);
		}
		if (widgetGbufferOutputs != 0u)
			RunWidgetGbufferPass(cmd, fi, widgetGbufferOutputs);
		if (hasDecals) {
			waitForAttachment(hdrA);
			beginBlendPass(hdrA, depthWriteLayout);
			drawDecals(decalPipe);
			ctx.fn.vkCmdEndRendering(cmd);
		}
		if (hasDecals && wantPathTraceQuality) {
			waitForAttachment(gAlbedo);
			beginBlendPass(gAlbedo, depthWriteLayout);
			drawDecals(decalAlbedoPipe);
			ctx.fn.vkCmdEndRendering(cmd);
		}
	}

	// Units and particles below the water are drawn before it, so that it tints and refracts them like in OpenGL. The
	// pass behind the water then only shows what sticks out of it.
	const auto drawTranslucentUnits = [&](VkPipeline pipe, const VkImageObj& target, VkImageLayout depthLayout) {
		if (pipe == VK_NULL_HANDLE || modelVertBuf.buffer == VK_NULL_HANDLE)
			return;
		constexpr VkPipelineStageFlags2 depthTestStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		constexpr VkPipelineStageFlags2 depthReadStages = depthTestStages | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		constexpr VkAccessFlags2 depthReads = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		if (depthLayout != VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
			ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
				depthLayout, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
				depthReadStages, depthReads,
				depthTestStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
		}

		const VkImageLayout normalLayout = (depthLayout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL)
			? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		constexpr VkPipelineStageFlags2 normalReadStages = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		ctx.TransitionImage(cmd, gNormal.image, VK_IMAGE_ASPECT_COLOR_BIT,
			normalLayout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			normalReadStages | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

		VkRenderingAttachmentInfo colorAtts[3]{};
		for (VkRenderingAttachmentInfo& att : colorAtts) {
			att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
			att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
			att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		}
		colorAtts[0].imageView = target.view;
		colorAtts[2].imageView = gNormal.view;
		// They write depth like in OpenGL's alpha pass, which hides grass and decals behind them
		VkRenderingAttachmentInfo unitDepthAtt = colorAtts[0];
		unitDepthAtt.imageView = gDepth.view;
		unitDepthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
		VkRenderingInfo unitRend{};
		unitRend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		unitRend.renderArea = { {0, 0}, curRenderExtent };
		unitRend.layerCount = 1;
		unitRend.colorAttachmentCount = 3;
		unitRend.pColorAttachments = colorAtts;
		unitRend.pDepthAttachment = &unitDepthAtt;

		VkDeviceSize zeroOff = 0;
		ctx.fn.vkCmdBeginRendering(cmd, &unitRend);
		ctx.fn.vkCmdSetViewport(cmd, 0, 1, &rvp);
		ctx.fn.vkCmdSetScissor(cmd, 0, 1, &rsc);
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipeLayout, 0, 2, sceneBind, 0, nullptr);
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
		ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &modelVertBuf.buffer, &zeroOff);
		ctx.fn.vkCmdBindIndexBuffer(cmd, modelIndxBuf.buffer, 0, VK_INDEX_TYPE_UINT32);
		RecordDrawModelsIndirect(ctx, cmd, indirectBufs[fi].buffer, buildIndirectCmdCount, buildIndirectCmdStart);
		ctx.fn.vkCmdEndRendering(cmd);

		ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
			VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, depthLayout,
			depthTestStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			depthReadStages, depthReads);
		ctx.TransitionImage(cmd, gNormal.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, normalLayout,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			normalReadStages | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		ctx.TransitionImage(cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	};
	// Expects gDepth in the read-only layout
	const auto drawParticleLayer = [&](VkPipeline particles, VkPipeline nanos) {
		ctx.TransitionImage(cmd, particleLayerImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

		VkRenderingAttachmentInfo layerAtt{};
		layerAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		layerAtt.imageView = particleLayerImg.view;
		layerAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		layerAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		layerAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		VkRenderingAttachmentInfo layerDepthAtt{};
		layerDepthAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		layerDepthAtt.imageView = gDepth.view;
		layerDepthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
		layerDepthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
		layerDepthAtt.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
		VkRenderingInfo layerRend{};
		layerRend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		layerRend.renderArea = { {0, 0}, curRenderExtent };
		layerRend.layerCount = 1;
		layerRend.colorAttachmentCount = 1;
		layerRend.pColorAttachments = &layerAtt;
		layerRend.pDepthAttachment = &layerDepthAtt;

		ctx.fn.vkCmdBeginRendering(cmd, &layerRend);
		ctx.fn.vkCmdSetViewport(cmd, 0, 1, &rvp);
		ctx.fn.vkCmdSetScissor(cmd, 0, 1, &rsc);
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipeLayout, 0, 2, sceneBind, 0, nullptr);
		if (particleIndxCount > 0 && particles != VK_NULL_HANDLE) {
			VkDeviceSize zeroOff = 0;
			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particles);
			ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &particleVertBufs[fi].buffer, &zeroOff);
			ctx.fn.vkCmdBindIndexBuffer(cmd, particleIndxBufs[fi].buffer, 0, VK_INDEX_TYPE_UINT32);
			ctx.fn.vkCmdDrawIndexed(cmd, static_cast<uint32_t>(particleIndxCount), 1u, 0u, 0, 0u);
		}
		if (nanoInstCount > 0 && nanos != VK_NULL_HANDLE) {
			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, nanos);
			ctx.fn.vkCmdDraw(cmd, 42u, static_cast<uint32_t>(nanoInstCount), 0u, 0u);
		}
		ctx.fn.vkCmdEndRendering(cmd);
		ctx.TransitionImage(cmd, particleLayerImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	};
	const auto blendParticleLayer = [&](const VkImageObj& target, bool hasCopyBehind) {
		VkRenderingAttachmentInfo colorAtt{};
		colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		colorAtt.imageView = target.view;
		colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
		colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		VkRenderingInfo blendRend{};
		blendRend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		blendRend.renderArea = { {0, 0}, curRenderExtent };
		blendRend.layerCount = 1;
		blendRend.colorAttachmentCount = 1;
		blendRend.pColorAttachments = &colorAtt;
		ctx.fn.vkCmdBeginRendering(cmd, &blendRend);
		ctx.fn.vkCmdSetViewport(cmd, 0, 1, &rvp);
		ctx.fn.vkCmdSetScissor(cmd, 0, 1, &rsc);
		DrawDepthResolve(cmd, fi, particleLayerPipe, hasCopyBehind ? DEPTH_RESOLVE_SCENE_BEHIND : 0u);
		ctx.fn.vkCmdEndRendering(cmd);
	};

	waitForFillJobs();
	if (wantAlphaParticles) {
		projectileDrawer->CopyAlphaChunks(
			static_cast<VA_TYPE_PROJ*>(particleVertBufs[fi].mapped), maxPVerts, particleVertCount,
			static_cast<uint32_t*>(particleIndxBufs[fi].mapped), maxPIndcs, particleIndxCount, smokeShadowIndxCount, particleBounds
		);
		static_cast<VkDrawIndexedIndirectCommand*>(indirectBufs[fi].mapped)[SMOKE_SHADOW_CMD] = {
			static_cast<uint32_t>(smokeShadowIndxCount), 1u, static_cast<uint32_t>(particleIndxCount), 0, 0u
		};
	}
	const bool particlesBelowWater = (particleBounds.mins.y < 0.0f);
	const bool nanosBelowWater = (nanoBounds.mins.y < 0.0f);
	particleBounds.Combine(nanoBounds);
	particleScreenBounds = GetScreenBounds(particleBounds, camera->GetProjectionMatrix() * camera->GetViewMatrix());

	if (drawWater && translucentUnitsLate && translucentBelowWater)
		drawTranslucentUnits(modelBuildWaterPipe, hdrA, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
	if (drawWater && (particlesBelowWater || nanosBelowWater)) {
		if (!overlaysInScene)
			changeDepthLayout(depthWriteLayout, depthReadLayout);
		drawParticleLayer(particlesBelowWater ? particlePipes[WATER_SIDE_BELOW] : VK_NULL_HANDLE, nanosBelowWater ? nanoPipes[WATER_SIDE_BELOW] : VK_NULL_HANDLE);
		waitForAttachment(hdrA);
		blendParticleLayer(hdrA, false);
		if (!overlaysInScene)
			changeDepthLayout(depthReadLayout, depthWriteLayout);
	}

	const uint32_t waterVerts = 32u * 32u * 6u + (bwEndlessOcean ? 24u : 0u);
	// 2d. Exact BumpWater Pass: snapshot underwater scene HDR + Depth for distortion refraction & shallow fade!
	if (drawWater && overlaysInScene) {
		// Refraction looks at most 60 pixels aside, see vk_water.frag
		VkRect2D area = rsc;
		if (!bwEndlessOcean) {
			const float4 bounds = GetWaterScreenBounds();
			const auto toPixel = [](float ndc, uint32_t size, float margin) {
				return static_cast<int32_t>(std::clamp((ndc * 0.5f + 0.5f) * static_cast<float>(size) + margin, 0.0f, static_cast<float>(size)));
			};
			const int32_t left   = toPixel( bounds.x, curRenderExtent.width,  -64.0f);
			const int32_t right  = toPixel( bounds.z, curRenderExtent.width,   64.0f);
			const int32_t top    = toPixel(-bounds.w, curRenderExtent.height, -64.0f);
			const int32_t bottom = toPixel(-bounds.y, curRenderExtent.height,  64.0f);
			area = { { left, top }, { static_cast<uint32_t>(std::max(1, right - left)), static_cast<uint32_t>(std::max(1, bottom - top)) } };
		}
		ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		ctx.TransitionImage(cmd, waterRefractImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
		VkImageCopy copy{};
		copy.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
		copy.srcOffset = { area.offset.x, area.offset.y, 0 };
		copy.dstSubresource = copy.srcSubresource;
		copy.dstOffset = copy.srcOffset;
		copy.extent = { area.extent.width, area.extent.height, 1u };
		ctx.fn.vkCmdCopyImage(cmd, hdrA.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			waterRefractImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copy);
		ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		ctx.TransitionImage(cmd, waterRefractImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

		beginBlendPass(hdrA, depthReadLayout);
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, waterColorPipe);
		ctx.fn.vkCmdDraw(cmd, waterVerts, 1, 0, 0);
		ctx.fn.vkCmdEndRendering(cmd);
	} else if (drawWater) {
		{
			VkImageMemoryBarrier2 wPre[4]{};
			for (int i = 0; i < 4; ++i) {
				wPre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
				wPre[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				wPre[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				wPre[i].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			}
			wPre[0].image = hdrA.image; wPre[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
			wPre[0].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL; wPre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			wPre[0].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT; wPre[0].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
			wPre[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;

			wPre[1].image = waterRefractImg.image; wPre[1].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
			wPre[1].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; wPre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			wPre[1].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT; wPre[1].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
			wPre[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;

			wPre[2].image = gDepth.image; wPre[2].subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
			wPre[2].oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL; wPre[2].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			wPre[2].srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT; wPre[2].srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
			wPre[2].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;

			wPre[3].image = waterDepthCopyImg.image; wPre[3].subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
			wPre[3].oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL; wPre[3].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			wPre[3].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT; wPre[3].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
			wPre[3].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;

			VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dep.imageMemoryBarrierCount = 4u;
			dep.pImageMemoryBarriers = wPre;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
		}

		VkImageCopy colorCopy{};
		colorCopy.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		colorCopy.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		colorCopy.extent = { curRenderExtent.width, curRenderExtent.height, 1 };
		ctx.fn.vkCmdCopyImage(cmd, hdrA.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			waterRefractImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &colorCopy);

		VkImageCopy depthCopyReg{};
		depthCopyReg.srcSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
		depthCopyReg.dstSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
		depthCopyReg.extent = { curRenderExtent.width, curRenderExtent.height, 1 };
		ctx.fn.vkCmdCopyImage(cmd, gDepth.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			waterDepthCopyImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &depthCopyReg);

		{
			VkImageMemoryBarrier2 wPost[4]{};
			for (int i = 0; i < 4; ++i) {
				wPost[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
				wPost[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				wPost[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				wPost[i].srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			}
			wPost[0].image = hdrA.image; wPost[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
			wPost[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; wPost[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			wPost[0].srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			wPost[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT; wPost[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

			wPost[1].image = waterRefractImg.image; wPost[1].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
			wPost[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; wPost[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			wPost[1].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			wPost[1].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT; wPost[1].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;

			wPost[2].image = gDepth.image; wPost[2].subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
			wPost[2].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; wPost[2].newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
			wPost[2].srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			wPost[2].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
			wPost[2].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

			wPost[3].image = waterDepthCopyImg.image; wPost[3].subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
			wPost[3].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; wPost[3].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
			wPost[3].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			wPost[3].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT; wPost[3].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;

			VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dep.imageMemoryBarrierCount = 4u;
			dep.pImageMemoryBarriers = wPost;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
		}

		for (uint32_t i = 0; i < 4u; ++i)
			colorAtts[i].loadOp = (i == 0 || i == 2 || needFullGbuf) ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;

		for (const VkImageObj* img : { &gAlbedo, &gNormal, &gMotion })
			waitForAttachment(*img);
		beginScenePass(mainRend);
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, waterPipe);
		ctx.fn.vkCmdDraw(cmd, waterVerts, 1, 0, 0);
		ctx.fn.vkCmdEndRendering(cmd);
	}

	// Batch G-buffer & HDR -> SHADER_READ_ONLY_OPTIMAL transitions into one barrier
	{
		VkImageMemoryBarrier2 gToRead[5]{};
		uint32_t rCnt = 0u;
		auto pushRead = [&](VkImage img, VkImageAspectFlags aspect, VkImageLayout oldLay, VkImageLayout newLay,
			VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
			VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
		{
			VkImageMemoryBarrier2& b = gToRead[rCnt++];
			b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			b.srcStageMask = srcStage; b.srcAccessMask = srcAccess;
			b.dstStageMask = dstStage; b.dstAccessMask = dstAccess;
			b.oldLayout = oldLay; b.newLayout = newLay;
			b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			b.image = img;
			b.subresourceRange = { aspect, 0u, 1u, 0u, 1u };
		};
		pushRead(hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		pushRead(gAlbedo.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		pushRead(gNormal.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		pushRead(gMotion.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		if (!overlaysInScene) {
			pushRead(gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
				VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
				VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
		}

		VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dep.imageMemoryBarrierCount = rCnt;
		dep.pImageMemoryBarriers = gToRead;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
	}

	const uint32_t gxRender = (curRenderExtent.width + 7u) / 8u;
	const uint32_t gyRender = (curRenderExtent.height + 7u) / 8u;
	const uint32_t gxDisp   = (curDisplayExtent.width + 7u) / 8u;
	const uint32_t gyDisp   = (curDisplayExtent.height + 7u) / 8u;

	VkImageView activeHdrView = hdrA.view;

	// Pure Zero-GL post-process output images: binding 6 always gets an FP16 GENERAL target,
	// binding 7 always gets an RGBA8 GENERAL target. In DualScreenMode (isSubViewport), write into
	// view-sized subView* targets and composite at worldViewRect onto the full-window present image.
	VkImage     outColorImg    = isSubViewport
		? (hdrActive ? subViewHdrImg.image : subViewColorImg.image)
		: (hdrActive ? presentHdrImgs[fi].image : presentColorImgs[fi].image);
	VkImageView outColorView   = isSubViewport ? subViewColorImg.view : presentColorImgs[fi].view;
	VkImageView outHdrDispView = isSubViewport ? subViewHdrImg.view   : presentHdrImgs[fi].view;
	VkImageView outDepthView = dummyZeroGlDepthImg.view;
	VkImageView outNormView  = dummyZeroGlNormImg.view;

	// === PASS 3: Hardware Ray Tracing Passes (RTX Shadows, RTX GI, RTX Path Tracing + Denoise / DLSS-RR) ===
	bool rrGuidesReady = false;
	if (anyRtx && rt.tlasBuilt) {
		const uint32_t rtxReadIdx  = rtxHistIdx;
		const uint32_t rtxWriteIdx = rtxHistIdx ^ 1u;

		ctx.TransitionImage(cmd, rtxHistory[rtxWriteIdx].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		ctx.TransitionImage(cmd, rtxSpecHistory[rtxWriteIdx].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		ctx.TransitionImage(cmd, rtxMoments[rtxWriteIdx].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		ctx.TransitionImage(cmd, hdrB.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

		WriteRtSet(
			fi, rtSets[fi], uboBufs[fi].buffer, dynLightBufs[fi].buffer,
			gDepth.view, gAlbedo.view, gNormal.view, gMotion.view,
			rtxHistory[rtxReadIdx].view, hdrA.view,
			rtxHistory[rtxWriteIdx].view, hdrB.view,
			rtxSpecHistory[rtxReadIdx].view, rtxMoments[rtxReadIdx].view, rtxPrevNormal.view,
			rtxSpecHistory[rtxWriteIdx].view, rtxMoments[rtxWriteIdx].view
		);
		VkDescriptorSet rtBind[2] = { texCache.bindlessSet, rtSets[fi] };

		if (wantPathTrace) {
			// GPU 16x16 Screen-Space RecoilLights Tile Culling + Volumetric Frustum Binning (up to 2,048 dynamic lights!)
			const uint32_t mlTilesX = (curRenderExtent.width  + 15u) / 16u;
			const uint32_t mlTilesY = (curRenderExtent.height + 15u) / 16u;
			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxRecoilLightsCullPipe);
			ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtPipeLayout, 0, 2, rtBind, 0, nullptr);
			ctx.fn.vkCmdDispatch(cmd, mlTilesX, mlTilesY, 1u);

			VkMemoryBarrier2 mlBar{};
			mlBar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
			mlBar.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			mlBar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
			mlBar.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			mlBar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
			VkDependencyInfo mlDep{};
			mlDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			mlDep.memoryBarrierCount = 1;
			mlDep.pMemoryBarriers = &mlBar;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &mlDep);
		}

		auto toRead = [&](VkImage img) {
			ctx.TransitionImage(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		};
		auto toWriteUndef = [&](VkImage img) {
			ctx.TransitionImage(cmd, img, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
				VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		};

		if (wantPathTraceQuality) {
			ctx.TransitionImage(cmd, lightGlowImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
			// True Physical Quality Path Tracing (real triangle normals/UVs/textures, VNDF GGX, RIS, RT water)
			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxPathQualityPipe);
			ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtPipeLayout, 0, 2, rtBind, 0, nullptr);
			ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

			toRead(rtxHistory[rtxWriteIdx].image);
			toRead(rtxSpecHistory[rtxWriteIdx].image);
			toRead(rtxMoments[rtxWriteIdx].image);
			toRead(hdrB.image);
			toRead(lightGlowImg.image);
			hasLightGlow = numDynLights > 0u && std::any_of(rankedLights.begin(), rankedLights.end(), [](const RankedLight& rl) {
				return rl.light.dirSpot[3] <= 1e-4f && std::max({ rl.light.encoded[0], rl.light.encoded[1], rl.light.encoded[2] }) > 0.0f;
			});

			if (activeDlssRr) {
				// DLSS-RR path: skip 3 SVGF A-Trous passes, pack single-frame noisy HDR + 4 noise-free guide buffers
				ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
				toWriteUndef(rtxDiffPing.image);
				toWriteUndef(rtxSpecPing.image);
				toWriteUndef(rtxMomPing.image);
				toWriteUndef(rtxSpecHitDist.image);

				WriteSvgfSet(
					svgfSets[fi][3], uboBufs[fi].buffer,
					rtxHistory[rtxWriteIdx].view, rtxSpecHistory[rtxWriteIdx].view, rtxMoments[rtxWriteIdx].view,
					gNormal.view, gAlbedo.view, gDepth.view, hdrB.view,
					hdrA.view, rtxDiffPing.view, rtxSpecPing.view, rtxMomPing.view, rtxSpecHitDist.view
				);
				VkDescriptorSet cBind[2] = { texCache.bindlessSet, svgfSets[fi][3] };
				const int compPc[4] = { 0, 4, 0, 0 };
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxQualityCompositePipe);
				ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, svgfPipeLayout, 0, 2, cBind, 0, nullptr);
				ctx.fn.vkCmdPushConstants(cmd, svgfPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16u, compPc);
				ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

				toRead(hdrA.image);
				toRead(rtxDiffPing.image);
				toRead(rtxSpecPing.image);
				toRead(rtxMomPing.image);
				toRead(rtxSpecHitDist.image);
				rrGuidesReady = true;
			} else {
				// 3-Iteration SVGF Variance-Guided A-Trous Wavelet Denoiser (step sizes 1, 2, 4)
				const int atrousSteps[3] = { 1, 2, 4 };
				for (int p = 0; p < 3; ++p) {
					const VkImageView inDiff  = (p == 0) ? rtxHistory[rtxWriteIdx].view     : ((p == 1) ? rtxDiffPing.view : rtxDiffPong.view);
					const VkImageView inSpec  = (p == 0) ? rtxSpecHistory[rtxWriteIdx].view : ((p == 1) ? rtxSpecPing.view : rtxSpecPong.view);
					const VkImageView inMom   = (p == 0) ? rtxMoments[rtxWriteIdx].view     : ((p == 1) ? rtxMomPing.view  : rtxMomPong.view);
					const bool toPing = (p == 0 || p == 2);
					VkImageObj& dstDiff = toPing ? rtxDiffPing : rtxDiffPong;
					VkImageObj& dstSpec = toPing ? rtxSpecPing : rtxSpecPong;
					VkImageObj& dstMom  = toPing ? rtxMomPing  : rtxMomPong;

					toWriteUndef(dstDiff.image);
					toWriteUndef(dstSpec.image);
					toWriteUndef(dstMom.image);

					WriteSvgfSet(
						svgfSets[fi][p], uboBufs[fi].buffer,
						inDiff, inSpec, inMom,
						gNormal.view, gAlbedo.view, gDepth.view, hdrB.view,
						dstDiff.view, dstSpec.view, dstMom.view
					);
					VkDescriptorSet sBind[2] = { texCache.bindlessSet, svgfSets[fi][p] };
					const int pcData[4] = { atrousSteps[p], p, 0, 0 };
					ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxSvgfAtrousPipe);
					ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, svgfPipeLayout, 0, 2, sBind, 0, nullptr);
					ctx.fn.vkCmdPushConstants(cmd, svgfPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16u, pcData);
					ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

					toRead(dstDiff.image);
					toRead(dstSpec.image);
					toRead(dstMom.image);
				}

				// Final SVGF Physical Compositor -> hdrA + saves rtxPrevNormal for next frame's disocclusion rejection!
				ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
				toWriteUndef(rtxPrevNormal.image);
				toWriteUndef(rtxMomPong.image);
				toWriteUndef(rtxSpecHitDist.image);

				WriteSvgfSet(
					svgfSets[fi][3], uboBufs[fi].buffer,
					rtxDiffPing.view, rtxSpecPing.view, rtxMomPing.view,
					gNormal.view, gAlbedo.view, gDepth.view, hdrB.view,
					hdrA.view, rtxPrevNormal.view, rtxMomPong.view
				);
				VkDescriptorSet cBind[2] = { texCache.bindlessSet, svgfSets[fi][3] };
				const int compPc[4] = { 0, 3, 0, 0 };
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxQualityCompositePipe);
				ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, svgfPipeLayout, 0, 2, cBind, 0, nullptr);
				ctx.fn.vkCmdPushConstants(cmd, svgfPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16u, compPc);
				ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

				toRead(hdrA.image);
				toRead(rtxPrevNormal.image);
				toRead(rtxMomPong.image);
				toRead(rtxSpecHitDist.image);
			}
			activeHdrView = hdrA.view;
			rtxHistIdx = rtxWriteIdx;
		} else if (wantPathTrace) {
			// Restore unused Quality-only write images back to SHADER_READ_ONLY_OPTIMAL so mode switches stay layout-clean
			ctx.TransitionImage(cmd, rtxSpecHistory[rtxWriteIdx].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			ctx.TransitionImage(cmd, rtxMoments[rtxWriteIdx].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxPathPipe);
			ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtPipeLayout, 0, 2, rtBind, 0, nullptr);
			ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

			// rtxPathPipe wrote indirect GI+sunVis to rtxHistory[rtxWriteIdx] AND full-res RT reflections+emissive to hdrB!
			toRead(rtxHistory[rtxWriteIdx].image);
			toRead(hdrB.image);
			ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

			if (activeDlssRr) {
				// DLSS-RR path: skip 3x3 spatial denoiser, pack single-frame noisy HDR + 4 noise-free guide buffers
				toWriteUndef(rtxDiffPing.image);
				toWriteUndef(rtxSpecPing.image);
				toWriteUndef(rtxMomPing.image);
				toWriteUndef(rtxSpecHitDist.image);

				WriteSvgfSet(
					svgfSets[fi][3], uboBufs[fi].buffer,
					rtxHistory[rtxWriteIdx].view, rtxSpecHistory[rtxWriteIdx].view, rtxMoments[rtxWriteIdx].view,
					gNormal.view, gAlbedo.view, gDepth.view, hdrB.view,
					hdrA.view, rtxDiffPing.view, rtxSpecPing.view, rtxMomPing.view, rtxSpecHitDist.view
				);
				VkDescriptorSet cBind[2] = { texCache.bindlessSet, svgfSets[fi][3] };
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxSvgfCompositePipe);
				ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, svgfPipeLayout, 0, 2, cBind, 0, nullptr);
				ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

				toRead(hdrA.image);
				toRead(rtxDiffPing.image);
				toRead(rtxSpecPing.image);
				toRead(rtxMomPing.image);
				toRead(rtxSpecHitDist.image);
				rrGuidesReady = true;
			} else {
				// Razor-sharp full-res PT compositor + tight 3x3 indirect-only denoiser -> hdrA
				WriteComputeSet(
					denoiseSets[fi], uboBufs[fi].buffer,
					rtxHistory[rtxWriteIdx].view, gNormal.view, gAlbedo.view, gDepth.view, hdrB.view,
					hdrA.view, outColorView, outDepthView, outNormView
				);
				VkDescriptorSet denBind[2] = { texCache.bindlessSet, denoiseSets[fi] };
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxDenoisePipe);
				ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 2, denBind, 0, nullptr);
				ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

				toRead(hdrA.image);
			}
			activeHdrView = hdrA.view;
			rtxHistIdx = rtxWriteIdx;
		} else {
			ctx.TransitionImage(cmd, rtxSpecHistory[rtxWriteIdx].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			ctx.TransitionImage(cmd, rtxMoments[rtxWriteIdx].image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			// Optional RTX Shadows (hdrA -> hdrB)
			if (wantRtxShadows) {
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxShadowsPipe);
				ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtPipeLayout, 0, 2, rtBind, 0, nullptr);
				ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

				ctx.TransitionImage(cmd, hdrB.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
				activeHdrView = hdrB.view;
			}

			// Optional RTX GI (traces hemisphere bounce -> rtxHistory[rtxWriteIdx], then denoises + composites!)
			if (wantRtxGi) {
				if (wantRtxShadows) {
					VkMemoryBarrier2 compToComp{};
					compToComp.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
					compToComp.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
					compToComp.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
					compToComp.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
					compToComp.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
					VkDependencyInfo dep{};
					dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
					dep.memoryBarrierCount = 1;
					dep.pMemoryBarriers = &compToComp;
					ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
				}
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxGiPipe);
				ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtPipeLayout, 0, 2, rtBind, 0, nullptr);
				ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

				ctx.TransitionImage(cmd, rtxHistory[rtxWriteIdx].image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

				// Composite denoised GI into the opposite HDR buffer
				VkImageObj& dstHdr = (activeHdrView == hdrA.view) ? hdrB : hdrA;
				ctx.TransitionImage(cmd, dstHdr.image, VK_IMAGE_ASPECT_COLOR_BIT,
					(dstHdr.image == hdrA.image) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL,
					VK_IMAGE_LAYOUT_GENERAL,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

				WriteComputeSet(
					denoiseSets[fi], uboBufs[fi].buffer,
					rtxHistory[rtxWriteIdx].view, gNormal.view, gAlbedo.view, gDepth.view, activeHdrView,
					dstHdr.view, outColorView, outDepthView, outNormView
				);
				VkDescriptorSet denBind[2] = { texCache.bindlessSet, denoiseSets[fi] };
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtxDenoisePipe);
				ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 2, denBind, 0, nullptr);
				ctx.fn.vkCmdDispatch(cmd, gxRender, gyRender, 1u);

				ctx.TransitionImage(cmd, dstHdr.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
				activeHdrView = dstHdr.view;
			} else {
				ctx.TransitionImage(cmd, rtxHistory[rtxWriteIdx].image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			}
			rtxHistIdx = rtxWriteIdx;
		}
	} else if (wantPathTraceQuality) {
		// No path tracer in this frame that would convert the image
		static_cast<VkFrameUBO*>(uboBufs[fi].mapped)->featureFlags[0] = ubo.featureFlags[0] & ~VK_FLAG_LINEAR_LIGHT;
	}

	// === PASS 3.5: Transparent Vulkan HDR Particles & Instanced Nano-Spray (before DLSS/TAAU & Frame Gen!), layer of the GroundFlashes ===
	bool hasPreTransGuide = false;
	translucentUnitsLastRender = translucentUnitsLate;
	particlesDrawnLastRender = (particleIndxCount > 0 || nanoInstCount > 0);
	if (translucentUnitsLate || particlesDrawnLastRender) {
		VkImageObj& activeHdrObj = (activeHdrView == hdrA.view) ? hdrA : hdrB;
		if (activeDlssRr && rrGuidesReady && activeHdrObj.image == hdrA.image
		 && hdrB.extent.width == curRenderExtent.width && hdrB.extent.height == curRenderExtent.height) {
			ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
			ctx.TransitionImage(cmd, hdrB.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

			VkImageCopy preTransCopy{};
			preTransCopy.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
			preTransCopy.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
			preTransCopy.extent = { curRenderExtent.width, curRenderExtent.height, 1u };
			ctx.fn.vkCmdCopyImage(cmd, hdrA.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				hdrB.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &preTransCopy);

			ctx.TransitionImage(cmd, hdrB.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			hasPreTransGuide = true;
		} else {
			ctx.TransitionImage(cmd, activeHdrObj.image, VK_IMAGE_ASPECT_COLOR_BIT,
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
				VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		}

		if (translucentUnitsLate)
			drawTranslucentUnits(modelBuildPipe, activeHdrObj, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
		if (particlesDrawnLastRender) {
			// Otherwise the water has written its depth, which hides what was drawn before it
			const bool aboveWater = overlaysInScene && drawWater;
			drawParticleLayer(
				particlePipes[(aboveWater && particlesBelowWater) ? WATER_SIDE_ABOVE : WATER_SIDE_BOTH],
				nanoPipes[(aboveWater && nanosBelowWater) ? WATER_SIDE_ABOVE : WATER_SIDE_BOTH]
			);
		}
		if (particlesDrawnLastRender) {
			const bool withSceneCopy = wantPathTraceQuality && activeHdrObj.image == hdrA.image;
			if (withSceneCopy) {
				ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
				ctx.TransitionImage(cmd, rtxDiffPong.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
				VkImageCopy sceneCopy{};
				sceneCopy.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
				sceneCopy.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
				sceneCopy.extent = { curRenderExtent.width, curRenderExtent.height, 1u };
				ctx.fn.vkCmdCopyImage(cmd, hdrA.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
					rtxDiffPong.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &sceneCopy);
				ctx.TransitionImage(cmd, rtxDiffPong.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
				ctx.TransitionImage(cmd, hdrA.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
					VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			}
			blendParticleLayer(activeHdrObj, withSceneCopy);
		}

		ctx.TransitionImage(cmd, activeHdrObj.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	}
	hasFlashLayer = hasGroundFlashes && !overlaysInScene
		&& groundFlashImg.extent.width == curRenderExtent.width && groundFlashImg.extent.height == curRenderExtent.height;
	if (hasFlashLayer) {
		constexpr VkPipelineStageFlags2 readStages = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		ctx.TransitionImage(cmd, groundFlashImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			readStages, 0,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		beginBlendPass(groundFlashImg, depthReadLayout, VK_ATTACHMENT_LOAD_OP_CLEAR);
		DrawGroundFlashes(cmd, fi, lateGroundFlashPipe, static_cast<uint32_t>(groundFlashIndxCount));
		ctx.fn.vkCmdEndRendering(cmd);
		ctx.TransitionImage(cmd, groundFlashImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			readStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	}

	// === PASS 4: DLSS Temporal Super-Resolution OR Native Post-Process -> Present Color (Zero-GL) / Interop ===
	ctx.TransitionImage(cmd, outColorImg, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

	if (activeDlss != DlssMode::Off) {
		const uint32_t tRead  = taauHistIdx;
		const uint32_t tWrite = taauHistIdx ^ 1u;

		ctx.TransitionImage(cmd, taauHistory[tWrite].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

		// Stage 4a: Official NVIDIA DLSS Ray Reconstruction OR DLSS 4 SR (Preset K), else Halton TAAU fallback
		bool evaluatedNgx = false;
		if (activeDlssRr && rrGuidesReady) {
			VkImageObj& activeHdrObj = (activeHdrView == hdrA.view) ? hdrA : hdrB;
			ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
				VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

			const float dtMs = std::clamp(globalRendering->lastFrameTime, 0.5f, 250.0f);
			evaluatedNgx = dlss.EvaluateRR(
				ctx, cmd,
				activeHdrObj.image, activeHdrObj.view, VK_FORMAT_R16G16B16A16_SFLOAT,
				rtxDiffPing.image, rtxDiffPing.view, VK_FORMAT_R16G16B16A16_SFLOAT,
				rtxSpecPing.image, rtxSpecPing.view, VK_FORMAT_R16G16B16A16_SFLOAT,
				rtxMomPing.image, rtxMomPing.view, VK_FORMAT_R16G16B16A16_SFLOAT,
				gDepth.image, gDepth.view, sceneDepthFmt,
				gMotion.image, gMotion.view, VK_FORMAT_R16G16_SFLOAT,
				rtxSpecHitDist.image, rtxSpecHitDist.view, VK_FORMAT_R16_SFLOAT,
				hasPreTransGuide ? hdrB.image : VK_NULL_HANDLE,
				hasPreTransGuide ? hdrB.view : VK_NULL_HANDLE,
				VK_FORMAT_R16G16B16A16_SFLOAT,
				viewMat.m, vkProjUnjit.m,
				taauHistory[tWrite].image, taauHistory[tWrite].view, VK_FORMAT_R16G16B16A16_SFLOAT,
				curRenderExtent, curDisplayExtent, dtMs
			);

			ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		} else if (!activeDlssRr && dlss.IsNgxActive() && dlss.EnsureFeature(ctx, cmd, curRenderExtent, curDisplayExtent, activeDlss)) {
			VkImageObj& activeHdrObj = (activeHdrView == hdrA.view) ? hdrA : hdrB;
			ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
				VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

			const float dtMs = std::clamp(globalRendering->lastFrameTime, 0.5f, 250.0f);
			evaluatedNgx = dlss.Evaluate(
				ctx, cmd,
				activeHdrObj.image, activeHdrObj.view, VK_FORMAT_R16G16B16A16_SFLOAT,
				gDepth.image, gDepth.view, sceneDepthFmt,
				gMotion.image, gMotion.view, VK_FORMAT_R16G16_SFLOAT,
				taauHistory[tWrite].image, taauHistory[tWrite].view, VK_FORMAT_R16G16B16A16_SFLOAT,
				curRenderExtent, curDisplayExtent, dtMs
			);

			ctx.TransitionImage(cmd, gDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		}
		if (!evaluatedNgx && EnsureComputePipeline(kVkTaauCompSpv, kVkTaauCompSpvWords, postPipeLayout, taauPipe)) {
			WriteComputeSet(
				taauSets[fi], uboBufs[fi].buffer,
				activeHdrView, taauHistory[tRead].view, gMotion.view, gDepth.view, gNormal.view,
				taauHistory[tWrite].view, outColorView, outDepthView, outNormView
			);
			VkDescriptorSet taauBind[2] = { texCache.bindlessSet, taauSets[fi] };
			ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taauPipe);
			ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 2, taauBind, 0, nullptr);
			ctx.fn.vkCmdDispatch(cmd, gxDisp, gyDisp, 1u);
		}

		ctx.TransitionImage(cmd, taauHistory[tWrite].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

		const VkImageView bloomView = wantPathTraceQuality ? RecordBloom(cmd, fi, taauHistory[tWrite].view) : gMotion.view;

		// Stage 4b: Display-res tonemap + color profile (and RCAS for fallback) -> outHdrDispView (HDR) / outColorView (SDR)
		WriteComputeSet(
			postSets[fi], uboBufs[fi].buffer,
			taauHistory[tWrite].view, rtxHistory[rtxHistIdx].view, bloomView, gDepth.view, gNormal.view,
			outHdrDispView, outColorView, outDepthView, outNormView
		);
		VkDescriptorSet postBind[2] = { texCache.bindlessSet, postSets[fi] };
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipe);
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 2, postBind, 0, nullptr);
		ctx.fn.vkCmdDispatch(cmd, gxDisp, gyDisp, 1u);

		taauHistIdx = tWrite;
	} else {
		const VkImageView bloomView = wantPathTraceQuality ? RecordBloom(cmd, fi, activeHdrView) : gMotion.view;
		WriteComputeSet(
			postSets[fi], uboBufs[fi].buffer,
			activeHdrView, rtxHistory[rtxHistIdx].view, bloomView, gDepth.view, gNormal.view,
			outHdrDispView, outColorView, outDepthView, outNormView
		);
		VkDescriptorSet postBind[2] = { texCache.bindlessSet, postSets[fi] };
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipe);
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 2, postBind, 0, nullptr);
		ctx.fn.vkCmdDispatch(cmd, gxDisp, gyDisp, 1u);
	}

	if (isSubViewport) {
		VkImage dstPresentImg = hdrActive ? presentHdrImgs[fi].image : presentColorImgs[fi].image;
		const VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
		const VkClearColorValue blackVal{ { 0.0f, 0.0f, 0.0f, 1.0f } };

		ctx.TransitionImage(cmd, outColorImg, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		ctx.TransitionImage(cmd, dstPresentImg, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
		ctx.fn.vkCmdClearColorImage(cmd, dstPresentImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &blackVal, 1u, &colorRange);

		VkImageMemoryBarrier2 clearToCopy{};
		clearToCopy.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		clearToCopy.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		clearToCopy.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		clearToCopy.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		clearToCopy.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		clearToCopy.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		clearToCopy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		clearToCopy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		clearToCopy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		clearToCopy.image = dstPresentImg;
		clearToCopy.subresourceRange = colorRange;
		VkDependencyInfo depClear{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		depClear.imageMemoryBarrierCount = 1u;
		depClear.pImageMemoryBarriers = &clearToCopy;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &depClear);

		VkImageCopy copyReg{};
		copyReg.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
		copyReg.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
		copyReg.srcOffset = { 0, 0, 0 };
		copyReg.dstOffset = { vkViewOffX, vkViewOffY, 0 };
		copyReg.extent = { dispW, dispH, 1u };
		ctx.fn.vkCmdCopyImage(cmd,
			outColorImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			dstPresentImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			1u, &copyReg);

		ctx.TransitionImage(cmd, outColorImg, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		ctx.TransitionImage(cmd, dstPresentImg, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
	}

	// If Frame Generation is enabled, archive this real display frame into fgFrames[nextFg] for the next intermediate frame!
	if (effFrameGen) {
		const uint32_t dstFg = fgFrameIdx ^ 1u;
		ctx.TransitionImage(cmd, outColorImg, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		ctx.TransitionImage(cmd, fgFrames[dstFg].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

		VkImageCopy copy{};
		copy.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		copy.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		copy.extent = { curDisplayExtent.width, curDisplayExtent.height, 1 };
		ctx.fn.vkCmdCopyImage(cmd,
			outColorImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			fgFrames[dstFg].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			1, &copy);

		ctx.TransitionImage(cmd, fgFrames[dstFg].image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		ctx.TransitionImage(cmd, outColorImg, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);

		fgFrameIdx = dstFg;
		if (hasPrevFrame) {
			fgHasTwoRealFrames = true;
			fgNextIsGenerated = true;
		}
	}

	// Save temporal state for next frame's exact motion vectors
	if (hasPrevFrame) {
		std::memcpy(prevPrevViewProjMat, prevViewProjMat, sizeof(prevViewProjMat));
	} else {
		CopyMat4(prevPrevViewProjMat, vpUnjit);
	}
	CopyMat4(prevViewProjMat, vpUnjit);
	prevFrameTimeOffset = globalRendering->timeOffset;
	prevDrawnSimFrame = gs->frameNum;
	hasPrevFrame = true;
	nextFrameIsGenerated = (effFrameGen && fgHasTwoRealFrames && fgNextIsGenerated);
	++frameCounter;

	// Pure Zero-OpenGL single-command-buffer path: leave cmd open so PresentSwapchain() appends
	// world overlays + HUD + fonts + RmlUi + cursor and executes ONE vkQueueSubmit2 + vkQueuePresentKHR!
	// Pre-world glClear calls must not wipe the freshly rendered 3D world during RecordScreenPass.
	overlay.ClearPendingClear();
	overlay.inGroundPhase = overlaysInScene;
	gDepthLayout = depthReadLayout;
	cmdOpenThisFrame = true;
	openFrameIdx = fi;
	presentImgHasWorld = true;
	return true;
}

uint32_t CVkRenderer::GatherGroundDecals(
	uint32_t frameIdx,
	uint32_t maxDecals,
	uint32_t baseSlot,
	const std::vector<uint32_t>& layerSlots
)
{
	if (maxDecals == 0u || baseSlot == UINT32_MAX || groundDecals == nullptr || !IGroundDecalDrawer::GetDrawDecals() || camera == nullptr)
		return 0u;
	const uint32_t decalLimit = std::min(maxDecals, MAX_GROUND_DECALS);
	const auto& allDecals = groundDecals->GetAllDecals();
	if (allDecals.empty())
		return 0u;

	struct VkDecalGpu {
		float posTL_TR[4];
		float posBR_BL[4];
		float texRect[4];
		float tintAlpha[4];
		float glowParams[4];
		uint32_t texInfo[4];
	};
	static_assert(sizeof(VkDecalGpu) == 96u);

	auto* dst = static_cast<VkDecalGpu*>(decalBufs[frameIdx].mapped);
	if (dst == nullptr)
		return 0u;

	const float curFrame = static_cast<float>(std::max(gs->frameNum, 0)) + globalRendering->timeOffset;
	const float midH = 0.5f * (readMap->GetCurrMinHeight() + readMap->GetCurrMaxHeight());
	float cullPlanes[6][4];
	const auto& camFrustum = camera->GetFrustum();
	for (int p = 0; p < 6; ++p) {
		cullPlanes[p][0] = camFrustum.planes[p].x;
		cullPlanes[p][1] = camFrustum.planes[p].y;
		cullPlanes[p][2] = camFrustum.planes[p].z;
		cullPlanes[p][3] = camFrustum.planes[p].w;
	}

	uint32_t outCount = 0u;
	const GroundDecal* candPtr[8];
	float candAlpha[8], candAge[8];
	float cx[8], cy[8], cz[8], rad[8];
	uint32_t candN = 0u;

	auto flushDecalBatch = [&]() {
		if (candN == 0u)
			return;
		for (uint32_t k = candN; k < 8u; ++k) {
			cx[k] = cx[0]; cy[k] = cy[0]; cz[k] = cz[0]; rad[k] = -1e9f;
		}
		const uint32_t mask = RecoilSimd::CullSpheres8(cx, cy, cz, rad, cullPlanes);
		for (uint32_t k = 0; k < candN && outCount < decalLimit; ++k) {
			if ((mask & (1u << k)) == 0u)
				continue;
			const GroundDecal& d = *candPtr[k];
			const float effGlow = std::clamp(d.glow - candAge[k] * d.glowFalloff, 0.0f, 1.0f);
			const float4 tint = d.tintColor;
			const float4 gCol = d.glowColorMap[0];

			const float pageF = std::floor(std::max(0.0f, d.texMainOffsets.x));
			const uint32_t pageIdx = static_cast<uint32_t>(pageF);
			VkDecalGpu& g = dst[outCount++];
			g.posTL_TR[0] = d.posTL.x; g.posTL_TR[1] = d.posTL.y;
			g.posTL_TR[2] = d.posTR.x; g.posTL_TR[3] = d.posTR.y;
			g.posBR_BL[0] = d.posBR.x; g.posBR_BL[1] = d.posBR.y;
			g.posBR_BL[2] = d.posBL.x; g.posBR_BL[3] = d.posBL.y;
			g.texRect[0]  = d.texMainOffsets.x - pageF; g.texRect[1] = d.texMainOffsets.y;
			g.texRect[2]  = d.texMainOffsets.z - pageF; g.texRect[3] = d.texMainOffsets.w;
			g.tintAlpha[0] = tint.x; g.tintAlpha[1] = tint.y; g.tintAlpha[2] = tint.z; g.tintAlpha[3] = candAlpha[k] * tint.w;
			g.glowParams[0] = gCol.x; g.glowParams[1] = gCol.y; g.glowParams[2] = gCol.z; g.glowParams[3] = effGlow;
			g.texInfo[0] = (pageIdx < layerSlots.size() && layerSlots[pageIdx] >= VkTextureCache::FIRST_DYNAMIC_SLOT)
				? layerSlots[pageIdx] : baseSlot;
			g.texInfo[1] = 0u; g.texInfo[2] = 0u; g.texInfo[3] = 0u;
		}
		candN = 0u;
	};

	for (const GroundDecal& d : allDecals) {
		if (outCount >= decalLimit)
			break;
		if (!d.IsValid() || d.visMult <= 0.001f)
			continue;

		const float age = std::max(0.0f, curFrame - d.createFrameMin);
		const float effAlpha = std::clamp((d.alpha - age * d.alphaFalloff) * d.visMult, 0.0f, 1.0f);
		if (effAlpha <= 0.01f)
			continue;

		// 8-wide AVX2+FMA sphere frustum cull (automatic scalar fallback on pre-Haswell CPUs)
		const float dx = d.posBR.x - d.posTL.x;
		const float dz = d.posBR.y - d.posTL.y;
		candPtr[candN]   = &d;
		candAlpha[candN] = effAlpha;
		candAge[candN]   = age;
		cx[candN]  = 0.25f * (d.posTL.x + d.posTR.x + d.posBR.x + d.posBL.x);
		cy[candN]  = midH;
		cz[candN]  = 0.25f * (d.posTL.y + d.posTR.y + d.posBR.y + d.posBL.y);
		rad[candN] = 0.65f * std::sqrt(dx * dx + dz * dz) + 64.0f;
		if (++candN == 8u)
			flushDecalBatch();
	}
	flushDecalBatch();
	return outCount;
}

#endif // HEADLESS
