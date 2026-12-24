/*-------------------------------------------------------------------------
 *
 * VkSharedTypes.h
 *    Shared CPU-to-GPU data structures and feature flags for the Vulkan
 *    renderer.
 *
 * Every struct in this header is mirrored byte-for-byte in GLSL shaders
 * (primarily vk_common.glsl).  Keeping them aligned to 16-byte boundaries
 * (alignas(16)) matches GLSL std140/std430 layout rules so C++ can memcpy
 * these structs straight into GPU-visible buffers with no extra packing.
 *
 * Important rule for contributors: if you add, remove, or reorder a field
 * in any struct here, make the exact same change in the matching GLSL
 * struct (and prefer appending new fields at the end).
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#include <cstdint>

namespace RecoilVk {

/*
 * Feature flag bitmask stored in VkFrameUBO::featureFlags[0].
 *
 * Shaders test individual bits (e.g. `(flags & VK_FLAG_HDR_OUTPUT) != 0u`)
 * to enable or skip optional lighting, map-texture, and post-processing
 * paths without recompiling pipelines for every combination of settings.
 */
static constexpr uint32_t VK_FLAG_RTX_SHADOWS      = 1u << 0;
static constexpr uint32_t VK_FLAG_RTX_GI           = 1u << 1;
static constexpr uint32_t VK_FLAG_RTX_PATHTRACING  = 1u << 2;
static constexpr uint32_t VK_FLAG_USE_SHADOWMAP    = 1u << 3;
static constexpr uint32_t VK_FLAG_HAS_TLAS         = 1u << 4;
static constexpr uint32_t VK_FLAG_DLSS_ACTIVE      = 1u << 5;
static constexpr uint32_t VK_FLAG_FRAMEGEN_ACTIVE  = 1u << 6;
static constexpr uint32_t VK_FLAG_HISTORY_VALID    = 1u << 7;
static constexpr uint32_t VK_FLAG_HAS_SPLAT        = 1u << 8;
static constexpr uint32_t VK_FLAG_HAS_SPECULAR_MAP = 1u << 9;
static constexpr uint32_t VK_FLAG_HAS_NORMALS_MAP            = 1u << 10;
static constexpr uint32_t VK_FLAG_NEURAL_TEXTURES            = 1u << 11;
static constexpr uint32_t VK_FLAG_HAS_BLEND_NORMALS          = 1u << 12;
static constexpr uint32_t VK_FLAG_HAS_SPLAT_NORMALS          = 1u << 13;
static constexpr uint32_t VK_FLAG_SPLAT_NORMAL_DIFFUSE_ALPHA = 1u << 14;
static constexpr uint32_t VK_FLAG_HAS_SKY_REFLECT_MOD        = 1u << 15;
static constexpr uint32_t VK_FLAG_HAS_LIGHT_EMISSION         = 1u << 16;
static constexpr uint32_t VK_FLAG_HDR_OUTPUT                 = 1u << 17;
static constexpr uint32_t VK_FLAG_WIDGET_SHARPEN             = 1u << 18;
static constexpr uint32_t VK_FLAG_WIDGET_GBUFFER             = 1u << 19;
static constexpr uint32_t VK_FLAG_CLAMP_OUTPUT               = 1u << 20;
static constexpr uint32_t VK_FLAG_LINEAR_LIGHT                = 1u << 21;
static constexpr uint32_t VK_FLAG_NEURAL_SUPERDET            = 1u << 22;
static constexpr uint32_t VK_FLAG_RTX_PATHTRACING_QUALITY    = 1u << 23;
static constexpr uint32_t VK_FLAG_ZERO_GL                    = 1u << 24;
static constexpr uint32_t VK_FLAG_SKIP_FXAA                  = 1u << 25;
static constexpr uint32_t VK_FLAG_NGX_DLSS                   = 1u << 26;
static constexpr uint32_t VK_FLAG_RECOILLIGHTS                 = 1u << 27;
static constexpr uint32_t VK_FLAG_RECOILLIGHTS_HIGH            = 1u << 28;
static constexpr uint32_t VK_FLAG_DLSS_RR_ACTIVE               = 1u << 29;

static constexpr uint32_t MAX_RECOILLIGHTS = 2048u;

struct alignas(16) VkFrameUBO {
	float viewProj[16];
	float unjitteredViewProj[16];
	float invViewProj[16];
	float prevViewProj[16];
	float shadowViewProj[16];

	float cameraPos[4];       // xyz, w = nearPlane
	float sunDir[4];          // xyz normalized toward sun, w = farPlane
	float sunDiffuseMap[4];   // rgb, a = groundShadowDensity
	float sunAmbientMap[4];   // rgb, a = modelShadowDensity
	float sunSpecularMap[4];  // rgb, a = specularExponent
	float sunDiffuseModel[4]; // rgb, a = drawSeconds
	float sunAmbientModel[4]; // rgb, a = frameTimeOffset (curr)
	float sunSpecularModel[4];// rgb, a = prevFrameTimeOffset

	float skyColor[4];        // rgb, a = drawWater
	float sunColor[4];        // rgb, a = hasInfoTex
	float fogColor[4];        // rgb, a = drawFog
	float fogParams[4];       // start, end, invRange, cloudDensity

	float waterBaseColor[4];    // rgb, a = surfaceAlpha
	float waterMinColor[4];     // rgb, a = fresnelMin
	float waterAbsorbColor[4];  // rgb, a = fresnelMax
	float waterSurfaceColor[4]; // rgb, a = fresnelPower

	float mapSize[4];         // worldW, worldH, numBigTexX, numBigTexY
	float renderParams[4];    // renderW, renderH, displayW, displayH
	float jitterParams[4];    // jitterX, jitterY, dlssMode, terrainGridRes

	uint32_t featureFlags[4]; // [0]=bitmask, [1]=frameCounter, [2]=heightTexSlot, [3]=minimapTexSlot
	uint32_t mapTexSlots0[4]; // [0]=normals, [1]=detail, [2]=shading, [3]=specular
	uint32_t mapTexSlots1[4]; // [0]=splatDistr, [1]=splatDetail, [2]=infoTex, [3]=numBigSquares
	uint32_t mapTexSlots2[4]; // [0..3]=splatNormal[0..3]
	uint32_t mapTexSlots3[4]; // [0]=blendNormals, [1]=skyReflectMod, [2]=lightEmission, [3]=grassDensityTex

	float splatScales[4];
	float splatMults[4];
	float infoTexParams[4];   // x = 1/(pwr2mapx*SQ), y = 1/(pwr2mapy*SQ), z = intensityMul (0=off, 1=normal, 2=metal), w = 0

	// GPU frustum culling planes (used by VK_EXT_mesh_shader terrain & Vulkan nano-particles)
	float frustumPlanes[6][4];
	float heightBounds[4];    // x = minH, y = maxH, z = softenThreshold, w = softenExponent
	float cameraRight[4];     // xyz = camera right, w = animationFrame (gs->frameNum + timeOffset)
	float cameraUp[4];        // xyz = camera up,    w = particleAtlasPageCount

	// Particle atlas bindless slots (up to 8 array pages)
	uint32_t particleAtlas0[4];
	uint32_t particleAtlas1[4];

	// Nano-particle appearance parameters (exact match to NanoParticles::AppearanceConfig)
	float nanoParams0[4]; // drawRadius, sizeVariation, baseAlpha, alphaVariation
	float nanoParams1[4]; // glowScale, glowIntensity, glowFalloff, colorEqualize
	float nanoParams2[4]; // colorTargetLuma, hueJitter, coreBoost, showInside
	float nanoParams3[4]; // noiseAmount, noiseScale, whiteHotspot, whiteHotspotThreshold
	float nanoParams4[4]; // rotationRange, rotationRatePerFrame, noiseSpeedPerFrame, numDynLights

	// Exact BumpWater parameters (matching BumpWaterVS.glsl / BumpWaterFS.glsl 1:1)
	float waterDiffuseSpec[4];  // rgb = diffuseColor, a = diffuseFactor * 15.0
	float waterSpecParams[4];   // rgb = specularColor, a = specularPower
	float waterLighting[4];     // x = specularFactor, y = ambientFactor, z = reflDistortion, w = waterFrame
	float waterPerlin[4];       // x = perlinStartFreq, y = perlinLacunarity, z = perlinAmplitude, w = waveOffsetFactor
	float waterShore[4];        // x = waveLength, y = waveFoamDistortion, z = waveFoamIntensity, w = causticsResolution
	float waterMisc[4];         // x = causticsStrength, y = blurBase, z = blurExponent, w = endlessOcean (0/1)
	float waterTexGenPlane[4];  // xy = 1/mapXZ, zw = scaleXZ/mapXZ
	float waterProjParams[4];   // x = vkProj[14] (pm14), y = vkProj[10] (pm10), z = windVecX, w = windVecY
	float waterClipPlane[4];    // reflection pass clip plane (0,1,0,5) or (0,0,0,0) disabled
	uint32_t waterTexSlots[4];  // [0]=normalmap, [1]=foam, [2]=waverand, [3]=coastmap
	uint32_t waterTexSlots2[4]; // [0]=caustic, [1]=waterFlags (bit0=shore, bit1=refr, bit2=refl, bit3=blurRefl, bit4=endless), [2]=0, [3]=0
	float hdrParams[4];         // [0]=peakNits, [1]=uiNits, [2]=maxGammaPeak, [3]=hdrMode (0=SDR, 1=HDR10_ST2084, 2=EXTENDED_SRGB_LINEAR)

	// Sky (CSkyBox / CModernSky)
	float skyBoxRot[3][4];      // [i].xyz = world -> skybox rotation row; .w: [0] = bindless slot, [1] = kind (0 = procedural, 1 = cube, 2 = equirect), [2] = sun intensity
	float skyPlaneColor[4];     // [0..2]=water plane colour, [3]=has water plane
	float skyCloudColor[4];     // [0..2]=cloud colour, [3]=animation time

	float voidParams[4];        // [0]=voidGround, [1]=voidWater, [2]=voidAlphaMin, [3]=3D noise slot for unit damage
	uint32_t smokeShadow[4];    // [0]=bindless slot of the light left by particles that cast shadows (0 = all of it), [1]=in grey, [2..3]=address of the particle vertices

	// For VK_FLAG_LINEAR_LIGHT: irradiance / pi in linear colours, see SetLinearLight()
	float linearSunMap[4];       // [3] = how dark the day is, from 0.25 to 1, for light that shows less on a bright day
	float linearAmbientMap[4];
	float linearSunModel[4];
	float linearAmbientModel[4]; // [3] = brightness of features at night, with every renderer
};

// Matches std430 Transform in RecoilEngine (32 bytes)
struct alignas(16) VkTransformData {
	float quat[4]; // x, y, z, w
	float trSc[4]; // tx, ty, tz, scale
};

// Which rays can hit an instance of the TLAS
enum VkRTMask : uint8_t {
	VK_RT_MASK_PROJECTILE     = 0x01,
	VK_RT_MASK_NO_PROJECTILES = 0xFE,
};

// Which of BAR's cus_gl4 feature materials an instance uses
enum VkFeatureKind : uint8_t {
	VK_FEATURE_PLAIN   = 0, // fixed metalness/roughness, never cut out by alpha
	VK_FEATURE_TREE    = 1, // plain, plus alpha cutout, wind sway and per-tree colour and size
	VK_FEATURE_PBR     = 2, // metalness/roughness from tex2
	VK_FEATURE_CRYSTAL = 3, // like VK_FEATURE_PBR, plus the light above it in VkModelInstance::wreck
	VK_FEATURE_WRECK   = 6, // VK_FEATURE_PBR that stays as bright at night
};

// Which of BAR's cus_gl4 unit materials an instance uses
enum VkUnitKind : uint8_t {
	VK_UNIT_OTHER  = 0,
	VK_UNIT_ARM    = 1, // factions: blinking lights, vertex ambient occlusion, moving treads, wreck textures as damage
	VK_UNIT_CORE   = 2,
	VK_UNIT_LEG    = 3,
	VK_UNIT_RAPTOR = 4, // blinking lights, vertex ambient occlusion, bloody wounds
};

// Per-visible unit/feature instance data (80 bytes, std430)
struct alignas(16) VkModelInstance {
	uint32_t matOffset;
	uint32_t bposeOffset;
	uint32_t tex1Slot;
	uint32_t tex2Slot;

	float teamColor[4];

	uint32_t flags;         // bit0=isFeature, bit1=staticTransform (pieces in bind pose), bit2=moves (world transform still interpolated), bit3=isGhost, bits4..5=VkFeatureKind, bit6=swaysInWind, bit7=engineShading (instead of that of cus_gl4), bits8..15=healthByte, bits16..23=featureDrawAlphaByte
	float buildProgress;    // features: -1 - featureID, which seeds their per-tree variation
	uint32_t normalTexSlot; // bindless slot for unit tangent-space normal map (FALLBACK_NORMAL if none)
	uint32_t ntcMatId;      // 0 = standard bindless tex1, >0 = 1-based index into uNtcMaterials[]

	float effects[4];       // x = selectedness, y = highlight (0..1 jammed, 2..3 self-destruct pulse), z = cloakedness, w = units: speed, features: model scale (0 = unscaled)
	// crystals: x = light colour * 2 | size << 24, y and z = light position x and z, w = (light position y + 8192) * 4
	uint32_t wreck[4];      // units: x = tex1, y = tex2, z = normal map to blend in with damage (0 = none), w = unitID | VkUnitKind << 16 | isScavenger << 20
};
static_assert(sizeof(VkModelInstance) == 80, "must match ModelInstance in vk_common.glsl");

// Per-visible nano-spray particle instance (64 bytes, std430)
// Terrain detail and bounds of 8x8 heightmap quads (vk_terrain.task)
struct alignas(16) VkTerrainPatch {
	float fullDetailDist; // within this camera distance every vertex is needed
	float halfDetailDist; // and within this one every second
	float minHeight;
	float maxHeight;
};

struct alignas(16) VkNanoParticleInstance {
	float startPos[4]; // xyz, w = 0
	float velocity[4]; // xyz, w = 0
	float frames[4];   // createFrame, deathFrame, baseFrame, fadeFrames
	float color[4];    // rgba [0..1]
};

// Metadata for RT TLAS instances indexed by instanceCustomIndex (48 bytes, std430)
struct alignas(16) VkRTInstanceMeta {
	float albedo[4];     // rgb = teamColor (or terrain avg), a = fallback emissive
	float matParams[4];  // x = roughness, y = metallic, z = isTerrain, w = unit id + 1
	uint32_t texInfo[4]; // x = tex1Slot, y = tex2Slot, z = vertAttrBase, w = normalTexSlot
};

// Per-triangle-vertex surface attributes for Quality Path Tracing hit shading (32 bytes, std430)
struct alignas(16) VkRTVertAttr {
	float nrmU[4]; // xyz = local normal, w = texCoord0.x (u)
	float posV[4]; // xyz = local pos,    w = texCoord0.y (v)
};

// RecoilLights dynamic emitter (point, directional spotlight, or capsule/beam light; 80 bytes, std430)
struct alignas(16) VkDynamicLight {
	float posRadius[4];      // xyz = world position (or capsule start A), w = falloff radius (elmos)
	float colorIntensity[4]; // rgb = vivid linear color, w = radiance intensity
	float dirSpot[4];        // point: 0, but x = the game's range of lamps on units in linear light; spot: xyz=dir, w=cosOuter (>0); capsule: xyz=end B, w=-capsuleR (<0)
	float params[4];         // x = areaEmitterRadius, y = cosInner (spot), z = volStrength, w = bounceBoost; in linear light
	                         // y = how much more models get (not spot), w = owner: unit id + 1, 0 = none, -1 = LIGHT_WITHOUT_SOURCE
	float encoded[4];        // rgb = what it adds to the gamma encoded image at its center, w = the share of it in the air; 0 for linear lights
};

// Per-16x16 screen-tile RecoilLights culling entry (400 bytes, std430)
struct alignas(16) VkRecoilLightTile {
	uint32_t count;
	uint32_t volCount;
	uint32_t skyIrradiance;
	uint32_t pad1;
	uint32_t indices[64];
	uint32_t volIndices[32];
};

} // namespace RecoilVk
