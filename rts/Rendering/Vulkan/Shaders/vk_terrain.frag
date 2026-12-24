#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require

/*-------------------------------------------------------------------------
 *
 * vk_terrain.frag
 *	  Fragment shader for SMF map terrain tiles.
 *
 * Blends each map square's diffuse texture with optional splat distribution
 * masks, splat detail normals/textures, legacy detail overlays, map-edge
 * feathering, line-of-sight/radar/metal info maps, shadow-map PCF, and
 * forward analytic dynamic lights (used when path tracing is disabled).
 *
 * Outputs match the shared 4-attachment G-buffer (HDR color, albedo+
 * roughness, normal+terrain-shadow metadata, and motion vectors) so both
 * standard rasterization and ray-traced path tracing read the same surface
 * data.
 *
 *-------------------------------------------------------------------------
 */

#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(std430, set = 1, binding = 3) readonly buffer TerrainSquareBuf { uint squareTexSlots[]; };
layout(set = 1, binding = 4) uniform sampler2D uShadowMap;
layout(std430, set = 1, binding = 12) readonly buffer DynLightBuf { DynamicLight dynamicLights[]; };
#ifndef PLAIN_SURFACE
#include "vk_ntc_eval.glsl"
#endif

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inNormal;

layout(location = 0) out vec4 outHdr;
layout(location = 1) out vec4 outAlbedoRough;
layout(location = 2) out vec4 outNormalMetal;
#ifdef MOTION_VECTORS
layout(location = 3) out vec2 outMotion;
#endif

const float SMF_INTENSITY_MULT = 210.0 / 255.0;

// Compute crisp full-resolution per-pixel heightmap normal aligned to Spring's exact (mapx+1 x mapy+1) texel centers
vec3 ComputeHeightmapNormal(vec2 mapUV) {
	uint heightSlot = ubo.featureFlags.z;
	vec2 hmSize = vec2(textureSize(uBindlessTex[nonuniformEXT(heightSlot)], 0));
	vec2 hUV = (clamp(mapUV, vec2(0.0), vec2(1.0)) * (hmSize - 1.0) + 0.5) / hmSize;
	vec2 eps = 1.0 / max(hmSize, vec2(2.0));
	float hL = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV - vec2(eps.x, 0.0), 0.0).r;
	float hR = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV + vec2(eps.x, 0.0), 0.0).r;
	float hD = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV - vec2(0.0, eps.y), 0.0).r;
	float hU = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV + vec2(0.0, eps.y), 0.0).r;
	float dx = ubo.mapSize.x * eps.x * 2.0;
	float dz = ubo.mapSize.y * eps.y * 2.0;
	return normalize(vec3((hL - hR) / max(dx, 1.0), 1.0, (hD - hU) / max(dz, 1.0)));
}

// Maps with holes (voidGround, voidWater) use their own pipelines, so that the others keep early depth writes
layout(constant_id = 0) const bool TERRAIN_HAS_HOLES = false;
layout(constant_id = 2) const bool WATER_CLIP = true; // for the views that have a waterClipPlane

void main() {
	if (WATER_CLIP && ubo.waterClipPlane.y > 0.5 && dot(vec4(inWorldPos, 1.0), ubo.waterClipPlane) < 0.0)
		discard;

	uint flags = ubo.featureFlags.x & ~FLAGS_LEFT_OUT;

	// 1. Reuse vertex-interpolated heightmap normal (saves 4 R32F fetches per 1080p terrain pixel = 8M fetches/frame!)
	vec2 mapUV = inWorldPos.xz / ubo.mapSize.xy;
	vec3 N = normalize(inNormal);
	// Patches may drop vertices from 1500 elmos on (vk_terrain.task), and with them the normals, which would make
	// slope lighting jump on every LOD switch while zooming. SMFFragProg.glsl reads them from this texture, too.
	float lodNormalW = smoothstep(1100.0, 1400.0, length(inWorldPos - ubo.cameraPos.xyz));
	if (lodNormalW > 0.0 && ubo.mapTexSlots0.x >= 4u && ubo.waterClipPlane.y < 0.5) {
		vec2 numQuads = ubo.mapSize.xy * 0.125;
		vec2 texNormal = textureLod(uBindlessTex[nonuniformEXT(ubo.mapTexSlots0.x)], (mapUV * numQuads + 0.5) / (numQuads + 1.0), 0.0).rg;
		N = normalize(mix(N, vec3(texNormal.x, sqrt(max(1.0 - dot(texNormal, texNormal), 0.0)), texNormal.y), lodNormalW));
	}
	vec3 tTangent = normalize(cross(N, vec3(-1.0, 0.0, 0.0)));
	vec3 sTangent = cross(N, tTangent);
	mat3 stnMatrix = mat3(sTangent, tTangent, N);

	vec3 camDir = inWorldPos - ubo.cameraPos.xyz;
	vec2 canonXZ = mapUV * ubo.mapSize.xy;

	// Display-resolution MIP bias for DLSS/TSR super-resolution (NVIDIA DLSS guide Section 3.6)
	float renderScale = clamp(ubo.renderParams.x / max(ubo.renderParams.z, 1.0), 0.25, 1.0);
	float mipBias = ((flags & VK_FLAG_DLSS_ACTIVE) != 0u)
		? (log2(renderScale) - ((renderScale < 0.99) ? 0.45 : 0.15))
		: 0.0;

	// 2. Full-map authored blendNormalsTex (exact SMFFragProg.glsl!) + optional Neural Normal Super-Detail
	vec3 geomN = N;
	if ((flags & VK_FLAG_HAS_BLEND_NORMALS) != 0u) {
		vec4 dtSample = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots3.x)], mapUV, mipBias);
		vec3 dtNormal = dtSample.xyz * 2.0 - 1.0;
		if ((flags & VK_FLAG_NEURAL_SUPERDET) != 0u && dtSample.a > 0.05) {
			vec2 bnSz = vec2(textureSize(uBindlessTex[nonuniformEXT(ubo.mapTexSlots3.x)], 0));
			vec2 bnDdx = dFdx(mapUV) * renderScale;
			vec2 bnDdy = dFdy(mapUV) * renderScale;
			float bnFoot = max(length(bnDdx * bnSz), length(bnDdy * bnSz));
			if (bnFoot < 2.1) {
				vec2 bnInv = 1.0 / max(bnSz, vec2(1.0));
				vec3 nL = textureGrad(uBindlessTex[nonuniformEXT(ubo.mapTexSlots3.x)], clamp(mapUV - vec2(bnInv.x, 0.0), vec2(0.0), vec2(1.0)), bnDdx, bnDdy).xyz * 2.0 - 1.0;
				vec3 nR = textureGrad(uBindlessTex[nonuniformEXT(ubo.mapTexSlots3.x)], clamp(mapUV + vec2(bnInv.x, 0.0), vec2(0.0), vec2(1.0)), bnDdx, bnDdy).xyz * 2.0 - 1.0;
				vec3 nU = textureGrad(uBindlessTex[nonuniformEXT(ubo.mapTexSlots3.x)], clamp(mapUV - vec2(0.0, bnInv.y), vec2(0.0), vec2(1.0)), bnDdx, bnDdy).xyz * 2.0 - 1.0;
				vec3 nD = textureGrad(uBindlessTex[nonuniformEXT(ubo.mapTexSlots3.x)], clamp(mapUV + vec2(0.0, bnInv.y), vec2(0.0), vec2(1.0)), bnDdx, bnDdy).xyz * 2.0 - 1.0;
				dtNormal = EvalNeuralNormalSuperDetail(dtNormal, nL, nR, nU, nD, bnFoot, 0.85);
			}
		}
		N = normalize(mix(N, stnMatrix * dtNormal, dtSample.a));
	}

	// 3. Full-resolution big-square SMF diffuse texture via exact continuous textureGrad (zero seam blur, zero aliasing!)
	float nX = max(ubo.mapSize.z, 1.0);
	float nY = max(ubo.mapSize.w, 1.0);
	vec2 sqCoord = clamp(mapUV, vec2(0.0), vec2(0.99999)) * vec2(nX, nY);
	uvec2 sqIdx = uvec2(floor(sqCoord));
	vec2 localUV = fract(sqCoord);
	float sqGradScale = ((flags & VK_FLAG_DLSS_ACTIVE) != 0u)
		? (renderScale * ((renderScale < 0.99) ? 0.73 : 0.90))
		: renderScale;
	vec2 sqDdx = dFdx(sqCoord) * sqGradScale;
	vec2 sqDdy = dFdy(sqCoord) * sqGradScale;
	uint flatIdx = sqIdx.y * uint(nX) + sqIdx.x;

	uint diffuseEntry = (flatIdx < ubo.mapTexSlots1.w) ? squareTexSlots[flatIdx] : ubo.featureFlags.w;
#ifdef PLAIN_SURFACE
	vec4 diffuseTexel = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], localUV, sqDdx, sqDdy);
#else
	vec4 diffuseTexel = ((diffuseEntry & 0x80000000u) != 0u)
		? EvalNeuralTextureGrad(diffuseEntry & 0x7FFFFFFFu, localUV, sqDdx, sqDdy)
		: textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], localUV, sqDdx, sqDdy);
#endif
	if (TERRAIN_HAS_HOLES) {
		// voidGround takes precedence, as in SMFFragProg.glsl; the water reflection pass keeps the seabed
		bool isHole = (ubo.voidParams.x > 0.5)
			? (diffuseTexel.a <= ubo.voidParams.z)
			: (ubo.voidParams.y > 0.5 && inWorldPos.y < 0.0 && ubo.waterClipPlane.y == 0.0);
		if (isHole)
			discard;
	}
	vec3 diffuseCol = diffuseTexel.rgb;
	if ((diffuseEntry & 0x80000000u) == 0u) {
		if ((flags & VK_FLAG_NEURAL_SUPERDET) != 0u) {
			vec2 texSz = vec2(textureSize(uBindlessTex[nonuniformEXT(diffuseEntry)], 0));
			vec2 invTex = 1.0 / max(texSz, vec2(1.0));
			float footprint = max(length(sqDdx * texSz), length(sqDdy * texSz));
			if (footprint < 2.1) {
				vec2 texPos = localUV * texSz;
				vec2 baseCtr = floor(texPos) + 0.5;
				vec2 subFrac = texPos - baseCtr;
				vec2 baseUV = baseCtr * invTex;
				vec2 gDx = sqDdx * 0.5;
				vec2 gDy = sqDdy * 0.5;
				vec3 cNW = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], clamp(baseUV + vec2(-invTex.x, -invTex.y), vec2(0.0), vec2(1.0)), gDx, gDy).rgb;
				vec3 cN  = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], clamp(baseUV + vec2( 0.0,      -invTex.y), vec2(0.0), vec2(1.0)), gDx, gDy).rgb;
				vec3 cNE = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], clamp(baseUV + vec2( invTex.x, -invTex.y), vec2(0.0), vec2(1.0)), gDx, gDy).rgb;
				vec3 cW  = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], clamp(baseUV + vec2(-invTex.x,  0.0     ), vec2(0.0), vec2(1.0)), gDx, gDy).rgb;
				vec3 cC  = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], clamp(baseUV,                               vec2(0.0), vec2(1.0)), gDx, gDy).rgb;
				vec3 cE  = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], clamp(baseUV + vec2( invTex.x,  0.0     ), vec2(0.0), vec2(1.0)), gDx, gDy).rgb;
				vec3 cSW = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], clamp(baseUV + vec2(-invTex.x,  invTex.y), vec2(0.0), vec2(1.0)), gDx, gDy).rgb;
				vec3 cS  = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], clamp(baseUV + vec2( 0.0,       invTex.y), vec2(0.0), vec2(1.0)), gDx, gDy).rgb;
				vec3 cSE = textureGrad(uBindlessTex[nonuniformEXT(diffuseEntry)], clamp(baseUV + vec2( invTex.x,  invTex.y), vec2(0.0), vec2(1.0)), gDx, gDy).rgb;
				vec2 microSlope;
				diffuseCol = EvalNeuralSuperDetail3x3(cNW, cN, cNE, cW, cC, cE, cSW, cS, cSE, diffuseCol, subFrac, footprint, 0.72, microSlope);
				if (dot(microSlope, microSlope) > 1e-6) {
					vec3 mN = normalize(vec3(-microSlope.x, -microSlope.y, 1.0));
					N = normalize(mix(N, stnMatrix * mN, 0.28));
				}
			}
		}
	}

	// 4. SSMF 4-channel Detail Normal Splatting OR legacy monochrome detail splat (exact SMFFragProg.glsl!)
	vec2 edgeDist = min(canonXZ, max(ubo.mapSize.xy - canonXZ, vec2(0.0)));
	float borderDetailFade = smoothstep(0.0, 24.0, min(edgeDist.x, edgeDist.y));
	vec3 detailMod = vec3(0.0);
	if ((flags & VK_FLAG_HAS_SPLAT_NORMALS) != 0u) {
		vec4 splatCofac = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots1.x)], mapUV) * ubo.splatMults;
		float splatDetailStrength = min(1.0, dot(splatCofac, vec4(1.0))) * borderDetailFade;

		vec4 sn = vec4(0.0);
		if (splatCofac.r > 0.001)
			sn += (texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots2.x)], canonXZ * ubo.splatScales.x, mipBias) * 2.0 - 1.0) * splatCofac.r;
		if (splatCofac.g > 0.001)
			sn += (texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots2.y)], canonXZ * ubo.splatScales.y, mipBias) * 2.0 - 1.0) * splatCofac.g;
		if (splatCofac.b > 0.001)
			sn += (texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots2.z)], canonXZ * ubo.splatScales.z, mipBias) * 2.0 - 1.0) * splatCofac.b;
		if (splatCofac.a > 0.001)
			sn += (texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots2.w)], canonXZ * ubo.splatScales.w, mipBias) * 2.0 - 1.0) * splatCofac.a;

		sn.xy *= 1.35;
		sn.y = max(sn.y, 0.01);
		if ((flags & VK_FLAG_SPLAT_NORMAL_DIFFUSE_ALPHA) != 0u) {
			detailMod = vec3(clamp(sn.a * 1.35, -1.0, 1.0));
		}
		if (splatDetailStrength > 0.001) {
			N = normalize(mix(N, normalize(stnMatrix * sn.xyz), splatDetailStrength));
		}
	} else if ((flags & VK_FLAG_HAS_SPLAT) != 0u) {
		vec4 splatDistr = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots1.x)], mapUV);
		uint splatSlot = ubo.mapTexSlots1.y;
		float d0 = texture(uBindlessTex[nonuniformEXT(splatSlot)], canonXZ * ubo.splatScales.x, mipBias).r * 2.0 - 1.0;
		float d1 = texture(uBindlessTex[nonuniformEXT(splatSlot)], canonXZ * ubo.splatScales.y, mipBias).g * 2.0 - 1.0;
		float d2 = texture(uBindlessTex[nonuniformEXT(splatSlot)], canonXZ * ubo.splatScales.z, mipBias).b * 2.0 - 1.0;
		float d3 = texture(uBindlessTex[nonuniformEXT(splatSlot)], canonXZ * ubo.splatScales.w, mipBias).a * 2.0 - 1.0;
		detailMod = vec3(clamp(dot(vec4(d0, d1, d2, d3) * ubo.splatMults, splatDistr) * 1.35, -1.0, 1.0));
	} else if (ubo.mapTexSlots0.y >= 4u) {
		vec3 det = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots0.y)], canonXZ * 0.02, mipBias).rgb;
		detailMod = clamp((det * 2.0 - 1.0) * 1.35, vec3(-1.0), vec3(1.0));
	}

	vec3 plainColor = max(diffuseCol + detailMod * borderDetailFade, vec3(0.0));

	// 5. Optional SSMF Sky Reflections modulation (using real mirrored map $reflection cubemap when available!)
	if ((flags & VK_FLAG_HAS_SKY_REFLECT_MOD) != 0u) {
		vec3 reflDir = reflect(camDir, N);
		uint envSlot = uint(ubo.infoTexParams.w + 0.5);
		vec3 reflCol = (envSlot >= 4u)
			? textureLod(uBindlessTex[nonuniformEXT(envSlot)], DirToEquirectUV(reflDir), 0.0).rgb
			: EvalSkyRadiance(reflDir, ubo.sunDir.xyz, ubo.skyColor.rgb, ubo.sunColor.rgb, ubo.fogColor.rgb);
		vec3 reflMod = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots3.y)], mapUV).rgb;
		diffuseCol = mix(diffuseCol, reflCol, reflMod);
	}

	// 6. InfoTexture overlay (LOS, Radar, Metal map, Heightmap view) matching SMFFragProg.glsl
	float infoMul = ubo.infoTexParams.z;
	if (infoMul > 0.5 && ubo.mapTexSlots1.z >= 4u) {
		vec2 infoUV = canonXZ * ubo.infoTexParams.xy;
		vec3 info = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots1.z)], infoUV).rgb;
		diffuseCol = diffuseCol + info * infoMul - vec3(0.5) * float(infoMul < 1.5);
	}

	vec3 albedo = max(diffuseCol + detailMod * borderDetailFade, vec3(0.0));

	vec3 L = normalize(ubo.sunDir.xyz);
	vec3 V = normalize(ubo.cameraPos.xyz - inWorldPos);
	vec3 H = normalize(L + V);
	float NdotL = clamp(dot(N, L), 0.0, 1.0);
	float HdotN = clamp(dot(N, H), 0.001, 1.0);

	// 8. Shadows. The terrain casts its own with an offset, so that it doesn't need a bias here.
	float shadow = 1.0;
	vec3 smokeShadow = vec3(1.0);
	if ((flags & VK_FLAG_USE_SHADOWMAP) != 0u) {
		shadow = SampleShadowMap(uShadowMap, ubo.shadowViewProj, inWorldPos, 0.0);
		if (ubo.smokeShadow.x != 0u)
			smokeShadow = SampleSmokeShadow(uBindlessTex[nonuniformEXT(ubo.smokeShadow.x)], ubo.shadowViewProj, inWorldPos);
	}
	vec3 shadowMult = mix(vec3(1.0), shadow * smokeShadow, ubo.sunDiffuseMap.a);

	// Exact SMFFragProg.glsl lighting (including SMF_INTENSITY_MULT = 210/255 & exact underwater absorption!)
	vec3 directLight = (ubo.sunAmbientMap.rgb + ubo.sunDiffuseMap.rgb * (NdotL * shadowMult)) * SMF_INTENSITY_MULT;
	if (inWorldPos.y < 0.0 && ubo.skyColor.a > 0.5) {
		float waterShadeAlpha  = abs(inWorldPos.y) * 0.1;
		float waterShadeDecay  = 0.2 + (waterShadeAlpha * 0.1);
		float vertexStepHeight = min(1023.0, -inWorldPos.y);
		float waterLightInt    = min(NdotL * 2.0 + 0.4, 1.0);
		waterShadeAlpha = min(1.0, waterShadeAlpha + float(inWorldPos.y <= -10.0));

		vec3 waterShadeInt = max(ubo.waterMinColor.rgb, ubo.waterBaseColor.rgb - ubo.waterAbsorbColor.rgb * vertexStepHeight);
		waterShadeInt *= (SMF_INTENSITY_MULT * waterLightInt);
		waterShadeInt *= (1.0 - waterShadeDecay * (1.0 - shadowMult));
		directLight = mix(directLight, waterShadeInt, waterShadeAlpha);
	}
	vec3 litColor = albedo * directLight;

	// Optional SSMF light emission
	if ((flags & VK_FLAG_HAS_LIGHT_EMISSION) != 0u) {
		vec4 em = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots3.z)], mapUV);
		litColor = litColor * (1.0 - em.a) + em.rgb;
		if ((flags & VK_FLAG_LINEAR_LIGHT) != 0u)
			albedo *= 1.0 - em.a; // the path tracer adds em.rgb
	}

	// Exact SMFFragProg.glsl specular lighting (both SSMF specularTex and fallback groundSpecularColor!)
	float roughness = 0.85;
	if ((flags & VK_FLAG_HAS_SPECULAR_MAP) != 0u) {
		vec4 sp = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots0.w)], mapUV);
		float specExp = max(sp.a * 16.0, 1.0);
		vec3 specInt = sp.rgb * pow(HdotN, specExp) * shadowMult;
		litColor += specInt;
		roughness = clamp(1.0 - max(sp.r, max(sp.g, sp.b)), 0.15, 0.95);
	} else {
		vec3 specInt = ubo.sunSpecularMap.rgb * pow(HdotN, max(ubo.sunSpecularMap.a, 1.0)) * shadowMult;
		litColor += specInt;
	}

	// Lights for path tracing without RecoilLights. Without path tracing gfx_deferred_rendering_GL4.lua draws them.
	if ((flags & (VK_FLAG_RTX_PATHTRACING | VK_FLAG_RECOILLIGHTS)) == VK_FLAG_RTX_PATHTRACING) {
		uint nLights = min(uint(ubo.nanoParams4.w + 0.5), 64u);
		for (uint li = 0u; li < nLights; ++li) {
			vec4 pr = dynamicLights[li].posRadius;
			vec3 toL = pr.xyz - inWorldPos;
			if (dynamicLights[li].dirSpot.w < -1e-4 || dot(toL, toL) < pr.w * pr.w) {
				vec3 lDiff, lSpec;
				EvalDynamicLightAnalytic(dynamicLights[li], inWorldPos, N, V, roughness, lDiff, lSpec);
				litColor += albedo * lDiff + lSpec * (1.0 - roughness) * 0.15;
			}
		}
	}

	// Distance fog (applied after RTX passes when RTX is active, or inline when raster-only)
	if (ubo.fogColor.a > 0.5 && ((flags & (VK_FLAG_RTX_SHADOWS | VK_FLAG_RTX_GI | VK_FLAG_RTX_PATHTRACING)) == 0u)) {
		float dist = length(ubo.cameraPos.xyz - inWorldPos);
		float fogFactor = clamp((ubo.fogParams.y - dist) * ubo.fogParams.z, 0.0, 1.0);
		litColor = mix(ubo.fogColor.rgb, litColor, fogFactor);
	}

	outHdr = vec4(litColor, 1.0);
	// $map_gbuffer_difftex has neither the reflections nor the info overlay
	outAlbedoRough = vec4(((flags & VK_FLAG_WIDGET_GBUFFER) != 0u) ? plainColor : albedo, roughness);
	// Negative w (< -0.5) marks terrain AND carries exact ShadowMap sun visibility for ground/explosion decals!
	outNormalMetal = vec4(N, -1.0 - clamp(shadow, 0.0, 1.0));
#ifdef MOTION_VECTORS
	outMotion = ComputeMotionVector(ubo.unjitteredViewProj * vec4(inWorldPos, 1.0), ubo.prevViewProj * vec4(inWorldPos, 1.0));
#endif
}
