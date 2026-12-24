#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require

/*-------------------------------------------------------------------------
 *
 * vk_model.frag
 *	  Fragment shader for 3D units, buildings, features (rocks/trees),
 *	  placement ghosts, and the under-construction hologram mesh.
 *
 * This shader computes physically based Cook-Torrance shading (albedo,
 * metalness, roughness, normal mapping, skybox reflections, shadows, and
 * battle-damage charring) matching BAR's OpenGL cus_gl4 look.
 *
 * It also writes the G-buffer outputs used by hardware ray tracing and
 * DLSS (HDR color, albedo+roughness, normal+metalness, and motion vectors).
 * Completed units and features draw as opaque geometry in Pass 2; units
 * still being built (buildProgress >= 0.0) draw in Pass 3.5 with alpha
 * blending so the glowing wireframe shell starts transparent at 0% and
 * becomes fully solid as construction reaches 100%.
 *
 *-------------------------------------------------------------------------
 */

#include "vk_common.glsl"

layout(constant_id = 0) const bool ONLY_BELOW_WATER = false;
layout(constant_id = 1) const bool ONLY_SOLID_UNITS = false; // no features, nothing under construction or cloaked
layout(constant_id = 2) const bool WATER_CLIP = true; // for the views that have a waterClipPlane
layout(constant_id = 3) const bool DEPTH_KNOWN = false; // vk_model_depth.frag has cut out the holes
layout(constant_id = 4) const bool SCENE_IS_LINEAR = false; // drawn after path tracing, see VK_FLAG_LINEAR_LIGHT


layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 0, binding = 0) uniform samplerCube uBindlessCube[];
layout(set = 0, binding = 0) uniform sampler3D uBindlessVolume[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(std430, set = 1, binding = 1) readonly buffer TransformBuf { Transform transforms[]; };
layout(std430, set = 1, binding = 2) readonly buffer InstanceBuf { ModelInstance instances[]; };
layout(set = 1, binding = 4) uniform sampler2D uShadowMap;
layout(std430, set = 1, binding = 12) readonly buffer DynLightBuf { DynamicLight dynamicLights[]; };
#ifndef PLAIN_SURFACE
#include "vk_ntc_eval.glsl"
#endif
#include "vk_linear_light.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNormal;
layout(location = 2) in vec3 inWorldTangent;
layout(location = 3) in vec4 inUvAoHeight; // z = vertex ambient occlusion, w = height in the model [0..1]
layout(location = 4) in flat uint inInstanceAndPiece;
#ifdef MOTION_VECTORS
layout(location = 5) in vec3 inPrevWorldPos;
#endif

layout(location = 0) out vec4 outHdr;
layout(location = 1) out vec4 outAlbedoRough;
layout(location = 2) out vec4 outNormalMetal;
#ifdef MOTION_VECTORS
layout(location = 3) out vec2 outMotion;
#endif

const float PI = 3.14159265359;

// Exact BAR cus_gl4.frag.glsl GGX NDF, Smith-GGX Visibility, Fresnel & CustomTM
float MicrofacetDistribution(float NdotH, float roughness4) {
	float f = (NdotH * roughness4 - NdotH) * NdotH + 1.0;
	return roughness4 / max(PI * f * f, 1e-5);
}

// cus_gl4's variant without the square roots
float VisibilityOcclusionFast(float NdotL, float NdotV, float roughness2) {
	float GGX = NdotL * mix(roughness2, 1.0, NdotV) + NdotV * mix(roughness2, 1.0, NdotL);
	return (GGX > 0.0) ? 0.5 / GGX : 0.0;
}

float VisibilityOcclusion(float NdotL, float NdotV, float roughness4) {
	float GGXV = NdotL * sqrt(NdotV * NdotV * (1.0 - roughness4) + roughness4);
	float GGXL = NdotV * sqrt(NdotL * NdotL * (1.0 - roughness4) + roughness4);
	float GGX = GGXV + GGXL;
	return (GGX > 1e-5) ? (0.5 / GGX) : 0.0;
}

vec3 FresnelSchlick(vec3 F0, vec3 F90, float cosTheta) {
	float f = clamp(1.0 - cosTheta, 0.0, 1.0);
	float f2 = f * f;
	return F0 + (F90 - F0) * (f2 * f2 * f);
}

// Lazarov / Karis analytic DFG Split-Sum approximation matching BAR's brdf_0.png LUT
vec2 EnvBRDFApprox(float NdotV, float roughness) {
	const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
	const vec4 c1 = vec4( 1.0,  0.0425,  1.04, -0.04);
	vec4 r = roughness * c0 + c1;
	float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
	return clamp(vec2(-1.04, 1.04) * a004 + r.zw, vec2(0.0), vec2(1.0));
}

// Stands in for $reflection, the sky and terrain around the camera that cus_gl4 samples with a mipmap bias
vec3 EnvReflection(vec3 dir, float roughness) {
	float blur = 6.0 * roughness;
	vec3 sky;
	if (ubo.skyBoxRot[1].w > 0.5) {
		vec3 uvw = vec3(dot(ubo.skyBoxRot[0].xyz, dir), -dot(ubo.skyBoxRot[1].xyz, dir), dot(ubo.skyBoxRot[2].xyz, dir));
		uint slot = uint(ubo.skyBoxRot[0].w + 0.5);
		sky = (ubo.skyBoxRot[1].w > 1.5)
			? textureLod(uBindlessTex[slot], vec2(atan(uvw.z, uvw.x) / 6.28318530718 + 0.5, acos(clamp(-uvw.y, -1.0, 1.0)) / 3.14159265359), blur + log2(float(textureSize(uBindlessTex[slot], 0).y) / 2048.0)).rgb
			: texture(uBindlessCube[slot], uvw, blur + log2(float(textureSize(uBindlessCube[slot], 0).x) / 1024.0)).rgb;
	} else {
		// vk_sky.frag's ModernSkyColor with the average of its clouds
		sky = mix(ubo.skyColor.rgb, ubo.skyPlaneColor.rgb, (1.0 - smoothstep(-0.5, -0.2, dir.y)) * ubo.skyPlaneColor.a);
		float density = smoothstep(1.0 - ubo.fogParams.w * 1.8, 1.0, 0.52);
		sky = mix(sky, min(ubo.skyCloudColor.rgb * density * 5.0, vec3(1.0)), density * max(dir.y, 0.0));
		float alpha = 0.5 - smoothstep(-0.8, 0.0, dir.y) * (1.0 - smoothstep(-0.5, 0.3, dir.y));
		sky = mix(ubo.fogColor.rgb, sky, clamp(alpha, 0.0, 1.0));
	}

	float softness = 0.005 + 0.002 * exp2(blur);
	float ground = smoothstep(-softness, softness, -dir.y);
	if (ground <= 0.0)
		return sky;
	float dist = max(ubo.cameraPos.y - inWorldPos.y, 1.0) / max(-dir.y, 0.02);
	vec2 mapUV = (ubo.cameraPos.xz + dir.xz * dist) / ubo.mapSize.xy;
	vec2 border = abs(mapUV - 0.5) - 0.5;
	ground *= 1.0 - smoothstep(-softness, softness, max(border.x, border.y));
	vec3 mapColor = textureLod(uBindlessTex[ubo.featureFlags.w], mapUV, blur + log2(1.57 * dist / ubo.mapSize.x)).rgb;
	vec3 light = ubo.sunAmbientMap.rgb + ubo.sunDiffuseMap.rgb * max(ubo.sunDir.y, 0.0);
	float depth = -textureLod(uBindlessTex[ubo.featureFlags.z], mapUV, 0.0).r;
	if (depth > 0.0 && ubo.voidParams.y < 0.5) {
		// The water absorption of vk_terrain.frag
		vec3 waterLight = max(ubo.waterMinColor.rgb, ubo.waterBaseColor.rgb - ubo.waterAbsorbColor.rgb * min(depth, 1023.0));
		light = mix(light, waterLight * min(ubo.sunDir.y * 2.0 + 0.4, 1.0), (depth >= 10.0) ? 1.0 : depth * 0.1);
	}
	return mix(sky, mapColor * light * (210.0 / 255.0), ground);
}

// BAR defaultMaterialTemplate.lua CustomTM: pbrParams = (4.75, 0.75, 3.5, 0.85, 1.0)
vec3 CustomTM(vec3 x) {
	return (x * (4.75 * x + 0.75)) / (x * (3.5 * x + 0.85) + 1.0);
}

// The position in the piece's own space, where cus_gl4 looks up the damage noise
vec3 PiecePosition(uint matOffset) {
	uint pieceOffset = matOffset + 2u * (1u + (inInstanceAndPiece >> 16u));
	Transform world = LerpTransform(transforms[matOffset], transforms[matOffset + 1u], ubo.sunAmbientModel.a);
	Transform piece = LerpTransform(transforms[pieceOffset], transforms[pieceOffset + 1u], ubo.sunAmbientModel.a);
	return ApplyTransformPos(InvertTransformAffine(piece), ApplyTransformPos(InvertTransformAffine(world), inWorldPos));
}

// How OpenGL draws what gets no cus_gl4 material: ghosts with ModelFragProgGL4.glsl, projectiles and flying pieces with ModelFragProg.glsl
vec3 EngineShading(vec3 albedo, vec2 emissiveAndReflective, vec3 environment, vec3 specular, float NdotL, float shadowMult) {
	vec3 light = ubo.sunAmbientModel.rgb + ubo.sunDiffuseModel.rgb * (NdotL * shadowMult);
	light = mix(light, environment, emissiveAndReflective.y) + emissiveAndReflective.x;
	return albedo * light + specular * (4.0 * emissiveAndReflective.y * shadowMult);
}

void main() {
	if (ONLY_BELOW_WATER && inWorldPos.y > 0.0)
		discard;
	if (WATER_CLIP && ubo.waterClipPlane.y > 0.5 && dot(vec4(inWorldPos, 1.0), ubo.waterClipPlane) < 0.0)
		discard;

	uint flags = ubo.featureFlags.x & ~FLAGS_LEFT_OUT;
	uint instanceID = inInstanceAndPiece & 0xFFFFu;
	uint instFlags = instances[instanceID].flags;
	uint tex1Slot = instances[instanceID].tex1Slot;
	uint tex2Slot = instances[instanceID].tex2Slot;
	uint normalTexSlot = instances[instanceID].normalTexSlot;
	uvec4 wreck = instances[instanceID].wreck;
	vec3 teamColor = instances[instanceID].teamColor.rgb;
	vec3 effects = instances[instanceID].effects.xyz; // x = selectedness, y = highlight, z = cloakedness
	float buildProgress = instances[instanceID].buildProgress; // -1 = built, features hold their ID here
	bool isFeature  = (instFlags & 1u) != 0u;
	if (ONLY_SOLID_UNITS) {
		isFeature = false;
		buildProgress = -1.0;
		effects.z = 0.0;
	}
	uint featureKind = (instFlags >> 4u) & 3u; // VkFeatureKind
	bool isTree = isFeature && VK_IS_TREE(instFlags);
	float nightFactor = (isFeature && (instFlags & 0x1000000u) == 0u) ? ubo.linearAmbientModel.w : 1.0;
	float healthFrac = float((instFlags >> 8u) & 0xFFu) / 255.0;

	// Trust authored vertex normal directly (exact BAR cus_gl4.frag.glsl:791; S3O/Assimp models have CW pieces!)
	vec3 baseN = normalize(inWorldNormal);
	vec3 V = normalize(ubo.cameraPos.xyz - inWorldPos);
	vec2 uv = inUvAoHeight.xy;

	// Exact BAR cus_gl4.frag.glsl:794 orthonormal TBN (cross(worldNormal, worldTangent) avoids mirrored UV bugs!)
	bool hasTbn = false;
	mat3 tbn = mat3(1.0);
	if (dot(inWorldTangent, inWorldTangent) > 1e-4) {
		vec3 T = normalize(inWorldTangent - baseN * dot(inWorldTangent, baseN));
		if (dot(T, T) > 0.5) {
			vec3 B = normalize(cross(baseN, T));
			tbn = mat3(T, B, baseN);
			hasTbn = true;
		}
	}

	float renderScale = clamp(ubo.renderParams.x / max(ubo.renderParams.z, 1.0), 0.25, 1.0);
	float mipBias = ModelMipBias(ubo, isFeature);

	vec4 texColor1;
	vec2 neuralMicroSlope = vec2(0.0);
#ifndef PLAIN_SURFACE
	uint ntcMatId = instances[instanceID].ntcMatId;
	if (ntcMatId != 0u) {
		texColor1 = EvalNeuralTexture(ntcMatId - 1u, uv);
	} else
#endif
	{
		texColor1 = texture(uBindlessTex[nonuniformEXT(tex1Slot)], uv, mipBias);
		if ((flags & VK_FLAG_NEURAL_SUPERDET) != 0u) {
			vec2 texSz = vec2(textureSize(uBindlessTex[nonuniformEXT(tex1Slot)], 0));
			vec2 ddx = dFdx(uv) * renderScale;
			vec2 ddy = dFdy(uv) * renderScale;
			float footprint = max(length(ddx * texSz), length(ddy * texSz));
			if (footprint < 2.1) {
				vec2 invTex = 1.0 / max(texSz, vec2(1.0));
				vec2 texPos = uv * texSz;
				vec2 baseCtr = floor(texPos) + 0.5;
				vec2 subFrac = texPos - baseCtr;
				vec2 baseUV = baseCtr * invTex;
				vec2 gDx = ddx * 0.5;
				vec2 gDy = ddy * 0.5;
				vec3 cNW = textureGrad(uBindlessTex[nonuniformEXT(tex1Slot)], baseUV + vec2(-invTex.x, -invTex.y), gDx, gDy).rgb;
				vec3 cN  = textureGrad(uBindlessTex[nonuniformEXT(tex1Slot)], baseUV + vec2( 0.0,      -invTex.y), gDx, gDy).rgb;
				vec3 cNE = textureGrad(uBindlessTex[nonuniformEXT(tex1Slot)], baseUV + vec2( invTex.x, -invTex.y), gDx, gDy).rgb;
				vec3 cW  = textureGrad(uBindlessTex[nonuniformEXT(tex1Slot)], baseUV + vec2(-invTex.x,  0.0     ), gDx, gDy).rgb;
				vec3 cC  = textureGrad(uBindlessTex[nonuniformEXT(tex1Slot)], baseUV,                               gDx, gDy).rgb;
				vec3 cE  = textureGrad(uBindlessTex[nonuniformEXT(tex1Slot)], baseUV + vec2( invTex.x,  0.0     ), gDx, gDy).rgb;
				vec3 cSW = textureGrad(uBindlessTex[nonuniformEXT(tex1Slot)], baseUV + vec2(-invTex.x,  invTex.y), gDx, gDy).rgb;
				vec3 cS  = textureGrad(uBindlessTex[nonuniformEXT(tex1Slot)], baseUV + vec2( 0.0,       invTex.y), gDx, gDy).rgb;
				vec3 cSE = textureGrad(uBindlessTex[nonuniformEXT(tex1Slot)], baseUV + vec2( invTex.x,  invTex.y), gDx, gDy).rgb;
				float armorMask = 1.0 - texColor1.a * 0.45;
				texColor1.rgb = EvalNeuralSuperDetail3x3(cNW, cN, cNE, cW, cC, cE, cSW, cS, cSE, texColor1.rgb, subFrac, footprint, 0.85 * armorMask, neuralMicroSlope);
			}
		}
	}
	vec4 texColor2 = texture(uBindlessTex[nonuniformEXT(tex2Slot)], uv, mipBias);

	// cus_gl4's ENABLE_OPTION_HEALTH_TEXTURING: blend in the faction's wreck textures with damage
	uint unitKind = VK_UNIT_KIND(wreck);
	vec4 damageNoise = vec4(0.0);
	float healthMix = 0.0;
	if (unitKind != 0u && ubo.voidParams.w > 0.5) {
		float damage = 1.0 - ((buildProgress > -0.5) ? clamp(healthFrac / max(buildProgress, 1e-4), 0.0, 1.0) : healthFrac);
		float baseDamage = VK_UNIT_IS_SCAV(wreck) ? 0.4 : 0.0;
		if (damage + baseDamage > 0.01 || effects.z > 0.0 || buildProgress > -0.5) {
			vec3 seed = PiecePosition(instances[instanceID].matOffset) * 0.6;
			seed.y += 1024.0 * UnitHash(float(wreck.w & 0xFFFFu)) + dot(seed.xz, vec2(0.1));
			damageNoise = textureLod(uBindlessVolume[uint(ubo.voidParams.w)], fract(seed * 0.1), 0.0) * 2.0 - 1.0;
			healthMix = (damageNoise.x * 0.5 + 0.5) * (2.0 - baseDamage);
			healthMix = smoothstep(0.0, max(healthMix, 1e-4), damage + baseDamage) * 0.8;
		}
	}
	if (healthMix > 0.05 && wreck.x >= 4u && wreck.y >= 4u) {
		vec3 wreckColor2 = texture(uBindlessTex[nonuniformEXT(wreck.y)], uv, mipBias).xyz;
		float wreckMix = healthMix * (1.0 - 0.9 * texColor2.r);
		texColor1 = mix(texColor1, texture(uBindlessTex[nonuniformEXT(wreck.x)], uv, mipBias), wreckMix);
		texColor2.xyz = mix(texColor2.xyz, wreckColor2, wreckMix);
		texColor2.z += 0.5 * wreckMix;
	}

	// Only trees are cut out by alpha in cus_gl4; other models may hold anything there
	if (!DEPTH_KNOWN && isFeature && (IsFadedOut(instFlags, gl_FragCoord.xy) || (isTree && texColor2.a < 0.5)))
		discard;

	if (isTree) {
		float featureID = floor(-buildProgress - 0.5);
		float saturation = clamp(dot(abs(texColor1.rgb - texColor1.gbr), vec3(1.0)), 0.0, 1.0);
		texColor1.rgb *= fract(featureID * vec3(0.01, 0.013, 0.017) - 0.5) * saturation + 1.0;
	}

	// BAR cus_gl4 runs at modelGamma = 1.0 (SRGBtoLINEAR / LINEARtoSRGB are identity!)
	vec3 albedoColor = mix(texColor1.rgb, teamColor, texColor1.a);
	float lightIntensity = (unitKind != 0u) ? max(-0.2, sin(ubo.cameraRight.w * (2.0 / 30.0) + float(wreck.w & 0xFFFFu) * 0.1)) + 0.2 : 1.0;
	float emissiveness = clamp(texColor2.r * lightIntensity, 0.0, 1.0);
	float metalness    = clamp(texColor2.g, 0.0, 1.0);
	float roughness    = clamp(texColor2.b, 0.04, 1.0);

	// BAR cus_gl4 OPTION_PBROVERRIDE
	if (isFeature && featureKind < 2u) {
		emissiveness = 0.2;
		metalness = 0.1;
		roughness = 0.8;
	}
	// Burning trees char as their health runs out
	if (isTree && ubo.cameraRight.w >= 0.5) {
		float charAmount = 1.0 - healthFrac;
		albedoColor = mix(albedoColor, vec3(0.018, 0.015, 0.013), charAmount);
		roughness = mix(roughness, 0.9, charAmount);
		metalness = mix(metalness, 0.0, charAmount);
	}

	// With ray tracing the look of the materials is tuned to its lighting
	bool likeOpenGL = (flags & (VK_FLAG_RTX_SHADOWS | VK_FLAG_RTX_GI | VK_FLAG_RTX_PATHTRACING)) == 0u;
	bool isGhost = (instFlags & 8u) != 0u;
	bool engineShading = !ONLY_SOLID_UNITS && (instFlags & 128u) != 0u && (likeOpenGL || isGhost);
	if (engineShading)
		roughness = 0.04; // reflects a sharp environment

	// Tangent-space normal mapping (matching BAR cus_gl4!) + optional Neural Super-Detail normal sharpening
	vec3 N = baseN;
	if (hasTbn && normalTexSlot >= 4u) {
		vec3 nSample = texture(uBindlessTex[nonuniformEXT(normalTexSlot)], uv, mipBias + 0.5).xyz * 2.0 - 1.0;
		if (abs(nSample.z) < 0.001 && dot(nSample.xy, nSample.xy) > 0.01) {
			nSample.z = sqrt(max(1.0 - dot(nSample.xy, nSample.xy), 0.0));
		}
		if ((flags & VK_FLAG_NEURAL_SUPERDET) != 0u && dot(nSample, nSample) > 0.05) {
			vec2 nSz = vec2(textureSize(uBindlessTex[nonuniformEXT(normalTexSlot)], 0));
			vec2 nDdx = dFdx(uv) * renderScale;
			vec2 nDdy = dFdy(uv) * renderScale;
			float nFoot = max(length(nDdx * nSz), length(nDdy * nSz));
			if (nFoot < 2.1) {
				vec2 nInv = 1.0 / max(nSz, vec2(1.0));
				vec3 nL = textureGrad(uBindlessTex[nonuniformEXT(normalTexSlot)], uv - vec2(nInv.x, 0.0), nDdx, nDdy).xyz * 2.0 - 1.0;
				vec3 nR = textureGrad(uBindlessTex[nonuniformEXT(normalTexSlot)], uv + vec2(nInv.x, 0.0), nDdx, nDdy).xyz * 2.0 - 1.0;
				vec3 nU = textureGrad(uBindlessTex[nonuniformEXT(normalTexSlot)], uv - vec2(0.0, nInv.y), nDdx, nDdy).xyz * 2.0 - 1.0;
				vec3 nD = textureGrad(uBindlessTex[nonuniformEXT(normalTexSlot)], uv + vec2(0.0, nInv.y), nDdx, nDdy).xyz * 2.0 - 1.0;
				nSample = EvalNeuralNormalSuperDetail(nSample, nL, nR, nU, nD, nFoot, 0.90);
			}
		}
		if (healthMix > 0.05 && wreck.z >= 4u)
			nSample = mix(nSample, texture(uBindlessTex[nonuniformEXT(wreck.z)], uv, mipBias).xyz * 2.0 - 1.0, healthMix);
		if (unitKind == VK_UNIT_RAPTOR) {
			// Wounds fill the low parts of the skin with blood
			float skinHeight = texture(uBindlessTex[nonuniformEXT(normalTexSlot)], uv, mipBias).a;
			float bloodLevel = clamp(healthMix * 2.0 - 0.5, 0.0, 1.0);
			if (skinHeight < bloodLevel) {
				float bloodDepth = clamp((bloodLevel - skinHeight) * 8.0, 0.0, 1.0);
				nSample = mix(nSample, vec3(0.0, 0.0, 1.0), bloodDepth);
				metalness = 0.2;
				roughness = max(roughness * 0.2, 0.04);
				albedoColor = mix(vec3(0.4, 0.0, 0.01), vec3(0.12, 0.0, 0.0), bloodDepth);
			}
		}
		if (dot(nSample, nSample) > 0.05) {
			nSample.xy -= neuralMicroSlope * 0.42;
			N = normalize(tbn * normalize(nSample));
		}
	} else if (hasTbn && dot(neuralMicroSlope, neuralMicroSlope) > 1e-6) {
		N = normalize(tbn * normalize(vec3(-neuralMicroSlope * 0.48, 1.0)));
	}

	float roughness2 = roughness * roughness;
	float roughness4 = roughness2 * roughness2;

	vec3 L = normalize(ubo.sunDir.xyz);
	vec3 H = normalize(L + V);
	vec3 Rv = -reflect(V, N);

	float NdotLu = dot(N, L);
	float NdotL = clamp(NdotLu, 0.0, 1.0);
	float NdotH = clamp(dot(H, N), 0.0, 1.0);
	float NdotV = clamp(dot(N, V), 1e-4, 1.0);
	float VdotH = clamp(dot(V, H), 0.0, 1.0);

	float gShadow = 1.0;
	if ((flags & VK_FLAG_USE_SHADOWMAP) != 0u) {
		float slope = sqrt(1.0 - NdotL * NdotL) / max(NdotL, 1e-3);
		gShadow = SampleShadowMap(uShadowMap, ubo.shadowViewProj, inWorldPos, 0.3 + ShadowTexelSize(uShadowMap, ubo.shadowViewProj) * min(1.5 * slope, 7.5));
	}
	float nShadow = smoothstep(0.0, 0.35, NdotLu);
	float shadowMult = mix(1.0, min(nShadow, gShadow), ubo.sunAmbientMap.a);

	// Exact BAR cus_gl4.frag.glsl Cook-Torrance PBR lighting (gamma = 1.0, CustomTM, brightnessFactor = 1.5!)
	vec3 F0 = mix(vec3(0.04), albedoColor, metalness);
	float reflectance = max(F0.r, max(F0.g, F0.b));
	vec3 F90 = vec3(clamp(reflectance * 50.0, 0.0, 1.0));

	vec2 envBRDF = EnvBRDFApprox(NdotV, roughness);
	vec3 energyCompensation = clamp(1.0 + F0 * (1.0 / max(envBRDF.x, 1e-4) - 1.0), vec3(1.0), vec3(2.0));

	vec3 maxSun = mix(ubo.sunSpecularModel.rgb, ubo.sunDiffuseModel.rgb,
		step(dot(ubo.sunSpecularModel.rgb, LUMA), dot(ubo.sunDiffuseModel.rgb, LUMA)));

	vec3 dirContrib = vec3(0.0);
	vec3 specular = vec3(0.0);
	if (NdotL > 1e-4 || NdotV > 1e-4) {
		vec3 F = FresnelSchlick(F0, F90, VdotH);
		float Vis = likeOpenGL ? VisibilityOcclusionFast(NdotL, NdotV, roughness2) : VisibilityOcclusion(NdotL, NdotV, roughness4);
		float D = MicrofacetDistribution(NdotH, roughness4) * (likeOpenGL ? PI : 1.0); // cus_gl4 leaves out the division by pi
		vec3 specDir = (F * Vis * D) * maxSun * (NdotL * shadowMult) * energyCompensation;
		vec3 kD = (vec3(1.0) - F) * (1.0 - metalness);
		dirContrib = maxSun * (kD * albedoColor) * (NdotL * shadowMult) + specDir;
		specular = specDir;
	}

	// Filament specular dominant direction + real mirrored map $reflection skybox cubemap (exact cus_gl4 IBL!)
	Rv = mix(Rv, N, roughness4);
	vec3 reflCol;
	vec3 environment = vec3(0.0);
	if (likeOpenGL || engineShading) {
		environment = EnvReflection(normalize(Rv), roughness);
		reflCol = environment;
		reflCol *= (1.0 + 0.4 * smoothstep(0.55, 1.0, dot(LUMA, reflCol))) * (1.0 - roughness);
	} else {
		vec3 envSky = max(EvalSkyRadiance(Rv, ubo.sunDir.xyz, ubo.skyColor.rgb, ubo.sunColor.rgb, ubo.fogColor.rgb), ubo.sunAmbientModel.rgb * 0.55);
		vec3 envGround = max(ubo.sunAmbientMap.rgb, ubo.sunAmbientModel.rgb * 0.45);
		reflCol = mix(envGround, envSky, smoothstep(-0.35, 0.30, Rv.y));
		// Keep painted blue armor vivid & saturated while matching BAR cus_gl4 IBL strength
		reflCol = mix(reflCol, vec3(dot(LUMA, reflCol)) * 0.80, roughness * 0.45);
		reflCol *= (1.0 - roughness * 0.35) * 0.80;
	}

	float ao = inUvAoHeight.z;
	float specAO = clamp(pow(NdotV + ao, exp2(-16.0 * roughness2 - 1.0)) - 1.0 + ao, 0.0, 1.0);
	vec3 F_ibl = F0 + (max((likeOpenGL ? F90 : vec3(1.0)) - roughness, F0) - F0) * pow(1.0 - (likeOpenGL ? VdotH : NdotV), 5.0);
	vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metalness);
	vec3 iblDiffuse = ubo.sunAmbientModel.rgb * (likeOpenGL ? ao * 0.875 : ao); // 1 - BAR's envAmbient
	vec3 iblSpecular = reflCol * (F0 * envBRDF.x + F90 * envBRDF.y) * specAO * energyCompensation;

	vec3 outColor = (kD_ibl * iblDiffuse * albedoColor + iblSpecular) + dirContrib + emissiveness * albedoColor;

	// The info overlay dims features, but not units (USE_LOSMAP in cus_gl4)
	if (isFeature && ubo.infoTexParams.z > 0.5 && ubo.mapTexSlots1.z >= 4u) {
		float los = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots1.z)], inWorldPos.xz * ubo.infoTexParams.xy).r;
		float dimming = clamp(los * 2.0, 0.5, 1.0);
		outColor *= dimming;
		albedoColor *= dimming; // for path tracing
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
				outColor += lDiff * albedoColor * (1.0 - metalness * 0.65) + lSpec * mix(vec3(0.25), F0, metalness);
			}
		}
	}

	// BAR CustomTM + brightnessFactor (preserve highlight headroom above 0.85 when HDR output is active)
	vec3 hdrExtra = ((flags & VK_FLAG_HDR_OUTPUT) != 0u)
		? (max(outColor - vec3(0.85), vec3(0.0)) * 0.55)
		: vec3(0.0);
	vec3 finalColor = CustomTM(max(outColor, vec3(0.0))) + hdrExtra;
	if (engineShading) {
		float RdotL = max(dot(-reflect(V, N), L), 0.0);
		vec3 highlight = isGhost
			? ubo.sunSpecularModel.rgb * min(pow(NdotH, 2.5 * ubo.sunSpecularMap.a) + 0.3 * pow(NdotH, 6.0), 1.0)
			: ubo.sunSpecularModel.rgb * ubo.sunSpecularModel.rgb * min(pow(RdotL, ubo.sunSpecularMap.a) + 0.25 * pow(RdotL, 3.0), 1.0);
		finalColor = EngineShading(albedoColor, texColor2.rg, environment, highlight, NdotL, shadowMult);
	}

	if (ubo.fogColor.a > 0.5 && ((flags & (VK_FLAG_RTX_SHADOWS | VK_FLAG_RTX_GI | VK_FLAG_RTX_PATHTRACING)) == 0u)) {
		float dist = length(ubo.cameraPos.xyz - inWorldPos);
		float fogFactor = clamp((ubo.fogParams.y - dist) * ubo.fogParams.z, 0.0, 1.0);
		finalColor = mix(ubo.fogColor.rgb, finalColor, fogFactor);
	}

	if (!engineShading)
		finalColor *= isFeature ? 1.3 * nightFactor : (likeOpenGL ? 1.5 : 1.48);

	// Exact BAR cus_gl4.frag.glsl:1185-1287 Under-Construction Wireframe-to-Solid Build Animation!
	float buildAlpha = 1.0;
	float normalMetaW = clamp(metalness, 0.05, 1.0);
	float simFrame = ubo.cameraRight.w;
	if (buildProgress > -0.5) {
		// cus_gl4's under construction effect
		float height = clamp(inUvAoHeight.w, 0.0, 1.0);
		float sintimefast = 0.5 + 0.5 * sin(simFrame * 0.15);
		vec4 progressLevels = pow(vec4(clamp(buildProgress, 0.0, 1.0)), vec4(3.0, 1.5, 0.7, 0.35));
		progressLevels = mix(progressLevels, vec4(damageNoise.g + damageNoise.b * sin(simFrame * 0.042342)), 0.05 * smoothstep(0.0, 0.05, 1.0 - buildProgress));
		float levelFactor = dot(clamp(1.0 - 100.0 * abs(progressLevels - height), 0.0, 1.0), vec4(1.0));

		vec3 fragSize = max(fwidth(inWorldPos), vec3(1e-4));
		vec3 buildGrid = abs(fract(inWorldPos / 8.0 - 0.5) - 0.5) * (8.0 / fragSize);
		float line = 1.0 - min(min(buildGrid.x, buildGrid.y), buildGrid.z);
		line = clamp(line * smoothstep(-0.5, 1.0, 1.0 / dot(vec3(1.0), fragSize)), 0.0, 1.0);
		vec3 pulseTeamColor = teamColor * mix(1.0, 1.78, sintimefast);

		if (height > progressLevels.x) {
			float unemissive = 1.0 - smoothstep(progressLevels.x, progressLevels.y, height);
			finalColor -= emissiveness * albedoColor * (1.0 - unemissive);
			emissiveness *= unemissive;
			specular *= unemissive;
		}
		if (height > progressLevels.y)
			finalColor = mix(finalColor, pulseTeamColor, smoothstep(progressLevels.y, progressLevels.z, height));
		if (height > progressLevels.z)
			finalColor = pulseTeamColor * clamp(NdotL, 0.3, 1.0);
		if (height > progressLevels.w) {
			float heightProgress = smoothstep(progressLevels.w, 1.0, height);
			float flatlight = 0.3 + 0.7 * smoothstep(0.0, 1.0, clamp(dot(baseN, L) * 0.5 + 0.5, heightProgress * 0.2, 1.0));
			finalColor = pulseTeamColor * flatlight;
			buildAlpha = max(0.4, max(clamp(line, min(buildProgress, 1.0), 1.0), 1.0 - heightProgress));
		}
		finalColor = mix(finalColor, pulseTeamColor, line * smoothstep(0.0, 0.05, 1.0 - buildProgress)) + levelFactor;
		specular += levelFactor + pulseTeamColor * line * sintimefast * 2.0; // for the bloom
		if ((flags & VK_FLAG_RTX_PATHTRACING) != 0u) {
			// The roll-off of the tone mapping would fade what OpenGL clips
			finalColor = min(finalColor, vec3(1.0));
			normalMetaW = 2.0 + buildAlpha; // tells the path tracer to keep this colour
		}
	}

	// cus_gl4's per-object effects. Path tracing lights solid models anew, so it gets them as a glow in the G-buffer.
	vec3 glow = vec3(0.0);
	vec3 gAlbedo = albedoColor;
	if (nightFactor < 0.999) {
		if ((flags & VK_FLAG_RTX_PATHTRACING) == 0u || metalness >= 0.25) { // crystals
			gAlbedo *= nightFactor;
		} else {
			normalMetaW = isTree ? NIGHT_LEAF_METALNESS : NIGHT_FEATURE_METALNESS;
			emissiveness *= ((flags & VK_FLAG_LINEAR_LIGHT) != 0u) ? pow(nightFactor, 1.35) : nightFactor; // LinearEmission() squares it
		}
	} else if (isTree && (flags & VK_FLAG_LINEAR_LIGHT) != 0u) {
		normalMetaW = LEAF_METALNESS;
	}
	if (isTree && (flags & VK_FLAG_LINEAR_LIGHT) != 0u)
		gAlbedo = min(gAlbedo * 1.15, vec3(1.0)); // leaves shade each other more than in OpenGL
	float facing = clamp(1.0 - dot(baseN, V), 0.0, 1.0);
	float rim = facing * facing;
	if (effects.x > 0.25) {
		vec3 highlight = clamp(teamColor, 0.65, 1.0);
		if (effects.x > 1.5) // under the mouse
			glow += fract(inWorldPos.y * (1.0 / 30.0) + simFrame * 0.05) * 0.5 * highlight;
		if (effects.x == 1.0 || effects.x == 3.0) // selected
			glow += rim * highlight;
		if ((flags & VK_FLAG_RTX_PATHTRACING) != 0u)
			glow *= 0.4; // there it also brightens the albedo that gets lit
	}
	bool isLitLater = (flags & VK_FLAG_LINEAR_LIGHT) != 0u && inWorldPos.y > 0.0;
	if (isFeature && featureKind == 3u && (flags & VK_FLAG_RTX_PATHTRACING) != 0u && !isLitLater) {
		// The light that gfx_deferred_rendering_GL4.lua hangs above each crystal, but not with path tracing. It ignores the crystal's own colour.
		// vk_rtx_pathtrace_quality.comp adds it by itself, but not under water.
		vec4 lightColor = unpackUnorm4x8(wreck.x);
		vec3 lightPos = vec3(uintBitsToFloat(wreck.y), float(wreck.w) * 0.25 - 8192.0, uintBitsToFloat(wreck.z));
		vec3 toLight = lightPos - inWorldPos;
		float dist = max(length(toLight), 1e-3);
		vec3 lightDir = toLight / dist;
		float linear = clamp(1.0 - dist / ((lightColor.a * 255.0 + 0.2) * 43.2), 0.0, 1.0);
		float att = mix(pow(linear, 2.5), linear * linear * (3.0 - 2.0 * linear), 0.17);
		att = min(att * (1.0 + 0.22 * linear * linear), 1.0);
		float highlight = pow(max(dot(normalize(lightDir + V), N), 0.0), 67.0) * 1.9;
		// The constant stands for the lights of the crystals next to it
		glow += lightColor.rgb * (max(dot(N, lightDir), 0.0) * 0.85 + 0.15 + highlight) * att * 2.9;
	}
	finalColor += glow;
	if (effects.y > 1.5) { // self-destruct countdown
		vec3 red = vec3(1.0, 0.2, 0.12);
		float amount = (effects.y - 2.0) * min(0.3 + 0.45 * rim, 1.0);
		finalColor = mix(finalColor, red, amount);
		gAlbedo = mix(gAlbedo, red, amount);
		glow = mix(glow, red, amount);
	} else if (effects.y > 0.001) { // jammed
		float brightness = max(finalColor.r, max(finalColor.g, finalColor.b));
		vec3 jammedColor = mix(vec3(1.0, 0.25, 0.18), vec3(0.45, 0.02, 0.0), smoothstep(0.35, 0.7, brightness));
		float amount = effects.y * min(0.08 + 0.22 * rim, 1.0);
		amount = 1.0 - (1.0 - amount) * (1.0 - effects.y * 0.3 * rim * rim * rim);
		finalColor = mix(finalColor, jammedColor, amount);
		gAlbedo = mix(gAlbedo, jammedColor, amount);
		glow = mix(glow, jammedColor, amount);
	}
	if (effects.z > 0.0) { // cloaked
		float wave = damageNoise.g * 0.5 + 0.5;
		float sweep = simFrame * 0.005;
		vec2 lines = clamp(1.0 - 20.0 * abs(wave - fract(vec2(sweep, sweep + 0.5))), 0.0, 1.0);
		finalColor += effects.z * (lines.x + lines.y) * 0.85;
		specular += min(effects.z * (lines.x + lines.y) * 0.75, 1.0);
		finalColor = min(mix(finalColor, teamColor * 3.0, rim * effects.z), vec3(1.0)); // the clipping whitens it
		buildAlpha *= 1.0 - 0.49 * effects.z;
		normalMetaW = 2.0 + buildAlpha;
	}

	if (isGhost) {
		// Ghost models render directly into post-tonemap display target (no extra gamma pow)
		vec3 x = max(finalColor, vec3(0.0)) * (((flags & VK_FLAG_HDR_OUTPUT) != 0u) ? 1.15 : 1.0);
		float peak = max(x.r, max(x.g, x.b));
		if (peak > 0.96) {
			float excess = peak - 0.96;
			float targetPeak = 0.96 + 0.04 * (excess / (excess + 0.55));
			finalColor = clamp(x * (targetPeak / peak), vec3(0.0), vec3(1.0));
		} else {
			finalColor = x;
		}
	}

	outHdr = vec4(finalColor, buildAlpha);
	if (SCENE_IS_LINEAR && !isGhost && (flags & VK_FLAG_LINEAR_LIGHT) != 0u)
		outHdr.rgb = ToLinear(finalColor);
	if ((flags & VK_FLAG_WIDGET_GBUFFER) == 0u && dot(glow, LUMA) > 0.004) {
		vec3 emitted = gAlbedo * emissiveness + glow;
		gAlbedo = min(max(gAlbedo, emitted), vec3(1.0));
		emissiveness = clamp(dot(emitted, LUMA) / max(dot(gAlbedo, LUMA), 1e-3), 0.0, 1.0);
	}
	outAlbedoRough = vec4(gAlbedo, clamp(roughness, 0.12, 0.96));
	// Encode exact texColor2.r emissiveness in normal length (all GNormal readers normalize(xyz))
	outNormalMetal = vec4(N * (1.0 + emissiveness * 4.0), normalMetaW);
	if ((flags & VK_FLAG_WIDGET_GBUFFER) != 0u) {
		// For vk_widget_gbuffer.frag: the emission buffer of cus_gl4, and in the free channels unitID + 1 as two bytes
		uint outlineID = (wreck.w & 0xFFFFu) + 1u;
		outAlbedoRough.rgb = (isTree || engineShading) ? vec3(0.0) : clamp(albedoColor * emissiveness * 2.0 + CustomTM(specular) * 0.3, 0.0, 1.0);
		outAlbedoRough.a = float(outlineID & 255u) / 255.0;
		outNormalMetal = vec4(N, engineShading ? 1.4 : isFeature ? 1.2 : 0.05 + 0.95 * float(outlineID >> 8u) / 255.0);
	}
#ifdef MOTION_VECTORS
	outMotion = ComputeMotionVector(ubo.unjitteredViewProj * vec4(inWorldPos, 1.0), ubo.prevViewProj * vec4(inPrevWorldPos, 1.0));
#endif
}
