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

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 4) uniform sampler2D uShadowMap;
layout(std430, set = 1, binding = 12) readonly buffer DynLightBuf { DynamicLight dynamicLights[]; };
#include "vk_ntc_eval.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inTeamColor;
layout(location = 4) in flat uvec4 inTexAndFlags; // x=tex1, y=tex2, z=normalTex, w=ntcMatId
layout(location = 5) in vec4 inCurrClip;
layout(location = 6) in vec4 inPrevClip;
layout(location = 7) in vec3 inWorldSTangent;
layout(location = 8) in vec3 inWorldTTangent;
layout(location = 9) in vec2 inBuildData; // x = buildProgress (-1=built, 0..1=building), y = normHeight [0..1]

layout(location = 0) out vec4 outHdr;
layout(location = 1) out vec4 outAlbedoRough;
layout(location = 2) out vec4 outNormalMetal;
layout(location = 3) out vec2 outMotion;

const float PI = 3.14159265359;
const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);

float SampleShadowMapPCF(vec3 wp, float NdotL) {
	vec4 sc = ubo.shadowViewProj * vec4(wp, 1.0);
	vec3 proj = sc.xyz / max(sc.w, 1e-6);
	vec2 uv = proj.xy * 0.5 + 0.5;
	if (uv.x <= 0.001 || uv.x >= 0.999 || uv.y <= 0.001 || uv.y >= 0.999 || proj.z <= 0.0 || proj.z >= 1.0)
		return 1.0;

	float bias = max(0.00026, 0.00078 * (1.0 - NdotL));
	vec2 texelSize = 1.0 / vec2(textureSize(uShadowMap, 0));
	float ang = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
	float sA = sin(ang), cA = cos(ang);
	mat2 rot = mat2(cA, -sA, sA, cA);

	const vec2 poisson4[4] = vec2[4](
		vec2(-0.62, -0.45), vec2( 0.58, -0.52),
		vec2(-0.48,  0.64), vec2( 0.65,  0.42)
	);
	float sum = 0.0;
	for (int i = 0; i < 4; ++i) {
		vec2 off = (rot * poisson4[i]) * (texelSize * 1.35);
		sum += (proj.z - bias <= texture(uShadowMap, uv + off).r) ? 1.0 : 0.0;
	}
	return sum * 0.25;
}

// Exact BAR cus_gl4.frag.glsl GGX NDF, Smith-GGX Visibility, Fresnel & CustomTM
float MicrofacetDistribution(float NdotH, float roughness4) {
	float f = (NdotH * roughness4 - NdotH) * NdotH + 1.0;
	return roughness4 / max(PI * f * f, 1e-5);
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

// BAR defaultMaterialTemplate.lua CustomTM: pbrParams = (4.75, 0.75, 3.5, 0.85, 1.0)
vec3 CustomTM(vec3 x) {
	return (x * (4.75 * x + 0.75)) / (x * (3.5 * x + 0.85) + 1.0);
}

void main() {
	if (ubo.waterClipPlane.y > 0.5 && dot(vec4(inWorldPos, 1.0), ubo.waterClipPlane) < 0.0)
		discard;

	uint flags = ubo.featureFlags.x;
	bool isFeature  = (inTexAndFlags.w & 0x80000000u) != 0u;
	bool isCloaked  = (inTexAndFlags.w & 0x40000000u) != 0u;
	float healthFrac = float((inTexAndFlags.w >> 16u) & 0xFFu) / 255.0;
	uint ntcMatId   = inTexAndFlags.w & 0xFFFFu;

	// Trust authored vertex normal directly (exact BAR cus_gl4.frag.glsl:791; S3O/Assimp models have CW pieces!)
	vec3 baseN = normalize(inWorldNormal);
	vec3 V = normalize(ubo.cameraPos.xyz - inWorldPos);
	vec2 uv = inUV;

	// Exact BAR cus_gl4.frag.glsl:794 orthonormal TBN (cross(worldNormal, worldTangent) avoids mirrored UV bugs!)
	bool hasTbn = false;
	mat3 tbn = mat3(1.0);
	if (dot(inWorldSTangent, inWorldSTangent) > 1e-4) {
		vec3 T = normalize(inWorldSTangent - baseN * dot(inWorldSTangent, baseN));
		if (dot(T, T) > 0.5) {
			vec3 B = normalize(cross(baseN, T));
			tbn = mat3(T, B, baseN);
			hasTbn = true;
		}
	}

	// Display-resolution MIP bias for DLSS/TSR super-resolution (clamp >= -0.25 for alpha-cutout features)
	float renderScale = clamp(ubo.renderParams.x / max(ubo.renderParams.z, 1.0), 0.25, 1.0);
	float mipBias = ((flags & VK_FLAG_DLSS_ACTIVE) != 0u)
		? (log2(renderScale) - ((renderScale < 0.99) ? 0.45 : 0.15))
		: 0.0;
	if (isFeature)
		mipBias = max(mipBias, -0.25);

	vec4 texColor1;
	vec2 neuralMicroSlope = vec2(0.0);
	if (ntcMatId != 0u) {
		texColor1 = EvalNeuralTexture(ntcMatId - 1u, uv);
	} else {
		texColor1 = texture(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], uv, mipBias);
		if ((flags & VK_FLAG_NEURAL_SUPERDET) != 0u) {
			vec2 texSz = vec2(textureSize(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], 0));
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
				vec3 cNW = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], baseUV + vec2(-invTex.x, -invTex.y), gDx, gDy).rgb;
				vec3 cN  = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], baseUV + vec2( 0.0,      -invTex.y), gDx, gDy).rgb;
				vec3 cNE = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], baseUV + vec2( invTex.x, -invTex.y), gDx, gDy).rgb;
				vec3 cW  = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], baseUV + vec2(-invTex.x,  0.0     ), gDx, gDy).rgb;
				vec3 cC  = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], baseUV,                               gDx, gDy).rgb;
				vec3 cE  = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], baseUV + vec2( invTex.x,  0.0     ), gDx, gDy).rgb;
				vec3 cSW = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], baseUV + vec2(-invTex.x,  invTex.y), gDx, gDy).rgb;
				vec3 cS  = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], baseUV + vec2( 0.0,       invTex.y), gDx, gDy).rgb;
				vec3 cSE = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.x)], baseUV + vec2( invTex.x,  invTex.y), gDx, gDy).rgb;
				float armorMask = 1.0 - texColor1.a * 0.45;
				texColor1.rgb = EvalNeuralSuperDetail3x3(cNW, cN, cNE, cW, cC, cE, cSW, cS, cSE, texColor1.rgb, subFrac, footprint, 0.85 * armorMask, neuralMicroSlope);
			}
		}
	}
	vec4 texColor2 = texture(uBindlessTex[nonuniformEXT(inTexAndFlags.y)], uv, mipBias);

	// S3O alpha test with mip-level coverage compensation and smooth distance-fade dither for features/trees
	if (isFeature) {
		float featAlpha = inBuildData.y;
		if (featAlpha < 0.999) {
			float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
			if (ign > featAlpha)
				discard;
		}
		vec2 t2Sz = vec2(textureSize(uBindlessTex[nonuniformEXT(inTexAndFlags.y)], 0));
		float t2Foot = max(length(dFdx(uv) * t2Sz), length(dFdy(uv) * t2Sz));
		float mipLvl = max(log2(max(t2Foot, 1.0)) + mipBias, 0.0);
		if (texColor2.a * (1.0 + 0.35 * clamp(mipLvl, 0.0, 3.0)) < 0.45)
			discard;
	} else if (texColor2.a < 0.5) {
		discard;
	}

	// BAR cus_gl4 runs at modelGamma = 1.0 (SRGBtoLINEAR / LINEARtoSRGB are identity!)
	vec3 albedoColor = mix(texColor1.rgb, inTeamColor.rgb, texColor1.a);
	float emissiveness = clamp(texColor2.r, 0.0, 1.0);
	float metalness    = clamp(texColor2.g, 0.0, 1.0);
	float roughness    = clamp(texColor2.b, 0.04, 1.0);

	// BAR cus_gl4 OPTION_PBROVERRIDE for features/trees (prevents dark rocks and frosted mirror trees)
	if (isFeature) {
		if (inTexAndFlags.z < 4u) {
			emissiveness = max(emissiveness, 0.2);
			metalness = 0.1;
			roughness = 0.8;
		} else {
			metalness = min(metalness, 0.12);
			roughness = max(roughness, 0.78);
		}
	}

	// Battle-damage scorch/charring only on completed units (under-construction HP climbs 1% -> 100%)
	float buildProgress = inBuildData.x;
	if (!isFeature && buildProgress < -0.5 && healthFrac < 0.72) {
		float dmg = clamp((0.72 - healthFrac) / 0.72, 0.0, 1.0);
		float scorchNoise = ValueNoise2D(inUV * 18.0 + inWorldPos.xz * 0.08);
		float scorchMask = smoothstep(0.68 - dmg * 0.52, 0.92 - dmg * 0.35, scorchNoise) * dmg;
		albedoColor = mix(albedoColor, albedoColor * vec3(0.28, 0.22, 0.18), scorchMask * 0.75);
		roughness = mix(roughness, 0.92, scorchMask * 0.70);
		metalness *= (1.0 - scorchMask * 0.65);
	}

	// Tangent-space normal mapping (matching BAR cus_gl4!) + optional Neural Super-Detail normal sharpening
	vec3 N = baseN;
	if (hasTbn && inTexAndFlags.z >= 4u) {
		vec3 nSample = texture(uBindlessTex[nonuniformEXT(inTexAndFlags.z)], uv, mipBias).xyz * 2.0 - 1.0;
		if (abs(nSample.z) < 0.001 && dot(nSample.xy, nSample.xy) > 0.01) {
			nSample.z = sqrt(max(1.0 - dot(nSample.xy, nSample.xy), 0.0));
		}
		if ((flags & VK_FLAG_NEURAL_SUPERDET) != 0u && dot(nSample, nSample) > 0.05) {
			vec2 nSz = vec2(textureSize(uBindlessTex[nonuniformEXT(inTexAndFlags.z)], 0));
			vec2 nDdx = dFdx(uv) * renderScale;
			vec2 nDdy = dFdy(uv) * renderScale;
			float nFoot = max(length(nDdx * nSz), length(nDdy * nSz));
			if (nFoot < 2.1) {
				vec2 nInv = 1.0 / max(nSz, vec2(1.0));
				vec3 nL = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.z)], uv - vec2(nInv.x, 0.0), nDdx, nDdy).xyz * 2.0 - 1.0;
				vec3 nR = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.z)], uv + vec2(nInv.x, 0.0), nDdx, nDdy).xyz * 2.0 - 1.0;
				vec3 nU = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.z)], uv - vec2(0.0, nInv.y), nDdx, nDdy).xyz * 2.0 - 1.0;
				vec3 nD = textureGrad(uBindlessTex[nonuniformEXT(inTexAndFlags.z)], uv + vec2(0.0, nInv.y), nDdx, nDdy).xyz * 2.0 - 1.0;
				nSample = EvalNeuralNormalSuperDetail(nSample, nL, nR, nU, nD, nFoot, 0.90);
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

	// Exact BAR cus_gl4 shadowing with normal-offset bias to eliminate flat factory pad & mex self-shadowing!
	float gShadow = 1.0;
	if ((flags & VK_FLAG_USE_SHADOWMAP) != 0u) {
		gShadow = SampleShadowMapPCF(inWorldPos + baseN * 2.4 + L * 1.0, NdotL);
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
	if (NdotL > 1e-4 || NdotV > 1e-4) {
		vec3 F = FresnelSchlick(F0, F90, VdotH);
		float Vis = VisibilityOcclusion(NdotL, NdotV, roughness4);
		float D = MicrofacetDistribution(NdotH, roughness4);
		vec3 specDir = (F * Vis * D) * maxSun * (NdotL * shadowMult) * energyCompensation;
		vec3 kD = (vec3(1.0) - F) * (1.0 - metalness);
		dirContrib = maxSun * (kD * albedoColor) * (NdotL * shadowMult) + specDir;
	}

	// Filament specular dominant direction + real mirrored map $reflection skybox cubemap (exact cus_gl4 IBL!)
	Rv = mix(Rv, N, roughness4);
	uint envSlot = uint(ubo.infoTexParams.w + 0.5);
	vec3 reflCol;
	if (envSlot >= 4u) {
		float envLod = roughness * 5.0; // matches cus_gl4 (maxLodLevel - 4.0) * roughness
		float envScale = clamp(max(dot(ubo.skyColor.rgb, LUMA), dot(ubo.sunAmbientMap.rgb, LUMA)) * 2.6, 0.08, 1.0);
		reflCol = textureLod(uBindlessTex[nonuniformEXT(envSlot)], DirToEquirectUV(Rv), envLod).rgb * envScale;
	} else {
		vec3 envSky = max(EvalSkyRadiance(Rv, ubo.sunDir.xyz, ubo.skyColor.rgb, ubo.sunColor.rgb, ubo.fogColor.rgb), ubo.sunAmbientModel.rgb * 0.55);
		vec3 envGround = max(ubo.sunAmbientMap.rgb, ubo.sunAmbientModel.rgb * 0.45);
		reflCol = mix(envGround, envSky, smoothstep(-0.35, 0.30, Rv.y));
	}
	// Keep painted blue armor vivid & saturated while matching BAR cus_gl4 IBL strength
	reflCol = mix(reflCol, vec3(dot(LUMA, reflCol)) * 0.80, roughness * 0.45);
	reflCol *= (1.0 - roughness * 0.35);

	float specAO = clamp(pow(NdotV + 1.0, exp2(-16.0 * roughness2 - 1.0)), 0.0, 1.0);
	vec3 F_ibl = F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(1.0 - NdotV, 5.0);
	vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metalness);
	vec3 iblDiffuse = ubo.sunAmbientModel.rgb;
	vec3 iblSpecular = reflCol * (F0 * envBRDF.x + F90 * envBRDF.y) * specAO * energyCompensation;
	iblSpecular *= (isFeature ? 0.15 : 0.80);

	vec3 outColor = (kD_ibl * iblDiffuse * albedoColor + iblSpecular) + dirContrib + emissiveness * albedoColor;

	// Standard Vulkan dynamic lights (Commander spotlight & volumetric beam cone) when PT+RecoilLights is inactive
	vec3 spotVolBeam = vec3(0.0);
	if ((flags & VK_FLAG_RTX_PATHTRACING) == 0u || (flags & VK_FLAG_RECOILLIGHTS) == 0u) {
		uint nLights = min(uint(ubo.nanoParams4.w + 0.5), 64u);
		if (nLights > 0u) {
			uint nSpots = min((ubo.waterTexSlots2.z >> 24u) & 0xFFu, nLights);
			bool doVolSpot = ((flags & VK_FLAG_RTX_PATHTRACING) == 0u) && (nSpots > 0u);
			vec3 dynAccum = vec3(0.0);
			float camDist = 0.0;
			vec3 rayDir = vec3(0.0);
			if (doVolSpot) {
				vec3 camToP = inWorldPos - ubo.cameraPos.xyz;
				camDist = length(camToP);
				rayDir = camToP / max(camDist, 1e-4);
			}
			for (uint li = 0u; li < nLights; ++li) {
				vec4 pr = dynamicLights[li].posRadius;
				vec4 ds = dynamicLights[li].dirSpot;
				bool inRange = (ds.w < -1e-4);
				if (!inRange) {
					vec3 toL = pr.xyz - inWorldPos;
					inRange = (dot(toL, toL) < pr.w * pr.w);
				}
				if (inRange) {
					vec3 lDiff, lSpec;
					EvalDynamicLightAnalytic(dynamicLights[li], inWorldPos, N, V, roughness, lDiff, lSpec);
					dynAccum += lDiff * albedoColor * (1.0 - metalness * 0.65) + lSpec * mix(vec3(0.25), F0, metalness);
				}
				if (doVolSpot && li < nSpots && ds.w > 1e-4) {
					spotVolBeam += EvalSpotConeVolumetric(dynamicLights[li], ubo.cameraPos.xyz, rayDir, camDist);
				}
			}
			outColor += dynAccum;
		}
	}

	// BAR CustomTM + brightnessFactor (preserve highlight headroom above 0.85 when HDR output is active)
	vec3 hdrExtra = ((flags & VK_FLAG_HDR_OUTPUT) != 0u)
		? (max(outColor - vec3(0.85), vec3(0.0)) * 0.55)
		: vec3(0.0);
	vec3 finalColor = CustomTM(max(outColor, vec3(0.0))) + hdrExtra + spotVolBeam;

	// Underwater absorption & animated caustics on submerged ships, submarines & wrecks (matching BumpWater / CUS GL4!)
	if (inWorldPos.y < 0.0 && ubo.skyColor.a > 0.5) {
		float subDepth = min(1023.0, -inWorldPos.y);
		float waterTintAlpha = clamp(subDepth * 0.045, 0.0, 0.85);
		vec3 waterTint = max(ubo.waterMinColor.rgb, ubo.waterBaseColor.rgb - ubo.waterAbsorbColor.rgb * subDepth);
		finalColor = mix(finalColor, finalColor * (waterTint * 1.45) + waterTint * 0.12, waterTintAlpha);
		uint causticSlot = ubo.waterTexSlots2.x;
		if (causticSlot >= 4u && ubo.waterMisc.x > 0.001) {
			float upMask = clamp(N.y, 0.0, 1.0);
			float depthFade = exp(-subDepth * 0.018);
			vec2 cUV = inWorldPos.xz * (ubo.waterShore.w * 0.012) + vec2(ubo.waterLighting.w * 3.5, -ubo.waterLighting.w * 2.2);
			vec3 caust = texture(uBindlessTex[nonuniformEXT(causticSlot)], cUV).rgb;
			finalColor += caust * (ubo.waterMisc.x * 0.42 * upMask * depthFade * shadowMult);
		}
	}

	if (ubo.fogColor.a > 0.5 && ((flags & (VK_FLAG_RTX_SHADOWS | VK_FLAG_RTX_GI | VK_FLAG_RTX_PATHTRACING)) == 0u)) {
		float dist = length(ubo.cameraPos.xyz - inWorldPos);
		float fogFactor = clamp((ubo.fogParams.y - dist) * ubo.fogParams.z, 0.0, 1.0);
		finalColor = mix(ubo.fogColor.rgb, finalColor, fogFactor);
	}

	finalColor *= (isFeature ? ((inTexAndFlags.z < 4u) ? 1.5 : 1.3) : 1.48);

	// Cloaked unit Fresnel rim shimmer
	if (isCloaked) {
		float rim = pow(clamp(1.0 - NdotV, 0.0, 1.0), 2.2);
		vec3 cloakTint = mix(inTeamColor.rgb, vec3(0.45, 0.85, 1.0), 0.55);
		finalColor = mix(finalColor * 0.65, cloakTint * 1.35, 0.28 + rim * 0.65);
	}

	// Exact BAR cus_gl4.frag.glsl:1185-1287 Under-Construction Wireframe-to-Solid Build Animation!
	float buildAlpha = 1.0;
	float normalMetaW = clamp(metalness, 0.05, 1.0);
	if (buildProgress > -0.5) {
		float height = clamp(inBuildData.y, 0.0, 1.0);
		float simFrame = ubo.cameraRight.w;
		float sintimefast = 0.5 + 0.5 * sin(simFrame * 0.15);

		// 4 power-curve progress waves rising from bottom (0) to top (1) with subtle organic noise ripple
		vec4 progressLevels = pow(vec4(clamp(buildProgress, 0.0, 1.0)), vec4(3.0, 1.5, 0.7, 0.35));
		float n1 = ValueNoise2D(inWorldPos.xz * 0.12 + vec2(inWorldPos.y * 0.09, simFrame * 0.012)) * 2.0 - 1.0;
		float n2 = ValueNoise2D(inWorldPos.xy * 0.18 - vec2(inWorldPos.z * 0.11, simFrame * 0.02)) * 2.0 - 1.0;
		float ripple = n1 * 0.65 + n2 * 0.35 * sin(simFrame * 0.042342);
		progressLevels = mix(progressLevels, vec4(ripple), 0.05 * smoothstep(0.0, 0.05, 1.0 - buildProgress));

		vec4 levelLines = clamp(1.0 - 100.0 * abs(progressLevels - vec4(height)), 0.0, 1.0);
		float levelFactor = dot(levelLines, vec4(1.0));

		// Crisp anti-aliased 8-elmo 3D world-space wireframe grid (exact cus_gl4.frag.glsl:1223)
		vec3 fragSize = max(fwidth(inWorldPos), vec3(1e-4));
		float fragSizeFactor = 1.0 / dot(vec3(1.0), fragSize);
		vec3 buildGrid = abs(fract(inWorldPos / 8.0 - 0.5) - 0.5) * (8.0 / fragSize);
		float line = 1.0 - min(min(buildGrid.x, buildGrid.y), buildGrid.z);
		line = clamp(line * smoothstep(-0.5, 1.0, fragSizeFactor), 0.0, 1.0);

		float tcLuma = dot(inTeamColor.rgb, LUMA);
		vec3 holoBase = mix(inTeamColor.rgb, max(inTeamColor.rgb, vec3(0.28, 0.58, 1.0)), clamp(0.62 - tcLuma * 1.4, 0.0, 0.58));
		holoBase = max(holoBase, vec3(0.24, 0.42, 0.52)) + vec3(0.14, 0.18, 0.20);
		vec3 pulseTeamColor = mix(holoBase * 1.08, holoBase * 1.75 + vec3(0.16, 0.24, 0.28), sintimefast);

		// Fade wireframe grid out smoothly over the last 5% of construction
		float last5percent = smoothstep(0.0, 0.05, 1.0 - buildProgress);
		// Bound lower-band opacity so flat-padded factories (e.g. armlab) stay see-through early and steadily solidify
		float bpClamped = clamp(buildProgress, 0.0, 1.0);
		float baseSolid = mix(0.26, 1.0, (bpClamped > 0.0) ? pow(bpClamped, 0.75) : 0.0);
		buildAlpha = baseSolid;

		// Stage 1: fade emissive above progressLevels.x
		if (height > progressLevels.x) {
			float unemissive = 1.0 - smoothstep(progressLevels.x, progressLevels.y, height);
			finalColor = max(finalColor - emissiveness * albedoColor * (1.0 - unemissive), vec3(0.0));
		}
		// Stage 2: transition solid shaded surface into glowing team color above progressLevels.y
		if (height > progressLevels.y) {
			float bandT = smoothstep(progressLevels.y, progressLevels.z, height);
			finalColor = mix(finalColor, pulseTeamColor, bandT);
			buildAlpha = mix(baseSolid, max(0.55 * baseSolid, buildProgress), bandT);
		}
		// Stage 3: shaded pulsing team color above progressLevels.z
		if (height > progressLevels.z) {
			finalColor = pulseTeamColor * clamp(NdotL, 0.68, 1.0);
			buildAlpha = clamp(mix(0.32, 0.92, bpClamped), 0.32, 0.92);
		}
		// Stage 4: translucent wireframe hologram shell above progressLevels.w (0% transparent -> 100% solid)
		if (height > progressLevels.w) {
			float heightProgress = smoothstep(progressLevels.w, 1.0, height);
			float flatlight = 0.68 + 0.32 * smoothstep(0.0, 1.0, clamp(dot(baseN, L) * 0.5 + 0.5, heightProgress * 0.2, 1.0));
			finalColor = pulseTeamColor * flatlight;
			N = baseN;
			float shellAlpha = mix(0.16, 0.78, buildProgress) * mix(1.0, 0.65, heightProgress);
			buildAlpha = clamp(max(shellAlpha, line * 0.85 * last5percent), 0.14, 1.0);
		}

		// Keep low-profile factory pads/ramps visibly glowing throughout construction until 96%
		float underBuildWash = (1.0 - smoothstep(0.35, 0.96, buildProgress)) * 0.48;
		finalColor = mix(finalColor, pulseTeamColor * (0.72 + 0.28 * NdotL), underBuildWash);

		// Crisp glowing wireframe grid across the whole unit, fading smoothly over the last 5%
		finalColor = mix(finalColor, pulseTeamColor * 1.15, line * last5percent);
		finalColor += pulseTeamColor * line * (0.65 + 1.15 * sintimefast) * last5percent;

		// Bright glowing horizontal scanlines at each rising progress wave (also boost alpha so bands read sharply)
		finalColor += vec3(levelFactor * 1.45);
		buildAlpha = max(buildAlpha, clamp(levelFactor * 0.95, 0.0, 0.95));

		// Cyan-white highlight spillover survives hue-preserving ToneMapBAR / ToneMapBAR_HDR instead of collapsing back to dark navy
		vec3 ex = max(finalColor - vec3(0.95), vec3(0.0));
		float exS = ex.r + ex.g + ex.b;
		finalColor += vec3(exS * 0.24, exS * 0.30, exS * 0.18);

		// Tag GNormal.w > 1.5 so RTX Path Tracing & GI preserve the exact glowing wireframe/hologram build animation!
		normalMetaW = 2.0 + buildAlpha;
	}

	if ((inTexAndFlags.w & (1u << 29u)) != 0u) {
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
	outAlbedoRough = vec4(albedoColor, clamp(roughness, 0.12, 0.96));
	// Encode exact texColor2.r emissiveness in normal length (all GNormal readers normalize(xyz))
	outNormalMetal = vec4(N * (1.0 + emissiveness * 4.0), normalMetaW);
	outMotion = ComputeMotionVector(inCurrClip, inPrevClip);
}
