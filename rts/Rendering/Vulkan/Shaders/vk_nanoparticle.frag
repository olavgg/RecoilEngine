#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(constant_id = 0) const uint WATER_SIDE = 0u; // 1 = only what is below the water, 2 = only what is above it

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

layout(location = 0) in vec4 inColor;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inWorldPos;
layout(location = 3) in vec3 inLocalPos;
layout(location = 4) in vec3 inNoiseSeed;
layout(location = 5) in vec2 inGlowUV;
layout(location = 6) in float inIsGlow;
layout(location = 7) in float inSeed;
layout(location = 8) in float inFade;

layout(location = 0) out vec4 outHdr;

const vec3 LUMA_WEIGHTS = vec3(0.2126, 0.7152, 0.0722);
const float GLOW_TARGET_LUMA = 0.55;
const float GLOW_MAX_BOOST = 5.0;

float Hash13(vec3 value) {
	value = fract(value * 0.1031);
	value += dot(value, value.zyx + 31.32);
	return fract((value.x + value.y) * value.z);
}

float ValueNoise3(vec3 value) {
	vec3 cell = floor(value);
	vec3 f = fract(value);
	f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

	float n000 = Hash13(cell + vec3(0, 0, 0));
	float n100 = Hash13(cell + vec3(1, 0, 0));
	float n010 = Hash13(cell + vec3(0, 1, 0));
	float n110 = Hash13(cell + vec3(1, 1, 0));
	float n001 = Hash13(cell + vec3(0, 0, 1));
	float n101 = Hash13(cell + vec3(1, 0, 1));
	float n011 = Hash13(cell + vec3(0, 1, 1));
	float n111 = Hash13(cell + vec3(1, 1, 1));
	vec4 xMix = mix(vec4(n000, n010, n001, n011), vec4(n100, n110, n101, n111), f.x);
	vec2 yMix = mix(xMix.xz, xMix.yw, f.y);
	return mix(yMix.x, yMix.y, f.z);
}

void main() {
	if ((WATER_SIDE == 1u && inWorldPos.y > 0.0) || (WATER_SIDE == 2u && inWorldPos.y <= 0.0))
		discard;

	float hueJitter = ubo.nanoParams2.y;
	vec3 tint = vec3(1.0) + hueJitter * vec3(
		sin(inSeed),
		sin(inSeed + 2.094),
		sin(inSeed + 4.188)
	);

	if (inIsGlow > 0.5) {
		float radialDist = length(inGlowUV);
		if (radialDist >= 0.9999)
			discard;

		float glow = pow(clamp(1.0 - radialDist, 1e-5, 1.0), clamp(ubo.nanoParams1.z, 0.1, 16.0)) * ubo.nanoParams1.y;
		vec3 glowTint = inColor.rgb / max(max(inColor.r, max(inColor.g, inColor.b)), 0.001);
		float glowLuma = dot(glowTint, LUMA_WEIGHTS);
		float glowBoost = min(GLOW_TARGET_LUMA / max(glowLuma, 0.001), GLOW_MAX_BOOST);

		vec4 glowOut = vec4(glowTint * tint * (glow * glowBoost), inColor.a * glow) * inFade;
		if (any(isnan(glowOut)) || any(isinf(glowOut)))
			discard;
		outHdr = clamp(glowOut, vec4(0.0), vec4(64.0));
		return;
	}

	vec3 normal = normalize(inNormal);
	vec3 lightDir = normalize(vec3(0.4, 1.0, 0.25));
	float dirShade = 0.85 + 0.15 * max(dot(normal, lightDir), 0.0);

	vec3 viewDir = normalize(ubo.cameraPos.xyz - inWorldPos);
	float ndv = dot(normal, viewDir);
	float shade3D = (ndv >= 0.0) ? (0.80 + 0.45 * (1.0 - ndv)) : (0.30 + 0.30 * (-ndv));
	float alpha3D = (ndv >= 0.0) ? 1.0 : 0.55;

	float showInside = ubo.nanoParams2.w;
	float shade = mix(dirShade, dirShade * shade3D, showInside);
	float alphaMul = mix(1.0, alpha3D, showInside);

	float noiseTime = ubo.cameraRight.w * ubo.nanoParams4.z;
	vec3 noisePos = inLocalPos * ubo.nanoParams3.y + inNoiseSeed + vec3(noiseTime, noiseTime * 0.7, noiseTime * 1.3);
	float noiseVal = ValueNoise3(noisePos);
	shade *= 1.0 + ubo.nanoParams3.x * (noiseVal * 2.0 - 1.0);

	vec3 baseCol = inColor.rgb * tint * shade * ubo.nanoParams2.z;
	float hotspot = smoothstep(ubo.nanoParams3.w, 1.0, noiseVal) * ubo.nanoParams3.z;
	baseCol = mix(baseCol, vec3(1.0) * max(shade, 0.6), hotspot);

	vec4 solidOut = vec4(baseCol, inColor.a * alphaMul) * inFade;
	if (any(isnan(solidOut)) || any(isinf(solidOut)))
		discard;
	solidOut.rgb /= ParticleLayerPeak(ubo.hdrParams);
	outHdr = clamp(solidOut, vec4(0.0), vec4(64.0));
}
