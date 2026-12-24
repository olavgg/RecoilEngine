#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 4) uniform sampler2D uShadowMap;

layout(constant_id = 0) const bool ALBEDO_ONLY = false; // for path tracing, which lights them with the ground

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec2 vUV;
layout(location = 2) in vec4 vTintAlpha;
layout(location = 3) in vec4 vGlowParams;
layout(location = 4) flat in uint vAtlasSlot;

layout(location = 0) out vec4 outHdr;

void main() {
	vec4 tex = texture(uBindlessTex[nonuniformEXT(vAtlasSlot)], vUV);
	float alpha = tex.a * vTintAlpha.a;
	bool isOnMap = all(equal(vWorldPos.xz, clamp(vWorldPos.xz, vec2(0.0), ubo.mapSize.xy)));
	if (alpha < 0.01 || !isOnMap)
		discard;
	if (ALBEDO_ONLY) {
		vec3 color = min(tex.rgb * vTintAlpha.rgb + vGlowParams.rgb * vGlowParams.a, vec3(1.0));
		outHdr = vec4(color * min(alpha, 1.0), min(alpha, 1.0));
		return;
	}

	vec3 sunDir = normalize(ubo.sunDir.xyz);
	vec3 N = vec3(0.0, 1.0, 0.0);
	float nDotL = max(dot(N, sunDir), 0.0);

	vec3 shadowVis = vec3(1.0);
	if ((ubo.featureFlags.x & VK_FLAG_USE_SHADOWMAP) != 0u) {
		shadowVis = vec3(SampleShadowMap(uShadowMap, ubo.shadowViewProj, vWorldPos, 0.5));
		if (ubo.smokeShadow.x != 0u)
			shadowVis *= SampleSmokeShadow(uBindlessTex[nonuniformEXT(ubo.smokeShadow.x)], ubo.shadowViewProj, vWorldPos);
	}
	float shadowDens = clamp(ubo.sunDiffuseMap.a, 0.0, 1.0);
	vec3 effVis = mix(vec3(1.0), shadowVis, shadowDens);

	vec3 light = ubo.sunAmbientMap.rgb + ubo.sunDiffuseMap.rgb * (nDotL * effVis);
	vec3 col = tex.rgb * vTintAlpha.rgb * light + vGlowParams.rgb * vGlowParams.a;

	// Underwater absorption matching terrain
	if (ubo.skyColor.a > 0.5 && vWorldPos.y < 0.0) {
		float depth = -vWorldPos.y;
		vec3 absorb = exp(-depth * ubo.waterAbsorbColor.rgb * 0.05);
		col = mix(ubo.waterMinColor.rgb, col, absorb);
	}

	// Distance fog
	if (ubo.fogColor.a > 0.5) {
		float dist = length(vWorldPos - ubo.cameraPos.xyz);
		float fogFactor = clamp((ubo.fogParams.y - dist) * ubo.fogParams.z, 0.0, 1.0);
		col = mix(ubo.fogColor.rgb, col, fogFactor);
	}

	vec4 decalOut = vec4(col * alpha, alpha);
	if (any(isnan(decalOut)) || any(isinf(decalOut)))
		discard;
	outHdr = clamp(decalOut, vec4(0.0), vec4(64.0));
}
