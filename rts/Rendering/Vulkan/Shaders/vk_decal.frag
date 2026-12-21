#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 4) uniform sampler2D uShadowMap;

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec2 vUV;
layout(location = 2) in vec4 vTintAlpha;
layout(location = 3) in vec4 vGlowParams;
layout(location = 4) flat in uint vAtlasSlot;

layout(location = 0) out vec4 outHdr;

float SampleDecalShadowPCF(vec3 wp, float NdotL) {
	vec4 sc = ubo.shadowViewProj * vec4(wp, 1.0);
	vec3 proj = sc.xyz / max(sc.w, 1e-6);
	vec2 uv = proj.xy * 0.5 + 0.5;
	if (uv.x <= 0.001 || uv.x >= 0.999 || uv.y <= 0.001 || uv.y >= 0.999 || proj.z <= 0.0 || proj.z >= 1.0)
		return 1.0;

	float bias = max(0.0003, 0.0012 * (1.0 - NdotL));
	vec2 texelSize = 1.0 / vec2(textureSize(uShadowMap, 0));
	const vec2 offs[4] = vec2[4](
		vec2(-0.6, -0.45), vec2( 0.6, -0.5),
		vec2(-0.5,  0.6),  vec2( 0.6,  0.45)
	);
	float sum = 0.0;
	for (int i = 0; i < 4; ++i) {
		float sd = texture(uShadowMap, uv + offs[i] * texelSize * 1.25).r;
		sum += (proj.z - bias <= sd) ? 1.0 : 0.0;
	}
	return sum * 0.25;
}

void main() {
	vec4 tex = texture(uBindlessTex[nonuniformEXT(vAtlasSlot)], vUV);
	float alpha = tex.a * vTintAlpha.a;
	if (alpha < 0.01)
		discard;

	vec3 sunDir = normalize(ubo.sunDir.xyz);
	vec3 N = vec3(0.0, 1.0, 0.0);
	float nDotL = max(dot(N, sunDir), 0.0);

	float shadowVis = 1.0;
	if ((ubo.featureFlags.x & VK_FLAG_USE_SHADOWMAP) != 0u) {
		shadowVis = SampleDecalShadowPCF(vWorldPos, nDotL);
	}
	float shadowDens = clamp(ubo.sunDiffuseMap.a, 0.0, 1.0);
	float effVis = mix(1.0, shadowVis, shadowDens);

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
