#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

layout(constant_id = 0) const uint WATER_SIDE = 0u; // 1 = only what is below the water, 2 = only what is above it

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 4) uniform sampler2D uShadowMap;
layout(set = 1, binding = 7) uniform sampler2D uSceneDepth;

layout(location = 0) in vec4 inColor;
layout(location = 1) in vec4 inUV;
layout(location = 2) in float inLayer;
layout(location = 3) in float inBlendFactor;
layout(location = 4) in float inFogFactor;
layout(location = 5) in float inWorldY;
#ifdef SHADOW_PASS
layout(location = 6) in vec3 inShadowPos;
#endif

layout(location = 0) out vec4 outHdr;

uint ResolveAtlasSlot(uint layerIdx) {
	if (layerIdx >= 4u)
		return ubo.particleAtlas1[min(layerIdx - 4u, 3u)];
	uint maxPages = clamp(uint(ubo.cameraUp.w + 0.5), 1u, 4u);
	return ubo.particleAtlas0[min(layerIdx, maxPages - 1u)];
}

float LinearizeDepth(float d) {
	float zn = max(ubo.cameraPos.w, 0.1);
	float zf = max(ubo.sunDir.w, zn + 1.0);
	return (zn * zf) / max(zf - d * (zf - zn), 1e-4);
}

void main() {
	if ((WATER_SIDE == 1u && inWorldY > 0.0) || (WATER_SIDE == 2u && inWorldY <= 0.0))
		discard;

	uint slot = ResolveAtlasSlot(uint(max(inLayer, 0.0) + 0.5));
	vec4 c0 = texture(uBindlessTex[nonuniformEXT(slot)], inUV.xy);
	vec4 c1 = texture(uBindlessTex[nonuniformEXT(slot)], inUV.zw);
	vec4 texCol = mix(c0, c1, inBlendFactor);

	vec4 fragCol = texCol * inColor;

#ifdef SHADOW_PASS
	// ProjFXFragShadowProg.glsl: the light that gets through, multiplied with what is there
	if (fragCol.a <= 0.0 || inShadowPos.z > textureLod(uShadowMap, inShadowPos.xy * 0.5 + 0.5, 0.0).r)
		discard;
	if (ubo.smokeShadow.y != 0u)
		fragCol.rgb = vec3(dot(fragCol.rgb, vec3(0.299, 0.587, 0.114)));
	outHdr = vec4(clamp(vec3(1.0) - fragCol.a + fragCol.rgb * fragCol.a, 0.0, 1.0), 1.0);
	return;
#endif

	fragCol.rgb = mix(fragCol.rgb, ubo.fogColor.rgb * fragCol.a, 1.0 - inFogFactor);

	// Soft-particle depth fade matching ProjFXFragProg.glsl (skip on ground-flash atlas layers >= 4)
	float softenThresh = ubo.heightBounds.z;
	if (softenThresh > 0.001 && inLayer < 3.5) {
		float sceneD = texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r;
		float sceneLin = LinearizeDepth(sceneD);
		float partLin  = LinearizeDepth(gl_FragCoord.z);
		float edgeSmooth = smoothstep(0.0, softenThresh, max(sceneLin - partLin, 0.0));
		if (edgeSmooth <= 1e-5)
			discard;
		fragCol *= pow(max(edgeSmooth, 1e-5), clamp(ubo.heightBounds.w, 0.1, 8.0));
	}

	// The alpha tests of ProjectileDrawer: textures like rain.tga have a color where they are empty
	if (fragCol.a <= (inLayer < 3.5 ? 0.0 : 0.01))
		discard;
	if (any(isnan(fragCol)) || any(isinf(fragCol)))
		discard;

	if (inLayer < 3.5)
		fragCol.rgb /= ParticleLayerPeak(ubo.hdrParams);
	outHdr = clamp(fragCol, vec4(0.0), vec4(64.0));
}
