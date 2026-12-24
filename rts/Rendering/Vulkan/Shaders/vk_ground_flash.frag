#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

// The glow of explosions on the ground, see CProjectileDrawer::DrawGroundFlashes()

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 7) uniform sampler2D uSceneDepth;
#ifdef AFTER_UNITS
layout(set = 1, binding = 10) uniform sampler2D uPreWaterDepth;
layout(set = 1, binding = 14) uniform sampler2D uSceneNormal;
#endif

layout(location = 0) in vec4 inColor;
layout(location = 1) in vec4 inUV;
layout(location = 2) in float inLayer;
layout(location = 3) in float inBlendFactor;
layout(location = 4) in float inFogFactor;

layout(location = 0) out vec4 outColor;

// CProjectileDrawer::softenThreshold and softenExponent
const float SOFTEN_RANGE = 350.0;
const float SOFTEN_EXPONENT = 8.0;

float LinearizeDepth(float d) {
	float zn = max(ubo.cameraPos.w, 0.1);
	float zf = max(ubo.sunDir.w, zn + 1.0);
	return (zn * zf) / max(zf - d * (zf - zn), 1e-4);
}

void main() {
	float depth = gl_FragCoord.z;
	float slope = max(abs(dFdx(depth)), abs(dFdy(depth)));
	uint slot = ubo.particleAtlas1[min(uint(max(inLayer, 0.0) + 0.5), 3u)];
	vec4 color = inColor * mix(texture(uBindlessTex[nonuniformEXT(slot)], inUV.xy), texture(uBindlessTex[nonuniformEXT(slot)], inUV.zw), inBlendFactor);
	color.rgb = mix(color.rgb, ubo.fogColor.rgb * color.a, 1.0 - inFogFactor);

	ivec2 px = ivec2(gl_FragCoord.xy);
	float groundDepth = texelFetch(uSceneDepth, px, 0).r;
	bool isHidden = groundDepth >= 1.0; // OpenGL draws the sky after the flashes
	float visibility = 1.0;
#ifdef AFTER_UNITS
	// OpenGL also draws the water and the units after them. See vk_water.frag and vk_model.frag for normal.w.
	float surface = texelFetch(uSceneNormal, px, 0).w;
	if (surface < -2.5) {
		visibility = clamp(-3.0 - surface, 0.0, 1.0);
		groundDepth = texelFetch(uPreWaterDepth, px, 0).r;
	} else if (surface > 2.0) {
		visibility = clamp(3.0 - surface, 0.0, 1.0);
		groundDepth = 1.0; // unknown behind a unit
	} else if (surface > -0.5) {
		isHidden = true;
	}
#endif
	if (ubo.heightBounds.z > 0.0) {
		color *= pow(smoothstep(-SOFTEN_RANGE, 0.0, LinearizeDepth(groundDepth) - LinearizeDepth(depth)), SOFTEN_EXPONENT);
	} else {
		// glPolygonOffset(-20, -1000), which D32_SFLOAT counts in steps of 2^-24
		isHidden = isHidden || depth - 20.0 * slope - 1000.0 * exp2(-24.0) > groundDepth;
	}
	if (isHidden || color.a <= 0.01)
		discard;
	outColor = vec4(color.rgb, color.a * visibility);
}
