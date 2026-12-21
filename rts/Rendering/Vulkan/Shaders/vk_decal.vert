#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

struct VkDecalInstance {
	vec4 posTL_TR;   // xy = posTL, zw = posTR
	vec4 posBR_BL;   // xy = posBR, zw = posBL
	vec4 texRect;    // x1, y1, x2, y2 normalized atlas UV
	vec4 tintAlpha;  // rgb = tint, a = effective alpha
	vec4 glowParams; // rgb = glowColor, a = effective glow
	uvec4 texInfo;   // x = atlasBindlessSlot, y = flags, z = 0, w = 0
};

layout(std430, set = 1, binding = 11) readonly buffer DecalBuf {
	VkDecalInstance decals[];
};

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec2 vUV;
layout(location = 2) out vec4 vTintAlpha;
layout(location = 3) out vec4 vGlowParams;
layout(location = 4) flat out uint vAtlasSlot;

// 4x4 terrain-conforming grid per decal (16 quads = 96 vertices)
void main() {
	VkDecalInstance d = decals[gl_InstanceIndex];
	uint cell = uint(gl_VertexIndex) / 6u;
	uint corner = uint(gl_VertexIndex) % 6u;
	uint cx = cell & 3u;
	uint cy = cell >> 2u;

	const ivec2 offs[6] = ivec2[6](
		ivec2(0, 0), ivec2(1, 0), ivec2(0, 1),
		ivec2(1, 0), ivec2(1, 1), ivec2(0, 1)
	);
	vec2 st = (vec2(cx, cy) + vec2(offs[corner])) * 0.25;

	vec2 topXZ = mix(d.posTL_TR.xy, d.posTL_TR.zw, st.x);
	vec2 botXZ = mix(d.posBR_BL.zw, d.posBR_BL.xy, st.x);
	vec2 xz = mix(topXZ, botXZ, st.y);

	vec2 mapUV = clamp(xz / max(ubo.mapSize.xy, vec2(1.0)), vec2(0.0), vec2(1.0));
	float h = texture(uBindlessTex[nonuniformEXT(ubo.featureFlags.z)], mapUV).r;
	// Subtle vertical lift so decals sit cleanly on top of terrain without z-fighting
	vec3 worldPos = vec3(xz.x, h + 0.35, xz.y);

	vWorldPos = worldPos;
	vUV = mix(d.texRect.xy, d.texRect.zw, st);
	vTintAlpha = d.tintAlpha;
	vGlowParams = d.glowParams;
	vAtlasSlot = d.texInfo.x;

	gl_Position = ubo.viewProj * vec4(worldPos, 1.0);
}
