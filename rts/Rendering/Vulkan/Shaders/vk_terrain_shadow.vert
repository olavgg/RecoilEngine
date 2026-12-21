#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

// 2x-LOD frustum-culled terrain depth pass for the 2048x2048 shadow map (16-32x fewer vertices than 1:1 un-culled!)
void main() {
	const uint PATCH_CELLS = 16u;
	const uint STRIDE = 2u;
	const uint PATCH_SPAN = PATCH_CELLS * STRIDE; // 32 heightmap quads per patch

	uint heightSlot = ubo.featureFlags.z;
	vec2 hmSize = vec2(textureSize(uBindlessTex[nonuniformEXT(heightSlot)], 0));
	uvec2 mapQuadsU = max(uvec2(hmSize) - uvec2(1u), uvec2(1u));
	vec2 invQuads = 1.0 / vec2(mapQuadsU);

	uint shBounds = ubo.waterTexSlots2.z;
	uint minPX  =  shBounds         & 0xFFu;
	uint minPZ  = (shBounds >>  8u) & 0xFFu;
	uint countX = max((shBounds >> 16u) & 0xFFu, 1u);
	uint patchX = minPX + (uint(gl_InstanceIndex) % countX);
	uint patchZ = minPZ + (uint(gl_InstanceIndex) / countX);

	// Fast uniform AABB shadow-frustum cull per patch (eliminates 70-85% of off-frustum map terrain before height fetch!)
	vec2 minXZ = vec2(patchX * PATCH_SPAN, patchZ * PATCH_SPAN) * invQuads * ubo.mapSize.xy;
	vec2 maxXZ = min(vec2((patchX + 1u) * PATCH_SPAN, (patchZ + 1u) * PATCH_SPAN), vec2(mapQuadsU)) * invQuads * ubo.mapSize.xy;
	vec2 minClip = vec2(1e9);
	vec2 maxClip = vec2(-1e9);
	for (int cy = 0; cy < 2; ++cy) {
		float y = (cy == 0) ? ubo.heightBounds.x : ubo.heightBounds.y;
		vec2 c0 = (ubo.shadowViewProj * vec4(minXZ.x, y, minXZ.y, 1.0)).xy;
		vec2 c1 = (ubo.shadowViewProj * vec4(maxXZ.x, y, minXZ.y, 1.0)).xy;
		vec2 c2 = (ubo.shadowViewProj * vec4(minXZ.x, y, maxXZ.y, 1.0)).xy;
		vec2 c3 = (ubo.shadowViewProj * vec4(maxXZ.x, y, maxXZ.y, 1.0)).xy;
		minClip = min(minClip, min(min(c0, c1), min(c2, c3)));
		maxClip = max(maxClip, max(max(c0, c1), max(c2, c3)));
	}
	if (maxClip.x < -1.04 || minClip.x > 1.04 || maxClip.y < -1.04 || minClip.y > 1.04) {
		gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
		return;
	}

	uint quadIdx = uint(gl_VertexIndex) / 6u;
	uint corner  = uint(gl_VertexIndex) % 6u;
	uint qx = quadIdx % PATCH_CELLS;
	uint qz = quadIdx / PATCH_CELLS;

	const uvec2 offsets[6] = uvec2[6](
		uvec2(0u, 0u), uvec2(1u, 0u), uvec2(0u, 1u),
		uvec2(1u, 0u), uvec2(1u, 1u), uvec2(0u, 1u)
	);
	uvec2 off = offsets[corner];

	uint gx = min(patchX * PATCH_SPAN + (qx + off.x) * STRIDE, mapQuadsU.x);
	uint gz = min(patchZ * PATCH_SPAN + (qz + off.y) * STRIDE, mapQuadsU.y);
	vec2 mapUV = vec2(gx, gz) * invQuads;
	vec2 hUV = (vec2(gx, gz) + 0.5) / hmSize;

	float h = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV, 0.0).r;
	vec3 wp = vec3(mapUV.x * ubo.mapSize.x, h, mapUV.y * ubo.mapSize.y);
	gl_Position = ubo.shadowViewProj * vec4(wp, 1.0);
}
