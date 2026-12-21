#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec2 outMapUV;
layout(location = 2) out vec4 outCurrClip;
layout(location = 3) out vec4 outPrevClip;
layout(location = 4) out vec3 outNormal;

// Frustum-culled instanced fallback terrain (16x16 quad patches with dynamic 1x/2x LOD for non-mesh-shader GPUs)
void main() {
	const uint PATCH_CELLS = 16u;

	uint packed = ubo.waterTexSlots2.w;
	uint lodStep = max((packed >> 24u) & 0xFu, 1u);
	uint minPX   = packed & 0xFFu;
	uint minPZ   = (packed >> 8u) & 0xFFu;
	uint countX  = (packed >> 16u) & 0xFFu;
	if (countX == 0u)
		countX = max(uint(ubo.jitterParams.w), 1u);

	uint patchX = minPX + (uint(gl_InstanceIndex) % countX);
	uint patchZ = minPZ + (uint(gl_InstanceIndex) / countX);

	uint quadIdx = uint(gl_VertexIndex) / 6u;
	uint corner  = uint(gl_VertexIndex) % 6u;

	uint qx = quadIdx % PATCH_CELLS;
	uint qz = quadIdx / PATCH_CELLS;

	const uvec2 offsets[6] = uvec2[6](
		uvec2(0u, 0u), uvec2(1u, 0u), uvec2(0u, 1u),
		uvec2(1u, 0u), uvec2(1u, 1u), uvec2(0u, 1u)
	);
	uvec2 off = offsets[corner];

	uint heightSlot = ubo.featureFlags.z;
	vec2 hmSize = vec2(textureSize(uBindlessTex[nonuniformEXT(heightSlot)], 0));
	uvec2 mapQuadsU = max(uvec2(hmSize) - uvec2(1u), uvec2(1u));

	uint gx = min((patchX * PATCH_CELLS + qx + off.x) * lodStep, mapQuadsU.x);
	uint gz = min((patchZ * PATCH_CELLS + qz + off.y) * lodStep, mapQuadsU.y);
	vec2 mapUV = vec2(gx, gz) / vec2(mapQuadsU);

	vec2 hUV = (vec2(gx, gz) + 0.5) / hmSize;
	float h = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV, 0.0).r;

	vec2 eps = vec2(1.0) / max(hmSize, vec2(2.0));
	float hL = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV - vec2(eps.x, 0.0), 0.0).r;
	float hR = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV + vec2(eps.x, 0.0), 0.0).r;
	float hD = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV - vec2(0.0, eps.y), 0.0).r;
	float hU = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV + vec2(0.0, eps.y), 0.0).r;
	float dx = ubo.mapSize.x * eps.x * 2.0;
	float dz = ubo.mapSize.y * eps.y * 2.0;
	outNormal = normalize(vec3((hL - hR) / max(dx, 1.0), 1.0, (hD - hU) / max(dz, 1.0)));

	vec3 wp = vec3(mapUV.x * ubo.mapSize.x, h, mapUV.y * ubo.mapSize.y);

	outWorldPos = wp;
	outMapUV = mapUV;
	outCurrClip = ubo.unjitteredViewProj * vec4(wp, 1.0);
	outPrevClip = ubo.prevViewProj * vec4(wp, 1.0);
	gl_Position = ubo.viewProj * vec4(wp, 1.0);
}
