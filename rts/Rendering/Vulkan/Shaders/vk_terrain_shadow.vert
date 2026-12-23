#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

// Terrain in the shadow map. The instance index holds the level of detail in the bits from 24 up.
void main() {
	const uint PATCH_CELLS = 16u;
	const uint STRIDE = 2u << (uint(gl_InstanceIndex) >> 24u);
	const uint PATCH_SPAN = PATCH_CELLS * STRIDE; // in heightmap quads
	uint patchIndex = uint(gl_InstanceIndex) & 0xFFFFFFu;

	uint heightSlot = ubo.featureFlags.z;
	vec2 hmSize = vec2(textureSize(uBindlessTex[nonuniformEXT(heightSlot)], 0));
	uvec2 mapQuadsU = max(uvec2(hmSize) - uvec2(1u), uvec2(1u));
	vec2 invQuads = 1.0 / vec2(mapQuadsU);

	uint shBounds = ubo.waterTexSlots2.z;
	uint minPX  =  shBounds         & 0xFFu;
	uint minPZ  = (shBounds >>  8u) & 0xFFu;
	uint countX = max((shBounds >> 16u) & 0xFFu, 1u);
	uint patchX = minPX + (patchIndex % countX);
	uint patchZ = minPZ + (patchIndex / countX);

	uint qx = uint(gl_VertexIndex) % (PATCH_CELLS + 1u);
	uint qz = uint(gl_VertexIndex) / (PATCH_CELLS + 1u);
	uint gx = min(patchX * PATCH_SPAN + qx * STRIDE, mapQuadsU.x);
	uint gz = min(patchZ * PATCH_SPAN + qz * STRIDE, mapQuadsU.y);
	vec2 mapUV = vec2(gx, gz) * invQuads;
	vec2 hUV = (vec2(gx, gz) + 0.5) / hmSize;

	float h = textureLod(uBindlessTex[nonuniformEXT(heightSlot)], hUV, 0.0).r;
	vec3 wp = vec3(mapUV.x * ubo.mapSize.x, h, mapUV.y * ubo.mapSize.y);
	// Away from the sun, as CSMFGroundDrawer::DrawShadowPass does with a polygon offset. Slopes would shade themselves.
	wp -= ubo.sunDir.xyz * 12.0;
	gl_Position = ubo.shadowViewProj * vec4(wp, 1.0);
}
