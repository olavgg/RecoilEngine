#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

// Counterpart of SMFBorderVertProg.glsl: a wall below one edge of the map per instance, 6 vertices per heightmap square

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out float outAlpha;
layout(location = 2) out vec4 outCurrClip;
layout(location = 3) out vec4 outPrevClip;

void main() {
	const ivec2 corners[6] = ivec2[6](ivec2(0, 1), ivec2(0, 0), ivec2(1, 1), ivec2(0, 0), ivec2(1, 0), ivec2(1, 1));
	ivec2 corner = corners[gl_VertexIndex % 6];
	int along = gl_VertexIndex / 6 + corner.x;

	uint heightSlot = ubo.featureFlags.z;
	ivec2 numQuads = textureSize(uBindlessTex[nonuniformEXT(heightSlot)], 0) - 1;
	ivec2 grid = (gl_InstanceIndex < 2)
		? ivec2(gl_InstanceIndex * numQuads.x, along)
		: ivec2(along, (gl_InstanceIndex - 2) * numQuads.y);

	vec3 wp;
	wp.xz = vec2(grid) / vec2(numQuads) * ubo.mapSize.xy;
	wp.y = (corner.y == 1)
		? texelFetch(uBindlessTex[nonuniformEXT(heightSlot)], grid, 0).r
		: min(ubo.heightBounds.x, -500.0);

	outWorldPos = wp;
	outAlpha = float(corner.y);
	outCurrClip = ubo.unjitteredViewProj * vec4(wp, 1.0);
	outPrevClip = ubo.prevViewProj * vec4(wp, 1.0);
	gl_Position = ubo.viewProj * vec4(wp, 1.0);
}
