#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

// BAR's map_edge_extension2.lua only gives the color and depth of its terrain. Adds the rest of the G-buffer.

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 4) uniform sampler2D uDepthIn;
layout(set = 1, binding = 9) uniform sampler2D uSceneIn;

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outAlbedoRough;
layout(location = 1) out vec4 outNormalMetal;
layout(location = 2) out vec2 outMotion;

void main() {
	ivec2 px = ivec2(gl_FragCoord.xy);
	vec4 wp = vec4(ReconstructWorldPos(inUV, texelFetch(uDepthIn, px, 0).r, ubo.invViewProj), 1.0);
	outAlbedoRough = vec4(texelFetch(uSceneIn, px, 0).rgb, 1.0);
	outNormalMetal = vec4(0.0); // like the sky, exempt from later lighting
	outMotion = ComputeMotionVector(ubo.unjitteredViewProj * wp, ubo.prevViewProj * wp);
}
