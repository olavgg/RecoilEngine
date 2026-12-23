#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 0, binding = 0) uniform samplerCube uBindlessCube[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outHdr;
layout(location = 1) out vec4 outAlbedoRough;
layout(location = 2) out vec4 outNormalMetal;
layout(location = 3) out vec2 outMotion;

#include "vk_sky_color.glsl"

void main() {
	vec3 farWorld = ReconstructWorldPos(inUV, 0.9999, ubo.invViewProj);
	vec3 rayDir = normalize(farWorld - ubo.cameraPos.xyz);

	bool isReflection = (ubo.waterClipPlane.y != 0.0);
	vec3 skyRad = SkyColor(rayDir, isReflection);

	// Reproject distant sky point for stable motion vectors
	vec3 skyPt = ubo.cameraPos.xyz + rayDir * 100000.0;
	vec4 currClip = ubo.unjitteredViewProj * vec4(skyPt, 1.0);
	vec4 prevClip = ubo.prevViewProj * vec4(skyPt, 1.0);

	outHdr = vec4(skyRad, 1.0);
	outAlbedoRough = vec4(skyRad, 1.0);
	outNormalMetal = vec4(0.0, 0.0, 0.0, 0.0); // normal length 0 = sky sentinel
	outMotion = ComputeMotionVector(currClip, prevClip);
}
