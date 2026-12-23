#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

// Counterpart of SMFBorderFragProg.glsl

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(std430, set = 1, binding = 3) readonly buffer TerrainSquareBuf { uint squareTexSlots[]; };
#include "vk_ntc_eval.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in float inAlpha;
layout(location = 2) in vec4 inCurrClip;
layout(location = 3) in vec4 inPrevClip;

layout(location = 0) out vec4 outHdr; // blended over the sky
layout(location = 1) out vec4 outAlbedoRough;
layout(location = 2) out vec4 outNormalMetal;
layout(location = 3) out vec2 outMotion;

void main() {
	vec2 numSquares = max(ubo.mapSize.zw, vec2(1.0));
	vec2 squareUV = clamp(inWorldPos.xz / ubo.mapSize.xy, vec2(0.0), vec2(1.0)) * numSquares;
	vec2 square = min(floor(squareUV), numSquares - 1.0);
	vec2 localUV = clamp(squareUV - square, vec2(0.01), vec2(0.99));
	vec2 ddx = dFdx(squareUV);
	vec2 ddy = dFdy(squareUV);

	uint flatIdx = uint(square.y * numSquares.x + square.x);
	uint entry = (flatIdx < ubo.mapTexSlots1.w) ? squareTexSlots[flatIdx] : ubo.featureFlags.w;
	vec4 diffuse = ((entry & 0x80000000u) != 0u)
		? EvalNeuralTextureGrad(entry & 0x7FFFFFFFu, localUV, ddx, ddy)
		: textureGrad(uBindlessTex[nonuniformEXT(entry)], localUV, ddx, ddy);

	vec2 detailUV = vec2((inWorldPos.x + inWorldPos.z) * 0.005, inWorldPos.y * 0.005) + 0.5;
	vec4 detail = texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots0.y)], detailUV) * 2.0 - 1.0;

	vec4 color = diffuse * vec4(vec3(110.0 / 255.0), 0.4) + detail;
	outHdr = vec4(max(color.rgb, vec3(0.0)), clamp(color.a * inAlpha, 0.0, 1.0));
	outAlbedoRough = vec4(outHdr.rgb, 1.0);
	outNormalMetal = vec4(0.0); // like the sky, exempt from later lighting
	outMotion = ComputeMotionVector(inCurrClip, inPrevClip);
}
