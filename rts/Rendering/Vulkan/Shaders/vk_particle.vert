#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

// Exact VA_TYPE_PROJ vertex layout (56 bytes)
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inUvw;
layout(location = 2) in vec4 inUvInfo;
layout(location = 3) in vec3 inAparams;
layout(location = 4) in vec4 inColor;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outUV;
layout(location = 2) out float outLayer;
layout(location = 3) out float outBlendFactor;
layout(location = 4) out float outFogFactor;

void main() {
	float ap = fract(inAparams.z);
	float maxImgIdx = inAparams.x * inAparams.y - 1.0;
	ap *= maxImgIdx;

	float i0 = floor(ap);
	float i1 = i0 + 1.0;
	outBlendFactor = fract(ap);

	if (maxImgIdx > 1.0) {
		vec2 uvDiff = inUvw.xy - inUvInfo.xy;
		outUV = uvDiff.xyxy + vec4(
			floor(mod(i0, inAparams.x)),
			floor(i0 / inAparams.x),
			floor(mod(i1, inAparams.x)),
			floor(i1 / inAparams.x)
		) * inUvInfo.zwzw;
		outUV /= inAparams.xyxy;
		outUV += inUvInfo.xyxy;
	} else {
		outUV = inUvw.xyxy;
	}

	outLayer = inUvw.z;
	outColor = inColor;

	if (ubo.fogColor.a > 0.5) {
		float fogDist = length(inPos - ubo.cameraPos.xyz);
		outFogFactor = clamp((ubo.fogParams.y - fogDist) * ubo.fogParams.z, 0.0, 1.0);
	} else {
		outFogFactor = 1.0;
	}

	gl_Position = ubo.viewProj * vec4(inPos, 1.0);
}
