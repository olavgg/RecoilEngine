#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#ifdef SHADOW_PASS
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#endif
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
layout(location = 5) out float outWorldY;
#ifdef SHADOW_PASS
layout(location = 6) out vec3 outShadowPos;

const uint FLOATS_PER_VERTEX = 14u;
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ParticleVertices { float data[]; };

vec3 GetVertexPos(uint vertex) {
	ParticleVertices vertices = ParticleVertices(ubo.smokeShadow.zw);
	uint i = vertex * FLOATS_PER_VERTEX;
	return vec3(vertices.data[i], vertices.data[i + 1u], vertices.data[i + 2u]);
}

// Quads that face the camera have to face the sun instead
vec3 TurnToSun(vec3 pos) {
	uint first = uint(gl_VertexIndex) & ~3u;
	vec3 p0 = GetVertexPos(first);
	vec3 p1 = GetVertexPos(first + 1u);
	vec3 p2 = GetVertexPos(first + 2u);
	vec3 p3 = GetVertexPos(first + 3u);

	vec3 normal = cross(p2 - p0, p3 - p1);
	vec3 cameraDir = cross(ubo.cameraRight.xyz, ubo.cameraUp.xyz);
	if (abs(dot(normal, cameraDir)) < 0.99 * length(normal))
		return pos;

	vec3 center = (p0 + p1 + p2 + p3) * 0.25;
	vec3 sunDir = normalize(ubo.sunDir.xyz);
	vec3 row0 = vec3(ubo.shadowViewProj[0].x, ubo.shadowViewProj[1].x, ubo.shadowViewProj[2].x);
	vec3 sunRight = normalize(row0 - sunDir * dot(row0, sunDir));
	vec3 sunUp = cross(sunDir, sunRight);
	return center + sunRight * dot(pos - center, ubo.cameraRight.xyz) + sunUp * dot(pos - center, ubo.cameraUp.xyz);
}
#endif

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
	outWorldY = inPos.y;

#ifdef SHADOW_PASS
	outFogFactor = 1.0;
	gl_Position = ubo.shadowViewProj * vec4(TurnToSun(inPos), 1.0);
	outShadowPos = gl_Position.xyz;
	gl_Position.z = clamp(gl_Position.z, 0.0, gl_Position.w);
	return;
#endif

	if (ubo.fogColor.a > 0.5) {
		float fogDist = length(inPos - ubo.cameraPos.xyz);
		outFogFactor = clamp((ubo.fogParams.y - fogDist) * ubo.fogParams.z, 0.0, 1.0);
	} else {
		outFogFactor = 1.0;
	}

	gl_Position = ubo.viewProj * vec4(inPos, 1.0);
}
