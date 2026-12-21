#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec2 inUV;
layout(location = 2) in vec4 inColor;

layout(push_constant) uniform UiPush {
	mat4 mvp;
	vec4 colorMod;
	vec4 srcClamp;
	uint texSlot;
	uint mode;
	uint flags;
	float alphaRef;
} pc;

layout(location = 0) out vec2 vUV;
layout(location = 1) out vec4 vColor;

void main() {
	vec4 clipPos = pc.mvp * vec4(inPos, 1.0);
	if ((pc.flags & 1u) != 0u) {
		clipPos.y = -clipPos.y;
	}
	gl_Position = clipPos;
	vUV = inUV;
	vColor = inColor * pc.colorMod;
}
