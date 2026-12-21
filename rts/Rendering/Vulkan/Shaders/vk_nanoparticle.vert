#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(std430, set = 1, binding = 6) readonly buffer NanoParticleBuf { NanoParticleInstance nanoParticles[]; };

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec3 outWorldPos;
layout(location = 3) out vec3 outLocalPos;
layout(location = 4) out vec3 outNoiseSeed;
layout(location = 5) out vec2 outGlowUV;
layout(location = 6) out float outIsGlow;
layout(location = 7) out float outSeed;
layout(location = 8) out float outFade;

const float TAU = 6.2831853;
const vec3 LUMA_WEIGHTS = vec3(0.2126, 0.7152, 0.0722);

// Procedural 42-vertex template (6 cube faces = 36 verts, plus 6-vert camera-facing halo quad)
void GetTemplateVertex(uint vid, out vec3 pos, out vec3 nrm, out vec2 glowUV, out float isGlow) {
	if (vid >= 36u) {
		const vec2 haloPts[6] = vec2[6](
			vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
			vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
		);
		pos = vec3(0.0);
		nrm = vec3(0.0, 1.0, 0.0);
		glowUV = haloPts[vid - 36u];
		isGlow = 1.0;
		return;
	}

	uint face = vid / 6u;
	uint corner = vid % 6u;
	const uint triIdx[6] = uint[6](0u, 1u, 2u, 0u, 2u, 3u);
	uint c = triIdx[corner];

	const vec3 faceN[6] = vec3[6](
		vec3( 1.0,  0.0,  0.0), vec3(-1.0,  0.0,  0.0),
		vec3( 0.0,  1.0,  0.0), vec3( 0.0, -1.0,  0.0),
		vec3( 0.0,  0.0,  1.0), vec3( 0.0,  0.0, -1.0)
	);
	const vec3 faceC[24] = vec3[24](
		// +X
		vec3( 1.0, -1.0, -1.0), vec3( 1.0,  1.0, -1.0), vec3( 1.0,  1.0,  1.0), vec3( 1.0, -1.0,  1.0),
		// -X
		vec3(-1.0, -1.0, -1.0), vec3(-1.0, -1.0,  1.0), vec3(-1.0,  1.0,  1.0), vec3(-1.0,  1.0, -1.0),
		// +Y
		vec3(-1.0,  1.0, -1.0), vec3(-1.0,  1.0,  1.0), vec3( 1.0,  1.0,  1.0), vec3( 1.0,  1.0, -1.0),
		// -Y
		vec3(-1.0, -1.0, -1.0), vec3( 1.0, -1.0, -1.0), vec3( 1.0, -1.0,  1.0), vec3(-1.0, -1.0,  1.0),
		// +Z
		vec3(-1.0, -1.0,  1.0), vec3( 1.0, -1.0,  1.0), vec3( 1.0,  1.0,  1.0), vec3(-1.0,  1.0,  1.0),
		// -Z
		vec3(-1.0, -1.0, -1.0), vec3(-1.0,  1.0, -1.0), vec3( 1.0,  1.0, -1.0), vec3( 1.0, -1.0, -1.0)
	);

	pos = faceC[face * 4u + c];
	nrm = faceN[face];
	glowUV = vec2(0.0);
	isGlow = 0.0;
}

bool OutsideFrustum(vec3 center, float radius) {
	for (int i = 0; i < 6; ++i) {
		if (dot(ubo.frustumPlanes[i].xyz, center) + ubo.frustumPlanes[i].w < -radius)
			return true;
	}
	return false;
}

void DiscardVertex() {
	outColor = vec4(0.0);
	outNormal = vec3(0.0);
	outWorldPos = vec3(0.0);
	outLocalPos = vec3(0.0);
	outNoiseSeed = vec3(0.0);
	outGlowUV = vec2(0.0);
	outIsGlow = 0.0;
	outSeed = 0.0;
	outFade = 0.0;
	gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}

float Hash11(float value) {
	return fract(sin(value) * 43758.5453);
}

vec3 EqualizeColor(vec3 color) {
	float luma = dot(color, LUMA_WEIGHTS);
	if (luma < 0.001) return color;
	color *= pow(ubo.nanoParams2.x / luma, ubo.nanoParams1.w);
	float maxC = max(color.r, max(color.g, color.b));
	if (maxC > 1.0) color /= maxC;
	return color;
}

mat3 RotXYZ(vec3 angle) {
	float cx = cos(angle.x), sx = sin(angle.x);
	float cy = cos(angle.y), sy = sin(angle.y);
	float cz = cos(angle.z), sz = sin(angle.z);
	mat3 rx = mat3(1, 0, 0, 0, cx, sx, 0, -sx, cx);
	mat3 ry = mat3(cy, 0, -sy, 0, 1, 0, sy, 0, cy);
	mat3 rz = mat3(cz, sz, 0, -sz, cz, 0, 0, 0, 1);
	return rz * ry * rx;
}

void main() {
	NanoParticleInstance np = nanoParticles[gl_InstanceIndex];
	float animFrame   = ubo.cameraRight.w;
	float createFrame = np.frames.x;
	float deathFrame  = np.frames.y;
	float baseFrame   = np.frames.z;
	float fadeFrames  = np.frames.w;

	if (animFrame >= deathFrame) {
		DiscardVertex();
		return;
	}

	float age = max(animFrame - createFrame, 0.0);
	float motionAge = max(animFrame - baseFrame, 0.0);
	float fade = clamp((deathFrame - animFrame) / max(fadeFrames, 0.01), 0.0, 1.0);
	vec3 center = np.startPos.xyz + np.velocity.xyz * motionAge;

	float pHash = dot(np.velocity.xyz, vec3(12.9898, 78.233, 37.719)) + createFrame * 0.6180339;
	vec3 randVals = vec3(Hash11(pHash + 1.7), Hash11(pHash + 3.3), Hash11(pHash + 5.9));

	float sizeMul = 1.0 + ubo.nanoParams0.y * (Hash11(pHash + 7.1) * 2.0 - 1.0);
	float size = ubo.nanoParams0.x * sizeMul * fade;
	float alpha = ubo.nanoParams0.z * (1.0 + ubo.nanoParams0.w * (Hash11(pHash + 11.3) * 2.0 - 1.0));
	float haloSize = size * ubo.nanoParams1.x;

	if (OutsideFrustum(center, haloSize)) {
		DiscardVertex();
		return;
	}

	vec3 tPos, tNrm; vec2 tGlowUV; float tIsGlow;
	GetTemplateVertex(uint(gl_VertexIndex), tPos, tNrm, tGlowUV, tIsGlow);

	outColor = vec4(EqualizeColor(np.color.rgb), max(alpha, 0.0));
	outSeed = randVals.x * TAU;
	outFade = fade;

	vec3 worldOffset;
	if (tIsGlow > 0.5) {
		worldOffset = (ubo.cameraRight.xyz * tGlowUV.x + ubo.cameraUp.xyz * tGlowUV.y) * haloSize;
		outNormal = vec3(0.0, 1.0, 0.0);
		outLocalPos = vec3(0.0);
		outNoiseSeed = vec3(0.0);
		outGlowUV = tGlowUV;
		outIsGlow = 1.0;
	} else {
		float rotVal = mix(-ubo.nanoParams4.x, ubo.nanoParams4.x, Hash11(pHash + 13.7));
		float rotVel = mix(-ubo.nanoParams4.y, ubo.nanoParams4.y, Hash11(pHash + 17.9));
		float rot = radians(rotVal + rotVel * age);
		mat3 rotM = RotXYZ(randVals * TAU + vec3(rot, rot * 1.3, rot * 0.7));

		worldOffset = rotM * (tPos * size);
		outNormal = rotM * tNrm;
		outLocalPos = worldOffset;
		outNoiseSeed = randVals * (360.0 * 137.0) + vec3(11.0, 47.0, 83.0);
		outGlowUV = vec2(0.0);
		outIsGlow = 0.0;
	}

	outWorldPos = center + worldOffset;
	gl_Position = ubo.viewProj * vec4(outWorldPos, 1.0);
}
