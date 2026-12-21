#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

layout(location = 0) out vec2 outPatchUV;

// Hardware Tessellation Patch Vertex Shader: emits 4 corners per quad patch across a 32x32 grid
void main() {
	const uint PATCHES_PER_SIDE = 32u;
	uint patchX = uint(gl_InstanceIndex) % PATCHES_PER_SIDE;
	uint patchZ = uint(gl_InstanceIndex) / PATCHES_PER_SIDE;

	const vec2 corners[4] = vec2[4](
		vec2(0.0, 0.0),
		vec2(1.0, 0.0),
		vec2(1.0, 1.0),
		vec2(0.0, 1.0)
	);
	outPatchUV = (vec2(patchX, patchZ) + corners[uint(gl_VertexIndex) & 3u]) / float(PATCHES_PER_SIDE);
}
