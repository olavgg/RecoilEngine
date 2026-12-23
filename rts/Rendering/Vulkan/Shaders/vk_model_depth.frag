#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

// Depth pass before vk_model.frag, for the features that have holes
layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(std430, set = 1, binding = 2) readonly buffer InstanceBuf { ModelInstance instances[]; };

layout(location = 3) in vec4 inUvAoHeight;
layout(location = 4) in flat uint inInstanceAndPiece;

void main() {
	uint instanceID = inInstanceAndPiece & 0xFFFFu;
	uint instFlags = instances[instanceID].flags;
	if (IsFadedOut(instFlags, gl_FragCoord.xy))
		discard;
	if (VK_IS_TREE(instFlags) && texture(uBindlessTex[nonuniformEXT(instances[instanceID].tex2Slot)], inUvAoHeight.xy, ModelMipBias(ubo, true)).a < 0.5)
		discard;
}
