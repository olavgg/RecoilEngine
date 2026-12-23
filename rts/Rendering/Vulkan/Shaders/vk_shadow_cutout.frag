#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_EXT_nonuniform_qualifier : require

// Shadow map pass for trees, whose leaves are cut out by tex2's alpha
layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];

layout(location = 0) in vec2 inUV;
layout(location = 1) in flat uint inTex2Slot;

void main() {
	if (texture(uBindlessTex[nonuniformEXT(inTex2Slot)], inUV).a < 0.5)
		discard;
}
