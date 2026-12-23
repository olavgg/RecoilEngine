#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

layout(set = 1, binding = 4) uniform sampler2D uDepthIn;

layout(location = 0) in vec2 inUV;

void main() {
	gl_FragDepth = textureLod(uDepthIn, vec2(inUV.x, 1.0 - inUV.y), 0.0).r; // GL texture origin
}
