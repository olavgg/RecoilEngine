#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

// Blends the premultiplied particle layer into the scene

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 7) uniform sampler2D uParticleLayer;

layout(location = 0) out vec4 outHdr;

void main() {
	vec4 layer = texelFetch(uParticleLayer, ivec2(gl_FragCoord.xy), 0);
	if (layer == vec4(0.0))
		discard;
	outHdr = vec4(layer.rgb * ParticleLayerPeak(ubo.hdrParams), layer.a);
}
