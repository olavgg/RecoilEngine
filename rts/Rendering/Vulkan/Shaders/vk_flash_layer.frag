#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

// Adds the ground flashes to the finished image, where the game's widgets have already drawn their scorch marks

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 4) uniform sampler2D uDepthIn;
layout(set = 1, binding = 7) uniform sampler2D uParticleLayer;
layout(set = 1, binding = 13) uniform sampler2D uGroundFlashes;

// Mirrors DepthResolvePC in vk_depth_resolve.frag
const uint RESOLVE_REPROJECT = 4u;
const uint RESOLVE_PARTICLES = 32u;
layout(push_constant) uniform DepthResolvePC {
	mat4 reprojection; // the rendered frame's clip space to this one's
	uint flags;
} pc;

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

void main() {
	bool dlssOn = (ubo.featureFlags.x & VK_FLAG_DLSS_ACTIVE) != 0u;
	vec2 jitterUV = dlssOn ? 0.5 * ubo.jitterParams.xy : vec2(0.0);
	vec2 srcUV = inUV;
	float depth;
	if ((pc.flags & RESOLVE_REPROJECT) != 0u)
		ReprojectRenderedDepth(uDepthIn, inUV, jitterUV, pc.reprojection, srcUV, depth);
	vec2 renderedUV = clamp(srcUV + jitterUV, vec2(0.0), vec2(1.0));

	vec3 flashes = textureLod(uGroundFlashes, renderedUV, 0.0).rgb;
	if ((pc.flags & RESOLVE_PARTICLES) != 0u)
		flashes *= 1.0 - textureLod(uParticleLayer, renderedUV, 0.0).a;
	if (max(flashes.r, max(flashes.g, flashes.b)) < 1.0 / 512.0)
		discard;
	outColor = vec4(flashes, 1.0);
}
