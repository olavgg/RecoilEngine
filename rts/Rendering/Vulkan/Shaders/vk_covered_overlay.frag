#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

// OpenGL draws the water and the particles over the overlays that come before the units (start grid, selection rings,
// Lua decals). Here both are already in the scene, so the scene without the overlays is blended back over them.
// On water the depth test skips pixels where an overlay that writes depth (map edge terrain) rises above the water.

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 4) uniform sampler2D uDepthIn;
layout(set = 1, binding = 5) uniform sampler2D uNormalIn;
layout(set = 1, binding = 6) uniform sampler2D uSceneBefore; // display-res scene without the overlays
layout(set = 1, binding = 7) uniform sampler2D uParticleLayer;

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

	float waterMeta = textureLod(uNormalIn, renderedUV, 0.0).w;
	bool isWater = waterMeta < -2.5;
	float transmittance = isWater ? clamp(-3.0 - waterMeta, 0.0, 1.0) : 1.0;
	if ((pc.flags & RESOLVE_PARTICLES) != 0u) {
		// How much of the background is left behind a glow is unknown, so glows hide the overlays the brighter they are
		vec4 particles = textureLod(uParticleLayer, renderedUV, 0.0);
		transmittance *= (1.0 - particles.a) * (1.0 - min(max(particles.r, max(particles.g, particles.b)), 1.0));
	}
	if (transmittance > 0.998)
		discard;
	if (isWater && (pc.flags & RESOLVE_REPROJECT) == 0u)
		depth = SampleNearestDepth(uDepthIn, inUV + jitterUV);
	gl_FragDepth = isWater ? depth : 0.0;

	outColor = vec4(texelFetch(uSceneBefore, ivec2(gl_FragCoord.xy), 0).rgb, 1.0 - transmittance);
}
