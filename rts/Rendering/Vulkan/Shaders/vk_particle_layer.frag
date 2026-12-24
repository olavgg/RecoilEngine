#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

// Blends the premultiplied particle layer into the scene

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 7) uniform sampler2D uParticleLayer;
layout(set = 1, binding = 12) uniform sampler2D uSceneBehind;

// Mirrors DepthResolvePC in vk_depth_resolve.frag
const uint RESOLVE_SCENE_BEHIND = 64u;
layout(push_constant) uniform DepthResolvePC {
	mat4 reprojection;
	uint flags;
} pc;

layout(location = 0) out vec4 outHdr;

#include "vk_linear_light.glsl"

void main() {
	vec4 layer = texelFetch(uParticleLayer, ivec2(gl_FragCoord.xy), 0);
	if (layer == vec4(0.0))
		discard;
	outHdr = vec4(layer.rgb * ParticleLayerPeak(ubo.hdrParams), layer.a);
	// Below the water they are drawn before the path tracer, into gamma encoded colours
	if ((ubo.featureFlags.x & VK_FLAG_LINEAR_LIGHT) != 0u && (pc.flags & RESOLVE_SCENE_BEHIND) != 0u) {
		// Smoke covers what is behind it by alpha, fire adds more light than that
		vec3 color = outHdr.rgb;
		float peak = max(MaxChannel(color), 1e-5);
		float glow = clamp(1.0 - layer.a / peak, 0.0, 1.0);
		// Blended in linear light this comes out as if gamma encoded colours were blended, like in OpenGL
		vec3 scene = texelFetch(uSceneBehind, ivec2(gl_FragCoord.xy), 0).rgb;
		outHdr.a = 1.0 - pow(1.0 - layer.a, 2.2);
		vec3 smoke = max(ToLinear(ToGamma(scene) * (1.0 - layer.a) + color) - scene * (1.0 - outHdr.a), vec3(0.0));
		outHdr.rgb = mix(smoke, max(smoke, LinearGlow(color)), glow);
	}
}
