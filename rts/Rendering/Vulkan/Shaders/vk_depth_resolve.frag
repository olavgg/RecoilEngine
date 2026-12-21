#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 3) uniform sampler2D uPreWaterDepthIn;
layout(set = 1, binding = 4) uniform sampler2D uDepthIn;
layout(set = 1, binding = 5) uniform sampler2D uNormalIn;

layout(push_constant) uniform DepthResolvePC {
	uint occludeModels;
} pc;

layout(location = 0) in vec2 inUV;

void main() {
	bool dlssOn = (ubo.featureFlags.x & VK_FLAG_DLSS_ACTIVE) != 0u;
	vec2 rendUV = dlssOn ? clamp(inUV + 0.5 * ubo.jitterParams.xy, vec2(0.0), vec2(1.0)) : inUV;
	float depth = texture(uDepthIn, rendUV).r;
	// Match OpenGL BumpWater glDepthMask(GL_FALSE) so underwater metal spots/overlays pass LEQUAL against seafloor depth
	if (ubo.skyColor.a > 0.5 && texture(uNormalIn, rendUV).w < -2.5) {
		depth = textureLod(uPreWaterDepthIn, rendUV, 0.0).r;
	}
	if (pc.occludeModels != 0u) {
		vec2 dispTexel = 1.0 / max(ubo.renderParams.zw, vec2(1.0));
		bool hitModel = false;
		for (int dy = -1; dy <= 1 && !hitModel; ++dy) {
			for (int dx = -1; dx <= 1; ++dx) {
				vec2 sUV = clamp(rendUV + vec2(float(dx), float(dy)) * dispTexel, vec2(0.0), vec2(1.0));
				float nw = texture(uNormalIn, sUV).w;
				if (nw > 0.02 && nw < 1.5) {
					hitModel = true;
					break;
				}
			}
		}
		gl_FragDepth = hitModel ? 0.0 : depth;
	} else {
		gl_FragDepth = depth;
	}
}
