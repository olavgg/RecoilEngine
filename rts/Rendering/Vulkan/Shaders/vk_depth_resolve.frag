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
	float depth = textureLod(uDepthIn, rendUV, 0.0).r;
	float centerNw = textureLod(uNormalIn, rendUV, 0.0).w;
	// Match OpenGL BumpWater glDepthMask(GL_FALSE) so underwater metal spots/overlays pass LEQUAL against seafloor depth
	if (ubo.skyColor.a > 0.5 && centerNw < -2.5) {
		depth = textureLod(uPreWaterDepthIn, rendUV, 0.0).r;
	}
	if (pc.occludeModels != 0u) {
		bool hitModel = (centerNw > 0.02 && centerNw < 1.5);
		bool needCrossDilate = dlssOn || any(notEqual(ubo.renderParams.xy, ubo.renderParams.zw));
		if (!hitModel && needCrossDilate) {
			// Cross dilation needed when DLSS jitter or sub-native render scale (Low/Medium) upscales gNormal
			vec2 dispTexel = 1.0 / max(ubo.renderParams.zw, vec2(1.0));
			const vec2 offs[4] = vec2[4](
				vec2(-1.0, 0.0), vec2(1.0, 0.0), vec2(0.0, -1.0), vec2(0.0, 1.0)
			);
			for (int i = 0; i < 4; ++i) {
				vec2 sUV = clamp(rendUV + offs[i] * dispTexel, vec2(0.0), vec2(1.0));
				float nw = textureLod(uNormalIn, sUV, 0.0).w;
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
