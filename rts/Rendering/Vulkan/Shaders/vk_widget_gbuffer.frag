#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

// Fills the images behind $map_gbuffer_* and $model_gbuffer_*: display resolution, GL texture origin, no jitter. The
// map and model variants share them, as whoever reads both compares their depths first.

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 4) uniform sampler2D uDepthIn;
layout(set = 1, binding = 5) uniform sampler2D uNormalIn;
layout(set = 1, binding = 9) uniform sampler2D uSceneColor;
layout(set = 1, binding = 10) uniform sampler2D uAlbedoIn;
layout(set = 1, binding = 11) uniform sampler2D uMapDepth; // flipped, from before the widgets drew their ground overlays

const uint DEPTH_OF_SCENE  = 1u; // like OpenGL's G-buffer without what widgets draw between the ground and the units
const uint DEPTH_OF_MODELS = 2u; // everything else is at the far plane, as in $model_gbuffer_zvaltex
layout(constant_id = 0) const uint DEPTH_OUTPUT = 0u;

layout(location = 0) in vec2 inUV;
// CVkRenderer::WidgetGbufferOutput. Only the ones that are in use have an attachment.
layout(location = 0) out vec4 outNorm;
layout(location = 1) out vec4 outDiff;
layout(location = 2) out vec4 outEmit;
layout(location = 3) out vec4 outMisc;

void main() {
	bool dlssOn = (ubo.featureFlags.x & VK_FLAG_DLSS_ACTIVE) != 0u;
	vec2 uv = vec2(inUV.x, 1.0 - inUV.y);
	if (dlssOn)
		uv = clamp(uv + 0.5 * ubo.jitterParams.xy, vec2(0.0), vec2(1.0));
	vec4 normal = textureLod(uNormalIn, uv, 0.0);
	vec4 albedo = textureLod(uAlbedoIn, uv, 0.0);
	bool direct = (ubo.featureFlags.x & VK_FLAG_WIDGET_GBUFFER) != 0u;
	bool isProjectile = direct && normal.w > 1.3; // OpenGL draws rockets and flying wreckage after its G-buffer
	bool isModel = normal.w > 0.02 && !isProjectile;
	bool isMap = normal.w < -0.5;
	bool isUnit = isModel && normal.w < 1.1; // see VK_FLAG_WIDGET_GBUFFER
	gl_FragDepth = 1.0;
	if ((DEPTH_OUTPUT != 0u && isModel) || (DEPTH_OUTPUT == DEPTH_OF_SCENE && isProjectile))
		gl_FragDepth = textureLod(uDepthIn, uv, 0.0).r;
	else if (DEPTH_OUTPUT == DEPTH_OF_SCENE)
		gl_FragDepth = textureLod(uMapDepth, inUV, 0.0).r;

	outNorm = outDiff = outEmit = outMisc = vec4(0.0);
	if (isModel || isMap) {
		outNorm = vec4(normalize(normal.xyz) * 0.5 + 0.5, 1.0);
		outDiff = vec4(isMap ? albedo.rgb : clamp(textureLod(uSceneColor, uv, 0.0).rgb, 0.0, 1.0), 1.0);
	}
	if (isProjectile) { // stands in for the ground behind it
		outNorm = vec4(0.5, 1.0, 0.5, 1.0);
		outDiff = vec4(vec3(0.3), 1.0);
	}
	if (dot(normal.xyz, normal.xyz) < 0.01 && textureLod(uDepthIn, uv, 0.0).r < 0.9999) { // vk_map_extension.frag
		outNorm = vec4(0.5, 1.0, 0.5, 1.0);
		outDiff = vec4(clamp(albedo.rgb, 0.0, 1.0), 1.0);
	}
	if (isModel) {
		float emissiveness = clamp((length(normal.xyz) - 1.0) * 0.25, 0.0, 1.0);
		outEmit = vec4(direct ? albedo.rgb : min(albedo.rgb * emissiveness * 2.0, vec3(1.0)), 1.0);
		if (direct && isUnit)
			outMisc = vec4(albedo.a, 1.0, (normal.w - 0.05) / 0.95, 1.0);
	}
}
