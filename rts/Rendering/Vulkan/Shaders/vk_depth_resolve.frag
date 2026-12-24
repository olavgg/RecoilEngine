#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 3) uniform sampler2D uPreWaterDepthIn;
layout(set = 1, binding = 4) uniform sampler2D uDepthIn;
layout(set = 1, binding = 5) uniform sampler2D uNormalIn;
layout(set = 1, binding = 8) uniform sampler2D uResolvedDepth; // earlier result of this shader, flipped and with models

const uint RESOLVE_MODELS_NEAR = 1u; // models write 0.0, so ground overlays never cover them
const uint RESOLVE_MODELS_FAR  = 2u; // models write 1.0, matching the map-only G-buffer depth
const uint RESOLVE_REPROJECT   = 4u; // generated frame: the G-buffer still holds the last rendered camera
const uint RESOLVE_FLIP_Y      = 8u; // GL texture origin, for sampling by LuaUI shaders
const uint RESOLVE_REUSE       = 16u; // take the depth from uResolvedDepth
const uint RESOLVE_GRASS       = 128u; // with RESOLVE_MODELS_NEAR, but grass can cover the feet of models
const uint RESOLVE_ONLY_MODELS = 256u; // the rest writes 1.0, matching the model G-buffer depth

// Fixed per pipeline, so that the common passes don't carry the code of the others
layout(constant_id = 0) const uint RESOLVE_FLAGS = 0u;

layout(push_constant) uniform DepthResolvePC {
	mat4 reprojection; // the rendered frame's clip space to this one's, with RESOLVE_REUSE the other way
	uint flags;        // only RESOLVE_REPROJECT
} pc;

layout(location = 0) in vec2 inUV;

const float GRASS_HEIGHT = 16.0;

bool IsInGrass(vec2 uv, float depth) {
	uint heightSlot = ubo.featureFlags.z;
	if (heightSlot < 4u)
		return false;
	vec3 wp = ReconstructWorldPos(uv, depth, ubo.invViewProj);
	return wp.y < textureLod(uBindlessTex[heightSlot], wp.xz / ubo.mapSize.xy, 0.0).r + GRASS_HEIGHT;
}

float ResolveDepth(sampler2D depthTex, vec2 srcUV, vec2 jitterUV) {
	float depth = SampleSceneDepth(depthTex, srcUV + jitterUV);
	if ((pc.flags & RESOLVE_REPROJECT) != 0u && depth < 0.9999) {
		vec4 clip = pc.reprojection * vec4(srcUV * 2.0 - 1.0, depth, 1.0);
		if (clip.w > 1e-5)
			depth = clamp(clip.z / clip.w, 0.0, 1.0);
	}
	return depth;
}

void main() {
	const uint RESOLVE_MODELS = RESOLVE_MODELS_NEAR | RESOLVE_MODELS_FAR;
	bool reuse = (RESOLVE_FLAGS & RESOLVE_REUSE) != 0u;
	if (reuse && (RESOLVE_FLAGS & (RESOLVE_MODELS | RESOLVE_ONLY_MODELS)) == 0u) {
		gl_FragDepth = textureLod(uResolvedDepth, vec2(inUV.x, 1.0 - inUV.y), 0.0).r;
		return;
	}

	bool dlssOn = (ubo.featureFlags.x & VK_FLAG_DLSS_ACTIVE) != 0u;
	vec2 jitterUV = dlssOn ? 0.5 * ubo.jitterParams.xy : vec2(0.0);
	vec2 uv = ((RESOLVE_FLAGS & RESOLVE_FLIP_Y) != 0u) ? vec2(inUV.x, 1.0 - inUV.y) : inUV;

	vec2 srcUV = uv;
	float depth;
	if (reuse) {
		depth = textureLod(uResolvedDepth, vec2(uv.x, 1.0 - uv.y), 0.0).r;
		if ((pc.flags & RESOLVE_REPROJECT) != 0u && depth < 0.9999) {
			vec4 clip = pc.reprojection * vec4(uv * 2.0 - 1.0, depth, 1.0);
			srcUV = (clip.w > 1e-5) ? (clip.xy / clip.w) * 0.5 + 0.5 : uv;
		}
	} else if ((pc.flags & RESOLVE_REPROJECT) != 0u) {
		ReprojectRenderedDepth(uDepthIn, uv, jitterUV, pc.reprojection, srcUV, depth);
	}
	vec2 rendUV = clamp(srcUV + jitterUV, vec2(0.0), vec2(1.0));
	float centerNw = textureLod(uNormalIn, rendUV, 0.0).w;
	if (!reuse) {
		// Match OpenGL BumpWater glDepthMask(GL_FALSE) so underwater metal spots/overlays pass LEQUAL against seafloor depth
		if (ubo.skyColor.a > 0.5 && centerNw < -2.5) {
			if ((pc.flags & RESOLVE_REPROJECT) != 0u)
				ReprojectRenderedDepth(uPreWaterDepthIn, uv, jitterUV, pc.reprojection, srcUV, depth);
			depth = ResolveDepth(uPreWaterDepthIn, srcUV, jitterUV);
		} else {
			depth = ResolveDepth(uDepthIn, srcUV, jitterUV);
		}
	}
	if ((RESOLVE_FLAGS & (RESOLVE_MODELS | RESOLVE_ONLY_MODELS)) != 0u) {
		bool hitModel = (centerNw > 0.02);
		vec2 modelUV = uv;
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
				if (nw > 0.02) {
					hitModel = true;
					modelUV += offs[i] * dispTexel;
					break;
				}
			}
		}
		bool inGrass = false;
		if ((RESOLVE_FLAGS & RESOLVE_GRASS) != 0u && hitModel) {
			float modelDepth = textureLod(uResolvedDepth, vec2(modelUV.x, 1.0 - modelUV.y), 0.0).r;
			inGrass = modelDepth > 0.0 && IsInGrass(modelUV, modelDepth);
		}
		bool isProjectile = (ubo.featureFlags.x & VK_FLAG_WIDGET_GBUFFER) != 0u && centerNw > 1.3;
		if ((RESOLVE_FLAGS & RESOLVE_ONLY_MODELS) != 0u)
			depth = (hitModel && !isProjectile) ? depth : 1.0;
		else if (hitModel && !inGrass && !(isProjectile && (RESOLVE_FLAGS & RESOLVE_MODELS_FAR) != 0u)) // see vk_widget_gbuffer.frag
			depth = ((RESOLVE_FLAGS & RESOLVE_MODELS_NEAR) != 0u) ? 0.0 : 1.0;
	}
	gl_FragDepth = depth;
}
