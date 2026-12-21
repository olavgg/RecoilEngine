#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

/*-------------------------------------------------------------------------
 *
 * vk_hdr_present.frag
 *	  Final HDR composition and display encoding shader (world + 2D UI).
 *
 * Combines two separate layers into the swapchain output format:
 *	  - binding 0 (uHdrScreenIn): the tonemapped 3D world in extended gamma
 *	    2.2 space, converted to nits via pure power-law pow(c, 2.2) so deep
 *	    shadows match SDR displays without toe lift.
 *	  - binding 1 (uHdrUi): the 2D HUD rendered to RGBA8_UNORM, converted
 *	    via exact piecewise IEC sRGB after unpremultiplying alpha (while
 *	    preserving additive glow where ui.rgb > ui.a) so dark panels,
 *	    anti-aliased text, and glowing highlights look clean in HDR.
 *
 * Encodes the combined BT.709 nit signal as HDR10 ST.2084 PQ (BT.2020,
 * hdrMode == 1) or extended linear scRGB (hdrMode == 2), with a simple
 * clamped SDR fallback (hdrMode == 0).
 *
 *-------------------------------------------------------------------------
 */

layout(set = 0, binding = 0) uniform sampler2D uHdrScreenIn;
layout(set = 0, binding = 1) uniform sampler2D uHdrUi;

layout(push_constant) uniform HdrPresentPC {
	float peakNits;
	float uiNits;
	uint hdrMode; // 1 = HDR10_ST2084 (BT.2020 PQ), 2 = EXTENDED_SRGB_LINEAR (scRGB)
	uint pad;
} pc;

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

// Exact BT.709 -> BT.2020 primary matrix (column-major)
const mat3 BT709_TO_BT2020 = mat3(
	0.6274040, 0.0690970, 0.0163916,
	0.3292820, 0.9195400, 0.0880132,
	0.0433136, 0.0113612, 0.8955950
);

// Pure power-law gamma 2.2 EOTF for 3D world (matches real SDR displays & maxGammaPeak without toe lift)
vec3 HdrExtendedGammaToLinear3(vec3 c) {
	return vec3(
		(c.r > 0.0) ? pow(c.r, 2.2) : 0.0,
		(c.g > 0.0) ? pow(c.g, 2.2) : 0.0,
		(c.b > 0.0) ? pow(c.b, 2.2) : 0.0
	);
}

// Exact piecewise IEC sRGB EOTF for 2D UI authored in sRGB (preserves dark charcoal panels & AA edges)
float IecSrgbToLinear(float c) {
	return (c <= 0.04045) ? (max(c, 0.0) / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

vec3 IecSrgbToLinear3(vec3 c) {
	return vec3(IecSrgbToLinear(c.r), IecSrgbToLinear(c.g), IecSrgbToLinear(c.b));
}

// SMPTE ST.2084 PQ OETF (input Y normalized to [0..1] = [0..10000 nits])
vec3 LinearToPQ(vec3 y) {
	const float m1 = 2610.0 / 16384.0;
	const float m2 = 2523.0 / 32.0;
	const float c1 = 3424.0 / 4096.0;
	const float c2 = 2413.0 / 128.0;
	const float c3 = 2392.0 / 128.0;
	vec3 p = vec3(
		(y.r > 0.0) ? pow(y.r, m1) : 0.0,
		(y.g > 0.0) ? pow(y.g, m1) : 0.0,
		(y.b > 0.0) ? pow(y.b, m1) : 0.0
	);
	vec3 q = max((c1 + c2 * p) / (1.0 + c3 * p), vec3(0.0));
	return vec3(
		(q.r > 0.0) ? pow(q.r, m2) : 0.0,
		(q.g > 0.0) ? pow(q.g, m2) : 0.0,
		(q.b > 0.0) ? pow(q.b, m2) : 0.0
	);
}

void main() {
	vec3 s = texture(uHdrScreenIn, inUV).rgb;
	if (any(isnan(s)) || any(isinf(s)))
		s = vec3(0.0);
	s = max(s, vec3(0.0));

	vec4 ui = texture(uHdrUi, inUV);
	if (any(isnan(ui)) || any(isinf(ui)))
		ui = vec4(0.0);
	ui = max(ui, vec4(0.0));
	float uiCov = clamp(ui.a, 0.0, 1.0);

	if (pc.hdrMode == 1u || pc.hdrMode == 2u) {
		vec3 worldNits = min(HdrExtendedGammaToLinear3(s) * pc.uiNits, vec3(pc.peakNits));
		// Unpremultiply covered sRGB UI before IEC EOTF, keeping AdditiveOne excess (ui.rgb > ui.a)
		vec3 covLin = (uiCov > 1e-4)
			? (IecSrgbToLinear3(clamp(min(ui.rgb, vec3(uiCov)) / uiCov, vec3(0.0), vec3(1.0))) * uiCov)
			: vec3(0.0);
		vec3 addLin = IecSrgbToLinear3(max(ui.rgb - vec3(uiCov), vec3(0.0)));
		vec3 bgNits = mix(worldNits, min(worldNits, vec3(pc.uiNits)), smoothstep(0.10, 0.60, uiCov));
		vec3 nits709 = clamp(bgNits * (1.0 - uiCov) + (covLin + addLin) * pc.uiNits, vec3(0.0), vec3(pc.peakNits));

		if (pc.hdrMode == 1u) {
			vec3 nits2020 = max(BT709_TO_BT2020 * nits709, vec3(0.0));
			vec3 y = clamp(nits2020 * 0.0001, vec3(0.0), vec3(1.0));
			outColor = vec4(LinearToPQ(y), 1.0);
		} else {
			outColor = vec4(nits709 * (1.0 / 80.0), 1.0);
		}
	} else {
		outColor = vec4(clamp(s * (1.0 - uiCov) + ui.rgb, vec3(0.0), vec3(1.0)), 1.0);
	}
}
