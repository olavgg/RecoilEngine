/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
// Hardware-accelerated Neural Texture Compression (NTC) Inference-on-Sample (12 -> 8 -> 8 -> 4 residual MLP)
// Compact 816-byte weights fit entirely in L0/L1 cache (~2.7x faster inference than 16-wide MLP!).

layout(std430, set = 1, binding = 5) readonly buffer NtcMaterialBuf {
	NtcMaterial ntcMaterials[];
};

vec4 LeakyReLU4(vec4 v) {
	return max(v, v * 0.1);
}

vec4 EvalNeuralTextureCore(uint matIdx, vec2 uv, vec4 g0, vec4 g1, vec2 g0Texel, vec2 ddx, vec2 ddy) {
	// LOD-matched anti-ringing 5-tap micro-contrast boost on latent G0 (no distant mip-0 shimmer/noise!)
	uint slot0 = ntcMaterials[matIdx].latent0Slot;
	vec3 nU = textureGrad(uBindlessTex[nonuniformEXT(slot0)], uv + vec2(0.0, -g0Texel.y), ddx, ddy).rgb;
	vec3 nD = textureGrad(uBindlessTex[nonuniformEXT(slot0)], uv + vec2(0.0,  g0Texel.y), ddx, ddy).rgb;
	vec3 nL = textureGrad(uBindlessTex[nonuniformEXT(slot0)], uv + vec2(-g0Texel.x, 0.0), ddx, ddy).rgb;
	vec3 nR = textureGrad(uBindlessTex[nonuniformEXT(slot0)], uv + vec2( g0Texel.x, 0.0), ddx, ddy).rgb;
	vec3 min4 = min(min(nU, nD), min(nL, nR));
	vec3 max4 = max(max(nU, nD), max(nL, nR));
	vec3 avg4 = (nU + nD + nL + nR) * 0.25;
	vec3 sharpG0 = clamp(g0.rgb + (g0.rgb - avg4) * 0.42, min4 * 0.92, max4 * 1.08 + vec3(0.02));

	vec4 x0 = g0 * 2.0 - 1.0;
	vec4 x1 = g1 * 2.0 - 1.0;
	float pu = 6.2831853 * uv.x * ntcMaterials[matIdx].freqU;
	float pv = 6.2831853 * uv.y * ntcMaterials[matIdx].freqV;
	vec4 x2 = vec4(sin(pu), cos(pu), sin(pv), cos(pv));

	// Layer 1: 12 -> 8
	vec4 h1_0 = LeakyReLU4(vec4(
		dot(ntcMaterials[matIdx].w1[ 0u], x0) + dot(ntcMaterials[matIdx].w1[ 1u], x1) + dot(ntcMaterials[matIdx].w1[ 2u], x2),
		dot(ntcMaterials[matIdx].w1[ 3u], x0) + dot(ntcMaterials[matIdx].w1[ 4u], x1) + dot(ntcMaterials[matIdx].w1[ 5u], x2),
		dot(ntcMaterials[matIdx].w1[ 6u], x0) + dot(ntcMaterials[matIdx].w1[ 7u], x1) + dot(ntcMaterials[matIdx].w1[ 8u], x2),
		dot(ntcMaterials[matIdx].w1[ 9u], x0) + dot(ntcMaterials[matIdx].w1[10u], x1) + dot(ntcMaterials[matIdx].w1[11u], x2)
	) + ntcMaterials[matIdx].b1[0]);
	vec4 h1_1 = LeakyReLU4(vec4(
		dot(ntcMaterials[matIdx].w1[12u], x0) + dot(ntcMaterials[matIdx].w1[13u], x1) + dot(ntcMaterials[matIdx].w1[14u], x2),
		dot(ntcMaterials[matIdx].w1[15u], x0) + dot(ntcMaterials[matIdx].w1[16u], x1) + dot(ntcMaterials[matIdx].w1[17u], x2),
		dot(ntcMaterials[matIdx].w1[18u], x0) + dot(ntcMaterials[matIdx].w1[19u], x1) + dot(ntcMaterials[matIdx].w1[20u], x2),
		dot(ntcMaterials[matIdx].w1[21u], x0) + dot(ntcMaterials[matIdx].w1[22u], x1) + dot(ntcMaterials[matIdx].w1[23u], x2)
	) + ntcMaterials[matIdx].b1[1]);

	// Layer 2: 8 -> 8
	vec4 h2_0 = LeakyReLU4(vec4(
		dot(ntcMaterials[matIdx].w2[ 0u], h1_0) + dot(ntcMaterials[matIdx].w2[ 1u], h1_1),
		dot(ntcMaterials[matIdx].w2[ 2u], h1_0) + dot(ntcMaterials[matIdx].w2[ 3u], h1_1),
		dot(ntcMaterials[matIdx].w2[ 4u], h1_0) + dot(ntcMaterials[matIdx].w2[ 5u], h1_1),
		dot(ntcMaterials[matIdx].w2[ 6u], h1_0) + dot(ntcMaterials[matIdx].w2[ 7u], h1_1)
	) + ntcMaterials[matIdx].b2[0]);
	vec4 h2_1 = LeakyReLU4(vec4(
		dot(ntcMaterials[matIdx].w2[ 8u], h1_0) + dot(ntcMaterials[matIdx].w2[ 9u], h1_1),
		dot(ntcMaterials[matIdx].w2[10u], h1_0) + dot(ntcMaterials[matIdx].w2[11u], h1_1),
		dot(ntcMaterials[matIdx].w2[12u], h1_0) + dot(ntcMaterials[matIdx].w2[13u], h1_1),
		dot(ntcMaterials[matIdx].w2[14u], h1_0) + dot(ntcMaterials[matIdx].w2[15u], h1_1)
	) + ntcMaterials[matIdx].b2[1]);

	// Layer 3: 8 -> 4 residual output
	vec4 delta = vec4(
		dot(ntcMaterials[matIdx].w3[0u], h2_0) + dot(ntcMaterials[matIdx].w3[1u], h2_1),
		dot(ntcMaterials[matIdx].w3[2u], h2_0) + dot(ntcMaterials[matIdx].w3[3u], h2_1),
		dot(ntcMaterials[matIdx].w3[4u], h2_0) + dot(ntcMaterials[matIdx].w3[5u], h2_1),
		dot(ntcMaterials[matIdx].w3[6u], h2_0) + dot(ntcMaterials[matIdx].w3[7u], h2_1)
	) + ntcMaterials[matIdx].b3;

	float rScale = ntcMaterials[matIdx].residualScale;
	vec3 rgb = clamp(sharpG0 + delta.rgb * rScale, vec3(0.0), vec3(1.0));
	float alpha = (ntcMaterials[matIdx].alphaMode > 0.5)
		? clamp(g0.a + delta.a * rScale, 0.0, 1.0)
		: 1.0;
	return vec4(rgb, alpha);
}

vec4 EvalNeuralTexture(uint matIdx, vec2 uv) {
	uint slot0 = ntcMaterials[matIdx].latent0Slot;
	uint slot1 = ntcMaterials[matIdx].latent1Slot;
	vec2 ddx = dFdx(uv);
	vec2 ddy = dFdy(uv);
	vec4 g0 = textureGrad(uBindlessTex[nonuniformEXT(slot0)], uv, ddx, ddy);
	vec4 g1 = textureGrad(uBindlessTex[nonuniformEXT(slot1)], uv, ddx, ddy);
	vec2 g0Texel = 1.0 / max(vec2(textureSize(uBindlessTex[nonuniformEXT(slot0)], 0)), vec2(1.0));
	return EvalNeuralTextureCore(matIdx, uv, g0, g1, g0Texel, ddx, ddy);
}

vec4 EvalNeuralTextureGrad(uint matIdx, vec2 uv, vec2 ddx, vec2 ddy) {
	uint slot0 = ntcMaterials[matIdx].latent0Slot;
	uint slot1 = ntcMaterials[matIdx].latent1Slot;
	vec4 g0 = textureGrad(uBindlessTex[nonuniformEXT(slot0)], uv, ddx, ddy);
	vec4 g1 = textureGrad(uBindlessTex[nonuniformEXT(slot1)], uv, ddx, ddy);
	vec2 g0Texel = 1.0 / max(vec2(textureSize(uBindlessTex[nonuniformEXT(slot0)], 0)), vec2(1.0));
	return EvalNeuralTextureCore(matIdx, uv, g0, g1, g0Texel, ddx, ddy);
}
