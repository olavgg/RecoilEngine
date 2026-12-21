#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];

layout(push_constant) uniform UiPush {
	mat4 mvp;
	vec4 colorMod;
	vec4 srcClamp;
	uint texSlot;
	uint mode;
	uint flags;
	float alphaRef;
} pc;

layout(location = 0) in vec2 vUV;
layout(location = 1) in vec4 vColor;

layout(location = 0) out vec4 outColor;

// pc.mode:
//   0 = Solid colored primitive (no texture)
//   1 = Standard textured RGBA (texture * vColor)
//   2 = Font single-channel R8 alpha with texel-space UVs (vUV / textureSize)
//   3 = Font RGBA color glyphs with texel-space UVs (vUV / textureSize)
//   4 = Single-channel R8 alpha with normalized [0..1] UVs
//   5 = Clamped LOD-0 sample (TextureRenderAtlas mip generation)
//   6 = Premultiplied alpha RGBA (RmlUi: tex.rgb already premultiplied by tex.a, tinted by vColor)
//   7 = PIP minimap LOS/radar darkening mask (srcClamp = losScale, showRadar, radSlot)
void main() {
	vec4 c = vColor;
	if (pc.mode == 1u) {
		c *= texture(uBindlessTex[nonuniformEXT(pc.texSlot)], vUV);
	} else if (pc.mode == 2u) {
		vec2 ts = max(vec2(textureSize(uBindlessTex[nonuniformEXT(pc.texSlot)], 0)), vec2(1.0));
		float a = texture(uBindlessTex[nonuniformEXT(pc.texSlot)], vUV / ts).r;
		c = vec4(vColor.rgb, vColor.a * a);
	} else if (pc.mode == 3u) {
		vec2 ts = max(vec2(textureSize(uBindlessTex[nonuniformEXT(pc.texSlot)], 0)), vec2(1.0));
		c *= texture(uBindlessTex[nonuniformEXT(pc.texSlot)], vUV / ts);
	} else if (pc.mode == 4u) {
		float a = texture(uBindlessTex[nonuniformEXT(pc.texSlot)], vUV).r;
		c = vec4(vColor.rgb, vColor.a * a);
	} else if (pc.mode == 5u) {
		vec2 clampedUv = clamp(vUV, pc.srcClamp.xy, pc.srcClamp.zw);
		c = textureLod(uBindlessTex[nonuniformEXT(pc.texSlot)], clampedUv, 0.0) * vColor;
	} else if (pc.mode == 6u) {
		vec4 t = texture(uBindlessTex[nonuniformEXT(pc.texSlot)], vUV);
		c = t * vColor;
	} else if (pc.mode == 7u) {
		float losVal = texture(uBindlessTex[nonuniformEXT(pc.texSlot)], vUV).r;
		uint radSlot = uint(pc.srcClamp.z + 0.5);
		float radVal = (radSlot >= 4u) ? texture(uBindlessTex[nonuniformEXT(radSlot)], vUV).r : 1.0;
		float darken = (1.0 - losVal) * pc.srcClamp.x * 0.28;
		if (pc.srcClamp.y > 0.5 && losVal < 0.2 && radVal < 0.2)
			darken += pc.srcClamp.x * 0.10;
		c = vec4(darken, darken, darken, 1.0);
	}

	if ((pc.flags & 2u) != 0u) {
		uint alphaOp = (pc.flags >> 2u) & 7u;
		bool pass = true;
		if (alphaOp == 0u)      pass = (c.a >  pc.alphaRef); // GL_GREATER (default)
		else if (alphaOp == 1u) pass = (c.a <  pc.alphaRef); // GL_LESS
		else if (alphaOp == 2u) pass = (c.a <= pc.alphaRef); // GL_LEQUAL
		else if (alphaOp == 3u) pass = (c.a == pc.alphaRef); // GL_EQUAL
		else if (alphaOp == 4u) pass = (c.a >= pc.alphaRef); // GL_GEQUAL
		else if (alphaOp == 5u) pass = (c.a != pc.alphaRef); // GL_NOTEQUAL
		else if (alphaOp == 6u) pass = false;                // GL_NEVER
		if (!pass)
			discard;
	}

	outColor = c;
}
