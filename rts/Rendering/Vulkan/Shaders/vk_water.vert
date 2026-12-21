#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec4 outCurrClip;
layout(location = 2) out vec4 outPrevClip;
layout(location = 3) out vec4 outTex0;
layout(location = 4) out vec4 outTex1;
layout(location = 5) out vec4 outTex2;
layout(location = 6) out vec4 outTex3;
layout(location = 7) out vec4 outTex4;

void main() {
	const uint GRID = 32u;
	const uint INNER_VERTS = GRID * GRID * 6u;
	const vec2 quadCorners[6] = vec2[6](
		vec2(0.0, 0.0), vec2(0.0, 1.0), vec2(1.0, 0.0),
		vec2(0.0, 1.0), vec2(1.0, 1.0), vec2(1.0, 0.0)
	);

	vec2 mapSz = ubo.mapSize.xy;
	vec2 xz;
	uint vIdx = uint(gl_VertexIndex);
	if (vIdx < INNER_VERTS) {
		uint cell = vIdx / 6u;
		uint corner = vIdx - cell * 6u;
		uint cx = cell % GRID;
		uint cz = cell / GRID;
		vec2 uv = (vec2(float(cx), float(cz)) + quadCorners[corner]) / float(GRID);
		xz = uv * mapSz;
	} else {
		// 4 endless-ocean horizon apron quads surrounding [0, mapSz] out to 9x map extent
		uint aIdx = vIdx - INNER_VERTS;
		uint quad = aIdx / 6u;
		uint corner = aIdx - quad * 6u;
		vec2 c = quadCorners[corner];
		float ext = 8.0;
		if (quad == 0u) {
			// North
			xz = vec2(mix(-ext * mapSz.x, (1.0 + ext) * mapSz.x, c.x), mix(-ext * mapSz.y, 0.0, c.y));
		} else if (quad == 1u) {
			// South
			xz = vec2(mix(-ext * mapSz.x, (1.0 + ext) * mapSz.x, c.x), mix(mapSz.y, (1.0 + ext) * mapSz.y, c.y));
		} else if (quad == 2u) {
			// West
			xz = vec2(mix(-ext * mapSz.x, 0.0, c.x), mix(0.0, mapSz.y, c.y));
		} else {
			// East
			xz = vec2(mix(mapSz.x, (1.0 + ext) * mapSz.x, c.x), mix(0.0, mapSz.y, c.y));
		}
	}

	vec3 wp = vec3(xz.x, 0.0, xz.y);

	// Exact BumpWaterVS.glsl texture coordinate generation
	vec4 tex0 = ubo.waterTexGenPlane * wp.xzxz;
	float fstart = ubo.waterPerlin.x;
	float f      = ubo.waterPerlin.y;
	float frame  = ubo.waterLighting.w;
	vec2 windVec = ubo.waterProjParams.zw;

	outTex0 = tex0;
	outTex1.xy = (vec2(-1.0, -1.0) + tex0.zw + 0.75) * fstart           + frame * windVec;
	outTex1.zw = (vec2(-1.0,  1.0) + tex0.zw + 0.50) * fstart * f       - frame * windVec;
	outTex2.xy = (vec2( 1.0, -1.0) + tex0.zw + 0.25) * fstart * f * f   + frame * windVec;
	outTex2.zw = (vec2( 1.0,  1.0) + tex0.zw + 0.00) * fstart * f * f * f + frame * windVec;
	outTex3.xy = tex0.zw * 160.0 + frame * 2.5;
	outTex3.zw = tex0.zw *  90.0 - frame * 2.0;
	outTex4.xy = tex0.zw * 2.0;
	outTex4.zw = tex0.zw * 6.0 + frame * 0.37;

	outWorldPos = wp;
	outCurrClip = ubo.unjitteredViewProj * vec4(wp, 1.0);
	outPrevClip = ubo.prevViewProj * vec4(wp, 1.0);
	gl_Position = ubo.viewProj * vec4(wp, 1.0);
}
