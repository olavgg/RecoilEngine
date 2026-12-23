#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inSTangent;
layout(location = 4) in vec4 inUV;
layout(location = 5) in uvec3 inBonesInfo;

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(std430, set = 1, binding = 1) readonly buffer TransformBuf { Transform transforms[]; };
layout(std430, set = 1, binding = 2) readonly buffer InstanceBuf { ModelInstance instances[]; };

// Attributes are what limits the throughput of small triangles. What is the same for the whole instance,
// the fragment shader reads from InstanceBuf.
invariant gl_Position; // drawn twice, see vk_model_depth.frag

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outWorldNormal;
layout(location = 2) out vec3 outWorldTangent;
layout(location = 3) out vec4 outUvAoHeight; // z = vertex ambient occlusion, w = height in the model [0..1]
layout(location = 4) out flat uint outInstanceAndPiece; // low half = index into InstanceBuf, high half = piece
#ifdef MOTION_VECTORS
layout(location = 5) out vec3 outPrevWorldPos;
#endif

uint UnpackByte(uint v, uint idx) { return (v >> (8u * idx)) & 0xFFu; }

void EvalSkinned(
	ModelInstance inst, float interpAlpha,
	out vec3 outWp, out vec3 outWn, out vec3 outWt, out float outModelY, out bool visible
) {
	bool isStatic = (inst.flags & 2u) != 0u;
	uint bID0 = UnpackByte(inBonesInfo.x, 0u) + (UnpackByte(inBonesInfo.z, 0u) << 8u);

	Transform pieceTx = isStatic
		? transforms[inst.bposeOffset + bID0]
		: LerpTransform(
			transforms[inst.matOffset + 2u * (1u + bID0) + 0u],
			transforms[inst.matOffset + 2u * (1u + bID0) + 1u],
			interpAlpha
		);

	visible = (pieceTx.trSc.w > 0.0);
	float w0 = float(UnpackByte(inBonesInfo.y, 0u)) / 255.0;

	vec3 localPos = inPos;
	if ((inst.flags & 0x31u) == 0x11u)
		localPos = ApplyTreeVariation(inPos, -inst.buildProgress - 1.0, (inst.flags & 0x40u) != 0u, ubo.cameraRight.w);
	// Ray tracing uses undisplaced geometry, which would shadow displaced surfaces
	if (VK_UNIT_KIND(inst.wreck) != 0u && (ubo.featureFlags.x & VK_FLAG_RTX_PATHTRACING) == 0u)
		localPos = ApplyDamageDisplacement(inPos, UnitHealthFraction(inst.flags, inst.buildProgress), VK_UNIT_IS_SCAV(inst.wreck) ? 0.4 : 0.0, float(inst.wreck.w & 0xFFFFu));
	vec3 msPos = ApplyTransformPos(pieceTx, localPos);
	vec3 msNrm = ApplyTransformDir(pieceTx, inNormal);
	vec3 msTan = ApplyTransformDir(pieceTx, inSTangent);

	if (!isStatic && w0 < 0.999) {
		msPos *= w0;
		msNrm *= w0;
		msTan *= w0;
		Transform bpose0 = transforms[inst.bposeOffset + bID0];
		for (uint bi = 1u; bi < 3u; ++bi) {
			uint bID = UnpackByte(inBonesInfo.x, bi) + (UnpackByte(inBonesInfo.z, bi) << 8u);
			float w = float(UnpackByte(inBonesInfo.y, bi)) / 255.0;
			if (bID == 0xFFFFu || w <= 0.0) continue;
			Transform bposeInv = InvertTransformAffine(transforms[inst.bposeOffset + bID]);
			Transform boneTx = LerpTransform(
				transforms[inst.matOffset + 2u * (1u + bID) + 0u],
				transforms[inst.matOffset + 2u * (1u + bID) + 1u],
				interpAlpha
			);
			Transform skinTx = ApplyTransformChain(boneTx, ApplyTransformChain(bposeInv, bpose0));
			msPos += ApplyTransformPos(skinTx, localPos) * w;
			msNrm += ApplyTransformDir(skinTx, inNormal) * w;
			msTan += ApplyTransformDir(skinTx, inSTangent) * w;
		}
	}

	if (inst.buildProgress > -0.5 && inst.buildProgress < 0.999) {
		// Exact cus_gl4.vert.glsl:537 lift prevents z-fighting with engine build preview ghosts
		msPos.y += 0.5 * (1.0 - smoothstep(0.95, 1.0, inst.buildProgress));
	}
	outModelY = msPos.y;
	if ((inst.flags & 1u) != 0u && inst.effects.w > 0.0)
		msPos *= inst.effects.w;

	Transform worldTx = (inst.flags & 6u) == 2u
		? transforms[inst.matOffset]
		: LerpTransform(transforms[inst.matOffset + 0u], transforms[inst.matOffset + 1u], interpAlpha);
	outWp = ApplyTransformPos(worldTx, msPos);
	outWn = normalize(ApplyTransformDir(worldTx, msNrm));
	outWt = ApplyTransformDir(worldTx, msTan);
}

// cus_gl4.vert.glsl's OPTION_TREADS: scrolls the track rectangles of the factions' texture atlases
vec2 ScrollTreads(vec2 uv, uint unitKind, float speed) {
	vec2 px = vec2(uv.x, 1.0 - uv.y) * 4096.0;
	if (speed > 0.5)
		speed = max(3.0, speed);
	float offset = mod(ubo.cameraRight.w, 8.0) * speed;
	#define IN_RECT(left, top, width, height) (px.x >= (left) && px.x <= (left) + (width) && px.y >= (top) && px.y <= (top) + (height))
	float shift = 0.0;
	if (unitKind == VK_UNIT_ARM) {
		if (IN_RECT(2573.0, 1548.0, 498.0, 82.0))
			shift = mod(offset * 4.0, 12.0);
		else if (IN_RECT(2572.0, 1631.0, 500.0, 132.0))
			shift = mod(offset * 4.0, 20.0);
	} else if (unitKind == VK_UNIT_CORE) {
		if (IN_RECT(3042.0, 3839.0, 1054.0, 257.0))
			shift = mod(offset * -6.0, 56.0);
		else if (IN_RECT(192.0, 636.0, 511.0, 68.0))
			shift = mod(offset * 3.0, 24.0);
		else if (IN_RECT(189.0, 705.0, 506.0, 94.0))
			shift = mod(offset * 3.0, 28.0);
	} else if (unitKind == VK_UNIT_LEG) {
		if (IN_RECT(2613.0, 768.0, 660.0, 404.0))
			shift = mod(offset * -6.0, 55.0);
	}
	#undef IN_RECT
	return vec2(uv.x + shift / 4096.0, uv.y);
}

void main() {
	ModelInstance inst = instances[gl_InstanceIndex];
	vec3 worldPos, worldNormal, worldTangent;
	float modelY;
	bool visible;
	EvalSkinned(inst, ubo.sunAmbientModel.a, worldPos, worldNormal, worldTangent, modelY, visible);
	if (!visible) {
		gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
		return;
	}

#ifdef MOTION_VECTORS
	outPrevWorldPos = worldPos;
	const uint needMotion = VK_FLAG_DLSS_ACTIVE | VK_FLAG_RTX_SHADOWS | VK_FLAG_RTX_GI | VK_FLAG_RTX_PATHTRACING | VK_FLAG_FRAMEGEN_ACTIVE;
	if ((ubo.featureFlags.x & needMotion) != 0u) {
		vec3 prevNormal, prevTangent;
		float prevModelY;
		EvalSkinned(inst, ubo.sunSpecularModel.a, outPrevWorldPos, prevNormal, prevTangent, prevModelY, visible);
	}
#endif

	outWorldPos = worldPos;
	outWorldNormal = worldNormal;
	outWorldTangent = worldTangent;
	outUvAoHeight = vec4(inUV.xy, 1.0, clamp(modelY / max(1.0, inst.teamColor.a), 0.0, 1.0));
	uint unitKind = VK_UNIT_KIND(inst.wreck);
	if (unitKind != 0u) {
		outUvAoHeight.xy = ScrollTreads(inUV.xy, unitKind, inst.effects.w);
		outUvAoHeight.z = clamp(fract(inUV.x * 16384.0), 0.1, 1.0);
	}
	uint piece = UnpackByte(inBonesInfo.x, 0u) + (UnpackByte(inBonesInfo.z, 0u) << 8u);
	outInstanceAndPiece = uint(gl_InstanceIndex) | (piece << 16u);
	gl_Position = (((inst.flags & 8u) != 0u) ? ubo.unjitteredViewProj : ubo.viewProj) * vec4(worldPos, 1.0);
}
