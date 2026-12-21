#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#include "vk_common.glsl"

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inSTangent;
layout(location = 3) in vec3 inTTangent;
layout(location = 4) in vec4 inUV;
layout(location = 5) in uvec3 inBonesInfo;
layout(location = 6) in vec4 inColor;

layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(std430, set = 1, binding = 1) readonly buffer TransformBuf { Transform transforms[]; };
layout(std430, set = 1, binding = 2) readonly buffer InstanceBuf { ModelInstance instances[]; };

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outWorldNormal;
layout(location = 2) out vec2 outUV;
layout(location = 3) out vec4 outTeamColor;
layout(location = 4) out flat uvec4 outTexAndFlags; // x=tex1, y=tex2, z=normalTex, w=ntcMatId
layout(location = 5) out vec4 outCurrClip;
layout(location = 6) out vec4 outPrevClip;
layout(location = 7) out vec3 outWorldSTangent;
layout(location = 8) out vec3 outWorldTTangent;
layout(location = 9) out vec2 outBuildData; // x = buildProgress (-1=built, 0..1=building), y = normHeight [0..1]

uint UnpackByte(uint v, uint idx) { return (v >> (8u * idx)) & 0xFFu; }

void EvalSkinned(
	ModelInstance inst, float interpAlpha,
	out vec3 outWp, out vec3 outWn, out vec3 outWt, out vec3 outWb, out float outModelY, out bool visible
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

	vec3 msPos = ApplyTransformPos(pieceTx, inPos);
	vec3 msNrm = ApplyTransformDir(pieceTx, inNormal);
	vec3 msTan = ApplyTransformDir(pieceTx, inSTangent);
	vec3 msBit = ApplyTransformDir(pieceTx, inTTangent);

	if (!isStatic && w0 < 0.999) {
		msPos *= w0;
		msNrm *= w0;
		msTan *= w0;
		msBit *= w0;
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
			msPos += ApplyTransformPos(skinTx, inPos) * w;
			msNrm += ApplyTransformDir(skinTx, inNormal) * w;
			msTan += ApplyTransformDir(skinTx, inSTangent) * w;
			msBit += ApplyTransformDir(skinTx, inTTangent) * w;
		}
	}

	if (inst.buildProgress > -0.5 && inst.buildProgress < 0.999) {
		// Exact cus_gl4.vert.glsl:537 lift prevents z-fighting with engine build preview ghosts
		msPos.y += 0.5 * (1.0 - smoothstep(0.95, 1.0, inst.buildProgress));
	}
	outModelY = msPos.y;

	Transform worldTx = isStatic
		? transforms[inst.matOffset]
		: LerpTransform(transforms[inst.matOffset + 0u], transforms[inst.matOffset + 1u], interpAlpha);
	outWp = ApplyTransformPos(worldTx, msPos);
	outWn = normalize(ApplyTransformDir(worldTx, msNrm));
	outWt = ApplyTransformDir(worldTx, msTan);
	outWb = ApplyTransformDir(worldTx, msBit);
}

void main() {
	ModelInstance inst = instances[gl_InstanceIndex];
	vec3 currWp, currWn, currWt, currWb;
	vec3 prevWp, prevWn, prevWt, prevWb;
	float currModelY = 0.0, prevModelY = 0.0;
	bool visCurr = true, visPrev = true;

	EvalSkinned(inst, ubo.sunAmbientModel.a, currWp, currWn, currWt, currWb, currModelY, visCurr);
	if (!visCurr) {
		gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
		return;
	}
	uint needMotion = ubo.featureFlags.x & (VK_FLAG_DLSS_ACTIVE | VK_FLAG_RTX_SHADOWS | VK_FLAG_RTX_GI | VK_FLAG_RTX_PATHTRACING | VK_FLAG_FRAMEGEN_ACTIVE);
	if (needMotion != 0u) {
		EvalSkinned(inst, ubo.sunSpecularModel.a, prevWp, prevWn, prevWt, prevWb, prevModelY, visPrev);
	} else {
		prevWp = currWp;
	}

	outWorldPos = currWp;
	outWorldNormal = currWn;
	outWorldSTangent = currWt;
	outWorldTTangent = currWb;
	bool isFeatureInst = (inst.flags & 1u) != 0u;
	float featAlphaOrH = isFeatureInst
		? (float((inst.flags >> 16u) & 0xFFu) / 255.0)
		: clamp(currModelY / max(1.0, inst.teamColor.a), 0.0, 1.0);
	outBuildData = vec2(inst.buildProgress, featAlphaOrH);
	outUV = inUV.xy;
	outTeamColor = inst.teamColor;
	uint packedMeta = (inst.ntcMatId & 0xFFFFu)
	                | (((inst.flags >> 8u) & 0xFFu) << 16u)
	                | ((inst.flags & 8u) << 26u)
	                | ((inst.flags & 4u) << 28u)
	                | ((inst.flags & 1u) << 31u);
	outTexAndFlags = uvec4(inst.tex1Slot, inst.tex2Slot, inst.normalTexSlot, packedMeta);
	outCurrClip = ubo.unjitteredViewProj * vec4(currWp, 1.0);
	outPrevClip = ubo.prevViewProj * vec4(prevWp, 1.0);
	gl_Position = (((inst.flags & 8u) != 0u) ? ubo.unjitteredViewProj : ubo.viewProj) * vec4(currWp, 1.0);
}
