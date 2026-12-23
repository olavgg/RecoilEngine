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

layout(location = 0) out vec2 outUV;
layout(location = 1) out flat uint outTex2Slot;

uint UnpackByte(uint v, uint idx) { return (v >> (8u * idx)) & 0xFFu; }

void main() {
	ModelInstance inst = instances[gl_InstanceIndex];
	float a = ubo.sunAmbientModel.a;
	bool isStatic = (inst.flags & 2u) != 0u;

	uint bID0 = UnpackByte(inBonesInfo.x, 0u) + (UnpackByte(inBonesInfo.z, 0u) << 8u);
	Transform pieceTx = isStatic
		? transforms[inst.bposeOffset + bID0]
		: LerpTransform(
			transforms[inst.matOffset + 2u * (1u + bID0) + 0u],
			transforms[inst.matOffset + 2u * (1u + bID0) + 1u],
			a
		);

	float w0 = float(UnpackByte(inBonesInfo.y, 0u)) / 255.0;
	// None from cloaked units, and with path tracing none from units less than 60% built, like its own shadows
	bool pathTracing = (ubo.featureFlags.x & VK_FLAG_RTX_PATHTRACING) != 0u;
	bool castsNoShadow = (inst.flags & 1u) == 0u && (inst.effects.z > 0.0 || (pathTracing && inst.buildProgress > -0.5 && inst.buildProgress < 0.6));
	if (pieceTx.trSc.w <= 0.0 || castsNoShadow) {
		gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
		return;
	}

	outUV = inUV.xy;
	outTex2Slot = inst.tex2Slot;
	vec3 localPos = inPos;
	if ((inst.flags & 0x31u) == 0x11u)
		localPos = ApplyTreeVariation(inPos, -inst.buildProgress - 1.0, (inst.flags & 0x40u) != 0u, ubo.cameraRight.w);
	if (VK_UNIT_KIND(inst.wreck) != 0u)
		localPos = ApplyDamageDisplacement(inPos, UnitHealthFraction(inst.flags, inst.buildProgress), VK_UNIT_IS_SCAV(inst.wreck) ? 0.4 : 0.0, float(inst.wreck.w & 0xFFFFu));
	vec3 msPos = ApplyTransformPos(pieceTx, localPos);
	if (!isStatic && w0 < 0.999) {
		msPos *= w0;
		Transform bpose0 = transforms[inst.bposeOffset + bID0];
		for (uint bi = 1u; bi < 3u; ++bi) {
			uint bID = UnpackByte(inBonesInfo.x, bi) + (UnpackByte(inBonesInfo.z, bi) << 8u);
			float w = float(UnpackByte(inBonesInfo.y, bi)) / 255.0;
			if (bID == 0xFFFFu || w <= 0.0) continue;
			Transform bposeInv = InvertTransformAffine(transforms[inst.bposeOffset + bID]);
			Transform boneTx = LerpTransform(
				transforms[inst.matOffset + 2u * (1u + bID) + 0u],
				transforms[inst.matOffset + 2u * (1u + bID) + 1u],
				a
			);
			Transform skinTx = ApplyTransformChain(boneTx, ApplyTransformChain(bposeInv, bpose0));
			msPos += ApplyTransformPos(skinTx, localPos) * w;
		}
	}

	if ((inst.flags & 1u) != 0u && inst.effects.w > 0.0)
		msPos *= inst.effects.w;

	Transform worldTx = (inst.flags & 6u) == 2u
		? transforms[inst.matOffset]
		: LerpTransform(transforms[inst.matOffset + 0u], transforms[inst.matOffset + 1u], a);
	vec3 wp = ApplyTransformPos(worldTx, msPos);

	gl_Position = ubo.shadowViewProj * vec4(wp, 1.0);
}
