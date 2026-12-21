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
	if (pieceTx.trSc.w <= 0.0) {
		gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
		return;
	}

	vec3 msPos = ApplyTransformPos(pieceTx, inPos);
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
			msPos += ApplyTransformPos(skinTx, inPos) * w;
		}
	}

	Transform worldTx = isStatic
		? transforms[inst.matOffset]
		: LerpTransform(transforms[inst.matOffset + 0u], transforms[inst.matOffset + 1u], a);
	vec3 wp = ApplyTransformPos(worldTx, msPos);

	gl_Position = ubo.shadowViewProj * vec4(wp, 1.0);
}
