/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

// Include after uBindlessTex, uTlas and rtMeta

layout(std430, set = 1, binding = 12) readonly buffer RTVertAttrBuf { RTVertAttr rtVertAttrs[]; };

// Only trees are not opaque (VkRayTracing::AddInstance). Their leaves are cut out by tex2's alpha, see vk_shadow_cutout.frag
bool HitsCutout(uint instance, uint triangle, vec2 bary) {
	uvec4 texInfo = rtMeta[nonuniformEXT(instance)].texInfo;
	uint vert = texInfo.z + triangle * 3u;
	vec3 weights = vec3(1.0 - bary.x - bary.y, bary);
	vec2 uv = vec2(
		dot(weights, vec3(rtVertAttrs[vert].nrmU.w, rtVertAttrs[vert + 1u].nrmU.w, rtVertAttrs[vert + 2u].nrmU.w)),
		dot(weights, vec3(rtVertAttrs[vert].posV.w, rtVertAttrs[vert + 1u].posV.w, rtVertAttrs[vert + 2u].posV.w))
	);
	return textureLod(uBindlessTex[nonuniformEXT(texInfo.y)], uv, 1.0).a >= 0.5;
}

// 1.0 if nothing blocks the way to the sun, else 0.0
float TraceSunRay(vec3 origin, float tMin, vec3 dir) {
	rayQueryEXT rq;
	rayQueryInitializeEXT(
		rq, uTlas,
		gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
		0xFF, origin, tMin, dir, 15000.0
	);
	while (rayQueryProceedEXT(rq)) {
		if (HitsCutout(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false),
			rayQueryGetIntersectionPrimitiveIndexEXT(rq, false), rayQueryGetIntersectionBarycentricsEXT(rq, false)))
			rayQueryConfirmIntersectionEXT(rq);
	}
	return (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) ? 1.0 : 0.0;
}

// For light that bounced or is out of focus, where the shape of leaves does not show
float TraceCoarseSunRay(vec3 origin, float tMin, vec3 dir) {
	rayQueryEXT rq;
	rayQueryInitializeEXT(
		rq, uTlas,
		gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
		0xFF, origin, tMin, dir, 15000.0
	);
	while (rayQueryProceedEXT(rq)) {}
	return (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) ? 1.0 : 0.0;
}
