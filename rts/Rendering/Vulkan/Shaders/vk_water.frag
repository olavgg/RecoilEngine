#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "vk_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uBindlessTex[];
layout(set = 1, binding = 0) uniform FrameUBOBinding { FrameUBOData ubo; };
layout(set = 1, binding = 4) uniform sampler2D uShadowMap;
layout(set = 1, binding = 7) uniform sampler2D uSceneDepth;
layout(set = 1, binding = 8) uniform sampler2D uWaterRefract;
layout(set = 1, binding = 9) uniform sampler2D uWaterReflect;
layout(set = 1, binding = 10) uniform sampler2D uWaterDepthCopy;
layout(std430, set = 1, binding = 12) readonly buffer DynLightBuf { DynamicLight dynamicLights[]; };

// Only draws into the scene's colour: not into its depth, which therefore needs no copy, nor into the G-buffer
layout(constant_id = 0) const bool COLOR_ONLY = false;

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec4 inCurrClip;
layout(location = 2) in vec4 inPrevClip;
layout(location = 3) in vec4 inTex0;
layout(location = 4) in vec4 inTex1;
layout(location = 5) in vec4 inTex2;
layout(location = 6) in vec4 inTex3;
layout(location = 7) in vec4 inTex4;

layout(location = 0) out vec4 outHdr;
layout(location = 1) out vec4 outAlbedoRough;
layout(location = 2) out vec4 outNormalMetal;
layout(location = 3) out vec2 outMotion;

const float CausticDepth = 0.5;
const float CausticRange = 0.45;

float SampleDepthBelowWater(vec2 uv) {
	return COLOR_ONLY ? texture(uSceneDepth, uv).r : texture(uWaterDepthCopy, uv).r;
}

// Exact Vulkan [0,1] clip-space depth to right-handed linear eye Z (negative in front of camera)
float ConvertDepthToEyeZ(float d) {
	float pm14 = ubo.waterProjParams.x;
	float pm10 = ubo.waterProjParams.y;
	float denom = d + pm10;
	if (abs(denom) < 1e-6)
		denom = (denom >= 0.0) ? 1e-6 : -1e-6;
	return -pm14 / denom;
}

float smoothlimit(const float x, const float edge) {
	float limitcurv = edge - (mod(x, edge) * edge) / (1.0 - edge);
	return mix(x, limitcurv, step(edge, x));
}

vec4 waveIntensity(const vec4 v) {
	vec4 front = vec4(1.0) - (abs(v - vec4(0.85))) / vec4(1.0 - 0.85);
	bvec4 bs = lessThan(v, vec4(0.85));
	front = max(front, vec4(bs) * v * 0.5);
	return front;
}

vec3 SampleWaterShadow(vec3 worldPos) {
	if ((ubo.featureFlags.x & VK_FLAG_USE_SHADOWMAP) == 0u)
		return vec3(1.0);
	vec3 smokeShadow = vec3(1.0);
	if (ubo.smokeShadow.x != 0u)
		smokeShadow = SampleSmokeShadow(uBindlessTex[nonuniformEXT(ubo.smokeShadow.x)], ubo.shadowViewProj, worldPos);
	return mix(1.0, SampleShadowMap(uShadowMap, ubo.shadowViewProj, worldPos, 1.0), ubo.sunDiffuseMap.a) * smokeShadow;
}

vec3 GetInfoTex(vec2 clampedWorldPos, float outside) {
	float infoMul = ubo.infoTexParams.z;
	if (infoMul > 0.5 && ubo.mapTexSlots1.z >= 4u) {
		vec2 infoUV = clampedWorldPos * ubo.infoTexParams.xy;
		vec3 info = (texture(uBindlessTex[nonuniformEXT(ubo.mapTexSlots1.z)], infoUV).rgb - 0.5) * 0.5;
		return mix(info, vec3(0.0), outside);
	}
	return vec3(0.0);
}

vec3 GetNormal(out vec3 octave) {
	uint nrmSlot = ubo.waterTexSlots.x;
	vec3 o1 = texture(uBindlessTex[nonuniformEXT(nrmSlot)], inTex1.xy).rgb;
	vec3 o2 = texture(uBindlessTex[nonuniformEXT(nrmSlot)], inTex1.zw).rgb;
	vec3 o3 = texture(uBindlessTex[nonuniformEXT(nrmSlot)], inTex2.xy).rgb;
	vec3 o4 = texture(uBindlessTex[nonuniformEXT(nrmSlot)], inTex2.zw).rgb;

	float a = ubo.waterPerlin.z;
	o1 = (o1 * 2.0 - 1.0) * a;
	o2 = (o2 * 2.0 - 1.0) * a * a;
	o3 = (o3 * 2.0 - 1.0) * a * a * a;
	o4 = (o4 * 2.0 - 1.0) * a * a * a * a;

	vec3 normal = normalize(o1 + o2 + o3 + o4).xzy;
	octave = o3;
	return normal;
}

vec3 GetShorewaves(vec2 coast, vec3 octave, float invwaterdepth) {
	vec3 color = vec3(0.0);
	float coastdist = coast.g + octave.x * 0.1;
	if (coastdist > 0.0) {
		float underground = 1.0 - step(1.0, invwaterdepth);
		uint foamSlot = ubo.waterTexSlots.y;
		uint randSlot = ubo.waterTexSlots.z;
		float waveFoamDist = ubo.waterShore.y;
		float waveFoamInt  = ubo.waterShore.z;
		float invWaveLen   = 1.0 / max(ubo.waterShore.x, 0.001);
		float waveOffFac   = ubo.waterPerlin.w;
		float frame        = ubo.waterLighting.w;

		vec3 wavefoam = texture(uBindlessTex[nonuniformEXT(foamSlot)], inTex3.xy + octave.xy * waveFoamDist).rgb;
		wavefoam     += texture(uBindlessTex[nonuniformEXT(foamSlot)], inTex3.zw + octave.xy * waveFoamDist).rgb;
		wavefoam     *= waveFoamInt;

		vec4 waverands = texture(uBindlessTex[nonuniformEXT(randSlot)], inTex4.zw);

		vec4 fi = vec4(0.25, 0.50, 0.75, 1.00);
		vec4 f = fract(fi + frame * 50.0 + (inTex1.x + inTex1.y) * waveOffFac);
		f = f * 1.4 - vec4(coastdist);
		f = vec4(1.0) - f * invWaveLen;
		f = clamp(f, 0.0, 1.0);
		f = waveIntensity(f);
		float intensity = dot(f, waverands) * coastdist;

		float iwd = smoothlimit(invwaterdepth, 0.8);
		intensity *= iwd * 1.5;

		color += wavefoam * underground * intensity;

		// Cliff foam
		color += (wavefoam * wavefoam) * (underground * 5.5 * (coast.r * coast.r * coast.r) * (coastdist * coastdist * coastdist * coastdist));
	}
	return color;
}

vec3 GetReflection(vec2 screencoord, vec2 invRender, float angle, vec3 normal, bool hasRefl, bool blurRefl, out float fresnel) {
	fresnel = 0.0;
	if (!hasRefl)
		return vec3(0.0);

	float reflDistort = ubo.waterLighting.z;
	vec2 refUV = screencoord + vec2(0.0, -3.0 * invRender.y) + normal.xz * 0.09 * reflDistort;
	refUV = clamp(refUV, vec2(0.001), vec2(0.999));

	vec3 reflColor = texture(uWaterReflect, refUV).rgb;
	if (blurRefl) {
		vec2 v = vec2(0.0, ubo.waterMisc.y * invRender.y);
		float s = ubo.waterMisc.z;
		vec2 o = v;
		reflColor += texture(uWaterReflect, clamp(refUV + o, vec2(0.001), vec2(0.999))).rgb; o *= s;
		reflColor += texture(uWaterReflect, clamp(refUV + o, vec2(0.001), vec2(0.999))).rgb; o *= s;
		reflColor += texture(uWaterReflect, clamp(refUV + o, vec2(0.001), vec2(0.999))).rgb; o *= s;
		reflColor += texture(uWaterReflect, clamp(refUV + o, vec2(0.001), vec2(0.999))).rgb; o *= s;
		reflColor += texture(uWaterReflect, clamp(refUV + o, vec2(0.001), vec2(0.999))).rgb; o *= s;
		reflColor += texture(uWaterReflect, clamp(refUV + o, vec2(0.001), vec2(0.999))).rgb; o *= s;
		reflColor += texture(uWaterReflect, clamp(refUV + o, vec2(0.001), vec2(0.999))).rgb;
		reflColor *= 0.125;
	}

	float fMin = ubo.waterMinColor.a;
	float fMax = ubo.waterAbsorbColor.a;
	float fPow = ubo.waterSurfaceColor.a;
	fresnel = clamp(fMin + fMax * pow(angle, fPow), 0.0, 1.0);
	return reflColor;
}

void main() {
	uint waterFlags = ubo.waterTexSlots2.y;
	bool hasShore   = (waterFlags & (1u << 0)) != 0u;
	bool hasRefr    = (waterFlags & (1u << 1)) != 0u;
	bool hasRefl    = (waterFlags & (1u << 2)) != 0u;
	bool blurRefl   = (waterFlags & (1u << 3)) != 0u;
	bool endless    = (waterFlags & (1u << 4)) != 0u;

	vec2 invRender   = 1.0 / max(ubo.renderParams.xy, vec2(1.0));
	vec2 screencoord = clamp(gl_FragCoord.xy * invRender, vec2(0.0), vec2(1.0));

	// 1. Exact BumpWater height / coastmap / endless-ocean depth
	vec2 clampedWorldPos = clamp(inWorldPos.xz, vec2(0.0), ubo.mapSize.xy);
	float outside = endless ? min(1.0, distance(clampedWorldPos, inWorldPos.xz)) : 0.0;

	vec2 coast = vec2(0.0);
	float invwaterdepth = 1.0;
	if (hasShore) {
		vec3 cm = texture(uBindlessTex[nonuniformEXT(ubo.waterTexSlots.w)], inTex0.st).rgb;
		coast = cm.rg;
		invwaterdepth = cm.b;
	} else {
		float h = texture(uBindlessTex[nonuniformEXT(ubo.featureFlags.z)], inTex0.st).r;
		invwaterdepth = (h < 0.0) ? clamp((255.0 + 10.0 * h) / 255.0, 0.0, 1.0) : 1.0;
	}
	if (endless) {
		invwaterdepth = mix(invwaterdepth, 1.0, step(0.5, outside));
	}
	float waterdepth = 1.0 - invwaterdepth;

	// Exact depth-buffer shallowScale (abs(texZ - fragZ) * 0.333 clamped to [0, 1])
	float sceneDepth = SampleDepthBelowWater(screencoord);
	float texZ  = ConvertDepthToEyeZ(sceneDepth);
	float fragZ = ConvertDepthToEyeZ(gl_FragCoord.z);
	float shallowScale = clamp(abs(texZ - fragZ) * 0.333, 0.0, 1.0);

	// 2. Exact 4-octave Perlin water normal map
	vec3 octave;
	vec3 normal = GetNormal(octave);

	vec3 eVec = normalize(ubo.cameraPos.xyz - inWorldPos);
	vec3 mapMid = vec3(ubo.mapSize.x * 0.5, 0.0, ubo.mapSize.y * 0.5);
	vec3 ligVec = normalize(ubo.sunDir.xyz * 20000.0 + mapMid - inWorldPos);
	float eyeNormalCos = dot(-eVec, normal);
	float angle = 1.0 - abs(eyeNormalCos);

	// 3. Shadow occlusion on water surface & shorewaves
	vec3 shadowOcc = SampleWaterShadow(inWorldPos + vec3(normal.x, 0.0, normal.z) * 10.0);

	// 4. Exact BumpWater ambient, diffuse, specular
	vec3 reflectDir = reflect(-ligVec, normal);
	float specular  = angle * pow(max(dot(reflectDir, eVec), 0.0), ubo.waterSpecParams.a) * ubo.waterLighting.x * shallowScale;
	vec3 sunLow     = ubo.sunDir.xyz * vec3(1.0, 0.1, 1.0);
	float diffuse   = pow(max(dot(normal, sunLow), 0.0), 3.0) * ubo.waterDiffuseSpec.a;
	float ambient   = smoothstep(-1.3, 0.0, eyeNormalCos) * ubo.waterLighting.y;
	vec3 waterSurface = ubo.waterSurfaceColor.rgb * 0.4 + ubo.waterDiffuseSpec.rgb * diffuse + vec3(ambient);
	float surfaceMix  = (ubo.waterBaseColor.a + diffuse) * shallowScale;
	float refractDistortion = 60.0 * (1.0 - pow(gl_FragCoord.z, 80.0)) * shallowScale;

	waterSurface += GetInfoTex(clampedWorldPos, outside);

	// 5. Screen-space distorted underwater refraction with anti-above-water-bleed depth check
	vec3 col;
	float seafloorTransmittance;
	if (hasRefr) {
		vec2 refrUV = clamp(screencoord + normal.xz * refractDistortion * invRender, vec2(0.001), vec2(0.999));
		vec3 refrColor = texture(uWaterRefract, refrUV).rgb;
		float refrTexZ = ConvertDepthToEyeZ(SampleDepthBelowWater(refrUV));
		float mixback = clamp(refrTexZ - fragZ, 0.0, 1.0);
		vec3 origRefrColor = texture(uWaterRefract, screencoord).rgb;
		refrColor = mix(refrColor, origRefrColor, mixback);
		float surfaceBlend = 0.1 + surfaceMix * 0.100;
		col = mix(refrColor, waterSurface, surfaceBlend);
		seafloorTransmittance = 1.0 - clamp(surfaceBlend, 0.0, 1.0);
	} else {
		vec3 origRefrColor = texture(uWaterRefract, screencoord).rgb;
		col = mix(origRefrColor, waterSurface, clamp(surfaceMix, 0.0, 1.0));
		seafloorTransmittance = 1.0 - clamp(surfaceMix, 0.0, 1.0);
	}

	// 6. Animated underwater sun caustics
	if (waterdepth > 0.0) {
		vec3 caust = texture(uBindlessTex[nonuniformEXT(ubo.waterTexSlots2.x)], inTex0.zw * ubo.waterShore.w).rgb;
		float caustBlend = smoothstep(CausticRange, 0.0, abs(waterdepth - CausticDepth));
		col += caust * caustBlend * ubo.waterMisc.x;
	}

	// 7. Breaking shorewaves & cliff foam
	vec3 shoreFoam = hasShore ? (shadowOcc * GetShorewaves(coast, octave, invwaterdepth)) : vec3(0.0);
	col += shoreFoam;

	// 8. Planar reflection with exact Schlick Fresnel
	float fresnel = 0.0;
	bool pathTraced = (ubo.featureFlags.x & VK_FLAG_LINEAR_LIGHT) != 0u; // adds its own reflections, highlights and fog
	vec3 reflColor = GetReflection(screencoord, invRender, angle, normal, hasRefl && !pathTraced, blurRefl, fresnel);
	col = mix(col, reflColor, fresnel * shallowScale);
	seafloorTransmittance *= 1.0 - clamp(fresnel * shallowScale, 0.0, 1.0);

	// 9. Sun specular
	if (!pathTraced)
		col += shadowOcc * specular * ubo.waterSpecParams.rgb;

	// 10. Standard Vulkan Commander volumetric spotlight beam cone over water (spotlights are partitioned first)
	if ((ubo.featureFlags.x & VK_FLAG_RTX_PATHTRACING) == 0u) {
		uint nLights = min(uint(ubo.nanoParams4.w + 0.5), 64u);
		uint nSpots = min((ubo.waterTexSlots2.z >> 24u) & 0xFFu, nLights);
		if (nSpots > 0u) {
			vec3 camToP = inWorldPos - ubo.cameraPos.xyz;
			float camDist = length(camToP);
			vec3 rayDir = camToP / max(camDist, 1e-4);
			for (uint li = 0u; li < nSpots; ++li) {
				if (dynamicLights[li].dirSpot.w > 1e-4) {
					col += EvalSpotConeVolumetric(dynamicLights[li], ubo.cameraPos.xyz, rayDir, camDist);
				}
			}
		}
	}

	// 11. Linear distance fog
	if (ubo.fogColor.a > 0.5) {
		float dist = length(ubo.cameraPos.xyz - inWorldPos);
		float fogFactor = clamp((ubo.fogParams.y - dist) * ubo.fogParams.z, 0.0, 1.0);
		if (!pathTraced)
			col = mix(ubo.fogColor.rgb, col, fogFactor);
		seafloorTransmittance *= fogFactor;
	}

	outHdr = vec4(col, 1.0);
	if (COLOR_ONLY)
		return;

	// Water depth in elmos, with which vk_rtx_pathtrace_quality.comp fades the water at the shore
	float terrainH = (outside < 0.5) ? texture(uBindlessTex[nonuniformEXT(ubo.featureFlags.z)], inTex0.st).r : -60.0;
	float depthElmos = max(0.0, -terrainH);

	// Models cover the overlays on the seafloor, so nothing of the overlays may show through where one stands
	vec3 floorPos = ubo.cameraPos.xyz + (inWorldPos - ubo.cameraPos.xyz) * (texZ / fragZ);
	float floorH = texture(uBindlessTex[nonuniformEXT(ubo.featureFlags.z)], floorPos.xz * ubo.waterTexGenPlane.xy).r;
	if (floorPos.y - floorH > 5.0 + 0.002 * distance(ubo.cameraPos.xyz, floorPos)) // tolerance for the terrain's level of detail
		seafloorTransmittance = 0.0;

	// rgb = the foam, which vk_rtx_shadows.comp puts in the shade, a = normalized depth; outNormalMetal.w tags water:
	// -3.0 minus the seafloor transmittance, which vk_covered_overlay.frag reads back
	outAlbedoRough = vec4(shoreFoam, clamp(depthElmos / 120.0, 0.0, 1.0));
	outNormalMetal = vec4(normal, -3.0 - seafloorTransmittance);
	outMotion = ComputeMotionVector(inCurrClip, inPrevClip);
}
