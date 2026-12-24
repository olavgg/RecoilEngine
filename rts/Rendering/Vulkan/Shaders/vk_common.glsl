/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
/*-------------------------------------------------------------------------
 *
 * vk_common.glsl
 *	  Shared constants, GPU data structures, and helper functions for all
 *	  RecoilEngine Vulkan 1.4 GLSL 460 shaders.
 *
 * Because Vulkan shaders share one frame uniform buffer (FrameUBOData),
 * one set of feature bit-flags (VK_FLAG_*), and common lighting/transform
 * math, keeping those definitions here guarantees that raster, path-tracing,
 * denoising, and post-processing passes always agree on memory layout,
 * coordinate spaces, and units.
 *
 * Key sections:
 *	  - VK_FLAG_* feature bitmasks (which rendering passes are enabled)
 *	  - FrameUBOData, ModelInstance, Transform, DynamicLight, RT metadata
 *	  - Procedural noise, sky radiance, and dynamic/area light evaluation
 *	  - Quaternion TRS transform skinning and motion-vector helpers
 *
 *-------------------------------------------------------------------------
 */

const uint VK_FLAG_RTX_SHADOWS      = 1u << 0;
const uint VK_FLAG_RTX_GI           = 1u << 1;
const uint VK_FLAG_RTX_PATHTRACING  = 1u << 2;
const uint VK_FLAG_USE_SHADOWMAP    = 1u << 3;
const uint VK_FLAG_HAS_TLAS         = 1u << 4;
const uint VK_FLAG_DLSS_ACTIVE      = 1u << 5;
const uint VK_FLAG_FRAMEGEN_ACTIVE  = 1u << 6;
const uint VK_FLAG_HISTORY_VALID    = 1u << 7;
const uint VK_FLAG_HAS_SPLAT        = 1u << 8;
const uint VK_FLAG_HAS_SPECULAR_MAP = 1u << 9;
const uint VK_FLAG_HAS_NORMALS_MAP            = 1u << 10;
const uint VK_FLAG_NEURAL_TEXTURES            = 1u << 11;
const uint VK_FLAG_HAS_BLEND_NORMALS          = 1u << 12;
const uint VK_FLAG_HAS_SPLAT_NORMALS          = 1u << 13;
const uint VK_FLAG_SPLAT_NORMAL_DIFFUSE_ALPHA = 1u << 14;
const uint VK_FLAG_HAS_SKY_REFLECT_MOD        = 1u << 15;
const uint VK_FLAG_HAS_LIGHT_EMISSION         = 1u << 16;
const uint VK_FLAG_HDR_OUTPUT                 = 1u << 17;
const uint VK_FLAG_WIDGET_SHARPEN             = 1u << 18; // gfx_cas.lua sharpens the finished image itself
const uint VK_FLAG_WIDGET_GBUFFER             = 1u << 19; // for $map_gbuffer_* and $model_gbuffer_*, normal.w: units up to 1.0, features 1.2, projectiles 1.4
const uint VK_FLAG_CLAMP_OUTPUT               = 1u << 20; // no highlight roll-off, as in OpenGL
const uint VK_FLAG_LINEAR_LIGHT               = 1u << 21; // the scene is in linear colours, see vk_linear_light.glsl
const uint VK_FLAG_NEURAL_SUPERDET            = 1u << 22;
const uint VK_FLAG_RTX_PATHTRACING_QUALITY    = 1u << 23;
const uint VK_FLAG_ZERO_GL                    = 1u << 24;
const uint VK_FLAG_SKIP_FXAA                  = 1u << 25;
const uint VK_FLAG_NGX_DLSS                   = 1u << 26;
const uint VK_FLAG_RECOILLIGHTS                 = 1u << 27;
const uint VK_FLAG_RECOILLIGHTS_HIGH            = 1u << 28;
const uint VK_FLAG_DLSS_RR_ACTIVE               = 1u << 29;

const uint VK_RT_MASK_NO_PROJECTILES = 0xFEu;

// Values of the metalness with which vk_model.frag marks trees and rocks for path tracing
const float NIGHT_LEAF_METALNESS = 0.025;
const float NIGHT_FEATURE_METALNESS = 0.03;
const float LEAF_METALNESS = 0.04;

bool IsMarked(float metalness, float mark) {
	return abs(metalness - mark) < 0.002;
}

bool IsDarkAtNight(float metalness) {
	return IsMarked(metalness, NIGHT_FEATURE_METALNESS) || IsMarked(metalness, NIGHT_LEAF_METALNESS);
}

float ModelMetalness(float metalness) {
	return (metalness < 0.045) ? 0.1 : clamp(metalness, 0.05, 1.0); // cus_gl4 gives trees and rocks 0.1
}

// The model and terrain shaders have a variant without ray tracing, neural textures and motion vectors
#ifdef PLAIN_SURFACE
const uint FLAGS_LEFT_OUT = VK_FLAG_RTX_SHADOWS | VK_FLAG_RTX_GI | VK_FLAG_RTX_PATHTRACING | VK_FLAG_NEURAL_SUPERDET;
#else
const uint FLAGS_LEFT_OUT = 0u;
#endif

struct FrameUBOData {
	mat4 viewProj;
	mat4 unjitteredViewProj;
	mat4 invViewProj;
	mat4 prevViewProj;
	mat4 shadowViewProj;

	vec4 cameraPos;        // xyz, w = nearPlane
	vec4 sunDir;           // xyz normalized toward sun, w = farPlane
	vec4 sunDiffuseMap;    // rgb, a = groundShadowDensity
	vec4 sunAmbientMap;    // rgb, a = modelShadowDensity
	vec4 sunSpecularMap;   // rgb, a = specularExponent
	vec4 sunDiffuseModel;  // rgb, a = drawSeconds
	vec4 sunAmbientModel;  // rgb, a = frameTimeOffset (curr)
	vec4 sunSpecularModel; // rgb, a = prevFrameTimeOffset

	vec4 skyColor;         // rgb, a = drawWater
	vec4 sunColor;         // rgb, a = hasInfoTex
	vec4 fogColor;         // rgb, a = drawFog
	vec4 fogParams;        // start, end, invRange, cloudDensity

	vec4 waterBaseColor;    // rgb, a = surfaceAlpha
	vec4 waterMinColor;     // rgb, a = fresnelMin
	vec4 waterAbsorbColor;  // rgb, a = fresnelMax
	vec4 waterSurfaceColor; // rgb, a = fresnelPower

	vec4 mapSize;          // worldW, worldH, numBigTexX, numBigTexY
	vec4 renderParams;     // renderW, renderH, displayW, displayH
	vec4 jitterParams;     // jitterX, jitterY, dlssMode, terrainGridRes

	uvec4 featureFlags;    // [0]=bitmask, [1]=frameCounter, [2]=heightTexSlot, [3]=minimapTexSlot
	uvec4 mapTexSlots0;    // [0]=normals, [1]=detail, [2]=shading, [3]=specular
	uvec4 mapTexSlots1;    // [0]=splatDistr, [1]=splatDetail, [2]=infoTex, [3]=numBigSquares
	uvec4 mapTexSlots2;    // [0..3]=splatNormal[0..3]
	uvec4 mapTexSlots3;    // [0]=blendNormals, [1]=skyReflectMod, [2]=lightEmission, [3]=grassDensityTex

	vec4 splatScales;
	vec4 splatMults;
	vec4 infoTexParams;    // x = 1/(pwr2mapx*SQ), y = 1/(pwr2mapy*SQ), z = intensityMul (0=off, 1=normal, 2=metal), w = 0

	vec4 frustumPlanes[6];
	vec4 heightBounds;     // x = minH, y = maxH, z = softenThreshold, w = softenExponent
	vec4 cameraRight;      // xyz = camera right, w = animationFrame
	vec4 cameraUp;         // xyz = camera up,    w = particleAtlasPageCount

	uvec4 particleAtlas0;
	uvec4 particleAtlas1;

	vec4 nanoParams0;      // drawRadius, sizeVariation, baseAlpha, alphaVariation
	vec4 nanoParams1;      // glowScale, glowIntensity, glowFalloff, colorEqualize
	vec4 nanoParams2;      // colorTargetLuma, hueJitter, coreBoost, showInside
	vec4 nanoParams3;      // noiseAmount, noiseScale, whiteHotspot, whiteHotspotThreshold
	vec4 nanoParams4;      // rotationRange, rotationRatePerFrame, noiseSpeedPerFrame, numDynLights

	// Exact BumpWater parameters (matching BumpWaterVS.glsl / BumpWaterFS.glsl 1:1)
	vec4 waterDiffuseSpec;  // rgb = diffuseColor, a = diffuseFactor * 15.0
	vec4 waterSpecParams;   // rgb = specularColor, a = specularPower
	vec4 waterLighting;     // x = specularFactor, y = ambientFactor, z = reflDistortion, w = waterFrame
	vec4 waterPerlin;       // x = perlinStartFreq, y = perlinLacunarity, z = perlinAmplitude, w = waveOffsetFactor
	vec4 waterShore;        // x = waveLength, y = waveFoamDistortion, z = waveFoamIntensity, w = causticsResolution
	vec4 waterMisc;         // x = causticsStrength, y = blurBase, z = blurExponent, w = endlessOcean (0/1)
	vec4 waterTexGenPlane;  // xy = 1/mapXZ, zw = scaleXZ/mapXZ
	vec4 waterProjParams;   // x = vkProj[14] (pm14), y = vkProj[10] (pm10), z = windVecX, w = windVecY
	vec4 waterClipPlane;    // reflection pass clip plane (0,1,0,5) or (0,0,0,0) disabled
	uvec4 waterTexSlots;    // [0]=normalmap, [1]=foam, [2]=waverand, [3]=coastmap
	uvec4 waterTexSlots2;   // [0]=caustic, [1]=waterFlags (bit0=shore, bit1=refr, bit2=refl, bit3=blurRefl, bit4=endless), [2]=0, [3]=0
	vec4 hdrParams;         // peakNits, uiNits, maxGammaPeak, hdrMode (0=SDR, 1=HDR10_ST2084, 2=scRGB)

	// Sky (CSkyBox / CModernSky)
	vec4 skyBoxRot[3];      // xyz = world -> skybox rotation rows; w: [0] = bindless slot, [1] = kind (0 = procedural, 1 = cube, 2 = equirect), [2] = sun intensity
	vec4 skyPlaneColor;     // rgb = water plane colour, a = has water plane
	vec4 skyCloudColor;     // rgb = cloud colour, a = animation time

	vec4 voidParams;        // voidGround (0/1), voidWater (0/1), voidAlphaMin, 3D noise slot for unit damage
	uvec4 smokeShadow;      // x = bindless slot of the light left by particles that cast shadows (0 = all of it), y = in grey, zw = address of the particle vertices

	// For VK_FLAG_LINEAR_LIGHT: rgb = irradiance / pi in linear colours
	vec4 linearSunMap;       // a = how dark the day is, from 0.25 to 1, for light that shows less on a bright day
	vec4 linearAmbientMap;
	vec4 linearSunModel;
	vec4 linearAmbientModel; // a = brightness of features at night, with every renderer
};

struct NanoParticleInstance {
	vec4 startPos;
	vec4 velocity;
	vec4 frames;
	vec4 color;
};

struct Transform {
	vec4 quat;
	vec4 trSc;
};

// cus_gl4.vert.glsl's TREE_RANDOMIZATION and DoWindVertexMove, on a piece-space position
vec3 ApplyTreeVariation(vec3 pos, float featureID, bool sway, float simFrame) {
	pos *= fract(featureID * 0.01) * 0.2 + 0.9;
	if (!sway)
		return pos;
	float period = simFrame * 0.001333;
	vec2 curWind  = sin(vec2(0.0, 1.56) + floor(period) * 5.0) * 10.0;
	vec2 nextWind = sin(vec2(0.0, 1.56) + (floor(period) + 1.0) * 5.0) * 10.0;
	vec2 wind = mix(curWind, nextWind, smoothstep(0.0, 1.0, fract(period)));

	vec3 p3 = fract(vec3(featureID) * vec3(0.1031, 0.1030, 0.0973));
	p3 += dot(p3, p3.yzx + 19.19);
	vec3 seed = clamp(fract(16.0 * fract((p3.xxy + p3.yzz) * p3.zyx)), 0.4, 1.0);

	float simTime = 0.02 * simFrame;
	vec3 wave = vec3(simTime * seed.x + pos.x, simTime * seed.z / 3.0 + seed.x, simTime + pos.z);
	vec3 tri = abs(fract(wave + 0.5) * 2.0 - 1.0);
	wave = tri * tri * (3.0 - 2.0 * tri);

	float limit = clamp((pos.x * pos.z * pos.y) / 3000.0, 0.0, 0.2);
	float bend = wave.y * clamp(pos.y / 30.0, 0.05, 0.2);
	pos += wave.z * limit * clamp(abs(wind.x) + abs(wind.y), 1.2, 1.7);
	pos.xz += wave.x * limit + bend * wind;
	return pos;
}

// VkUnitKind
#define VK_UNIT_ARM 1u
#define VK_UNIT_CORE 2u
#define VK_UNIT_LEG 3u
#define VK_UNIT_RAPTOR 4u
#define VK_UNIT_KIND(wreck) (((wreck).w >> 16u) & 7u)
#define VK_UNIT_IS_SCAV(wreck) ((((wreck).w >> 20u) & 1u) != 0u)

float UnitHash(float p) {
	vec3 p3 = fract(vec3(p) * 0.1031);
	p3 += dot(p3, p3.yzx + 19.19);
	return fract((p3.x + p3.y) * p3.z);
}

float Perlin3D( vec3 P ) {
	//  https://github.com/BrianSharpe/Wombat/blob/master/Perlin3D.glsl

	// establish our grid cell and unit position
	vec3 Pi = floor(P);
	vec3 Pf = P - Pi;
	vec3 Pf_min1 = Pf - 1.0;

	// clamp the domain
	Pi.xyz = Pi.xyz - floor(Pi.xyz * ( 1.0 / 69.0 )) * 69.0;
	vec3 Pi_inc1 = step( Pi, vec3( 69.0 - 1.5 ) ) * ( Pi + 1.0 );

	// calculate the hash
	vec4 Pt = vec4( Pi.xy, Pi_inc1.xy ) + vec2( 50.0, 161.0 ).xyxy;
	Pt *= Pt;
	Pt = Pt.xzxz * Pt.yyww;
	const vec3 SOMELARGEFLOATS = vec3( 635.298681, 682.357502, 668.926525 );
	const vec3 ZINC = vec3( 48.500388, 65.294118, 63.934599 );
	vec3 lowz_mod = vec3( 1.0 / ( SOMELARGEFLOATS + Pi.zzz * ZINC ) );
	vec3 highz_mod = vec3( 1.0 / ( SOMELARGEFLOATS + Pi_inc1.zzz * ZINC ) );
	vec4 hashx0 = fract( Pt * lowz_mod.xxxx );
	vec4 hashx1 = fract( Pt * highz_mod.xxxx );
	vec4 hashy0 = fract( Pt * lowz_mod.yyyy );
	vec4 hashy1 = fract( Pt * highz_mod.yyyy );
	vec4 hashz0 = fract( Pt * lowz_mod.zzzz );
	vec4 hashz1 = fract( Pt * highz_mod.zzzz );

	// calculate the gradients
	vec4 grad_x0 = hashx0 - 0.49999;
	vec4 grad_y0 = hashy0 - 0.49999;
	vec4 grad_z0 = hashz0 - 0.49999;
	vec4 grad_x1 = hashx1 - 0.49999;
	vec4 grad_y1 = hashy1 - 0.49999;
	vec4 grad_z1 = hashz1 - 0.49999;
	vec4 grad_results_0 = inversesqrt( grad_x0 * grad_x0 + grad_y0 * grad_y0 + grad_z0 * grad_z0 ) * ( vec2( Pf.x, Pf_min1.x ).xyxy * grad_x0 + vec2( Pf.y, Pf_min1.y ).xxyy * grad_y0 + Pf.zzzz * grad_z0 );
	vec4 grad_results_1 = inversesqrt( grad_x1 * grad_x1 + grad_y1 * grad_y1 + grad_z1 * grad_z1 ) * ( vec2( Pf.x, Pf_min1.x ).xyxy * grad_x1 + vec2( Pf.y, Pf_min1.y ).xxyy * grad_y1 + Pf_min1.zzzz * grad_z1 );

	// Classic Perlin Interpolation
	vec3 blend = Pf * Pf * Pf * (Pf * (Pf * 6.0 - 15.0) + 10.0);
	vec4 res0 = mix( grad_results_0, grad_results_1, blend.z );
	vec4 blend2 = vec4( blend.xy, vec2( 1.0 - blend.xy ) );
	float final = dot( res0, blend2.zxzx * blend2.wwyy );
	return ( final * 1.1547005383792515290182975610039 );  // scale things to a strict -1.0->1.0 range  *= 1.0/sqrt(0.75)
}

// cus_gl4's healthFraction: a unit under construction is only damaged below the health its progress gives it
float UnitHealthFraction(uint flags, float buildProgress) {
	float health = float((flags >> 8u) & 0xFFu) / 255.0;
	return (buildProgress > -0.5) ? clamp(health / max(buildProgress, 1e-4), 0.0, 1.0) : health;
}

// cus_gl4.vert.glsl's OPTION_HEALTH_DISPLACE, on a piece-space position
vec3 ApplyDamageDisplacement(vec3 pos, float healthFraction, float baseDisplacement, float unitID) {
	if (healthFraction >= 0.95 && baseDisplacement <= 0.01)
		return pos;
	vec3 seed = 0.1 * pos;
	seed.y += 1024.0 * UnitHash(unitID);
	return pos + max((1.0 - healthFraction) * 0.8, baseDisplacement) * 6.0 * Perlin3D(seed) * (pos / max(length(pos), 1e-4));
}

struct ModelInstance {
	uint matOffset;
	uint bposeOffset;
	uint tex1Slot;
	uint tex2Slot;

	vec4 teamColor;

	uint flags;
	float buildProgress;
	uint normalTexSlot;
	uint ntcMatId;

	vec4 effects;
	uvec4 wreck;
};

struct NtcMaterial {
	uint latent0Slot;
	uint latent1Slot;
	float freqU;
	float freqV;

	float residualScale;
	float alphaMode;
	float psnrDb;
	float compressionRatio;

	vec4 w1[24]; // 8 rows x 3 vec4s (12 inputs -> 8 hidden)
	vec4 b1[2];  // 8 biases
	vec4 w2[16]; // 8 rows x 2 vec4s (8 hidden -> 8 hidden)
	vec4 b2[2];  // 8 biases
	vec4 w3[8];  // 4 rows x 2 vec4s (8 hidden -> 4 outputs)
	vec4 b3;     // 4 biases
};

struct RTInstanceMeta {
	vec4 albedo;    // rgb = teamColor (or terrain avg), a = fallback emissive
	vec4 matParams; // x = roughness, y = metallic, z = isTerrain, w = unit id + 1
	uvec4 texInfo;  // x = tex1Slot, y = tex2Slot, z = vertAttrBase, w = normalTexSlot
};

struct RTVertAttr {
	vec4 nrmU; // xyz = local normal, w = u
	vec4 posV; // xyz = local pos,    w = v
};

struct DynamicLight {
	vec4 posRadius;      // xyz = world pos (or capsule start A), w = falloff radius
	vec4 colorIntensity; // rgb = vivid linear color, w = radiance intensity
	vec4 dirSpot;        // point: 0, but x = the game's range of lamps on units in linear light; spot: xyz=dir, w=cosOuter (>0); capsule: xyz=endPos B, w=-capsuleRadius (<0)
	vec4 params;         // x = areaEmitterRadius, y = cosInner (spot), z = volStrength, w = bounceBoost; in linear light
	                     // y = how much more models get (not spot), w = owner: unit id + 1, 0 = none, -1 = LIGHT_WITHOUT_SOURCE
	vec4 encoded;        // rgb = what it adds to the gamma encoded image at its center, w = the share of it in the air; 0 for linear lights
};

struct RecoilLightTile {
	uint count;          // overlapping surface lights (0..64)
	uint volCount;       // overlapping volumetric lights (0..32)
	uint skyIrradiance;  // on level ground, in linear colours / pi, see PackRGB9E5
	uint pad1;
	uint indices[64];
	uint volIndices[32];
};

// Physically-based RecoilLights emitter evaluation supporting Spherical Area, Spotlight Cone, and Capsule/Beam lights.
// Returns true if the light contributes non-zero radiance to shading point `wp` with normal `N`.
bool EvalRecoilLightGeom(
	DynamicLight dl, vec3 wp, vec3 N, bool checkNdotL,
	out vec3 outLightPos, out vec3 outDir, out float outDist, out float outEmitterR, out vec3 outRad
) {
	vec3 A = dl.posRadius.xyz;
	float R = dl.posRadius.w;
	float r2 = R * R;
	float typeW = dl.dirSpot.w;

	outLightPos = A;
	outEmitterR = max(dl.params.x, 3.0);

	if (typeW < -1e-4) {
		// Capsule / line-segment light (beamlasers, lightning bolts, active nano-beams!)
		vec3 B = dl.dirSpot.xyz;
		vec3 ab = B - A;
		float abLen2 = max(dot(ab, ab), 1e-4);
		float tSeg = clamp(dot(wp - A, ab) / abLen2, 0.0, 1.0);
		outLightPos = A + ab * tSeg;
		outEmitterR = max(-typeW, outEmitterR);
	}

	vec3 toL = outLightPos - wp;
	float d2 = dot(toL, toL);
	if (d2 >= r2)
		return false;

	float d = sqrt(max(d2, 1.0));
	vec3 lDir = toL / d;
	if (checkNdotL && dot(N, lDir) <= 0.002)
		return false;

	// Spotlight cone attenuation (smooth inner->outer cone falloff)
	float spotAtt = 1.0;
	if (typeW > 1e-4) {
		float cosAngle = dot(-lDir, dl.dirSpot.xyz);
		float cosOuter = typeW;
		float cosInner = max(dl.params.y, cosOuter + 0.04);
		float nearFade = (checkNdotL && N.y > 0.65)
			? mix(0.42, 1.0, smoothstep(2.0, 18.0, d))
			: smoothstep(5.0, 22.0, d);
		spotAtt = smoothstep(cosOuter, cosInner, cosAngle) * nearFade;
		if (spotAtt <= 1e-4)
			return false;
	}

	// Physical area-light attenuation: bright readable pool + smooth zero-edge window!
	float ratio2 = d2 / r2;
	float window = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
	float coreFrac = mix(0.09, 0.25, smoothstep(260.0, 1800.0, R));
	float coreR = max(outEmitterR * 1.6, R * coreFrac);
	float att = (window * window) / (1.0 + d2 / (coreR * coreR));

	outDir  = lDir;
	outDist = d;
	outRad  = dl.colorIntensity.rgb * (dl.colorIntensity.a * att * spotAtt);
	return max(outRad.r, max(outRad.g, outRad.b)) > 0.002;
}

// Forward-pass dynamic light evaluation (Commander spotlight & weapon flashes in standard Vulkan raster mode).
void EvalDynamicLightAnalytic(
	DynamicLight dl, vec3 wp, vec3 N, vec3 V, float roughness,
	out vec3 outDiff, out vec3 outSpec
) {
	outDiff = vec3(0.0);
	outSpec = vec3(0.0);

	vec3 A = dl.posRadius.xyz;
	float R = dl.posRadius.w;
	float r2 = R * R;
	float typeW = dl.dirSpot.w;

	vec3 lightPos = A;
	float emitterR = max(dl.params.x, 3.0);
	if (typeW < -1e-4) {
		vec3 ab = dl.dirSpot.xyz - A;
		float abLen2 = max(dot(ab, ab), 1e-4);
		lightPos = A + ab * clamp(dot(wp - A, ab) / abLen2, 0.0, 1.0);
		emitterR = max(-typeW, emitterR);
	}

	vec3 toL = lightPos - wp;
	float d2 = dot(toL, toL);
	if (d2 >= r2)
		return;

	float d = sqrt(max(d2, 1.0));
	vec3 lDir = toL / d;
	float ndl = dot(N, lDir);
	if (ndl <= 0.002)
		return;

	float spotAtt = 1.0;
	if (typeW > 1e-4) {
		float cosAngle = dot(-lDir, dl.dirSpot.xyz);
		float cosOuter = typeW;
		float cosInner = max(dl.params.y, cosOuter + 0.04);
		float nearFade = (N.y > 0.65)
			? mix(0.42, 1.0, smoothstep(2.0, 18.0, d))
			: smoothstep(5.0, 22.0, d);
		spotAtt = smoothstep(cosOuter, cosInner, cosAngle) * nearFade;
		if (spotAtt <= 1e-4)
			return;
	}

	float ratio2 = d2 / r2;
	float window = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
	float coreFrac = mix(0.12, 0.25, smoothstep(260.0, 1800.0, R));
	float coreR = (typeW > 1e-4) ? max(emitterR * 2.0, R * 0.16) : max(emitterR * 1.6, R * coreFrac);
	float att = (window * window) / (1.0 + d2 / (coreR * coreR));
	vec3 rad = dl.colorIntensity.rgb * (dl.colorIntensity.a * att * spotAtt);
	if (typeW > 1e-4) {
		float rPeak = max(rad.r, max(rad.g, rad.b));
		if (rPeak > 0.001)
			rad *= (1.15 / (1.15 + rPeak));
	}
	if (max(rad.r, max(rad.g, rad.b)) <= 0.002)
		return;

	vec3 H = normalize(lDir + V);
	float specExp = mix(48.0, 8.0, clamp(roughness, 0.0, 1.0));
	float spec = pow(clamp(dot(N, H), 0.0, 1.0), specExp) * mix(0.55, 0.08, clamp(roughness, 0.0, 1.0));
	outDiff = rad * ndl;
	outSpec = rad * (spec * ndl);
}

// RecoilEngine exact quaternion TRS helpers (matching ModelVertProgGL4.glsl)
vec4 MultiplyQuat(vec4 a, vec4 b) {
	return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

vec3 RotateByQuaternion(vec4 q, vec3 v) {
	return 2.0 * dot(q.xyz, v) * q.xyz + (q.w * q.w - dot(q.xyz, q.xyz)) * v + 2.0 * q.w * cross(q.xyz, v);
}

vec4 InvertNormalizedQuaternion(vec4 q) {
	return vec4(-q.x, -q.y, -q.z, q.w);
}

vec3 ApplyTransformPos(Transform tra, vec3 v) {
	return RotateByQuaternion(tra.quat, v * tra.trSc.w) + tra.trSc.xyz;
}

vec3 ApplyTransformDir(Transform tra, vec3 v) {
	return RotateByQuaternion(tra.quat, v);
}

Transform ApplyTransformChain(Transform parentTra, Transform childTra) {
	return Transform(
		MultiplyQuat(parentTra.quat, childTra.quat),
		vec4(
			parentTra.trSc.xyz + RotateByQuaternion(parentTra.quat, parentTra.trSc.w * childTra.trSc.xyz),
			parentTra.trSc.w * childTra.trSc.w
		)
	);
}

Transform InvertTransformAffine(Transform tra) {
	vec4 invR = InvertNormalizedQuaternion(tra.quat);
	float invS = (abs(tra.trSc.w) > 1e-6) ? (1.0 / tra.trSc.w) : 1.0;
	return Transform(
		invR,
		vec4(RotateByQuaternion(invR, -tra.trSc.xyz * invS), invS)
	);
}

vec4 SLerpQuat(vec4 qa, vec4 qb, float t) {
	float cosHalfTheta = dot(qa, qb);
	float s = (cosHalfTheta < 0.0) ? -1.0 : 1.0;
	qb *= s;
	cosHalfTheta *= s;
	if (cosHalfTheta >= 0.995)
		return normalize(mix(qa, qb, t));
	float halfTheta = acos(clamp(cosHalfTheta, 0.0, 1.0));
	float ratioA = sin((1.0 - t) * halfTheta);
	float ratioB = sin(t * halfTheta);
	return normalize(qa * ratioA + qb * ratioB);
}

// Negative `a` for poses before t0, which motion vectors need
Transform LerpTransform(Transform t0, Transform t1, float a) {
	a = clamp(a, -3.0, 1.0);
	return Transform(SLerpQuat(t0.quat, t1.quat, a), mix(t0.trSc, t1.trSc, a));
}

// Compute screen-space motion vector (prevUV - currUV) in [0, 1] UV coordinates
// The particle layer has a UNORM format, so that glows saturate while they add up like in OpenGL's framebuffer and what
// is drawn over them stays visible. In HDR its 1.0 stands for the display's peak.
float ParticleLayerPeak(vec4 hdrParams) {
	return max(hdrParams.z, 1.0);
}

vec2 ComputeMotionVector(vec4 currUnjitteredClip, vec4 prevClip) {
	vec2 currNdc = currUnjitteredClip.xy / max(abs(currUnjitteredClip.w), 1e-6);
	vec2 prevNdc = prevClip.xy / max(abs(prevClip.w), 1e-6);
	vec2 currUV = currNdc * 0.5 + 0.5;
	vec2 prevUV = prevNdc * 0.5 + 0.5;
	return prevUV - currUV;
}

// Reconstruct world position from Vulkan UV [0, 1] and hardware depth [0, 1]
vec3 ReconstructWorldPos(vec2 uv, float depth, mat4 invViewProj) {
	vec4 clip = vec4(uv * 2.0 - 1.0, depth, 1.0);
	vec4 wp = invViewProj * clip;
	return wp.xyz / max(abs(wp.w), 1e-6);
}

bool IsDepthStep(float before, float a, float b, float after) {
	// A slope keeps stepping on at least one side of the pair, a silhouette does not
	float side = max(abs(a - before), abs(after - b));
	return abs(b - a) > 2.0 * side + 0.0015 * (1.0 - min(a, b));
}

// Resolves scene depth between texels. Device depth is affine in screen space along a plane, so bilinear
// weights are exact on slopes; across a silhouette they would invent a surface, so that axis snaps to a texel.
float SampleSceneDepth(sampler2D depthTex, vec2 uv) {
	ivec2 maxPx = textureSize(depthTex, 0) - 1;
	vec2 p = clamp(uv, vec2(0.0), vec2(1.0)) * vec2(maxPx + 1) - 0.5;
	if (all(lessThan(abs(p - round(p)), vec2(0.01)))) // texel centre: nothing to interpolate without upscaling
		return texelFetch(depthTex, clamp(ivec2(round(p)), ivec2(0), maxPx), 0).r;
	vec2 f = fract(p);
	vec2 texel = 1.0 / vec2(maxPx + 1);
	vec2 c = (floor(p) + 1.0) * texel;
	// textureGather order: (0,1), (1,1), (1,0), (0,0)
	vec4 m = textureGather(depthTex, c);
	float lo = min(min(m.x, m.y), min(m.z, m.w));
	float hi = max(max(m.x, m.y), max(m.z, m.w));
	if (hi - lo > 0.0015 * (1.0 - hi)) { // less than IsDepthStep's tolerance everywhere otherwise
		vec4 l = textureGather(depthTex, c + vec2(-texel.x, 0.0));
		vec4 r = textureGather(depthTex, c + vec2( texel.x, 0.0));
		vec4 t = textureGather(depthTex, c + vec2(0.0, -texel.y));
		vec4 u = textureGather(depthTex, c + vec2(0.0,  texel.y));
		if (IsDepthStep(l.w, m.w, m.z, r.z) || IsDepthStep(l.x, m.x, m.y, r.y))
			f.x = step(0.5, f.x);
		if (IsDepthStep(t.w, m.w, m.x, u.x) || IsDepthStep(t.z, m.z, m.y, u.y))
			f.y = step(0.5, f.y);
	}
	return mix(mix(m.w, m.z, f.x), mix(m.x, m.y, f.x), f.y);
}

float SampleNearestDepth(sampler2D depthTex, vec2 uv) {
	ivec2 size = textureSize(depthTex, 0);
	return texelFetch(depthTex, clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1), 0).r;
}

// Finds which point of the last rendered frame is visible at uv through the current camera, and its depth there.
// jitterUV is the sub-pixel offset the rendered depth was rasterized with, reprojection maps the rendered frame's clip
// space to the current one. Returns false for sky. Depth is only read at whole texels.
bool ReprojectRenderedDepth(
	sampler2D depthTex, vec2 uv, vec2 jitterUV, mat4 reprojection,
	out vec2 srcUV, out float outDepth
) {
	srcUV = uv;
	outDepth = SampleNearestDepth(depthTex, uv + jitterUV);
	if (outDepth >= 0.9999)
		return false;

	float depth = outDepth;
	for (int i = 0; i < 4; ++i) {
		vec4 clip = reprojection * vec4(srcUV * 2.0 - 1.0, depth, 1.0);
		if (clip.w <= 1e-5)
			return true;
		outDepth = clamp(clip.z / clip.w, 0.0, 1.0);
		vec2 miss = uv - ((clip.xy / clip.w) * 0.5 + 0.5);
		if (i == 3 || dot(miss, miss) < 1e-10)
			break;
		vec2 nextUV = clamp(srcUV + miss, vec2(0.0), vec2(1.0));
		float nextDepth = SampleNearestDepth(depthTex, nextUV + jitterUV);
		if (nextDepth >= 0.9999)
			break;
		srcUV = nextUV;
		depth = nextDepth;
	}
	return true;
}

// Equirectangular UV projection matching VkTextureCache::MirrorGLCubeMapToEquirect
vec2 DirToEquirectUV(vec3 dir) {
	vec3 d = normalize(dir);
	float phi = atan(d.z, d.x);
	float theta = acos(clamp(d.y, -1.0, 1.0));
	return vec2(phi * (1.0 / 6.2831853) + 0.5, clamp(theta * (1.0 / 3.14159265), 0.002, 0.998));
}

// Procedural BAR-matched sky radiance for sky pass, water reflections, and RTX sky misses
vec3 EvalSkyRadiance(vec3 dir, vec3 sunDir, vec3 skyCol, vec3 sunCol, vec3 fogCol) {
	vec3 d = normalize(dir);
	float elev = clamp(d.y, 0.0, 1.0);
	float horizon = pow(1.0 - elev, 3.0);
	vec3 baseSky = mix(skyCol, fogCol, horizon * 0.85);
	float sunDot = max(dot(d, normalize(sunDir)), 0.0);
	float sunHalo = pow(sunDot, 8.0) * 0.22;
	return max(baseSky + sunCol * sunHalo, vec3(0.0));
}

// Hash / RNG for RTX sampling
uint PcHash(uint v) {
	uint state = v * 747796405u + 2891336453u;
	uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return (word >> 22u) ^ word;
}

float Rand01(inout uint seed) {
	seed = PcHash(seed);
	return float(seed & 0x00FFFFFFu) / 16777216.0;
}

void BuildONB(vec3 n, out vec3 t, out vec3 b) {
	vec3 up = (abs(n.y) < 0.999) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
	t = normalize(cross(up, n));
	b = cross(n, t);
}

vec3 SampleCosineHemisphere(vec3 n, float u1, float u2) {
	float r = sqrt(u1);
	float phi = 6.2831853 * u2;
	vec3 t, b;
	BuildONB(n, t, b);
	return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

float Hash21(vec2 p) {
	p = fract(p * vec2(123.34, 456.21));
	p += dot(p, p + 45.32);
	return fract(p.x * p.y);
}

float ValueNoise2D(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	float a = Hash21(i);
	float b = Hash21(i + vec2(1.0, 0.0));
	float c = Hash21(i + vec2(0.0, 1.0));
	float d = Hash21(i + vec2(1.0, 1.0));
	return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Deterministic multi-scale rocky ridge + geological strata relief in [-1, 1]
float EvalCliffRockRelief(vec2 worldXZ, float baseH) {
	float n1 = 1.0 - abs(ValueNoise2D(worldXZ * 0.036 + vec2(baseH * 0.015, -baseH * 0.012)) * 2.0 - 1.0);
	float n2 = 1.0 - abs(ValueNoise2D(worldXZ * 0.092 + vec2(-baseH * 0.024, baseH * 0.019)) * 2.0 - 1.0);
	float strata = sin(baseH * 0.28 + n1 * 2.6) * 0.5 + 0.5;
	return (n1 * 0.52 + n2 * 0.30 + strata * 0.18) * 2.0 - 1.0;
}

// Zero-Noise Edge-Directed Texture Super-Detail (Anisotropic Oriented Lanczos + Real Micro-Contrast + Artwork Relief)
// Reconstructs crisp sub-texel edges, rivets, panel seams & rock fissures directly from the real 3x3 texel neighborhood:
//  - ZERO procedural noise (smooth painted armor stays silky smooth!)
//  - Structure-tensor anisotropic resampling sharpens across edges & smooths stair-stepping along diagonals
//  - Real Sobel artwork gradients drive 3D micro-normal sunlight/specular relief on seams, grates & rock cracks!
vec3 EvalNeuralSuperDetail3x3(
	vec3 cNW, vec3 cN, vec3 cNE,
	vec3 cW,  vec3 cC, vec3 cE,
	vec3 cSW, vec3 cS, vec3 cSE,
	vec3 cBilinear,
	vec2 subFrac,
	float footprint,
	float detailStrength,
	out vec2 outMicroSlope
) {
	outMicroSlope = vec2(0.0);
	float zoomW = smoothstep(2.10, 0.28, footprint);
	if (zoomW <= 0.005)
		return cBilinear;

	const vec3 lumaW = vec3(0.299, 0.587, 0.114);
	float lNW = dot(cNW, lumaW); float lN = dot(cN, lumaW); float lNE = dot(cNE, lumaW);
	float lW  = dot(cW,  lumaW); float lC = dot(cC, lumaW); float lE  = dot(cE,  lumaW);
	float lSW = dot(cSW, lumaW); float lS = dot(cS, lumaW); float lSE = dot(cSE, lumaW);

	// 1. Structure-tensor Sobel edge orientation & coherence from the REAL artwork
	float gx = (lNE + 2.0 * lE + lSE) - (lNW + 2.0 * lW + lSW);
	float gy = (lSW + 2.0 * lS + lSE) - (lNW + 2.0 * lN + lNE);
	float gradMag = sqrt(gx * gx + gy * gy + 1e-6);
	vec2 nDir = (gradMag > 0.004) ? (vec2(gx, gy) / gradMag) : vec2(1.0, 0.0);
	vec2 tDir = vec2(-nDir.y, nDir.x);

	// Real directional coherence (0 on flat areas, 1 on crisp panel lines, rivets, grates, strata)
	float edgeCoh = smoothstep(0.025, 0.22, gradMag);

	// 2. Anisotropic edge-directed sub-texel reconstruction (sharp across edges, smooth along diagonals!)
	// subFrac is offset from cC texel center in [-0.5, +0.5]
	float scaleAcross = mix(1.05, 1.55, edgeCoh);
	float scaleAlong  = mix(1.05, 0.78, edgeCoh);

	vec3 cols[9] = vec3[9](cNW, cN, cNE, cW, cC, cE, cSW, cS, cSE);
	vec2 offs[9] = vec2[9](
		vec2(-1.0, -1.0), vec2(0.0, -1.0), vec2(1.0, -1.0),
		vec2(-1.0,  0.0), vec2(0.0,  0.0), vec2(1.0,  0.0),
		vec2(-1.0,  1.0), vec2(0.0,  1.0), vec2(1.0,  1.0)
	);

	vec3 reconNum = vec3(0.0);
	float reconDen = 0.0;
	vec3 min3 = cC;
	vec3 max3 = cC;
	for (int i = 0; i < 9; ++i) {
		min3 = min(min3, cols[i]);
		max3 = max(max3, cols[i]);
		vec2 d = offs[i] - subFrac;
		float dAcross = dot(d, nDir) * scaleAcross;
		float dAlong  = dot(d, tDir) * scaleAlong;
		float r2 = dAcross * dAcross + dAlong * dAlong;
		// Crisp windowed sinc-like directional kernel (zero negative overshoot ringing!)
		float w = exp(-r2 * 1.45) * max(1.0 - r2 * 0.22, 0.0);
		reconNum += cols[i] * w;
		reconDen += w;
	}
	vec3 reconCol = clamp(reconNum / max(reconDen, 1e-5), min3, max3);
	vec3 superBase = mix(cBilinear, reconCol, zoomW);

	// 3. Multi-scale real artwork micro-contrast (enhances real painted rivets, grates & rock fissures; ZERO noise!)
	vec3 avgCross = 0.25 * (cN + cS + cW + cE);
	vec3 avgBox   = (cNW + cN + cNE + cW + cC + cE + cSW + cS + cSE) * (1.0 / 9.0);
	// Luminance-only detail boost preserves exact original hue & team colors without chroma fringing
	float lFine = dot(superBase - avgCross, lumaW);
	float lMed  = dot(superBase - avgBox,   lumaW);
	float localRange = dot(max3 - min3, lumaW);
	// Suppress amplification on nearly-flat compressed patches so DXT compression blocks never get exaggerated
	float realDetailMask = smoothstep(0.018, 0.11, localRange);
	float clarity = (lFine * 0.72 + lMed * 0.42) * (detailStrength * zoomW * realDetailMask);

	// Anti-ringing clamp allows crisp bevel pop without bright/dark edge halos
	vec3 enhanced = clamp(
		superBase + vec3(clarity),
		min3 * 0.88 - vec3(0.008),
		max3 * 1.12 + vec3(0.015)
	);

	// 4. Artwork-derived 3D micro-normal relief from real Sobel gradients (flat metal stays smooth, seams/rivets catch light!)
	vec2 sobelGrad = vec2(gx, gy) * (0.25 * realDetailMask);
	// Soft-cap extreme high-contrast decal edges so relief stays natural and never over-bumps painted stripes
	float gLen = length(sobelGrad);
	vec2 cappedGrad = (gLen > 1e-4) ? (sobelGrad * (0.45 / (0.45 + gLen))) : vec2(0.0);
	outMicroSlope = cappedGrad * (detailStrength * zoomW * 1.15);

	return clamp(enhanced, vec3(0.0), vec3(1.0));
}

// Evaluate directional micro-shadow from the SMF grass density map (matches map_grass_gl4 SHADOWFACTOR).
float EvalGrassMicroShadow(sampler2D grassTex, sampler2D heightTex, vec2 mapSize, vec3 wp, vec3 L, float simTime) {
	if (L.y <= 0.02)
		return 0.45;
	float occ = 0.0;
	const float steps[6] = float[6](1.2, 3.2, 6.0, 9.5, 14.5, 21.0);
	for (int i = 0; i < 6; ++i) {
		float t = steps[i];
		vec3 p = wp + L * t;
		vec2 gUV = clamp(p.xz / max(mapSize, vec2(1.0)), vec2(0.0), vec2(1.0));
		float gd = textureLod(grassTex, gUV, 0.0).r;
		if (gd <= 0.05)
			continue;
		float hGround = textureLod(heightTex, gUV, 0.0).r;
		float relY = p.y - hGround;
		float maxBladeH = mix(8.0, 22.0, gd);
		if (relY >= maxBladeH)
			continue;
		vec2 sway = vec2(sin(simTime * 1.4 + p.x * 0.08 + p.z * 0.06), cos(simTime * 1.1 + p.z * 0.09)) * (0.65 * clamp(relY / maxBladeH, 0.0, 1.0));
		vec2 bladeCell = (p.xz + sway) / 3.5;
		float bladeNoise = ValueNoise2D(bladeCell) * 0.65 + ValueNoise2D(bladeCell * 2.13 + vec2(17.3, 9.1)) * 0.35;
		float heightFade = clamp(1.0 - relY / maxBladeH, 0.0, 1.0);
		float bladeHit = smoothstep(0.58 - gd * 0.28, 0.85, bladeNoise) * heightFade * gd;
		occ = max(occ, bladeHit * 0.82);
	}
	return mix(1.0, 0.25, clamp(occ, 0.0, 1.0));
}

// Analytic ray-cone volumetric air scattering for spotlights (occluded at maxDist by scene depth).
vec3 EvalSpotConeVolumetric(DynamicLight dl, vec3 camPos, vec3 rayDir, float maxDist) {
	float cosOuter = dl.dirSpot.w;
	float volStr = dl.params.z;
	if (cosOuter <= 1e-4 || volStr <= 0.01 || maxDist <= 1.0)
		return vec3(0.0);

	vec3 tip = dl.posRadius.xyz;
	vec3 dir = dl.dirSpot.xyz;
	float coneH = dl.posRadius.w;
	if (coneH <= 1.0)
		return vec3(0.0);

	float cos2 = cosOuter * cosOuter;
	float tanOuter = sqrt(max(1.0 - cos2, 0.0)) / max(cosOuter, 0.2);
	float bottomR = coneH * tanOuter;

	// Fast bounding-sphere reject so pixels outside the cone pay almost zero cost
	vec3 sCenter = tip + dir * (coneH * 0.5);
	float sRad2 = coneH * coneH * 0.25 + bottomR * bottomR;
	vec3 toC = sCenter - camPos;
	float projC = dot(toC, rayDir);
	if (projC < -sqrt(sRad2) || projC > maxDist + sqrt(sRad2))
		return vec3(0.0);
	vec3 perp = toC - rayDir * clamp(projC, 0.0, maxDist);
	if (dot(perp, perp) > sRad2)
		return vec3(0.0);

	// Intersect camera ray with finite cone [0, coneH] using quadratic + end-cap clipping
	vec3 co = camPos - tip;
	float dv = dot(rayDir, dir);
	float cov = dot(co, dir);
	float a = dv * dv - cos2;
	float b = dv * cov - dot(rayDir, co) * cos2;
	float c = cov * cov - dot(co, co) * cos2;

	float tMin = maxDist;
	float tMax = 0.0;
	bool hitAny = false;

	float disc = b * b - a * c;
	if (abs(a) > 1e-6 && disc >= 0.0) {
		float sq = sqrt(disc);
		float invA = 1.0 / a;
		float roots[2] = float[2]((-b - sq) * invA, (-b + sq) * invA);
		for (int i = 0; i < 2; ++i) {
			float t = roots[i];
			if (t < 0.0) continue;
			float h = cov + dv * t;
			if (h >= 0.0 && h <= coneH) {
				tMin = min(tMin, t);
				tMax = max(tMax, t);
				hitAny = true;
			}
		}
	}

	// Check cone end-cap plane (h == coneH)
	if (abs(dv) > 1e-5) {
		float tCap = (coneH - cov) / dv;
		if (tCap >= 0.0) {
			vec3 pCap = camPos + rayDir * tCap - (tip + dir * coneH);
			if (dot(pCap, pCap) <= bottomR * bottomR) {
				tMin = min(tMin, tCap);
				tMax = max(tMax, tCap);
				hitAny = true;
			}
		}
	}

	// Handle camera inside the cone
	float hCam = dot(co, dir);
	if (hCam >= 0.0 && hCam <= coneH && dot(co, co) > 1e-4) {
		if (dot(normalize(co), dir) >= cosOuter) {
			tMin = 0.0;
			hitAny = true;
		}
	}

	if (!hitAny)
		return vec3(0.0);

	float t0 = clamp(tMin, 0.0, maxDist);
	float t1 = clamp(tMax, 0.0, maxDist);
	float segLen = t1 - t0;
	if (segLen <= 0.5)
		return vec3(0.0);

	float cosInner = max(dl.params.y, cosOuter + 0.04);
	float phase = 0.65 + 0.35 * pow(max(dot(-rayDir, dir), 0.0), 2.0);
	float acc = 0.0;
	float dt = segLen * (1.0 / 6.0);
	for (int s = 0; s < 6; ++s) {
		float t = t0 + (float(s) + 0.5) * dt;
		vec3 sp = camPos + rayDir * t;
		vec3 fromTip = sp - tip;
		float h = dot(fromTip, dir);
		if (h <= 0.0 || h >= coneH)
			continue;
		float dist = length(fromTip);
		float cosAng = h / max(dist, 1e-4);
		float radial = smoothstep(cosOuter, cosInner, cosAng);
		float u = h / coneH;
		float nearFade = smoothstep(4.0, 20.0, dist);
		float axial = nearFade * (1.0 - u) * (1.0 - u) / (1.0 + u * u * 3.0);
		acc += radial * axial * dt;
	}

	float beamScale = volStr * mix(0.28, 1.0, smoothstep(0.45, 0.82, cosOuter));
	float intensity = (acc / max(coneH, 1.0)) * dl.colorIntensity.a * phase * beamScale * 0.85;
	float capped = (intensity / (1.0 + intensity * 1.15)) * 0.72;
	return dl.colorIntensity.rgb * capped;
}

// Zero-Noise Edge-Directed Normal Map Super-Detail:
// Sharpens real tangent-space XY normal bevels, rivets & rocky ridges directly from actual 5-tap normal map texels
// (anti-ringing clamped, zero procedural noise -> flat surfaces stay silky smooth, real normal edges catch crisp light!)
vec3 EvalNeuralNormalSuperDetail(
	vec3 nC, vec3 nL, vec3 nR, vec3 nU, vec3 nD,
	float footprint,
	float strength
) {
	float zoomW = smoothstep(2.10, 0.30, footprint);
	if (zoomW <= 0.005)
		return nC;
	vec2 avgXY = 0.25 * (nL.xy + nR.xy + nU.xy + nD.xy);
	vec2 minXY = min(nC.xy, min(min(nL.xy, nR.xy), min(nU.xy, nD.xy)));
	vec2 maxXY = max(nC.xy, max(max(nL.xy, nR.xy), max(nU.xy, nD.xy)));
	vec2 hp = nC.xy - avgXY;
	float activity = smoothstep(0.015, 0.14, length(maxXY - minXY));
	vec2 sharpXY = clamp(nC.xy + hp * (strength * zoomW * activity), minXY * 1.15 - vec2(0.04), maxXY * 1.15 + vec2(0.04));
	sharpXY = clamp(sharpXY, vec2(-0.96), vec2(0.96));
	float nz = sqrt(max(1.0 - dot(sharpXY, sharpXY), 0.04));
	return normalize(vec3(sharpXY, nz));
}
// One bilinearly filtered shadow map comparison like OpenGL's sampler2DShadow, 0 in shadow. The bias is in elmos.
float SampleShadowMap(sampler2D shadowMap, mat4 shadowViewProj, vec3 worldPos, float bias) {
	vec3 pos = (shadowViewProj * vec4(worldPos, 1.0)).xyz;
	vec2 uv = pos.xy * 0.5 + 0.5;
	if (any(lessThan(vec3(uv, pos.z), vec3(0.0))) || any(greaterThan(vec3(uv, pos.z), vec3(1.0))))
		return 1.0;
	pos.z -= bias * length(vec3(shadowViewProj[0].z, shadowViewProj[1].z, shadowViewProj[2].z));
	vec2 size = vec2(textureSize(shadowMap, 0));
	vec2 texel = uv * size - 0.5;
	vec2 corner = floor(texel);
	vec4 lit = step(vec4(pos.z), textureGather(shadowMap, (corner + 1.0) / size));
	vec2 f = texel - corner;
	return mix(mix(lit.w, lit.z, f.x), mix(lit.x, lit.y, f.x), f.y);
}

// The share of sunlight that comes through smoke and other particles that cast shadows
vec3 SampleSmokeShadow(sampler2D smokeShadow, mat4 shadowViewProj, vec3 worldPos) {
	vec2 uv = (shadowViewProj * vec4(worldPos, 1.0)).xy * 0.5 + 0.5;
	if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
		return vec3(1.0);
	return textureLod(smokeShadow, uv, 0.0).rgb;
}

// In elmos. Shadow maps are not square on the ground, this is the longer side.
float ShadowTexelSize(sampler2D shadowMap, mat4 shadowViewProj) {
	vec2 scale = vec2(
		length(vec3(shadowViewProj[0].x, shadowViewProj[1].x, shadowViewProj[2].x)),
		length(vec3(shadowViewProj[0].y, shadowViewProj[1].y, shadowViewProj[2].y))
	);
	return 2.0 / (min(scale.x, scale.y) * float(textureSize(shadowMap, 0).x));
}

#define VK_IS_TREE(instFlags) (((instFlags) & 0x31u) == 0x11u) // a feature of kind 1

// cus_gl4's textureLODBias, plus the difference between render and display resolution
float ModelMipBias(FrameUBOData ubo, bool isFeature) {
	float bias = -0.5;
	if ((ubo.featureFlags.x & VK_FLAG_DLSS_ACTIVE) != 0u)
		bias += log2(clamp(ubo.renderParams.x / max(ubo.renderParams.z, 1.0), 0.25, 1.0));
	return isFeature ? max(bias, -1.0) : bias; // sharper leaves would flicker
}

// Features fade by dithering
bool IsFadedOut(uint instFlags, vec2 fragCoord) {
	float alpha = float((instFlags >> 16u) & 0xFFu) / 255.0;
	if ((instFlags & 1u) == 0u || alpha >= 0.999)
		return false;
	return fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715)))) > alpha;
}
