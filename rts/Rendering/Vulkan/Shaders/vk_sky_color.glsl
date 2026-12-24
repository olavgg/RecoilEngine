/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

// Counterpart of CubeMapFS.glsl (CSkyBox) and ModernSkyFS.glsl (CModernSky)
// Include after uBindlessTex, uBindlessCube and ubo

#ifndef SKY_CUBE_LOOKUP
#define SKY_CUBE_LOOKUP(tex, uvw) texture(tex, uvw)
#endif
#ifndef SKY_FLAT_LOD
#define SKY_FLAT_LOD 0.0
#endif

vec3 SkyBoxColor(vec3 dir, bool flat2D) {
	vec3 uvw = vec3(dot(ubo.skyBoxRot[0].xyz, dir), -dot(ubo.skyBoxRot[1].xyz, dir), dot(ubo.skyBoxRot[2].xyz, dir));
	uint slot = uint(ubo.skyBoxRot[0].w + 0.5);

	vec3 color = flat2D
		? textureLod(uBindlessTex[slot], vec2(atan(uvw.z, uvw.x) / 6.28318530718 + 0.5, acos(clamp(-uvw.y, -1.0, 1.0)) / 3.14159265359), SKY_FLAT_LOD).rgb
		: SKY_CUBE_LOOKUP(uBindlessCube[slot], uvw).rgb;

	// GL draws a cube, so its uvw is the point where the ray leaves it
	float cubeY = uvw.y / max(abs(uvw.x), max(abs(uvw.y), abs(uvw.z)));
	return mix(color, ubo.skyPlaneColor.rgb, smoothstep(0.0, 0.5, cubeY) * ubo.skyPlaneColor.a);
}

//  https://github.com/BrianSharpe/Wombat/blob/master/Value3D.glsl
float Value3D(vec3 P) {
	vec3 Pi = floor(P);
	vec3 Pf = P - Pi;

	Pi.xyz = Pi.xyz - floor(Pi.xyz * (1.0 / 69.0)) * 69.0;
	vec3 Pi_inc1 = step(Pi, vec3(69.0 - 1.5)) * (Pi + 1.0);

	vec4 Pt = vec4(Pi.xy, Pi_inc1.xy) + vec2(50.0, 161.0).xyxy;
	Pt *= Pt;
	Pt = Pt.xzxz * Pt.yyww;
	vec2 hash_mod = vec2(1.0 / (635.298681 + vec2(Pi.z, Pi_inc1.z) * 48.500388));
	vec4 hash_lowz = fract(Pt * hash_mod.xxxx);
	vec4 hash_highz = fract(Pt * hash_mod.yyyy);

	vec3 blend = Pf * Pf * Pf * (Pf * (Pf * 6.0 - 15.0) + 10.0);
	vec4 res0 = mix(hash_lowz, hash_highz, blend.z);
	vec4 blend2 = vec4(blend.xy, vec2(1.0 - blend.xy));
	return dot(res0, blend2.zxzx * blend2.wwyy);
}

float Fbm(vec3 p, bool simplified) {
	const mat3 m = mat3(0.0, 1.60, 1.20, -1.6, 0.72, -0.96, -1.2, -0.96, 1.28);
	float f = 0.0;
	f += Value3D(p) / 2.0; p = m * p * 1.1;
	if (simplified) {
		f += Value3D(p) / 4.0; p = m * p * 2.2;
		f += Value3D(p) / 12.0;
		return f * 1.25;
	}
	f += Value3D(p) / 4.0; p = m * p * 1.2;
	f += Value3D(p) / 6.0; p = m * p * 1.3;
	f += Value3D(p) / 12.0; p = m * p * 1.4;
	f += Value3D(p) / 24.0;
	return f;
}

vec3 ModernSkyColor(vec3 pos, bool simplified) {
	float cirrus  = ubo.fogParams.w * 0.9;
	float cumulus = ubo.fogParams.w * 1.8;
	float time = ubo.skyCloudColor.a;
	vec3 sunDir = normalize(ubo.sunDir.xyz);

	vec3 color = mix(ubo.skyColor.rgb, ubo.skyPlaneColor.rgb, (1.0 - smoothstep(-0.5, -0.2, pos.y)) * ubo.skyPlaneColor.a);
	color = mix(color, ubo.sunColor.rgb * ubo.skyBoxRot[2].w * 1.3, pow(max(0.0, dot(pos, sunDir)), 64.0));

	vec3 cloudColor = ubo.skyCloudColor.rgb * mix(1.0, (1.0 - exp(sunDir.y)) * 0.2, -sunDir.y * 0.2 + 0.5);

	if (pos.y > 0.0) {
		float density = smoothstep(1.0 - cirrus, 1.0, Fbm(pos / pos.y * 2.0 + time * 0.05, simplified)) * 0.3;
		color = mix(color, cloudColor * 4.0, density * pos.y);

		vec3 cpos = pos;
		cpos.y = smoothstep(-0.5, 1.5, pos.y);
		cpos.xz /= cpos.y;
		for (int i = 0; i < (simplified ? 1 : 2); i++) {
			density = smoothstep(1.0 - cumulus, 1.0, Fbm((0.7 + float(i) * 0.01) * cpos + time * 0.3, simplified));
			color = mix(color, cloudColor * density * 5.0, min(density, 1.0) * pos.y);
		}
	}

	// GL blends the sky over the clear colour, which is the fog colour
	float alpha = 0.5 - smoothstep(-0.8, 0.0, pos.y) * (1.0 - smoothstep(-0.5, 0.3, pos.y));
	return mix(ubo.fogColor.rgb, clamp(color, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
}

vec3 SkyColor(vec3 dir, bool simplified) {
	return (ubo.skyBoxRot[1].w > 0.5)
		? SkyBoxColor(dir, ubo.skyBoxRot[1].w > 1.5)
		: ModernSkyColor(dir, simplified);
}
