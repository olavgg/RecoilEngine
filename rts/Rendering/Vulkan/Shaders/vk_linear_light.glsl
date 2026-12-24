/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

// Quality path tracing adds up light in linear colours. OpenGL, and with it all of the game's maps, models and effects,
// add and multiply gamma encoded ones. SetLinearLight() in VkRenderer.cpp matches the brightness of both.
// Include after ubo

const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);

// What cus_gl4's tone mapping does to the midtones of models, split between their colour and the light they get.
// SetLinearLight() applies MODEL_LIGHT_GAIN to the sun and the sky.
const float MODEL_ALBEDO_GAIN = 1.94;
const float MODEL_LIGHT_GAIN = 2.1;

const float WHITE_HOT = 2.0; // OpenGL cuts off at 1, and this at what still looks like that colour on bright screens

const float SKY_LIGHT_DISTANCE = 1e5; // the glow of lights in front of the sky

const float EMISSIVE_GAIN = 9.0;
const float DYNAMIC_LIGHT_GAIN = 4.5;

float MaxChannel(vec3 color) {
	return max(color.r, max(color.g, color.b));
}

vec3 ToLinear(vec3 color) {
	return pow(max(color, vec3(0.0)), vec3(2.2));
}

vec3 ToGamma(vec3 color) {
	return pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
}

vec3 LimitPeak(vec3 color, float limit) {
	return color * min(limit / max(MaxChannel(color), 1e-5), 1.0);
}

vec3 LinearAlbedo(vec3 color, bool isModel) {
	color = ToLinear(color);
	if (!isModel)
		return color;
	// That tone mapping also darkens what is dark, and turns bright blue paint towards the colour of the sky by clipping it
	float peak = MaxChannel(color);
	color *= MODEL_ALBEDO_GAIN * 1.4 * pow(peak, 0.22);
	float saturation = 1.0 - min(color.r, min(color.g, color.b)) / max(MaxChannel(color), 1e-5);
	float limit = 1.0 + 0.9 * saturation; // OpenGL shows such paint brighter than white
	return mix(LimitPeak(color, limit), min(color, vec3(limit)), 0.65);
}

// What light adds to a colour in OpenGL, which adds it to the gamma encoded one: bright colours gain much more
vec3 AddEncoded(vec3 color, vec3 encodedLight) {
	return ToLinear(ToGamma(color) + encodedLight) - color;
}

// The same for a highlight on a model, which cus_gl4 adds before its tone mapping
vec3 AddModelHighlight(vec3 color, vec3 highlight) {
	const float BRIGHTNESS = 1.5; // brightnessFactor of cus_gl4
	vec3 y = min(ToGamma(color) / BRIGHTNESS, vec3(1.3));
	vec3 a = 4.75 - 3.5 * y;
	vec3 b = 0.75 - 0.85 * y;
	vec3 x = (sqrt(b * b + 4.0 * a * y) - b) / (2.0 * a) + highlight;
	return max(ToLinear(BRIGHTNESS * (x * (4.75 * x + 0.75)) / (x * (3.5 * x + 0.85) + 1.0)) - color, vec3(0.0));
}

// What a surface reflects at a right angle. The usual 4% of the sky would hide the dark, saturated colours of leaves and
// of the teams' paint under grey once they are linear.
vec3 BaseReflectance(vec3 linearAlbedo, float metalness, bool isModel) {
	if (!isModel)
		return mix(vec3(0.04), min(linearAlbedo, vec3(1.0)), metalness);
	// Colored paint and leaves tint what they reflect, or the sun would turn them pale
	float peak = MaxChannel(linearAlbedo);
	vec3 tint = pow(linearAlbedo / max(peak, 1e-5), vec3(0.45));
	return mix(tint * (0.025 * clamp(peak * 10.0, 0.15, 1.0)), min(linearAlbedo, vec3(1.0)), metalness);
}

// The same at a grazing angle, where paint would otherwise turn grey under a bright sky
vec3 GrazingReflectance(vec3 F0, float metalness, bool isModel) {
	float peak = MaxChannel(F0);
	if (!isModel)
		return vec3(clamp(peak * 50.0, 0.0, 1.0));
	return mix(F0 / max(peak, 1e-5) * 0.35, vec3(0.8), metalness) * clamp(peak * 50.0, 0.0, 1.0);
}

// OpenGL leaves out more of the reflections the rougher a surface is, and most of them on the ground
float ReflectionShare(float roughness, bool isModel) {
	return isModel ? 1.0 - 0.5 * roughness : 0.3 * (1.0 - roughness);
}

bool IsLeaf(float metalness) {
	return IsMarked(metalness, LEAF_METALNESS) || IsMarked(metalness, NIGHT_LEAF_METALNESS);
}

// The game darkens trees and rocks more than the ground at night, except in the light of lamps and explosions
float DayShare(float metalness) {
	return IsDarkAtNight(metalness) ? pow(ubo.linearAmbientModel.w, 2.1) : 1.0;
}

// Leaves pass on part of the light from behind
float FacingLight(float NdotL, bool isLeaf) {
	return max(NdotL, isLeaf ? -0.6 * NdotL : 0.0);
}

// The strength of glowing parts, 0 to 1 in the textures
float LinearEmission(float strength) {
	return strength * strength * EMISSIVE_GAIN;
}

// Glows that OpenGL adds to the gamma encoded image
vec3 LinearGlow(vec3 color) {
	float peak = MaxChannel(color);
	// The hue of a single layer. OpenGL shows many on top of each other, which turns orange into yellow.
	return pow(max(color, vec3(0.0)) / max(peak, 1e-5), vec3(1.75)) * (pow(peak, 1.6) * (1.0 + 5.0 * peak * peak * peak));
}

uint PackRGB9E5(vec3 color) {
	color = clamp(color, vec3(0.0), vec3(65408.0));
	int exponent = max(-16, int(floor(log2(max(MaxChannel(color), 1e-6))))) + 16;
	float scale = exp2(float(24 - exponent));
	if (floor(MaxChannel(color) * scale + 0.5) >= 512.0) {
		scale *= 0.5;
		++exponent;
	}
	uvec3 mantissa = uvec3(floor(color * scale + 0.5));
	return mantissa.r | (mantissa.g << 9u) | (mantissa.b << 18u) | (uint(exponent) << 27u);
}

vec3 UnpackRGB9E5(uint bits) {
	return vec3(bits & 511u, (bits >> 9u) & 511u, (bits >> 18u) & 511u) * exp2(float(bits >> 27u) - 24.0);
}
