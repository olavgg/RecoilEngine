#version 460
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */
layout(location = 0) out vec2 outUV;
void main() {
	vec2 pos = vec2((gl_VertexIndex & 1) * 4.0 - 1.0, (gl_VertexIndex & 2) * 2.0 - 1.0);
	outUV = pos * 0.5 + 0.5;
	gl_Position = vec4(pos, 1.0, 1.0);
}
