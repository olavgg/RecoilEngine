/*-------------------------------------------------------------------------
 *
 * VkOverlayRenderer.cpp
 *	  Implementation of batched Vulkan 2D/3D overlays and offscreen FBOs.
 *
 * Pipeline layout & state table:
 *   All built-in overlay draws share one descriptor set (set 0 = bindless
 *   texture heap from VkTextureCache) and a 112-byte push constant block
 *   holding the MVP matrix, color multiplier, clamp rect, texture slot,
 *   shading mode, flags, and alpha-test reference.
 *
 *   Because Vulkan graphics pipelines bake blend mode, topology, and depth
 *   state in upfront, Init() pre-creates a flat lookup table indexed by
 *   PipeIndex(topology, blend, depth) for four attachment variants:
 *     - screenPipes           (RGBA8_UNORM + depth/stencil)
 *     - screenNoDepthPipes    (RGBA8_UNORM, no depth attachment)
 *     - screenHdrPipes        (R16G16B16A16_SFLOAT + depth/stencil)
 *     - screenHdrNoDepthPipes (R16G16B16A16_SFLOAT, no depth attachment)
 *
 *   Native GL4 widget draws (VkGL4Runtime) are interleaved directly inside
 *   queuedCmds via gl4DrawIdx >= 0 so LuaUI painter's order matches OpenGL
 *   exactly.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/Rendering/Vulkan/VkOverlayRenderer.cpp
 *
 *-------------------------------------------------------------------------
 */

#ifndef HEADLESS

#include "VkOverlayRenderer.h"
#include "VkGL4Runtime.h"
#include "Shaders/VkEmbeddedShaders.h"
#include "System/Log/ILog.h"
#include "System/Simd/SimdDispatch.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace RecoilVk {

uint32_t VkOverlayRenderer::PackRGBA8(float r, float g, float b, float a)
{
	const uint32_t cr = static_cast<uint32_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f + 0.5f);
	const uint32_t cg = static_cast<uint32_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f + 0.5f);
	const uint32_t cb = static_cast<uint32_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f + 0.5f);
	const uint32_t ca = static_cast<uint32_t>(std::clamp(a, 0.0f, 1.0f) * 255.0f + 0.5f);
	return cr | (cg << 8u) | (cb << 16u) | (ca << 24u);
}

void VkOverlayRenderer::SetLineWidth(const VkContext& ctx, VkCommandBuffer cmd, float width)
{
	if (width <= 0.0f)
		return;
	const auto& range = ctx.deviceProps.limits.lineWidthRange;
	ctx.fn.vkCmdSetLineWidth(cmd, ctx.hasWideLines ? std::clamp(width, std::max(range[0], 1.0f), range[1]) : 1.0f);
}

uint8_t VkOverlayRenderer::PipeIndex(VkUiTopology topo, VkUiBlend blend, VkUiDepth depth)
{
	return static_cast<uint8_t>(
		(static_cast<uint32_t>(topo) * static_cast<uint32_t>(VkUiBlend::Count) + static_cast<uint32_t>(blend))
		* static_cast<uint32_t>(VkUiDepth::Count)
		+ static_cast<uint32_t>(depth)
	);
}

bool VkOverlayRenderer::Init(const VkContext& ctx, const VkTextureCache& texCache, VkFormat depthStencilFmt)
{
	if (initialized)
		return true;
	if (!ctx.initialized || texCache.setLayout == VK_NULL_HANDLE)
		return false;
	screenDepthFormat = depthStencilFmt;

	// Pipeline layout: set 0 = bindless texture heap, push constants = VkUiPushConstants (112 bytes)
	VkPushConstantRange pcr{};
	pcr.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	pcr.offset = 0;
	pcr.size = sizeof(VkUiPushConstants);

	VkPipelineLayoutCreateInfo plCi{};
	plCi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	plCi.setLayoutCount = 1;
	plCi.pSetLayouts = &texCache.setLayout;
	plCi.pushConstantRangeCount = 1;
	plCi.pPushConstantRanges = &pcr;
	if (ctx.fn.vkCreatePipelineLayout(ctx.device, &plCi, nullptr, &pipeLayout) != VK_SUCCESS) {
		Destroy(ctx);
		return false;
	}

	if (!CreateShaderModule(ctx, kVkUiVertSpv, kVkUiVertSpvWords, uiVertMod)
	 || !CreateShaderModule(ctx, kVkUiFragSpv, kVkUiFragSpvWords, uiFragMod)) {
		Destroy(ctx);
		return false;
	}

	bool ok = true;
	for (uint32_t t = 0; t < static_cast<uint32_t>(VkUiTopology::Count); ++t) {
		for (uint32_t b = 0; b < static_cast<uint32_t>(VkUiBlend::Count); ++b) {
			for (uint32_t d = 0; d < static_cast<uint32_t>(VkUiDepth::Count); ++d) {
				const uint8_t idx = PipeIndex(static_cast<VkUiTopology>(t), static_cast<VkUiBlend>(b), static_cast<VkUiDepth>(d));
				ok &= BuildPipeline(ctx, static_cast<VkUiTopology>(t), static_cast<VkUiBlend>(b), static_cast<VkUiDepth>(d),
					VK_FORMAT_R8G8B8A8_UNORM, screenDepthFormat, screenPipes[idx]);
				ok &= BuildPipeline(ctx, static_cast<VkUiTopology>(t), static_cast<VkUiBlend>(b), VkUiDepth::Off,
					VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, screenNoDepthPipes[idx]);
				ok &= BuildPipeline(ctx, static_cast<VkUiTopology>(t), static_cast<VkUiBlend>(b), static_cast<VkUiDepth>(d),
					VK_FORMAT_R16G16B16A16_SFLOAT, screenDepthFormat, screenHdrPipes[idx]);
				ok &= BuildPipeline(ctx, static_cast<VkUiTopology>(t), static_cast<VkUiBlend>(b), VkUiDepth::Off,
					VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_UNDEFINED, screenHdrNoDepthPipes[idx]);
			}
		}
	}
	ok &= BuildPipeline(ctx, VkUiTopology::Triangles, VkUiBlend::None, VkUiDepth::Off,
		VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, offscreenRgba8Pipe);
	ok &= BuildPipeline(ctx, VkUiTopology::Triangles, VkUiBlend::None, VkUiDepth::Off,
		VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_UNDEFINED, offscreenRgb10A2Pipe);

	if (!ok) {
		LOG_L(L_ERROR, "[VkOverlayRenderer] Failed to create overlay graphics pipelines");
		Destroy(ctx);
		return false;
	}

	const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		if (!CreateBuffer(ctx, MAX_VERTS_PER_FRAME * sizeof(VkUiVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, hostMem, true, vertBufs[i])
		 || !CreateBuffer(ctx, MAX_INDCS_PER_FRAME * sizeof(uint32_t),   VK_BUFFER_USAGE_INDEX_BUFFER_BIT,  hostMem, true, indxBufs[i])) {
			Destroy(ctx);
			return false;
		}
	}
	if (!CreateBuffer(ctx, 16384u * sizeof(VkUiVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, hostMem, true, offscreenVertBuf)
	 || !CreateBuffer(ctx, 32768u * sizeof(uint32_t),   VK_BUFFER_USAGE_INDEX_BUFFER_BIT,  hostMem, true, offscreenIndxBuf)) {
		Destroy(ctx);
		return false;
	}

	queuedCmds.reserve(2048);
	initialized = true;
	LOG("[VkOverlayRenderer] Initialized native Vulkan UI/Font/RmlUi/Overlay renderer (%u ring verts/frame)", MAX_VERTS_PER_FRAME);
	return true;
}

bool VkOverlayRenderer::BuildPipeline(
	const VkContext& ctx,
	VkUiTopology topo,
	VkUiBlend blendMode,
	VkUiDepth depthMode,
	VkFormat colorFmt,
	VkFormat depthFmt,
	VkPipeline& outPipe,
	const VkOverlayCustomState* custom
) const
{
	if (uiVertMod == VK_NULL_HANDLE || uiFragMod == VK_NULL_HANDLE || pipeLayout == VK_NULL_HANDLE)
		return false;

	VkPipelineShaderStageCreateInfo stages[2]{};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = uiVertMod;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = uiFragMod;
	stages[1].pName = "main";

	VkVertexInputBindingDescription vBind{};
	vBind.binding = 0;
	vBind.stride = sizeof(VkUiVertex);
	vBind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription vAttrs[3]{};
	vAttrs[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(VkUiVertex, x) };
	vAttrs[1] = { 1, 0, VK_FORMAT_R32G32_SFLOAT,    offsetof(VkUiVertex, u) };
	vAttrs[2] = { 2, 0, VK_FORMAT_R8G8B8A8_UNORM,   offsetof(VkUiVertex, rgba) };

	VkPipelineVertexInputStateCreateInfo vi{};
	vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vi.vertexBindingDescriptionCount = 1;
	vi.pVertexBindingDescriptions = &vBind;
	vi.vertexAttributeDescriptionCount = 3;
	vi.pVertexAttributeDescriptions = vAttrs;

	VkPipelineViewportStateCreateInfo vp{};
	vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	vp.viewportCount = 1;
	vp.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo rs{};
	rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rs.polygonMode = VK_POLYGON_MODE_FILL;
	rs.cullMode = VK_CULL_MODE_NONE;
	rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rs.lineWidth = 1.0f;
	if (custom != nullptr) {
		switch (custom->cullMode) {
			case 1u: rs.cullMode = VK_CULL_MODE_FRONT_BIT; break;
			case 2u: rs.cullMode = VK_CULL_MODE_BACK_BIT; break;
			case 3u: rs.cullMode = VK_CULL_MODE_FRONT_AND_BACK; break;
			default: rs.cullMode = VK_CULL_MODE_NONE; break;
		}
		rs.frontFace = (custom->frontFace != 0u) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
		rs.depthBiasEnable = (custom->polygonOffsetEnable != 0u) ? VK_TRUE : VK_FALSE;
	}

	VkPipelineMultisampleStateCreateInfo ms{};
	ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

	const bool fmtHasStencil = (depthFmt == VK_FORMAT_D32_SFLOAT_S8_UINT || depthFmt == VK_FORMAT_D24_UNORM_S8_UINT);
	const bool wantStencil = (custom != nullptr && custom->stencilEnable != 0u && fmtHasStencil);
	const bool wantPolyOffset = (custom != nullptr && custom->polygonOffsetEnable != 0u);
	VkDynamicState dynStates[7]{};
	uint32_t dynCount = 0u;
	dynStates[dynCount++] = VK_DYNAMIC_STATE_VIEWPORT;
	dynStates[dynCount++] = VK_DYNAMIC_STATE_SCISSOR;
	if (wantStencil) {
		dynStates[dynCount++] = VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK;
		dynStates[dynCount++] = VK_DYNAMIC_STATE_STENCIL_WRITE_MASK;
		dynStates[dynCount++] = VK_DYNAMIC_STATE_STENCIL_REFERENCE;
	}
	if (wantPolyOffset) {
		dynStates[dynCount++] = VK_DYNAMIC_STATE_DEPTH_BIAS;
	}
	if (topo == VkUiTopology::Lines) {
		dynStates[dynCount++] = VK_DYNAMIC_STATE_LINE_WIDTH;
	}
	VkPipelineDynamicStateCreateInfo dyn{};
	dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dyn.dynamicStateCount = dynCount;
	dyn.pDynamicStates = dynStates;

	VkPipelineInputAssemblyStateCreateInfo ia{};
	ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	ia.topology = (topo == VkUiTopology::Lines)
		? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
		: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

	VkPipelineDepthStencilStateCreateInfo ds{};
	ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	ds.depthTestEnable  = (depthFmt != VK_FORMAT_UNDEFINED && depthMode != VkUiDepth::Off) ? VK_TRUE : VK_FALSE;
	ds.depthWriteEnable = (depthFmt != VK_FORMAT_UNDEFINED && depthMode == VkUiDepth::TestWrite) ? VK_TRUE : VK_FALSE;
	ds.depthCompareOp   = (custom != nullptr) ? static_cast<VkCompareOp>(custom->depthFunc) : VK_COMPARE_OP_LESS_OR_EQUAL;
	if (wantStencil) {
		ds.stencilTestEnable = VK_TRUE;
		ds.front.failOp      = static_cast<VkStencilOp>(custom->stencilFailFront);
		ds.front.passOp      = static_cast<VkStencilOp>(custom->stencilZPassFront);
		ds.front.depthFailOp = static_cast<VkStencilOp>(custom->stencilZFailFront);
		ds.front.compareOp   = static_cast<VkCompareOp>(custom->stencilCompareFront);
		ds.back.failOp       = static_cast<VkStencilOp>(custom->stencilFailBack);
		ds.back.passOp       = static_cast<VkStencilOp>(custom->stencilZPassBack);
		ds.back.depthFailOp  = static_cast<VkStencilOp>(custom->stencilZFailBack);
		ds.back.compareOp    = static_cast<VkCompareOp>(custom->stencilCompareBack);
	}

	VkPipelineColorBlendAttachmentState att{};
	const uint8_t cMask = (custom != nullptr) ? (custom->colorWriteMask & 0xFu) : 0xFu;
	att.colorWriteMask = static_cast<VkColorComponentFlags>(cMask);

	const bool hwLogicOp = (custom != nullptr && custom->logicOpEnable != 0u && ctx.hasLogicOp);
	const bool emulInvert = (custom != nullptr && custom->logicOpEnable != 0u && !ctx.hasLogicOp
		&& custom->logicOp == static_cast<uint8_t>(VK_LOGIC_OP_INVERT));

	if (hwLogicOp) {
		att.blendEnable = VK_FALSE;
	} else if (emulInvert) {
		att.blendEnable = VK_TRUE;
		att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
		att.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
		att.colorBlendOp = VK_BLEND_OP_ADD;
		att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
		att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
		att.alphaBlendOp = VK_BLEND_OP_ADD;
	} else if (custom != nullptr && custom->useCustomBlend != 0u) {
		att.blendEnable = (custom->blendEnable != 0u) ? VK_TRUE : VK_FALSE;
		att.srcColorBlendFactor = static_cast<VkBlendFactor>(custom->srcColor);
		att.dstColorBlendFactor = static_cast<VkBlendFactor>(custom->dstColor);
		att.colorBlendOp        = static_cast<VkBlendOp>(custom->colorOp);
		att.srcAlphaBlendFactor = static_cast<VkBlendFactor>(custom->srcAlpha);
		att.dstAlphaBlendFactor = static_cast<VkBlendFactor>(custom->dstAlpha);
		att.alphaBlendOp        = static_cast<VkBlendOp>(custom->alphaOp);
	} else {
		switch (blendMode) {
			case VkUiBlend::None:
				att.blendEnable = VK_FALSE;
				break;
			case VkUiBlend::Alpha:
				att.blendEnable = VK_TRUE;
				att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
				att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
				att.colorBlendOp = VK_BLEND_OP_ADD;
				att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
				att.alphaBlendOp = VK_BLEND_OP_ADD;
				break;
			case VkUiBlend::PremulAlpha:
				att.blendEnable = VK_TRUE;
				att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
				att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
				att.colorBlendOp = VK_BLEND_OP_ADD;
				att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
				att.alphaBlendOp = VK_BLEND_OP_ADD;
				break;
			case VkUiBlend::Additive:
				att.blendEnable = VK_TRUE;
				att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
				att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
				att.colorBlendOp = VK_BLEND_OP_ADD;
				att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				att.alphaBlendOp = VK_BLEND_OP_ADD;
				break;
			case VkUiBlend::AdditiveOne:
				att.blendEnable = VK_TRUE;
				att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
				att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
				att.colorBlendOp = VK_BLEND_OP_ADD;
				att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				att.alphaBlendOp = VK_BLEND_OP_ADD;
				break;
			case VkUiBlend::RevSubtract:
				att.blendEnable = VK_TRUE;
				att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
				att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
				att.colorBlendOp = VK_BLEND_OP_REVERSE_SUBTRACT;
				att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
				att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				att.alphaBlendOp = VK_BLEND_OP_ADD;
				break;
			case VkUiBlend::Multiply:
				att.blendEnable = VK_TRUE;
				att.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
				att.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
				att.colorBlendOp = VK_BLEND_OP_ADD;
				att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
				att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				att.alphaBlendOp = VK_BLEND_OP_ADD;
				break;
			case VkUiBlend::R2tPremul:
			default:
				att.blendEnable = VK_TRUE;
				att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
				att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
				att.colorBlendOp = VK_BLEND_OP_ADD;
				att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
				att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				att.alphaBlendOp = VK_BLEND_OP_ADD;
				break;
		}
	}
	// Offscreen pipelines have no depth format; their alpha belongs to the Lua texture being drawn
	if (depthFmt != VK_FORMAT_UNDEFINED)
		TrackUiCoverage(att);

	VkPipelineColorBlendStateCreateInfo cb{};
	cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	cb.logicOpEnable = hwLogicOp ? VK_TRUE : VK_FALSE;
	cb.logicOp = hwLogicOp ? static_cast<VkLogicOp>(custom->logicOp) : VK_LOGIC_OP_COPY;
	cb.attachmentCount = 1;
	cb.pAttachments = &att;

	VkPipelineRenderingCreateInfo rendCi{};
	rendCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
	rendCi.colorAttachmentCount = 1;
	rendCi.pColorAttachmentFormats = &colorFmt;
	rendCi.depthAttachmentFormat = depthFmt;
	rendCi.stencilAttachmentFormat = fmtHasStencil ? depthFmt : VK_FORMAT_UNDEFINED;

	VkGraphicsPipelineCreateInfo gpCi{};
	gpCi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	gpCi.pNext = &rendCi;
	gpCi.stageCount = 2;
	gpCi.pStages = stages;
	gpCi.pVertexInputState = &vi;
	gpCi.pInputAssemblyState = &ia;
	gpCi.pViewportState = &vp;
	gpCi.pRasterizationState = &rs;
	gpCi.pMultisampleState = &ms;
	gpCi.pDepthStencilState = &ds;
	gpCi.pColorBlendState = &cb;
	gpCi.pDynamicState = &dyn;
	gpCi.layout = pipeLayout;

	return ctx.fn.vkCreateGraphicsPipelines(ctx.device, ctx.pipelineCache, 1, &gpCi, nullptr, &outPipe) == VK_SUCCESS;
}

VkPipeline VkOverlayRenderer::GetOrCreateCustomPipe(
	const VkContext& ctx,
	VkFormat colorFmt,
	VkFormat depthFmt,
	uint8_t pipeIdx,
	const VkOverlayCustomState& custom
)
{
	CustomPipeKey key{};
	key.colorFmt = colorFmt;
	key.depthFmt = depthFmt;
	key.pipeIdx = pipeIdx;
	key.colorWriteMask = custom.colorWriteMask & 0xFu;
	key.cullMode = custom.cullMode;
	key.frontFace = custom.frontFace;
	key.depthFunc = custom.depthFunc;
	key.useCustomBlend = custom.useCustomBlend;
	if (custom.useCustomBlend != 0u) {
		key.blendEnable = custom.blendEnable;
		key.srcColor = custom.srcColor;
		key.dstColor = custom.dstColor;
		key.colorOp = custom.colorOp;
		key.srcAlpha = custom.srcAlpha;
		key.dstAlpha = custom.dstAlpha;
		key.alphaOp = custom.alphaOp;
	}
	key.logicOpEnable = custom.logicOpEnable;
	if (custom.logicOpEnable != 0u)
		key.logicOp = custom.logicOp;
	key.stencilEnable = custom.stencilEnable;
	if (custom.stencilEnable != 0u) {
		key.stencilCompareFront = custom.stencilCompareFront;
		key.stencilFailFront    = custom.stencilFailFront;
		key.stencilZFailFront   = custom.stencilZFailFront;
		key.stencilZPassFront   = custom.stencilZPassFront;
		key.stencilCompareBack  = custom.stencilCompareBack;
		key.stencilFailBack     = custom.stencilFailBack;
		key.stencilZFailBack    = custom.stencilZFailBack;
		key.stencilZPassBack    = custom.stencilZPassBack;
	}
	key.polygonOffsetEnable = custom.polygonOffsetEnable;
	auto it = customStatePipes.find(key);
	if (it != customStatePipes.end())
		return it->second;

	const uint32_t dCount = static_cast<uint32_t>(VkUiDepth::Count);
	const uint32_t bCount = static_cast<uint32_t>(VkUiBlend::Count);
	const uint32_t t = static_cast<uint32_t>(pipeIdx) / (bCount * dCount);
	const uint32_t b = (static_cast<uint32_t>(pipeIdx) / dCount) % bCount;
	const uint32_t d = static_cast<uint32_t>(pipeIdx) % dCount;

	VkPipeline pipe = VK_NULL_HANDLE;
	if (!BuildPipeline(ctx, static_cast<VkUiTopology>(t), static_cast<VkUiBlend>(b), static_cast<VkUiDepth>(d),
			colorFmt, depthFmt, pipe, &custom)) {
		customStatePipes.emplace(key, VK_NULL_HANDLE);
		return VK_NULL_HANDLE;
	}
	customStatePipes.emplace(key, pipe);
	return pipe;
}

VkPipeline VkOverlayRenderer::GetOrCreateOffscreenPipe(const VkContext& ctx, VkFormat colorFmt, uint8_t pipeIdx)
{
	if (colorFmt == VK_FORMAT_R8G8B8A8_UNORM && pipeIdx < NUM_SCREEN_PIPES)
		return screenNoDepthPipes[pipeIdx];
	if (colorFmt == VK_FORMAT_R16G16B16A16_SFLOAT && pipeIdx < NUM_SCREEN_PIPES)
		return screenHdrNoDepthPipes[pipeIdx];

	const uint32_t dCount = static_cast<uint32_t>(VkUiDepth::Count);
	const uint32_t bCount = static_cast<uint32_t>(VkUiBlend::Count);
	const uint32_t t = static_cast<uint32_t>(pipeIdx) / (bCount * dCount);
	const uint32_t b = (static_cast<uint32_t>(pipeIdx) / dCount) % bCount;
	const uint8_t normIdx = PipeIndex(static_cast<VkUiTopology>(t), static_cast<VkUiBlend>(b), VkUiDepth::Off);

	const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(colorFmt)) << 8u) | static_cast<uint64_t>(normIdx);
	auto it = offscreenFormatPipes.find(key);
	if (it != offscreenFormatPipes.end())
		return it->second;

	VkPipeline pipe = VK_NULL_HANDLE;
	if (!BuildPipeline(ctx, static_cast<VkUiTopology>(t), static_cast<VkUiBlend>(b), VkUiDepth::Off,
			colorFmt, VK_FORMAT_UNDEFINED, pipe)) {
		offscreenFormatPipes.emplace(key, VK_NULL_HANDLE);
		return VK_NULL_HANDLE;
	}
	offscreenFormatPipes.emplace(key, pipe);
	return pipe;
}

void VkOverlayRenderer::Destroy(const VkContext& ctx)
{
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	auto killPipe = [&](VkPipeline& p) {
		if (p != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE) {
			ctx.fn.vkDestroyPipeline(ctx.device, p, nullptr);
			p = VK_NULL_HANDLE;
		}
	};
	for (uint32_t i = 0; i < NUM_SCREEN_PIPES; ++i) {
		killPipe(screenPipes[i]);
		killPipe(screenNoDepthPipes[i]);
		killPipe(screenHdrPipes[i]);
		killPipe(screenHdrNoDepthPipes[i]);
	}
	killPipe(offscreenRgba8Pipe);
	killPipe(offscreenRgb10A2Pipe);
	for (auto& kv : offscreenFormatPipes) {
		killPipe(kv.second);
	}
	offscreenFormatPipes.clear();
	for (auto& kv : customStatePipes) {
		killPipe(kv.second);
	}
	customStatePipes.clear();
	if (uiVertMod != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE) {
		ctx.fn.vkDestroyShaderModule(ctx.device, uiVertMod, nullptr);
		uiVertMod = VK_NULL_HANDLE;
	}
	if (uiFragMod != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE) {
		ctx.fn.vkDestroyShaderModule(ctx.device, uiFragMod, nullptr);
		uiFragMod = VK_NULL_HANDLE;
	}

	if (pipeLayout != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE) {
		ctx.fn.vkDestroyPipelineLayout(ctx.device, pipeLayout, nullptr);
		pipeLayout = VK_NULL_HANDLE;
	}

	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		DestroyBuffer(ctx, vertBufs[i]);
		DestroyBuffer(ctx, indxBufs[i]);
	}
	DestroyBuffer(ctx, offscreenVertBuf);
	DestroyBuffer(ctx, offscreenIndxBuf);
	ResetMatchState(ctx);
	initialized = false;
}

void VkOverlayRenderer::ClearOffscreenState(const VkContext& ctx)
{
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr && !offscreenDepthCache.empty())
		ctx.fn.vkDeviceWaitIdle(ctx.device);
	for (auto& de : offscreenDepthCache) {
		DestroyImage(ctx, de.img);
	}
	offscreenDepthCache.clear();
	ClearQueuedOffscreenPasses();
}

void VkOverlayRenderer::ResetMatchState(const VkContext& ctx)
{
	ClearOffscreenState(ctx);
	ClearQueuedCmds();
	vertCursor = 0;
	indxCursor = 0;
	pendingClear = false;
	pendingClearStencil = 0u;
}

void VkOverlayRenderer::BeginFrame(uint32_t frameIdx)
{
	activeFrame = frameIdx % MAX_FRAMES_IN_FLIGHT;
	++frameSeq;
	vertCursor = 0;
	indxCursor = 0;
	ClearQueuedCmds();
	ClearQueuedOffscreenPasses();
	pendingClear = false;
	pendingClearStencil = 0u;
}

void VkOverlayRenderer::RequestClear(float r, float g, float b, float a, uint32_t stencilVal)
{
	pendingClear = true;
	pendingClearColor[0] = r;
	pendingClearColor[1] = g;
	pendingClearColor[2] = b;
	pendingClearColor[3] = a;
	pendingClearStencil = stencilVal & 0xFFu;
	// Clearing the full screen discards earlier screen draws; preserve ring cursor if offscreen passes hold verts
	ClearQueuedCmds();
	if (queuedOffscreenPasses.empty()) {
		vertCursor = 0;
		indxCursor = 0;
	}
}

void VkOverlayRenderer::QueueScreenClear(
	bool clearColor,
	const float rgba[4],
	bool clearDepth,
	float depthVal,
	bool clearStencil,
	uint32_t stencilVal,
	bool hasScissor,
	VkRect2D scissor
)
{
	if (!initialized || (!clearColor && !clearDepth && !clearStencil))
		return;
	QueuedCmd cmd{};
	cmd.pipeIdx = 0xFFu;
	cmd.isClear = true;
	cmd.clearAspectFlags = (clearColor ? 1u : 0u) | (clearDepth ? 2u : 0u) | (clearStencil ? 4u : 0u);
	if (clearColor && rgba != nullptr) {
		std::memcpy(cmd.clearRgba, rgba, sizeof(cmd.clearRgba));
	}
	cmd.clearDepthVal = depthVal;
	cmd.clearStencilVal = stencilVal & 0xFFu;
	cmd.hasScissor = hasScissor;
	cmd.scissor = scissor;
	queuedCmds.push_back(cmd);
}

void VkOverlayRenderer::ClearPendingClear()
{
	pendingClear = false;
	pendingClearStencil = 0u;
	// Strip any pre-world clear-only commands so they do not wipe freshly rendered 3D world depth/color.
	bool onlyClears = !queuedCmds.empty();
	for (const QueuedCmd& qc : queuedCmds) {
		if (!qc.isClear) {
			onlyClears = false;
			break;
		}
	}
	if (onlyClears)
		ClearQueuedCmds();
}

void VkOverlayRenderer::DiscardQueuedDraws()
{
	ClearQueuedCmds();
	if (queuedOffscreenPasses.empty()) {
		vertCursor = 0;
		indxCursor = 0;
	}
	pendingClear = false;
}

namespace {

constexpr float kIdentityMvp[16] = {
	1.0f, 0.0f, 0.0f, 0.0f,
	0.0f, 1.0f, 0.0f, 0.0f,
	0.0f, 0.0f, 1.0f, 0.0f,
	0.0f, 0.0f, 0.0f, 1.0f
};
constexpr float kWhiteColorMod[4] = { 1.0f, 1.0f, 1.0f, 1.0f };

inline bool CanBakeAffine2D(const VkOverlayDrawDesc& desc, uint32_t vertCount)
{
	if (desc.depth != VkUiDepth::Off || vertCount > 512u)
		return false;
	const float* m = desc.mvp;
	if (m[3] != 0.0f || m[7] != 0.0f || m[11] != 0.0f || m[15] != 1.0f)
		return false;
	const float* c = desc.colorMod;
	if (c[0] < 0.0f || c[0] > 1.0f || c[1] < 0.0f || c[1] > 1.0f
	 || c[2] < 0.0f || c[2] > 1.0f || c[3] < 0.0f || c[3] > 1.0f)
		return false;
	return true;
}

#if RECOIL_HAS_X86_AVX2_DISPATCH
RECOIL_TARGET_AVX2_FMA
static void CopyOrBakeVerticesAvx2(
	VkUiVertex* dstV,
	const VkUiVertex* srcV,
	uint32_t vertCount,
	const float* m,
	float yFlip,
	bool modColor,
	uint32_t cmR,
	uint32_t cmG,
	uint32_t cmB,
	uint32_t cmA
)
{
	const __m256 vm0  = _mm256_set1_ps(m[0]);
	const __m256 vm4  = _mm256_set1_ps(m[4]);
	const __m256 vm8  = _mm256_set1_ps(m[8]);
	const __m256 vm12 = _mm256_set1_ps(m[12]);

	const __m256 vm1  = _mm256_set1_ps(m[1]  * yFlip);
	const __m256 vm5  = _mm256_set1_ps(m[5]  * yFlip);
	const __m256 vm9  = _mm256_set1_ps(m[9]  * yFlip);
	const __m256 vm13 = _mm256_set1_ps(m[13] * yFlip);

	const __m256 vm2  = _mm256_set1_ps(m[2]);
	const __m256 vm6  = _mm256_set1_ps(m[6]);
	const __m256 vm10 = _mm256_set1_ps(m[10]);
	const __m256 vm14 = _mm256_set1_ps(m[14]);

	const __m128i vMul16 = _mm_setr_epi16(
		static_cast<int16_t>(cmR), static_cast<int16_t>(cmG),
		static_cast<int16_t>(cmB), static_cast<int16_t>(cmA),
		static_cast<int16_t>(cmR), static_cast<int16_t>(cmG),
		static_cast<int16_t>(cmB), static_cast<int16_t>(cmA)
	);
	const __m256i vMul256 = _mm256_broadcastsi128_si256(vMul16);
	const __m256i vZero = _mm256_setzero_si256();

	uint32_t i = 0;
	for (; i + 8u <= vertCount; i += 8u) {
		alignas(32) float sx[8], sy[8], sz[8];
		for (uint32_t k = 0; k < 8u; ++k) {
			sx[k] = srcV[i + k].x;
			sy[k] = srcV[i + k].y;
			sz[k] = srcV[i + k].z;
		}
		const __m256 vx = _mm256_load_ps(sx);
		const __m256 vy = _mm256_load_ps(sy);
		const __m256 vz = _mm256_load_ps(sz);

		const __m256 ox = _mm256_fmadd_ps(vm0, vx, _mm256_fmadd_ps(vm4, vy, _mm256_fmadd_ps(vm8,  vz, vm12)));
		const __m256 oy = _mm256_fmadd_ps(vm1, vx, _mm256_fmadd_ps(vm5, vy, _mm256_fmadd_ps(vm9,  vz, vm13)));
		const __m256 oz = _mm256_fmadd_ps(vm2, vx, _mm256_fmadd_ps(vm6, vy, _mm256_fmadd_ps(vm10, vz, vm14)));

		alignas(32) float rx[8], ry[8], rz[8];
		_mm256_store_ps(rx, ox);
		_mm256_store_ps(ry, oy);
		_mm256_store_ps(rz, oz);

		if (!modColor) {
			for (uint32_t k = 0; k < 8u; ++k) {
				VkUiVertex& d = dstV[i + k];
				const VkUiVertex& s = srcV[i + k];
				d.x = rx[k]; d.y = ry[k]; d.z = rz[k];
				d.u = s.u;   d.v = s.v;   d.rgba = s.rgba;
			}
		} else {
			alignas(32) uint32_t colIn[8], colOut[8];
			for (uint32_t k = 0; k < 8u; ++k) colIn[k] = srcV[i + k].rgba;
			const __m256i vc = _mm256_load_si256(reinterpret_cast<const __m256i*>(colIn));
			const __m256i lo16 = _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_unpacklo_epi8(vc, vZero), vMul256), 8);
			const __m256i hi16 = _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_unpackhi_epi8(vc, vZero), vMul256), 8);
			const __m256i packed = _mm256_packus_epi16(lo16, hi16);
			_mm256_store_si256(reinterpret_cast<__m256i*>(colOut), packed);
			for (uint32_t k = 0; k < 8u; ++k) {
				VkUiVertex& d = dstV[i + k];
				const VkUiVertex& s = srcV[i + k];
				d.x = rx[k]; d.y = ry[k]; d.z = rz[k];
				d.u = s.u;   d.v = s.v;   d.rgba = colOut[k];
			}
		}
	}
	for (; i < vertCount; ++i) {
		const VkUiVertex& s = srcV[i];
		VkUiVertex& d = dstV[i];
		d.x = m[0] * s.x + m[4] * s.y + m[8]  * s.z + m[12];
		d.y = (m[1] * s.x + m[5] * s.y + m[9]  * s.z + m[13]) * yFlip;
		d.z = m[2] * s.x + m[6] * s.y + m[10] * s.z + m[14];
		d.u = s.u;
		d.v = s.v;
		if (!modColor) {
			d.rgba = s.rgba;
		} else {
			const uint32_t r = ((s.rgba & 0xFFu) * cmR) >> 8u;
			const uint32_t g = (((s.rgba >> 8u) & 0xFFu) * cmG) >> 8u;
			const uint32_t b = (((s.rgba >> 16u) & 0xFFu) * cmB) >> 8u;
			const uint32_t a = (((s.rgba >> 24u) & 0xFFu) * cmA) >> 8u;
			d.rgba = std::min(r, 255u) | (std::min(g, 255u) << 8u) | (std::min(b, 255u) << 16u) | (std::min(a, 255u) << 24u);
		}
	}
}
#endif

inline void CopyOrBakeVertices(
	VkUiVertex* dstV,
	const VkUiVertex* srcV,
	uint32_t vertCount,
	const VkOverlayDrawDesc& desc,
	bool bake2D
)
{
	if (!bake2D) {
		std::memcpy(dstV, srcV, static_cast<size_t>(vertCount) * sizeof(VkUiVertex));
		return;
	}
	const float* m = desc.mvp;
	const float yFlip = ((desc.flags & 1u) != 0u) ? -1.0f : 1.0f;
	const float* c = desc.colorMod;
	const bool modColor = (c[0] != 1.0f || c[1] != 1.0f || c[2] != 1.0f || c[3] != 1.0f);
	const uint32_t cmR = modColor ? static_cast<uint32_t>(c[0] * 256.0f + 0.5f) : 256u;
	const uint32_t cmG = modColor ? static_cast<uint32_t>(c[1] * 256.0f + 0.5f) : 256u;
	const uint32_t cmB = modColor ? static_cast<uint32_t>(c[2] * 256.0f + 0.5f) : 256u;
	const uint32_t cmA = modColor ? static_cast<uint32_t>(c[3] * 256.0f + 0.5f) : 256u;

#if RECOIL_HAS_X86_AVX2_DISPATCH
	if (vertCount >= 8u && RecoilSimd::HasAvx2Fma()) {
		CopyOrBakeVerticesAvx2(dstV, srcV, vertCount, m, yFlip, modColor, cmR, cmG, cmB, cmA);
		return;
	}
#endif

	for (uint32_t i = 0; i < vertCount; ++i) {
		const VkUiVertex& s = srcV[i];
		VkUiVertex& d = dstV[i];
		d.x = m[0] * s.x + m[4] * s.y + m[8]  * s.z + m[12];
		d.y = (m[1] * s.x + m[5] * s.y + m[9]  * s.z + m[13]) * yFlip;
		d.z = m[2] * s.x + m[6] * s.y + m[10] * s.z + m[14];
		d.u = s.u;
		d.v = s.v;
		if (!modColor) {
			d.rgba = s.rgba;
		} else {
			const uint32_t r = ((s.rgba & 0xFFu) * cmR) >> 8u;
			const uint32_t g = (((s.rgba >> 8u) & 0xFFu) * cmG) >> 8u;
			const uint32_t b = (((s.rgba >> 16u) & 0xFFu) * cmB) >> 8u;
			const uint32_t a = (((s.rgba >> 24u) & 0xFFu) * cmA) >> 8u;
			d.rgba = (std::min(r, 255u))
			       | (std::min(g, 255u) << 8u)
			       | (std::min(b, 255u) << 16u)
			       | (std::min(a, 255u) << 24u);
		}
	}
}

} // namespace

void VkOverlayRenderer::SubmitIndexed(
	const VkOverlayDrawDesc& desc,
	const VkUiVertex* verts,
	uint32_t vertCount,
	const uint32_t* indcs,
	uint32_t indxCount
)
{
	if (!initialized || verts == nullptr || indcs == nullptr || vertCount == 0 || indxCount == 0)
		return;
	if (vertCursor + vertCount > MAX_VERTS_PER_FRAME || indxCursor + indxCount > MAX_INDCS_PER_FRAME)
		return;

	const bool bake2D = CanBakeAffine2D(desc, vertCount);
	auto* dstV = static_cast<VkUiVertex*>(vertBufs[activeFrame].mapped) + vertCursor;
	auto* dstI = static_cast<uint32_t*>(indxBufs[activeFrame].mapped) + indxCursor;
	CopyOrBakeVertices(dstV, verts, vertCount, desc, bake2D);

	const uint32_t baseV = vertCursor;
	for (uint32_t i = 0; i < indxCount; ++i) {
		dstI[i] = baseV + indcs[i];
	}

	const uint32_t firstI = indxCursor;
	vertCursor += vertCount;
	indxCursor += indxCount;

	const uint8_t pIdx = PipeIndex(desc.topology, desc.blend, desc.depth);
	const float* effMvp = bake2D ? kIdentityMvp : desc.mvp;
	const float* effColorMod = bake2D ? kWhiteColorMod : desc.colorMod;
	const uint32_t effFlags = bake2D ? (desc.flags & ~1u) : desc.flags;

	// Coalesce consecutive matching draws into one vkCmdDrawIndexed (even across different 2D transforms & colors!)
	if (!queuedCmds.empty()) {
		QueuedCmd& prev = queuedCmds.back();
		if (prev.pipeIdx == pIdx
		 && prev.lineWidth == LineWidth(desc)
		 && !prev.isClear && !prev.isScreenCopy && prev.gl4DrawIdx < 0
		 && prev.hasCustomState == desc.hasCustomState
		 && (!desc.hasCustomState || std::memcmp(&prev.customState, &desc.customState, sizeof(VkOverlayCustomState)) == 0)
		 && prev.firstIndex + prev.indexCount == firstI
		 && prev.pc.texSlot == desc.texSlot
		 && prev.pc.mode == static_cast<uint32_t>(desc.mode)
		 && prev.pc.flags == effFlags
		 && prev.pc.alphaRef == desc.alphaRef
		 && prev.hasScissor == desc.hasScissor
		 && prev.hasViewport == desc.hasViewport
		 && (!desc.hasScissor || std::memcmp(&prev.scissor, &desc.scissor, sizeof(VkRect2D)) == 0)
		 && (!desc.hasViewport || std::memcmp(&prev.viewport, &desc.viewport, sizeof(VkViewport)) == 0)
		 && std::memcmp(prev.pc.mvp, effMvp, sizeof(desc.mvp)) == 0
		 && std::memcmp(prev.pc.colorMod, effColorMod, sizeof(desc.colorMod)) == 0
		 && std::memcmp(prev.pc.srcClamp, desc.srcClamp, sizeof(desc.srcClamp)) == 0)
		{
			prev.indexCount += indxCount;
			return;
		}
	}

	QueuedCmd cmd{};
	std::memcpy(cmd.pc.mvp, effMvp, sizeof(desc.mvp));
	std::memcpy(cmd.pc.colorMod, effColorMod, sizeof(desc.colorMod));
	std::memcpy(cmd.pc.srcClamp, desc.srcClamp, sizeof(desc.srcClamp));
	cmd.pc.texSlot = desc.texSlot;
	cmd.pc.mode = static_cast<uint32_t>(desc.mode);
	cmd.pc.flags = effFlags;
	cmd.pc.alphaRef = desc.alphaRef;
	cmd.firstIndex = firstI;
	cmd.indexCount = indxCount;
	cmd.pipeIdx = pIdx;
	cmd.lineWidth = LineWidth(desc);
	cmd.hasScissor = desc.hasScissor;
	cmd.scissor = desc.scissor;
	cmd.hasViewport = desc.hasViewport;
	cmd.viewport = desc.viewport;
	cmd.hasCustomState = desc.hasCustomState;
	cmd.customState = desc.customState;
	queuedCmds.push_back(cmd);
}

void VkOverlayRenderer::SubmitArrays(
	const VkOverlayDrawDesc& desc,
	const VkUiVertex* verts,
	uint32_t vertCount
)
{
	if (!initialized || verts == nullptr || vertCount == 0)
		return;
	if (vertCursor + vertCount > MAX_VERTS_PER_FRAME || indxCursor + vertCount > MAX_INDCS_PER_FRAME)
		return;

	const bool bake2D = CanBakeAffine2D(desc, vertCount);
	auto* dstV = static_cast<VkUiVertex*>(vertBufs[activeFrame].mapped) + vertCursor;
	auto* dstI = static_cast<uint32_t*>(indxBufs[activeFrame].mapped) + indxCursor;
	CopyOrBakeVertices(dstV, verts, vertCount, desc, bake2D);

	const uint32_t baseV = vertCursor;
	for (uint32_t i = 0; i < vertCount; ++i) {
		dstI[i] = baseV + i;
	}

	const uint32_t firstI = indxCursor;
	vertCursor += vertCount;
	indxCursor += vertCount;

	const uint8_t pIdx = PipeIndex(desc.topology, desc.blend, desc.depth);
	const float* effMvp = bake2D ? kIdentityMvp : desc.mvp;
	const float* effColorMod = bake2D ? kWhiteColorMod : desc.colorMod;
	const uint32_t effFlags = bake2D ? (desc.flags & ~1u) : desc.flags;

	if (!queuedCmds.empty()) {
		QueuedCmd& prev = queuedCmds.back();
		if (prev.pipeIdx == pIdx
		 && prev.lineWidth == LineWidth(desc)
		 && !prev.isClear && !prev.isScreenCopy && prev.gl4DrawIdx < 0
		 && prev.hasCustomState == desc.hasCustomState
		 && (!desc.hasCustomState || std::memcmp(&prev.customState, &desc.customState, sizeof(VkOverlayCustomState)) == 0)
		 && prev.firstIndex + prev.indexCount == firstI
		 && prev.pc.texSlot == desc.texSlot
		 && prev.pc.mode == static_cast<uint32_t>(desc.mode)
		 && prev.pc.flags == effFlags
		 && prev.pc.alphaRef == desc.alphaRef
		 && prev.hasScissor == desc.hasScissor
		 && prev.hasViewport == desc.hasViewport
		 && (!desc.hasScissor || std::memcmp(&prev.scissor, &desc.scissor, sizeof(VkRect2D)) == 0)
		 && (!desc.hasViewport || std::memcmp(&prev.viewport, &desc.viewport, sizeof(VkViewport)) == 0)
		 && std::memcmp(prev.pc.mvp, effMvp, sizeof(desc.mvp)) == 0
		 && std::memcmp(prev.pc.colorMod, effColorMod, sizeof(desc.colorMod)) == 0
		 && std::memcmp(prev.pc.srcClamp, desc.srcClamp, sizeof(desc.srcClamp)) == 0)
		{
			prev.indexCount += vertCount;
			return;
		}
	}

	QueuedCmd cmd{};
	std::memcpy(cmd.pc.mvp, effMvp, sizeof(desc.mvp));
	std::memcpy(cmd.pc.colorMod, effColorMod, sizeof(desc.colorMod));
	std::memcpy(cmd.pc.srcClamp, desc.srcClamp, sizeof(desc.srcClamp));
	cmd.pc.texSlot = desc.texSlot;
	cmd.pc.mode = static_cast<uint32_t>(desc.mode);
	cmd.pc.flags = effFlags;
	cmd.pc.alphaRef = desc.alphaRef;
	cmd.firstIndex = firstI;
	cmd.indexCount = vertCount;
	cmd.pipeIdx = pIdx;
	cmd.lineWidth = LineWidth(desc);
	cmd.hasScissor = desc.hasScissor;
	cmd.scissor = desc.scissor;
	cmd.hasViewport = desc.hasViewport;
	cmd.viewport = desc.viewport;
	cmd.hasCustomState = desc.hasCustomState;
	cmd.customState = desc.customState;
	queuedCmds.push_back(cmd);
}

void VkOverlayRenderer::SubmitQuads(
	const VkOverlayDrawDesc& desc,
	const VkUiVertex* verts,
	uint32_t vertCount
)
{
	const uint32_t qCount = vertCount / 4u;
	if (!initialized || verts == nullptr || qCount == 0u)
		return;
	const uint32_t vCount = qCount * 4u;
	const uint32_t iCount = qCount * 6u;
	if (vertCursor + vCount > MAX_VERTS_PER_FRAME || indxCursor + iCount > MAX_INDCS_PER_FRAME)
		return;

	const bool bake2D = CanBakeAffine2D(desc, vCount);
	auto* dstV = static_cast<VkUiVertex*>(vertBufs[activeFrame].mapped) + vertCursor;
	auto* dstI = static_cast<uint32_t*>(indxBufs[activeFrame].mapped) + indxCursor;
	CopyOrBakeVertices(dstV, verts, vCount, desc, bake2D);

	uint32_t baseV = vertCursor;
	for (uint32_t q = 0; q < qCount; ++q) {
		dstI[0] = baseV + 0u; dstI[1] = baseV + 1u; dstI[2] = baseV + 2u;
		dstI[3] = baseV + 0u; dstI[4] = baseV + 2u; dstI[5] = baseV + 3u;
		baseV += 4u;
		dstI += 6;
	}

	const uint32_t firstI = indxCursor;
	vertCursor += vCount;
	indxCursor += iCount;

	const uint8_t pIdx = PipeIndex(VkUiTopology::Triangles, desc.blend, desc.depth);
	const float* effMvp = bake2D ? kIdentityMvp : desc.mvp;
	const float* effColorMod = bake2D ? kWhiteColorMod : desc.colorMod;
	const uint32_t effFlags = bake2D ? (desc.flags & ~1u) : desc.flags;

	if (!queuedCmds.empty()) {
		QueuedCmd& prev = queuedCmds.back();
		if (prev.pipeIdx == pIdx
		 && prev.lineWidth == LineWidth(desc)
		 && !prev.isClear && !prev.isScreenCopy && prev.gl4DrawIdx < 0
		 && prev.hasCustomState == desc.hasCustomState
		 && (!desc.hasCustomState || std::memcmp(&prev.customState, &desc.customState, sizeof(VkOverlayCustomState)) == 0)
		 && prev.firstIndex + prev.indexCount == firstI
		 && prev.pc.texSlot == desc.texSlot
		 && prev.pc.mode == static_cast<uint32_t>(desc.mode)
		 && prev.pc.flags == effFlags
		 && prev.pc.alphaRef == desc.alphaRef
		 && prev.hasScissor == desc.hasScissor
		 && prev.hasViewport == desc.hasViewport
		 && (!desc.hasScissor || std::memcmp(&prev.scissor, &desc.scissor, sizeof(VkRect2D)) == 0)
		 && (!desc.hasViewport || std::memcmp(&prev.viewport, &desc.viewport, sizeof(VkViewport)) == 0)
		 && std::memcmp(prev.pc.mvp, effMvp, sizeof(desc.mvp)) == 0
		 && std::memcmp(prev.pc.colorMod, effColorMod, sizeof(desc.colorMod)) == 0
		 && std::memcmp(prev.pc.srcClamp, desc.srcClamp, sizeof(desc.srcClamp)) == 0)
		{
			prev.indexCount += iCount;
			return;
		}
	}

	QueuedCmd cmd{};
	std::memcpy(cmd.pc.mvp, effMvp, sizeof(desc.mvp));
	std::memcpy(cmd.pc.colorMod, effColorMod, sizeof(desc.colorMod));
	std::memcpy(cmd.pc.srcClamp, desc.srcClamp, sizeof(desc.srcClamp));
	cmd.pc.texSlot = desc.texSlot;
	cmd.pc.mode = static_cast<uint32_t>(desc.mode);
	cmd.pc.flags = effFlags;
	cmd.pc.alphaRef = desc.alphaRef;
	cmd.firstIndex = firstI;
	cmd.indexCount = iCount;
	cmd.pipeIdx = pIdx;
	cmd.lineWidth = LineWidth(desc);
	cmd.hasScissor = desc.hasScissor;
	cmd.scissor = desc.scissor;
	cmd.hasViewport = desc.hasViewport;
	cmd.viewport = desc.viewport;
	cmd.hasCustomState = desc.hasCustomState;
	cmd.customState = desc.customState;
	queuedCmds.push_back(cmd);
}

void VkOverlayRenderer::QueueOffscreenClear(
	VkImage targetImage,
	VkImageView targetView,
	VkFormat targetFormat,
	VkExtent2D targetExtent,
	uint32_t mipLevel,
	uint32_t arrayLayer,
	const float clearRgba[4],
	bool scissored,
	VkRect2D scissorRect,
	bool hasDepth,
	bool clearDepth,
	float clearDepthVal
)
{
	if (!initialized || targetImage == VK_NULL_HANDLE || targetView == VK_NULL_HANDLE
	 || targetExtent.width == 0 || targetExtent.height == 0)
		return;

	// If unscissored and the last pass targets the same view with no draws yet and no scissored clear, fold clear into it
	const uint32_t curScreenPos = static_cast<uint32_t>(queuedCmds.size());
	if (!scissored && !queuedOffscreenPasses.empty()) {
		QueuedOffscreenPass& last = queuedOffscreenPasses.back();
		if (!last.isMipGen && !last.isImageCopy && !last.clearScissored && last.afterScreenCmdIdx == curScreenPos
		 && last.targetImage == targetImage && last.targetView == targetView
		 && last.mipLevel == mipLevel && last.arrayLayer == arrayLayer && last.cmds.empty()) {
			if (clearRgba != nullptr) {
				last.clearColor = true;
				last.clearScissored = false;
				std::memcpy(last.clearRgba, clearRgba, sizeof(last.clearRgba));
			}
			if (hasDepth) last.hasDepth = true;
			if (clearDepth) {
				last.hasDepth = true;
				last.clearDepth = true;
				last.clearDepthVal = clearDepthVal;
			}
			return;
		}
	}

	QueuedOffscreenPass pass{};
	pass.targetImage = targetImage;
	pass.targetView = targetView;
	pass.targetFormat = targetFormat;
	pass.targetExtent = targetExtent;
	pass.mipLevel = mipLevel;
	pass.arrayLayer = arrayLayer;
	pass.clearColor = (clearRgba != nullptr);
	pass.clearScissored = scissored;
	if (clearRgba != nullptr) {
		std::memcpy(pass.clearRgba, clearRgba, sizeof(pass.clearRgba));
	}
	pass.clearRect = scissorRect;
	pass.hasDepth = hasDepth || clearDepth;
	pass.clearDepth = clearDepth;
	pass.clearDepthVal = clearDepthVal;
	pass.afterScreenCmdIdx = curScreenPos;
	queuedOffscreenPasses.push_back(std::move(pass));
}

void VkOverlayRenderer::QueueOffscreenIndexed(
	VkImage targetImage,
	VkImageView targetView,
	VkFormat targetFormat,
	VkExtent2D targetExtent,
	uint32_t mipLevel,
	uint32_t arrayLayer,
	const VkOverlayDrawDesc& desc,
	const VkUiVertex* verts,
	uint32_t vertCount,
	const uint32_t* indcs,
	uint32_t indxCount
)
{
	if (!initialized || targetImage == VK_NULL_HANDLE || targetView == VK_NULL_HANDLE
	 || targetExtent.width == 0 || targetExtent.height == 0
	 || verts == nullptr || indcs == nullptr || vertCount == 0 || indxCount == 0)
		return;
	if (vertCursor + vertCount > MAX_VERTS_PER_FRAME || indxCursor + indxCount > MAX_INDCS_PER_FRAME)
		return;

	const bool bake2D = CanBakeAffine2D(desc, vertCount);
	auto* dstV = static_cast<VkUiVertex*>(vertBufs[activeFrame].mapped) + vertCursor;
	auto* dstI = static_cast<uint32_t*>(indxBufs[activeFrame].mapped) + indxCursor;
	CopyOrBakeVertices(dstV, verts, vertCount, desc, bake2D);

	const uint32_t baseV = vertCursor;
	for (uint32_t i = 0; i < indxCount; ++i) {
		dstI[i] = baseV + indcs[i];
	}

	const uint32_t firstI = indxCursor;
	vertCursor += vertCount;
	indxCursor += indxCount;

	// Batch consecutive draws targeting the same (targetImage, targetView, mipLevel, arrayLayer) into ONE pass,
	// but never absorb a depth-bearing pass (whose queued depth clear must be preserved for subsequent GL4 draws).
	const uint32_t curScreenPos = static_cast<uint32_t>(queuedCmds.size());
	QueuedOffscreenPass* pass = nullptr;
	if (!queuedOffscreenPasses.empty()) {
		QueuedOffscreenPass& last = queuedOffscreenPasses.back();
		if (!last.isMipGen && !last.isImageCopy && last.afterScreenCmdIdx == curScreenPos
		 && last.targetImage == targetImage && last.targetView == targetView
		 && last.mipLevel == mipLevel && last.arrayLayer == arrayLayer && !last.hasDepth) {
			pass = &last;
		}
	}
	if (pass == nullptr) {
		QueuedOffscreenPass np{};
		np.targetImage = targetImage;
		np.targetView = targetView;
		np.targetFormat = targetFormat;
		np.targetExtent = targetExtent;
		np.mipLevel = mipLevel;
		np.arrayLayer = arrayLayer;
		np.afterScreenCmdIdx = curScreenPos;
		queuedOffscreenPasses.push_back(std::move(np));
		pass = &queuedOffscreenPasses.back();
	}

	const uint8_t pIdx = PipeIndex(desc.topology, desc.blend, VkUiDepth::Off);
	const float* effMvp = bake2D ? kIdentityMvp : desc.mvp;
	const float* effColorMod = bake2D ? kWhiteColorMod : desc.colorMod;
	const uint32_t effFlags = bake2D ? (desc.flags & ~1u) : desc.flags;
	if (!pass->cmds.empty()) {
		QueuedCmd& prev = pass->cmds.back();
		if (prev.pipeIdx == pIdx
		 && prev.lineWidth == LineWidth(desc)
		 && !prev.isClear && !prev.isScreenCopy && prev.gl4DrawIdx < 0
		 && prev.hasCustomState == desc.hasCustomState
		 && (!desc.hasCustomState || std::memcmp(&prev.customState, &desc.customState, sizeof(VkOverlayCustomState)) == 0)
		 && prev.firstIndex + prev.indexCount == firstI
		 && prev.pc.texSlot == desc.texSlot
		 && prev.pc.mode == static_cast<uint32_t>(desc.mode)
		 && prev.pc.flags == effFlags
		 && prev.pc.alphaRef == desc.alphaRef
		 && prev.hasScissor == desc.hasScissor
		 && prev.hasViewport == desc.hasViewport
		 && (!desc.hasScissor || std::memcmp(&prev.scissor, &desc.scissor, sizeof(VkRect2D)) == 0)
		 && (!desc.hasViewport || std::memcmp(&prev.viewport, &desc.viewport, sizeof(VkViewport)) == 0)
		 && std::memcmp(prev.pc.mvp, effMvp, sizeof(desc.mvp)) == 0
		 && std::memcmp(prev.pc.colorMod, effColorMod, sizeof(desc.colorMod)) == 0
		 && std::memcmp(prev.pc.srcClamp, desc.srcClamp, sizeof(desc.srcClamp)) == 0)
		{
			prev.indexCount += indxCount;
			return;
		}
	}

	QueuedCmd cmd{};
	std::memcpy(cmd.pc.mvp, effMvp, sizeof(desc.mvp));
	std::memcpy(cmd.pc.colorMod, effColorMod, sizeof(desc.colorMod));
	std::memcpy(cmd.pc.srcClamp, desc.srcClamp, sizeof(desc.srcClamp));
	cmd.pc.texSlot = desc.texSlot;
	cmd.pc.mode = static_cast<uint32_t>(desc.mode);
	cmd.pc.flags = effFlags;
	cmd.pc.alphaRef = desc.alphaRef;
	cmd.firstIndex = firstI;
	cmd.indexCount = indxCount;
	cmd.pipeIdx = pIdx;
	cmd.lineWidth = LineWidth(desc);
	cmd.hasScissor = desc.hasScissor;
	cmd.scissor = desc.scissor;
	cmd.hasViewport = desc.hasViewport;
	cmd.viewport = desc.viewport;
	cmd.hasCustomState = desc.hasCustomState;
	cmd.customState = desc.customState;
	pass->cmds.push_back(cmd);
}

void VkOverlayRenderer::SubmitGL4Draw(int32_t gl4DrawIdx, bool isGrass, bool isMapExtension)
{
	if (!initialized || gl4DrawIdx < 0)
		return;
	QueuedCmd cmd{};
	cmd.gl4DrawIdx = gl4DrawIdx;
	cmd.isGrass = isGrass;
	cmd.isMapExtension = isMapExtension;
	cmd.pipeIdx = 0xFFu;
	queuedCmds.push_back(cmd);
}

void VkOverlayRenderer::QueueOffscreenGL4Draw(
	VkImage targetImage,
	VkImageView targetView,
	VkFormat targetFormat,
	VkExtent2D targetExtent,
	uint32_t mipLevel,
	uint32_t arrayLayer,
	int32_t gl4DrawIdx,
	bool hasDepth
)
{
	if (!initialized || gl4DrawIdx < 0 || targetImage == VK_NULL_HANDLE || targetView == VK_NULL_HANDLE
	 || targetExtent.width == 0 || targetExtent.height == 0)
		return;
	const uint32_t curScreenPos = static_cast<uint32_t>(queuedCmds.size());
	QueuedOffscreenPass* pass = nullptr;
	if (!queuedOffscreenPasses.empty()) {
		QueuedOffscreenPass& back = queuedOffscreenPasses.back();
		if (!back.isMipGen && !back.isImageCopy && back.afterScreenCmdIdx == curScreenPos
		 && back.targetImage == targetImage && back.targetView == targetView
		 && back.mipLevel == mipLevel && back.arrayLayer == arrayLayer
		 && (back.hasDepth == hasDepth || back.cmds.empty())) {
			back.hasDepth = back.hasDepth || hasDepth;
			pass = &back;
		}
	}
	if (pass == nullptr) {
		QueuedOffscreenPass np{};
		np.targetImage = targetImage;
		np.targetView = targetView;
		np.targetFormat = targetFormat;
		np.targetExtent = targetExtent;
		np.mipLevel = mipLevel;
		np.arrayLayer = arrayLayer;
		np.hasDepth = hasDepth;
		np.afterScreenCmdIdx = curScreenPos;
		queuedOffscreenPasses.push_back(std::move(np));
		pass = &queuedOffscreenPasses.back();
	}
	QueuedCmd cmd{};
	cmd.gl4DrawIdx = gl4DrawIdx;
	cmd.pipeIdx = 0xFFu;
	pass->cmds.push_back(cmd);
}

void VkOverlayRenderer::QueueMipGen(VkImage image, VkExtent2D extent, uint32_t mipLevels)
{
	if (!initialized || image == VK_NULL_HANDLE || mipLevels <= 1u || extent.width == 0 || extent.height == 0)
		return;
	QueuedOffscreenPass pass{};
	pass.targetImage = image;
	pass.targetExtent = extent;
	pass.isMipGen = true;
	pass.mipGenLevels = mipLevels;
	pass.afterScreenCmdIdx = static_cast<uint32_t>(queuedCmds.size());
	queuedOffscreenPasses.push_back(std::move(pass));
}

void VkOverlayRenderer::QueueScreenImageCopy(
	VkImage dstImage,
	VkImageView dstView,
	VkFormat dstFormat,
	VkExtent2D dstExtent,
	uint32_t dstMip,
	int32_t dstX,
	int32_t dstY,
	int32_t srcX,
	int32_t srcY,
	uint32_t width,
	uint32_t height
)
{
	if (!initialized || dstImage == VK_NULL_HANDLE || width == 0 || height == 0
	 || dstExtent.width == 0 || dstExtent.height == 0)
		return;
	QueuedCmd cmd{};
	cmd.pipeIdx = 0xFFu;
	cmd.isScreenCopy = true;
	cmd.copyDstImage = dstImage;
	cmd.copyDstView = dstView;
	cmd.copyDstFormat = dstFormat;
	cmd.copyDstExtent = dstExtent;
	cmd.copyDstMip = dstMip;
	cmd.copyDstX = dstX;
	cmd.copyDstY = dstY;
	cmd.copySrcX = srcX;
	cmd.copySrcY = srcY;
	cmd.copyWidth = width;
	cmd.copyHeight = height;
	if (dstView != VK_NULL_HANDLE && uiLayerSlots[activeFrame] != 0u
	 && vertCursor + 6u <= MAX_VERTS_PER_FRAME && indxCursor + 6u <= MAX_INDCS_PER_FRAME) {
		// Full-screen quad for BlendUiLayerIntoScreenCopy; the texture's first row is the bottom of the screen
		static constexpr float CORNERS[6][2] = { { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, { 0, 1 } };
		auto* dstV = static_cast<VkUiVertex*>(vertBufs[activeFrame].mapped) + vertCursor;
		auto* dstI = static_cast<uint32_t*>(indxBufs[activeFrame].mapped) + indxCursor;
		for (uint32_t c = 0; c < 6u; ++c) {
			dstV[c] = {};
			dstV[c].x = CORNERS[c][0] * 2.0f - 1.0f;
			dstV[c].y = CORNERS[c][1] * 2.0f - 1.0f;
			dstV[c].u = CORNERS[c][0];
			dstV[c].v = 1.0f - CORNERS[c][1];
			dstV[c].rgba = 0xFFFFFFFFu;
			dstI[c] = vertCursor + c;
		}
		cmd.firstIndex = indxCursor;
		cmd.indexCount = 6u;
		vertCursor += 6u;
		indxCursor += 6u;
	}
	queuedCmds.push_back(cmd);
}

bool VkOverlayRenderer::HasPreUnitDraws() const
{
	for (const QueuedCmd& qc : queuedCmds) {
		if (qc.isPostUnitSplit || qc.isScreenUiSplit)
			return false;
		if (!qc.isClear && !qc.isScreenCopy && !qc.isInScene && !qc.isGroundDecalsSplit)
			return true;
	}
	return false;
}

std::vector<int32_t> VkOverlayRenderer::TakeMapExtensionDraws()
{
	std::vector<int32_t> draws;
	for (QueuedCmd& qc : queuedCmds) {
		if (qc.isPostUnitSplit || qc.isScreenUiSplit)
			break;
		if (!qc.isMapExtension || qc.isInScene)
			continue;
		qc.isInScene = true;
		draws.push_back(qc.gl4DrawIdx);
	}
	return draws;
}

/*
 * BlendUiLayerIntoScreenCopy
 *    In HDR the UI lives in its own layer until present, so a copy of the
 *    screen taken while the UI is drawn (blur behind panels) also needs the
 *    UI drawn so far.  Expects both images in the layouts the copy left them.
 */
void VkOverlayRenderer::BlendUiLayerIntoScreenCopy(
	const VkContext& ctx,
	const VkTextureCache& texCache,
	VkCommandBuffer cmd,
	const QueuedCmd& qc,
	VkImage uiImage,
	VkExtent2D screenExtent
)
{
	const uint32_t uiSlot = uiLayerSlots[activeFrame];
	if (qc.indexCount == 0u || qc.copyDstView == VK_NULL_HANDLE || uiSlot == 0u)
		return;
	const VkPipeline pipe = GetOrCreateOffscreenPipe(ctx, qc.copyDstFormat, PipeIndex(VkUiTopology::Triangles, VkUiBlend::PremulAlpha, VkUiDepth::Off));
	if (pipe == VK_NULL_HANDLE)
		return;

	const auto uiToLayout = [&](VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
		ctx.TransitionImage(cmd, uiImage, VK_IMAGE_ASPECT_COLOR_BIT, from, to, srcStage, srcAccess, dstStage, dstAccess);
	};
	const auto dstToLayout = [&](VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
		VkImageMemoryBarrier2 bar{};
		bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		bar.srcStageMask = srcStage; bar.srcAccessMask = srcAccess;
		bar.dstStageMask = dstStage; bar.dstAccessMask = dstAccess;
		bar.oldLayout = from; bar.newLayout = to;
		bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		bar.image = qc.copyDstImage;
		bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, qc.copyDstMip, 1u, 0u, 1u };
		VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dep.imageMemoryBarrierCount = 1u;
		dep.pImageMemoryBarriers = &bar;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
	};

	uiToLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	dstToLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

	VkRenderingAttachmentInfo att{};
	att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	att.imageView = qc.copyDstView;
	att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingInfo ri{};
	ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	ri.renderArea = { { 0, 0 }, qc.copyDstExtent };
	ri.layerCount = 1;
	ri.colorAttachmentCount = 1;
	ri.pColorAttachments = &att;
	ctx.fn.vkCmdBeginRendering(cmd, &ri);

	// The quad spans the whole screen, shifted like the copy and cut to the copied rectangle
	const VkViewport vp{
		static_cast<float>(qc.copyDstX - qc.copySrcX), static_cast<float>(qc.copyDstY - qc.copySrcY),
		static_cast<float>(screenExtent.width), static_cast<float>(screenExtent.height), 0.0f, 1.0f
	};
	const int32_t x0 = std::clamp(qc.copyDstX, 0, static_cast<int32_t>(qc.copyDstExtent.width));
	const int32_t y0 = std::clamp(qc.copyDstY, 0, static_cast<int32_t>(qc.copyDstExtent.height));
	const VkRect2D sc{ { x0, y0 }, {
		std::min(qc.copyWidth,  qc.copyDstExtent.width  - static_cast<uint32_t>(x0)),
		std::min(qc.copyHeight, qc.copyDstExtent.height - static_cast<uint32_t>(y0))
	} };
	VkUiPushConstants pc{};
	std::memcpy(pc.mvp, kIdentityMvp, sizeof(pc.mvp));
	std::fill(std::begin(pc.colorMod), std::end(pc.colorMod), 1.0f);
	pc.texSlot = uiSlot;
	pc.mode = static_cast<uint32_t>(VkUiMode::TexPremulRGBA);

	const VkDeviceSize zeroOff = 0;
	ctx.fn.vkCmdSetViewport(cmd, 0, 1, &vp);
	ctx.fn.vkCmdSetScissor(cmd, 0, 1, &sc);
	ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
	ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &texCache.bindlessSet, 0, nullptr);
	ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &vertBufs[activeFrame].buffer, &zeroOff);
	ctx.fn.vkCmdBindIndexBuffer(cmd, indxBufs[activeFrame].buffer, 0, VK_INDEX_TYPE_UINT32);
	ctx.fn.vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
	ctx.fn.vkCmdDrawIndexed(cmd, qc.indexCount, 1u, qc.firstIndex, 0, 0u);
	ctx.fn.vkCmdEndRendering(cmd);

	uiToLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	dstToLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void VkOverlayRenderer::QueueOffscreenImageCopy(
	VkImage srcImage,
	VkExtent2D srcExtent,
	uint32_t srcMip,
	VkImage dstImage,
	VkExtent2D dstExtent,
	uint32_t dstMip,
	int32_t dstX,
	int32_t dstY,
	int32_t srcX,
	int32_t srcY,
	uint32_t width,
	uint32_t height
)
{
	if (!initialized || srcImage == VK_NULL_HANDLE || dstImage == VK_NULL_HANDLE
	 || width == 0 || height == 0 || srcExtent.width == 0 || srcExtent.height == 0
	 || dstExtent.width == 0 || dstExtent.height == 0)
		return;
	QueuedOffscreenPass pass{};
	pass.isImageCopy = true;
	pass.targetImage = dstImage;
	pass.targetExtent = dstExtent;
	pass.mipLevel = dstMip;
	pass.copySrcImage = srcImage;
	pass.copySrcExtent = srcExtent;
	pass.copySrcMip = srcMip;
	pass.copySrcX = srcX;
	pass.copySrcY = srcY;
	pass.copyDstX = dstX;
	pass.copyDstY = dstY;
	pass.copyWidth = width;
	pass.copyHeight = height;
	pass.afterScreenCmdIdx = static_cast<uint32_t>(queuedCmds.size());
	queuedOffscreenPasses.push_back(std::move(pass));
}

void VkOverlayRenderer::FlushOffscreenPassesImmediate(
	const VkContext& ctx,
	const VkTextureCache& texCache,
	VkGL4Runtime* gl4
)
{
	if (!initialized || queuedOffscreenPasses.empty())
		return;
	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE)
		return;
	RecordOffscreenPasses(ctx, texCache, cmd, gl4);
	ctx.EndOneShot(cmd);
	ClearQueuedOffscreenPasses();
}

void VkOverlayRenderer::FinishOffscreenPasses(const VkContext& ctx)
{
	ClearQueuedOffscreenPasses();

	// Evict stale offscreen depth buffers unused for > 180 frames (guaranteed idle past MAX_FRAMES_IN_FLIGHT).
	for (size_t i = 0; i < offscreenDepthCache.size(); ) {
		if (frameSeq > offscreenDepthCache[i].lastUsedFrame + 180u) {
			DestroyImage(ctx, offscreenDepthCache[i].img);
			offscreenDepthCache[i] = offscreenDepthCache.back();
			offscreenDepthCache.pop_back();
		} else {
			++i;
		}
	}
}

void VkOverlayRenderer::RecordOffscreenPasses(
	const VkContext& ctx,
	const VkTextureCache& texCache,
	VkCommandBuffer cmd,
	VkGL4Runtime* gl4
)
{
	RecordOffscreenPassRange(ctx, texCache, cmd, gl4, numRecordedOffscreen, queuedOffscreenPasses.size());
	FinishOffscreenPasses(ctx);
}

void VkOverlayRenderer::RecordOffscreenPassRange(
	const VkContext& ctx,
	const VkTextureCache& texCache,
	VkCommandBuffer cmd,
	VkGL4Runtime* gl4,
	size_t beginIdx,
	size_t endIdx
)
{
	if (!initialized || queuedOffscreenPasses.empty() || beginIdx >= endIdx || cmd == VK_NULL_HANDLE || ctx.fn.vkCmdBeginRendering == nullptr)
		return;
	endIdx = std::min(endIdx, queuedOffscreenPasses.size());

	const VkDeviceSize zeroOff = 0;
	for (size_t passIdx = beginIdx; passIdx < endIdx; ++passIdx) {
		const QueuedOffscreenPass& pass = queuedOffscreenPasses[passIdx];
		if (pass.isMipGen) {
			if (pass.targetImage == VK_NULL_HANDLE || pass.mipGenLevels <= 1u
			 || pass.targetExtent.width == 0 || pass.targetExtent.height == 0)
				continue;
			VkImageMemoryBarrier2 bar{};
			bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			bar.image = pass.targetImage;
			VkDependencyInfo dep{};
			dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dep.imageMemoryBarrierCount = 1;
			dep.pImageMemoryBarriers = &bar;

			bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
			bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			bar.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
			bar.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
			bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

			int32_t mw = static_cast<int32_t>(pass.targetExtent.width);
			int32_t mh = static_cast<int32_t>(pass.targetExtent.height);
			for (uint32_t lvl = 1u; lvl < pass.mipGenLevels; ++lvl) {
				bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, lvl, 1u, 0u, 1u };
				bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				bar.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
				bar.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
				bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bar.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

				const int32_t nw = std::max(1, mw >> 1);
				const int32_t nh = std::max(1, mh >> 1);
				VkImageBlit blit{};
				blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, lvl - 1u, 0u, 1u };
				blit.srcOffsets[1] = { mw, mh, 1 };
				blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, lvl, 0u, 1u };
				blit.dstOffsets[1] = { nw, nh, 1 };
				ctx.fn.vkCmdBlitImage(cmd,
					pass.targetImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
					pass.targetImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					1, &blit, VK_FILTER_LINEAR);

				bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, lvl - 1u, 1u, 0u, 1u };
				bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
				bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
				bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
				bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
				ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

				bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, lvl, 1u, 0u, 1u };
				bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
				bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
				ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

				mw = nw;
				mh = nh;
			}

			bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, pass.mipGenLevels - 1u, 1u, 0u, 1u };
			bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
			continue;
		}

		if (pass.isImageCopy) {
			if (pass.copySrcImage == VK_NULL_HANDLE || pass.targetImage == VK_NULL_HANDLE)
				continue;
			const int32_t sx0 = std::clamp(pass.copySrcX, 0, static_cast<int32_t>(pass.copySrcExtent.width));
			const int32_t sy0 = std::clamp(pass.copySrcY, 0, static_cast<int32_t>(pass.copySrcExtent.height));
			const int32_t dx0 = std::clamp(pass.copyDstX, 0, static_cast<int32_t>(pass.targetExtent.width));
			const int32_t dy0 = std::clamp(pass.copyDstY, 0, static_cast<int32_t>(pass.targetExtent.height));
			const int32_t maxW = std::min(
				static_cast<int32_t>(pass.copySrcExtent.width) - sx0,
				static_cast<int32_t>(pass.targetExtent.width) - dx0
			);
			const int32_t maxH = std::min(
				static_cast<int32_t>(pass.copySrcExtent.height) - sy0,
				static_cast<int32_t>(pass.targetExtent.height) - dy0
			);
			const int32_t cw = std::min(static_cast<int32_t>(pass.copyWidth), maxW);
			const int32_t ch = std::min(static_cast<int32_t>(pass.copyHeight), maxH);
			if (cw <= 0 || ch <= 0)
				continue;

			VkImageMemoryBarrier2 bars[2]{};
			for (int bi = 0; bi < 2; ++bi) {
				bars[bi].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
				bars[bi].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				bars[bi].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				bars[bi].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bars[bi].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
				bars[bi].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bars[bi].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			}
			bars[0].image = pass.copySrcImage;
			bars[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, pass.copySrcMip, 1u, 0u, 1u };
			bars[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			bars[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;

			bars[1].image = pass.targetImage;
			bars[1].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, pass.mipLevel, 1u, 0u, 1u };
			bars[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			bars[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;

			const bool sameSubres = (pass.copySrcImage == pass.targetImage && pass.copySrcMip == pass.mipLevel);
			VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dep.imageMemoryBarrierCount = sameSubres ? 1u : 2u;
			dep.pImageMemoryBarriers = sameSubres ? &bars[1] : bars;
			if (sameSubres) {
				bars[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
				bars[1].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
			}
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

			VkImageBlit blit{};
			blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, pass.copySrcMip, 0u, 1u };
			blit.srcOffsets[0] = { sx0, sy0, 0 };
			blit.srcOffsets[1] = { sx0 + cw, sy0 + ch, 1 };
			blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, pass.mipLevel, 0u, 1u };
			blit.dstOffsets[0] = { dx0, dy0, 0 };
			blit.dstOffsets[1] = { dx0 + cw, dy0 + ch, 1 };
			const VkImageLayout srcLay = sameSubres ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			const VkImageLayout dstLay = sameSubres ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			ctx.fn.vkCmdBlitImage(cmd, pass.copySrcImage, srcLay, pass.targetImage, dstLay, 1u, &blit, VK_FILTER_NEAREST);

			for (int bi = 0; bi < 2; ++bi) {
				bars[bi].srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bars[bi].srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
				bars[bi].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bars[bi].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
				bars[bi].oldLayout = bars[bi].newLayout;
				bars[bi].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			}
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
			continue;
		}

		if (pass.targetImage == VK_NULL_HANDLE || pass.targetView == VK_NULL_HANDLE
		 || pass.targetExtent.width == 0 || pass.targetExtent.height == 0)
			continue;

		VkImageMemoryBarrier2 toAtt{};
		toAtt.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		toAtt.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
			| VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		toAtt.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
			| VK_ACCESS_2_TRANSFER_WRITE_BIT;
		toAtt.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		toAtt.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
		toAtt.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		toAtt.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		toAtt.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toAtt.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toAtt.image = pass.targetImage;
		toAtt.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, pass.mipLevel, 1u, pass.arrayLayer, 1u };

		VkDependencyInfo dep{};
		dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
		dep.imageMemoryBarrierCount = 1;
		dep.pImageMemoryBarriers = &toAtt;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

		VkRenderingAttachmentInfo colorAtt{};
		colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		colorAtt.imageView = pass.targetView;
		colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		colorAtt.loadOp = (pass.clearColor && !pass.clearScissored) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
		colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		colorAtt.clearValue.color = { { pass.clearRgba[0], pass.clearRgba[1], pass.clearRgba[2], pass.clearRgba[3] } };

		VkRenderingAttachmentInfo depthAtt{};
		VkFormat activeDepthFmt = VK_FORMAT_UNDEFINED;
		if (pass.hasDepth) {
			OffscreenDepthEntry* dEntry = nullptr;
			for (auto& de : offscreenDepthCache) {
				if (de.keyImage == pass.targetImage) {
					dEntry = &de;
					break;
				}
			}
			if (dEntry == nullptr) {
				OffscreenDepthEntry ne{};
				ne.keyImage = pass.targetImage;
				offscreenDepthCache.push_back(ne);
				dEntry = &offscreenDepthCache.back();
			}
			if (dEntry->img.image == VK_NULL_HANDLE
			 || dEntry->img.extent.width != pass.targetExtent.width
			 || dEntry->img.extent.height != pass.targetExtent.height) {
				if (dEntry->img.image != VK_NULL_HANDLE) {
					if (ctx.fn.vkDeviceWaitIdle)
						ctx.fn.vkDeviceWaitIdle(ctx.device);
					DestroyImage(ctx, dEntry->img);
				}
				dEntry->initialized = false;
				CreateImage2D(ctx, pass.targetExtent, VK_FORMAT_D32_SFLOAT,
					VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, dEntry->img);
			}
			if (dEntry->img.view != VK_NULL_HANDLE) {
				activeDepthFmt = VK_FORMAT_D32_SFLOAT;
				dEntry->lastUsedFrame = frameSeq;
				const bool needFullDepthClear = !dEntry->initialized || (pass.clearDepth && !pass.clearScissored);
				if (!dEntry->initialized) {
					ctx.TransitionImage(cmd, dEntry->img.image, VK_IMAGE_ASPECT_DEPTH_BIT,
						VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
						VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
						VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
						VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
					dEntry->initialized = true;
				} else {
					ctx.TransitionImage(cmd, dEntry->img.image, VK_IMAGE_ASPECT_DEPTH_BIT,
						VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
						VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
						VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
						VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
						VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
				}
				depthAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				depthAtt.imageView = dEntry->img.view;
				depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
				depthAtt.loadOp = needFullDepthClear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
				depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
				depthAtt.clearValue.depthStencil = { pass.clearDepth ? pass.clearDepthVal : 1.0f, 0u };
			}
		}

		VkRenderingInfo ri{};
		ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		ri.renderArea = { {0, 0}, pass.targetExtent };
		ri.layerCount = 1;
		ri.colorAttachmentCount = 1;
		ri.pColorAttachments = &colorAtt;
		ri.pDepthAttachment = (activeDepthFmt != VK_FORMAT_UNDEFINED) ? &depthAtt : nullptr;

		ctx.fn.vkCmdBeginRendering(cmd, &ri);

		if (pass.clearScissored && (pass.clearColor || (pass.clearDepth && activeDepthFmt != VK_FORMAT_UNDEFINED))) {
			VkRect2D cr = pass.clearRect;
			if (cr.offset.x < 0) {
				const int32_t d = -cr.offset.x;
				cr.extent.width = (cr.extent.width > static_cast<uint32_t>(d)) ? (cr.extent.width - static_cast<uint32_t>(d)) : 0u;
				cr.offset.x = 0;
			}
			if (cr.offset.y < 0) {
				const int32_t d = -cr.offset.y;
				cr.extent.height = (cr.extent.height > static_cast<uint32_t>(d)) ? (cr.extent.height - static_cast<uint32_t>(d)) : 0u;
				cr.offset.y = 0;
			}
			if (static_cast<uint32_t>(cr.offset.x) < pass.targetExtent.width
			 && static_cast<uint32_t>(cr.offset.y) < pass.targetExtent.height) {
				cr.extent.width  = std::min(cr.extent.width,  pass.targetExtent.width  - static_cast<uint32_t>(cr.offset.x));
				cr.extent.height = std::min(cr.extent.height, pass.targetExtent.height - static_cast<uint32_t>(cr.offset.y));
				if (cr.extent.width > 0 && cr.extent.height > 0) {
					VkClearAttachment atts[2]{};
					uint32_t attCount = 0;
					if (pass.clearColor) {
						atts[attCount].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
						atts[attCount].colorAttachment = 0;
						atts[attCount].clearValue.color = { { pass.clearRgba[0], pass.clearRgba[1], pass.clearRgba[2], pass.clearRgba[3] } };
						++attCount;
					}
					if (pass.clearDepth && activeDepthFmt != VK_FORMAT_UNDEFINED) {
						atts[attCount].aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
						atts[attCount].clearValue.depthStencil = { pass.clearDepthVal, 0u };
						++attCount;
					}
					if (attCount > 0) {
						VkClearRect clrRect{};
						clrRect.rect = cr;
						clrRect.baseArrayLayer = 0;
						clrRect.layerCount = 1;
						ctx.fn.vkCmdClearAttachments(cmd, attCount, atts, 1, &clrRect);
					}
				}
			}
		}

		if (!pass.cmds.empty()) {
			const VkViewport fullVp{ 0.0f, 0.0f, static_cast<float>(pass.targetExtent.width), static_cast<float>(pass.targetExtent.height), 0.0f, 1.0f };
			const VkRect2D fullSc{ {0, 0}, pass.targetExtent };

			ctx.fn.vkCmdSetViewport(cmd, 0, 1, &fullVp);
			ctx.fn.vkCmdSetScissor(cmd, 0, 1, &fullSc);
			ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &texCache.bindlessSet, 0, nullptr);
			ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &vertBufs[activeFrame].buffer, &zeroOff);
			ctx.fn.vkCmdBindIndexBuffer(cmd, indxBufs[activeFrame].buffer, 0, VK_INDEX_TYPE_UINT32);

			VkPipeline curBoundPipe = VK_NULL_HANDLE;
			bool curCustomScissor = false;
			bool curCustomViewport = false;
			bool viewportUnknown = false;
			bool scissorUnknown = false;
			VkRect2D lastScissor = fullSc;
			VkViewport lastViewport = fullVp;

			for (const QueuedCmd& qc : pass.cmds) {
				if (qc.gl4DrawIdx >= 0 && gl4 != nullptr) {
					gl4->RecordDraw(ctx, cmd, qc.gl4DrawIdx, pass.targetFormat, activeDepthFmt, pass.targetExtent, true);
					curBoundPipe = VK_NULL_HANDLE;
					viewportUnknown = true;
					scissorUnknown = true;
					ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &texCache.bindlessSet, 0, nullptr);
					ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &vertBufs[activeFrame].buffer, &zeroOff);
					ctx.fn.vkCmdBindIndexBuffer(cmd, indxBufs[activeFrame].buffer, 0, VK_INDEX_TYPE_UINT32);
					continue;
				}
				// Non-GL4 offscreen pipelines have depthAttachmentFormat == VK_FORMAT_UNDEFINED
				if (activeDepthFmt != VK_FORMAT_UNDEFINED)
					continue;
				VkPipeline targetPipe = qc.hasCustomState
					? GetOrCreateCustomPipe(ctx, pass.targetFormat, VK_FORMAT_UNDEFINED, qc.pipeIdx, qc.customState)
					: GetOrCreateOffscreenPipe(ctx, pass.targetFormat, qc.pipeIdx);
				if (targetPipe == VK_NULL_HANDLE)
					continue;
				if (targetPipe != curBoundPipe) {
					ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, targetPipe);
					curBoundPipe = targetPipe;
				}
				SetLineWidth(ctx, cmd, qc.lineWidth);
				if (qc.hasCustomState && qc.customState.polygonOffsetEnable != 0u && ctx.fn.vkCmdSetDepthBias != nullptr) {
					ctx.fn.vkCmdSetDepthBias(cmd, qc.customState.polygonOffsetUnits, 0.0f, qc.customState.polygonOffsetFactor);
				}

				if (qc.hasViewport) {
					if (viewportUnknown || !curCustomViewport || std::memcmp(&lastViewport, &qc.viewport, sizeof(VkViewport)) != 0) {
						ctx.fn.vkCmdSetViewport(cmd, 0, 1, &qc.viewport);
						lastViewport = qc.viewport;
						curCustomViewport = true;
						viewportUnknown = false;
					}
				} else if (viewportUnknown || curCustomViewport) {
					ctx.fn.vkCmdSetViewport(cmd, 0, 1, &fullVp);
					lastViewport = fullVp;
					curCustomViewport = false;
					viewportUnknown = false;
				}

				if (qc.hasScissor) {
					VkRect2D clamped = qc.scissor;
					if (clamped.offset.x < 0) {
						const int32_t d = -clamped.offset.x;
						clamped.extent.width = (clamped.extent.width > static_cast<uint32_t>(d)) ? (clamped.extent.width - static_cast<uint32_t>(d)) : 0u;
						clamped.offset.x = 0;
					}
					if (clamped.offset.y < 0) {
						const int32_t d = -clamped.offset.y;
						clamped.extent.height = (clamped.extent.height > static_cast<uint32_t>(d)) ? (clamped.extent.height - static_cast<uint32_t>(d)) : 0u;
						clamped.offset.y = 0;
					}
					if (static_cast<uint32_t>(clamped.offset.x) >= pass.targetExtent.width
					 || static_cast<uint32_t>(clamped.offset.y) >= pass.targetExtent.height)
						continue;
					clamped.extent.width  = std::min(clamped.extent.width,  pass.targetExtent.width  - static_cast<uint32_t>(clamped.offset.x));
					clamped.extent.height = std::min(clamped.extent.height, pass.targetExtent.height - static_cast<uint32_t>(clamped.offset.y));
					if (clamped.extent.width == 0 || clamped.extent.height == 0)
						continue;
					if (scissorUnknown || !curCustomScissor || std::memcmp(&lastScissor, &clamped, sizeof(VkRect2D)) != 0) {
						ctx.fn.vkCmdSetScissor(cmd, 0, 1, &clamped);
						lastScissor = clamped;
						curCustomScissor = true;
						scissorUnknown = false;
					}
				} else if (scissorUnknown || curCustomScissor) {
					ctx.fn.vkCmdSetScissor(cmd, 0, 1, &fullSc);
					lastScissor = fullSc;
					curCustomScissor = false;
					scissorUnknown = false;
				}

				ctx.fn.vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
					0, sizeof(VkUiPushConstants), &qc.pc);
				ctx.fn.vkCmdDrawIndexed(cmd, qc.indexCount, 1u, qc.firstIndex, 0, 0u);
			}
		}

		ctx.fn.vkCmdEndRendering(cmd);

		VkImageMemoryBarrier2 toRead{};
		toRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		toRead.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		toRead.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
		toRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
			| VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		toRead.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
		toRead.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		toRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toRead.image = pass.targetImage;
		toRead.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, pass.mipLevel, 1u, pass.arrayLayer, 1u };
		dep.pImageMemoryBarriers = &toRead;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
	}
}

/*
 * MarkPostUnitPhase
 *	  Records a marker between PreUnit overlays (which can be occluded by
 *	  3D unit/feature meshes) and PostUnit DrawWorld overlays (which draw
 *	  after units). RecordScreenPass uses this to trigger the second-phase
 *	  depth resolve callback.
 */
void VkOverlayRenderer::MarkPostUnitPhase()
{
	inGroundPhase = false;
	if (!initialized)
		return;
	if (!queuedCmds.empty() && queuedCmds.back().isPostUnitSplit)
		return;
	QueuedCmd qc{};
	qc.pipeIdx = 0xFFu;
	qc.isPostUnitSplit = true;
	queuedCmds.push_back(qc);
}

void VkOverlayRenderer::MarkGroundDecalsPhase()
{
	if (!initialized)
		return;
	QueuedCmd qc{};
	qc.pipeIdx = 0xFFu;
	qc.isGroundDecalsSplit = true;
	queuedCmds.push_back(qc);
}

void VkOverlayRenderer::MarkWorldDrawn()
{
	if (!initialized)
		return;
	QueuedCmd qc{};
	qc.pipeIdx = 0xFFu;
	qc.isWorldDrawn = true;
	queuedCmds.push_back(qc);
}

/*
 * MarkScreenUiPhase
 *	  Records a marker after the full-screen effects of Draw::Screen, at the
 *	  start of the 2D HUD, tooltips, RmlUi, and cursor. When HDR output is
 *	  active, RecordScreenPass uses this marker to switch from the FP16 HDR
 *	  world target to the dedicated RGBA8_UNORM UI overlay target.
 */
void VkOverlayRenderer::MarkScreenUiPhase()
{
	if (!initialized)
		return;
	if (!queuedCmds.empty() && queuedCmds.back().isScreenUiSplit)
		return;
	QueuedCmd qc{};
	qc.pipeIdx = 0xFFu;
	qc.isScreenUiSplit = true;
	queuedCmds.push_back(qc);
}

/*
 * RecordScreenPass
 *	  Replays every queued screen-space overlay and interleaved GL4 draw
 *	  into a dynamic rendering pass. Handles PreUnit/PostUnit depth split
 *	  and (when uiColorView is provided in HDR mode) the HDR-to-RGBA8 UI
 *	  layer transition while keeping stencil clipping alive for RmlUi.
 */
void VkOverlayRenderer::RecordScreenPass(
	const VkContext& ctx,
	const VkTextureCache& texCache,
	VkCommandBuffer cmd,
	VkImageView colorView,
	VkImageView depthView,
	VkExtent2D extent,
	bool forceClearColor,
	const float fallbackClearRgba[4],
	VkGL4Runtime* gl4,
	bool clearDepth,
	const std::function<void(VkCommandBuffer)>& onPostUnitPhase,
	VkFormat colorFormat,
	VkImageView uiColorView,
	VkImage colorImage,
	VkImage uiColorImage,
	bool preserveStencil,
	bool* inOutDidPostUnit,
	bool* inOutDidScreenUi,
	const GlowCallback& onWorldDone,
	const std::function<void(VkCommandBuffer)>& onGrass,
	const std::function<void(VkCommandBuffer)>& onWorldDrawn,
	const std::function<void(VkCommandBuffer)>& onGroundDecals
)
{
	if (!initialized || colorView == VK_NULL_HANDLE || extent.width == 0 || extent.height == 0)
		return;
	const uint32_t firstCmdIdx = numRecordedCmds;
	uint32_t endCmdIdx = static_cast<uint32_t>(queuedCmds.size());
	if (recordingGround) {
		const auto isSplit = [](const QueuedCmd& qc) { return qc.isPostUnitSplit || qc.isScreenUiSplit; };
		endCmdIdx = static_cast<uint32_t>(std::find_if(queuedCmds.begin(), queuedCmds.end(), isSplit) - queuedCmds.begin());
	} else if (!forceClearColor && !pendingClear && firstCmdIdx == endCmdIdx) {
		if (!queuedOffscreenPasses.empty())
			RecordOffscreenPasses(ctx, texCache, cmd, gl4);
		return;
	}

	// Execute all offscreen FBO passes queued before the first screen command.
	size_t nextOffIdx = numRecordedOffscreen;
	while (nextOffIdx < queuedOffscreenPasses.size() && queuedOffscreenPasses[nextOffIdx].afterScreenCmdIdx <= firstCmdIdx)
		++nextOffIdx;
	if (nextOffIdx > numRecordedOffscreen)
		RecordOffscreenPassRange(ctx, texCache, cmd, gl4, numRecordedOffscreen, nextOffIdx);

	const bool useHdrTarget = (colorFormat == VK_FORMAT_R16G16B16A16_SFLOAT);
	bool didPostUnitSplit = (inOutDidPostUnit != nullptr) ? *inOutDidPostUnit : false;
	bool didScreenUiSplit = (inOutDidScreenUi != nullptr) ? *inOutDidScreenUi : false;
	const bool startOnUiLayer = didScreenUiSplit && useHdrTarget && (uiColorView != VK_NULL_HANDLE);
	bool inWorldPhase = didPostUnitSplit && !didScreenUiSplit;
	std::vector<int32_t> glowingDraws;
	bool didGrass = false;

	const bool doClear = !startOnUiLayer && !recordingGround && (forceClearColor || pendingClear);
	const float* clearRgb = pendingClear ? pendingClearColor : fallbackClearRgba;

	VkRenderingAttachmentInfo colorAtt{};
	colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	colorAtt.imageView = startOnUiLayer ? uiColorView : colorView;
	colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colorAtt.loadOp = doClear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
	colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	colorAtt.clearValue.color = { { clearRgb[0], clearRgb[1], clearRgb[2], clearRgb[3] } };

	VkRenderingAttachmentInfo depthAtt{};
	VkRenderingAttachmentInfo stencilAtt{};
	const bool hasDepth = (depthView != VK_NULL_HANDLE);
	const bool hasStencil = hasDepth && (screenDepthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT || screenDepthFormat == VK_FORMAT_D24_UNORM_S8_UINT);
	if (hasDepth) {
		depthAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		depthAtt.imageView = depthView;
		depthAtt.imageLayout = hasStencil ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
		depthAtt.loadOp = clearDepth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
		depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		depthAtt.clearValue.depthStencil = { 1.0f, 0u };
	}
	if (hasStencil) {
		stencilAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		stencilAtt.imageView = depthView;
		stencilAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
		stencilAtt.loadOp = preserveStencil ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
		stencilAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		stencilAtt.clearValue.depthStencil = { 1.0f, (pendingClear && !recordingGround) ? pendingClearStencil : 0u };
	}

	VkRenderingInfo ri{};
	ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	ri.renderArea = { {0, 0}, extent };
	ri.layerCount = 1;
	ri.colorAttachmentCount = 1;
	ri.pColorAttachments = &colorAtt;
	ri.pDepthAttachment = hasDepth ? &depthAtt : nullptr;
	ri.pStencilAttachment = hasStencil ? &stencilAtt : nullptr;

	ctx.fn.vkCmdBeginRendering(cmd, &ri);

	if (firstCmdIdx < endCmdIdx) {
		const VkViewport fullVp{ 0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f };
		const VkRect2D fullSc{ {0, 0}, extent };

		ctx.fn.vkCmdSetViewport(cmd, 0, 1, &fullVp);
		ctx.fn.vkCmdSetScissor(cmd, 0, 1, &fullSc);
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &texCache.bindlessSet, 0, nullptr);

		const VkDeviceSize zeroOff = 0;
		ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &vertBufs[activeFrame].buffer, &zeroOff);
		ctx.fn.vkCmdBindIndexBuffer(cmd, indxBufs[activeFrame].buffer, 0, VK_INDEX_TYPE_UINT32);

		VkPipeline curBoundPipe = VK_NULL_HANDLE;
		bool curCustomScissor = false;
		bool curCustomViewport = false;
		bool viewportUnknown = false;
		bool scissorUnknown = false;
		VkRect2D lastScissor = fullSc;
		VkViewport lastViewport = fullVp;

		VkFormat activeColorFmt = startOnUiLayer ? VK_FORMAT_R8G8B8A8_UNORM : colorFormat;
		VkImage activeColorImg = (startOnUiLayer && uiColorImage != VK_NULL_HANDLE) ? uiColorImage : colorImage;
		const VkFormat activeDepthFmt = hasDepth ? screenDepthFormat : VK_FORMAT_UNDEFINED;
		const VkPipeline* pipeTable = hasDepth
			? ((useHdrTarget && !startOnUiLayer) ? screenHdrPipes : screenPipes)
			: ((useHdrTarget && !startOnUiLayer) ? screenHdrNoDepthPipes : screenNoDepthPipes);
		bool hasLastPc = false;
		bool overlayBindingsDirty = false;
		VkUiPushConstants lastPc{};

		const auto resumeRendering = [&]() {
			colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
			depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
			stencilAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
			ctx.fn.vkCmdBeginRendering(cmd, &ri);
			ctx.fn.vkCmdSetViewport(cmd, 0, 1, &fullVp);
			ctx.fn.vkCmdSetScissor(cmd, 0, 1, &fullSc);
			ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &texCache.bindlessSet, 0, nullptr);
			ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &vertBufs[activeFrame].buffer, &zeroOff);
			ctx.fn.vkCmdBindIndexBuffer(cmd, indxBufs[activeFrame].buffer, 0, VK_INDEX_TYPE_UINT32);
			curBoundPipe = VK_NULL_HANDLE;
			curCustomViewport = false;
			curCustomScissor = false;
			viewportUnknown = false;
			scissorUnknown = false;
			hasLastPc = false;
			overlayBindingsDirty = false;
		};

		for (uint32_t cmdIdx = firstCmdIdx; cmdIdx < endCmdIdx; ++cmdIdx) {
			if (nextOffIdx < queuedOffscreenPasses.size() && queuedOffscreenPasses[nextOffIdx].afterScreenCmdIdx <= cmdIdx) {
				size_t batchEnd = nextOffIdx;
				while (batchEnd < queuedOffscreenPasses.size() && queuedOffscreenPasses[batchEnd].afterScreenCmdIdx <= cmdIdx)
					++batchEnd;
				ctx.fn.vkCmdEndRendering(cmd);
				RecordOffscreenPassRange(ctx, texCache, cmd, gl4, nextOffIdx, batchEnd);
				nextOffIdx = batchEnd;
				resumeRendering();
			}
			const QueuedCmd& qc = queuedCmds[cmdIdx];
			if (qc.isInScene)
				continue;
			if (qc.isPostUnitSplit) {
				inWorldPhase = !didScreenUiSplit;
				if (!didPostUnitSplit && !didScreenUiSplit && hasDepth && onPostUnitPhase) {
					didPostUnitSplit = true;
					ctx.fn.vkCmdEndRendering(cmd);
					onPostUnitPhase(cmd);
					resumeRendering();
				}
				continue;
			}
			if (qc.isWorldDrawn || qc.isGroundDecalsSplit) {
				const auto& callback = qc.isWorldDrawn ? onWorldDrawn : onGroundDecals;
				if (callback) {
					ctx.fn.vkCmdEndRendering(cmd);
					callback(cmd);
					resumeRendering();
				}
				continue;
			}
			if (qc.isScreenUiSplit) {
				inWorldPhase = false;
				const bool toUiLayer = !didScreenUiSplit && uiColorView != VK_NULL_HANDLE;
				if (toUiLayer || !glowingDraws.empty()) {
					ctx.fn.vkCmdEndRendering(cmd);
					if (toUiLayer && !didPostUnitSplit && hasDepth && onPostUnitPhase) {
						didPostUnitSplit = true;
						onPostUnitPhase(cmd);
					}
					if (!glowingDraws.empty()) {
						onWorldDone(cmd, glowingDraws);
						glowingDraws.clear();
					}

					colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
					depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
					stencilAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
					if (toUiLayer) {
						didScreenUiSplit = true;
						activeColorFmt = VK_FORMAT_R8G8B8A8_UNORM;
						if (uiColorImage != VK_NULL_HANDLE)
							activeColorImg = uiColorImage;
						pipeTable = hasDepth ? screenPipes : screenNoDepthPipes;
						colorAtt.imageView = uiColorView;
					}
					if (toUiLayer && hasDepth) {
						// Clear world depth/stencil so 3D depth never occludes 2D UI while preserving depth across mid-pass splits
						depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
						depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
						depthAtt.clearValue.depthStencil = { 1.0f, 0u };
					}
					if (toUiLayer && hasStencil) {
						stencilAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
						stencilAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
						stencilAtt.clearValue.depthStencil = { 1.0f, 0u };
					}
					ctx.fn.vkCmdBeginRendering(cmd, &ri);

					ctx.fn.vkCmdSetViewport(cmd, 0, 1, &fullVp);
					ctx.fn.vkCmdSetScissor(cmd, 0, 1, &fullSc);
					ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &texCache.bindlessSet, 0, nullptr);
					ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &vertBufs[activeFrame].buffer, &zeroOff);
					ctx.fn.vkCmdBindIndexBuffer(cmd, indxBufs[activeFrame].buffer, 0, VK_INDEX_TYPE_UINT32);
					curBoundPipe = VK_NULL_HANDLE;
					curCustomViewport = false;
					curCustomScissor = false;
					viewportUnknown = false;
					scissorUnknown = false;
					hasLastPc = false;
					overlayBindingsDirty = false;
				}
				continue;
			}
			if (qc.isScreenCopy) {
				// Copy live screen contents into destination texture in exact painter's order (glCopyTexSubImage2D).
				// In HDR the copy starts from the world; once the UI has its own layer, that is blended on top.
				VkImage srcImg = (colorImage != VK_NULL_HANDLE) ? colorImage : activeColorImg;
				if (srcImg != VK_NULL_HANDLE && qc.copyDstImage != VK_NULL_HANDLE && qc.copyWidth > 0 && qc.copyHeight > 0) {
					const int32_t sx0 = std::clamp(qc.copySrcX, 0, static_cast<int32_t>(extent.width));
					const int32_t syBottom = std::clamp(qc.copySrcY, 0, static_cast<int32_t>(extent.height));
					const int32_t dx0 = std::clamp(qc.copyDstX, 0, static_cast<int32_t>(qc.copyDstExtent.width));
					const int32_t dy0 = std::clamp(qc.copyDstY, 0, static_cast<int32_t>(qc.copyDstExtent.height));
					const int32_t maxW = std::min(static_cast<int32_t>(extent.width) - sx0, static_cast<int32_t>(qc.copyDstExtent.width) - dx0);
					const int32_t maxH = std::min(static_cast<int32_t>(extent.height) - syBottom, static_cast<int32_t>(qc.copyDstExtent.height) - dy0);
					const int32_t cw = std::min(static_cast<int32_t>(qc.copyWidth), maxW);
					const int32_t ch = std::min(static_cast<int32_t>(qc.copyHeight), maxH);
					if (cw > 0 && ch > 0) {
						ctx.fn.vkCmdEndRendering(cmd);

						const int32_t vkSrcTop = static_cast<int32_t>(extent.height) - (syBottom + ch);
						const int32_t vkSrcBot = static_cast<int32_t>(extent.height) - syBottom;

						VkImageMemoryBarrier2 preBars[2]{};
						preBars[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
						preBars[0].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
						preBars[0].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
						preBars[0].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
						preBars[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
						preBars[0].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
						preBars[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
						preBars[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
						preBars[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
						preBars[0].image = srcImg;
						preBars[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };

						preBars[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
						preBars[1].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
						preBars[1].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
						preBars[1].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
						preBars[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
						preBars[1].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
						preBars[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
						preBars[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
						preBars[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
						preBars[1].image = qc.copyDstImage;
						preBars[1].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, qc.copyDstMip, 1u, 0u, 1u };
						VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
						dep.imageMemoryBarrierCount = 2u;
						dep.pImageMemoryBarriers = preBars;
						ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

						// Flip Y during blit so Vulkan top-down screen row (vkSrcBot-1) lands at GL texture bottom row (dy0).
						VkImageBlit blit{};
						blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
						blit.srcOffsets[0] = { sx0, vkSrcBot, 0 };
						blit.srcOffsets[1] = { sx0 + cw, vkSrcTop, 1 };
						blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, qc.copyDstMip, 0u, 1u };
						blit.dstOffsets[0] = { dx0, dy0, 0 };
						blit.dstOffsets[1] = { dx0 + cw, dy0 + ch, 1 };
						ctx.fn.vkCmdBlitImage(cmd,
							srcImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
							qc.copyDstImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
							1u, &blit, VK_FILTER_NEAREST);

						VkImageMemoryBarrier2 postBars[2] = { preBars[0], preBars[1] };
						postBars[0].srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
						postBars[0].srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
						postBars[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
						postBars[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
						postBars[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
						postBars[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

						postBars[1].srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
						postBars[1].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
						postBars[1].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
						postBars[1].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
						postBars[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
						postBars[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
						dep.pImageMemoryBarriers = postBars;
						ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

						if (uiColorImage != VK_NULL_HANDLE && activeColorImg == uiColorImage && srcImg != uiColorImage)
							BlendUiLayerIntoScreenCopy(ctx, texCache, cmd, qc, uiColorImage, extent);

						colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
						if (hasDepth)
							depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
						if (hasStencil)
							stencilAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
						ctx.fn.vkCmdBeginRendering(cmd, &ri);
						ctx.fn.vkCmdSetViewport(cmd, 0, 1, &fullVp);
						ctx.fn.vkCmdSetScissor(cmd, 0, 1, &fullSc);
						ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &texCache.bindlessSet, 0, nullptr);
						ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &vertBufs[activeFrame].buffer, &zeroOff);
						ctx.fn.vkCmdBindIndexBuffer(cmd, indxBufs[activeFrame].buffer, 0, VK_INDEX_TYPE_UINT32);
						curBoundPipe = VK_NULL_HANDLE;
						curCustomViewport = false;
						curCustomScissor = false;
						viewportUnknown = false;
						scissorUnknown = false;
						hasLastPc = false;
						overlayBindingsDirty = false;
					}
				}
				continue;
			}
			if (qc.isClear) {
				VkRect2D cr = qc.hasScissor ? qc.scissor : fullSc;
				if (cr.offset.x < 0) {
					const int32_t d = -cr.offset.x;
					cr.extent.width = (cr.extent.width > static_cast<uint32_t>(d)) ? (cr.extent.width - static_cast<uint32_t>(d)) : 0u;
					cr.offset.x = 0;
				}
				if (cr.offset.y < 0) {
					const int32_t d = -cr.offset.y;
					cr.extent.height = (cr.extent.height > static_cast<uint32_t>(d)) ? (cr.extent.height - static_cast<uint32_t>(d)) : 0u;
					cr.offset.y = 0;
				}
				if (static_cast<uint32_t>(cr.offset.x) < extent.width && static_cast<uint32_t>(cr.offset.y) < extent.height) {
					cr.extent.width  = std::min(cr.extent.width,  extent.width  - static_cast<uint32_t>(cr.offset.x));
					cr.extent.height = std::min(cr.extent.height, extent.height - static_cast<uint32_t>(cr.offset.y));
					if (cr.extent.width > 0 && cr.extent.height > 0) {
						VkClearAttachment atts[2]{};
						uint32_t attCount = 0;
						if ((qc.clearAspectFlags & 1u) != 0u) {
							atts[attCount].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
							atts[attCount].colorAttachment = 0;
							atts[attCount].clearValue.color = { { qc.clearRgba[0], qc.clearRgba[1], qc.clearRgba[2], qc.clearRgba[3] } };
							++attCount;
						}
						VkImageAspectFlags dsAspect = 0;
						if (((qc.clearAspectFlags & 2u) != 0u) && hasDepth)
							dsAspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
						if (((qc.clearAspectFlags & 4u) != 0u) && hasStencil)
							dsAspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
						if (dsAspect != 0) {
							atts[attCount].aspectMask = dsAspect;
							atts[attCount].clearValue.depthStencil = { qc.clearDepthVal, qc.clearStencilVal };
							++attCount;
						}
						if (attCount > 0) {
							VkClearRect clrRect{};
							clrRect.rect = cr;
							clrRect.baseArrayLayer = 0;
							clrRect.layerCount = 1;
							ctx.fn.vkCmdClearAttachments(cmd, attCount, atts, 1, &clrRect);
						}
					}
				}
				continue;
			}
			if (qc.gl4DrawIdx >= 0 && gl4 != nullptr) {
				if (qc.isGrass && onGrass && hasDepth && !didGrass && !didPostUnitSplit && !didScreenUiSplit) {
					didGrass = true;
					ctx.fn.vkCmdEndRendering(cmd);
					onGrass(cmd);
					resumeRendering();
				}
				if (inWorldPhase && onWorldDone && gl4->CanGlow(qc.gl4DrawIdx))
					glowingDraws.push_back(qc.gl4DrawIdx);
				gl4->RecordDraw(ctx, cmd, qc.gl4DrawIdx,
					activeColorFmt,
					hasDepth ? screenDepthFormat : VK_FORMAT_UNDEFINED,
					extent, false, recordingGround);
				curBoundPipe = VK_NULL_HANDLE;
				viewportUnknown = true;
				scissorUnknown = true;
				hasLastPc = false;
				overlayBindingsDirty = true;
				continue;
			}
			if (overlayBindingsDirty) {
				ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &texCache.bindlessSet, 0, nullptr);
				ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &vertBufs[activeFrame].buffer, &zeroOff);
				ctx.fn.vkCmdBindIndexBuffer(cmd, indxBufs[activeFrame].buffer, 0, VK_INDEX_TYPE_UINT32);
				overlayBindingsDirty = false;
			}
			VkPipeline targetPipe = qc.hasCustomState
				? GetOrCreateCustomPipe(ctx, activeColorFmt, activeDepthFmt, qc.pipeIdx, qc.customState)
				: pipeTable[qc.pipeIdx];
			if (targetPipe == VK_NULL_HANDLE)
				continue;
			if (targetPipe != curBoundPipe) {
				ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, targetPipe);
				curBoundPipe = targetPipe;
			}
			SetLineWidth(ctx, cmd, qc.lineWidth);
			if (qc.hasCustomState && qc.customState.stencilEnable != 0u && hasStencil) {
				ctx.fn.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_BIT, qc.customState.stencilCompareMaskFront);
				ctx.fn.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_BIT, qc.customState.stencilWriteMaskFront);
				ctx.fn.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, qc.customState.stencilRefFront);
				ctx.fn.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_BACK_BIT, qc.customState.stencilCompareMaskBack);
				ctx.fn.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_BACK_BIT, qc.customState.stencilWriteMaskBack);
				ctx.fn.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, qc.customState.stencilRefBack);
			}
			if (qc.hasCustomState && qc.customState.polygonOffsetEnable != 0u && ctx.fn.vkCmdSetDepthBias != nullptr) {
				ctx.fn.vkCmdSetDepthBias(cmd, qc.customState.polygonOffsetUnits, 0.0f, qc.customState.polygonOffsetFactor);
			}

			if (qc.hasViewport) {
				if (viewportUnknown || !curCustomViewport || std::memcmp(&lastViewport, &qc.viewport, sizeof(VkViewport)) != 0) {
					ctx.fn.vkCmdSetViewport(cmd, 0, 1, &qc.viewport);
					lastViewport = qc.viewport;
					curCustomViewport = true;
					viewportUnknown = false;
				}
			} else if (viewportUnknown || curCustomViewport) {
				ctx.fn.vkCmdSetViewport(cmd, 0, 1, &fullVp);
				lastViewport = fullVp;
				curCustomViewport = false;
				viewportUnknown = false;
			}

			if (qc.hasScissor) {
				VkRect2D clamped = qc.scissor;
				if (clamped.offset.x < 0) {
					const int32_t d = -clamped.offset.x;
					clamped.extent.width = (clamped.extent.width > static_cast<uint32_t>(d)) ? (clamped.extent.width - static_cast<uint32_t>(d)) : 0u;
					clamped.offset.x = 0;
				}
				if (clamped.offset.y < 0) {
					const int32_t d = -clamped.offset.y;
					clamped.extent.height = (clamped.extent.height > static_cast<uint32_t>(d)) ? (clamped.extent.height - static_cast<uint32_t>(d)) : 0u;
					clamped.offset.y = 0;
				}
				if (static_cast<uint32_t>(clamped.offset.x) >= extent.width || static_cast<uint32_t>(clamped.offset.y) >= extent.height)
					continue;
				clamped.extent.width  = std::min(clamped.extent.width,  extent.width  - static_cast<uint32_t>(clamped.offset.x));
				clamped.extent.height = std::min(clamped.extent.height, extent.height - static_cast<uint32_t>(clamped.offset.y));
				if (clamped.extent.width == 0 || clamped.extent.height == 0)
					continue;
				if (scissorUnknown || !curCustomScissor || std::memcmp(&lastScissor, &clamped, sizeof(VkRect2D)) != 0) {
					ctx.fn.vkCmdSetScissor(cmd, 0, 1, &clamped);
					lastScissor = clamped;
					curCustomScissor = true;
					scissorUnknown = false;
				}
			} else if (scissorUnknown || curCustomScissor) {
				ctx.fn.vkCmdSetScissor(cmd, 0, 1, &fullSc);
				lastScissor = fullSc;
				curCustomScissor = false;
				scissorUnknown = false;
			}

			if (!hasLastPc || std::memcmp(&lastPc, &qc.pc, sizeof(VkUiPushConstants)) != 0) {
				ctx.fn.vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
					0, sizeof(VkUiPushConstants), &qc.pc);
				lastPc = qc.pc;
				hasLastPc = true;
			}
			ctx.fn.vkCmdDrawIndexed(cmd, qc.indexCount, 1u, qc.firstIndex, 0, 0u);
		}
	}

	ctx.fn.vkCmdEndRendering(cmd);
	if (!glowingDraws.empty())
		onWorldDone(cmd, glowingDraws);

	if (recordingGround) {
		size_t endOffIdx = nextOffIdx;
		while (endOffIdx < queuedOffscreenPasses.size() && queuedOffscreenPasses[endOffIdx].afterScreenCmdIdx <= endCmdIdx)
			++endOffIdx;
		RecordOffscreenPassRange(ctx, texCache, cmd, gl4, nextOffIdx, endOffIdx);
		numRecordedCmds = endCmdIdx;
		numRecordedOffscreen = endOffIdx;
		return;
	}
	if (nextOffIdx < queuedOffscreenPasses.size()) {
		RecordOffscreenPassRange(ctx, texCache, cmd, gl4, nextOffIdx, queuedOffscreenPasses.size());
	}
	FinishOffscreenPasses(ctx);
	numRecordedCmds = 0u;

	if (inOutDidPostUnit != nullptr)
		*inOutDidPostUnit = didPostUnitSplit;
	if (inOutDidScreenUi != nullptr)
		*inOutDidScreenUi = didScreenUiSplit;
}

void VkOverlayRenderer::RecordGroundPass(
	const VkContext& ctx,
	const VkTextureCache& texCache,
	VkCommandBuffer cmd,
	VkImage colorImage,
	VkImageView colorView,
	VkFormat colorFormat,
	VkImageView depthView,
	VkExtent2D extent,
	VkGL4Runtime* gl4,
	const std::function<void(VkCommandBuffer)>& onGroundDecals
)
{
	constexpr float unusedClear[4]{};
	recordingGround = true;
	RecordScreenPass(ctx, texCache, cmd, colorView, depthView, extent, false, unusedClear, gl4, false, {}, colorFormat, VK_NULL_HANDLE, colorImage,
		VK_NULL_HANDLE, false, nullptr, nullptr, {}, {}, {}, onGroundDecals);
	recordingGround = false;
}

bool VkOverlayRenderer::RenderOffscreenImmediate(
	const VkContext& ctx,
	const VkTextureCache& texCache,
	VkImage targetImage,
	VkImageView targetView,
	VkFormat targetFormat,
	VkExtent2D targetExtent,
	uint32_t mipLevel,
	uint32_t arrayLayer,
	bool clearColor,
	const float clearRgba[4],
	const VkOverlayDrawDesc& desc,
	const VkUiVertex* verts,
	uint32_t vertCount,
	const uint32_t* indcs,
	uint32_t indxCount
)
{
	if (!initialized || targetImage == VK_NULL_HANDLE || targetView == VK_NULL_HANDLE
	 || targetExtent.width == 0 || targetExtent.height == 0)
		return false;
	if (vertCount > 16384u || indxCount > 32768u)
		return false;

	VkPipeline pipe = (targetFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32)
		? offscreenRgb10A2Pipe
		: screenNoDepthPipes[PipeIndex(desc.topology, desc.blend, VkUiDepth::Off)];
	if (pipe == VK_NULL_HANDLE)
		return false;

	if (vertCount > 0 && indxCount > 0 && verts != nullptr && indcs != nullptr) {
		std::memcpy(offscreenVertBuf.mapped, verts, static_cast<size_t>(vertCount) * sizeof(VkUiVertex));
		std::memcpy(offscreenIndxBuf.mapped, indcs, static_cast<size_t>(indxCount) * sizeof(uint32_t));
	}

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE)
		return false;

	// Transition target subresource from SHADER_READ_ONLY_OPTIMAL -> COLOR_ATTACHMENT_OPTIMAL
	VkImageMemoryBarrier2 toAtt{};
	toAtt.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
	toAtt.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	toAtt.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	toAtt.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	toAtt.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
	toAtt.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	toAtt.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	toAtt.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	toAtt.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	toAtt.image = targetImage;
	toAtt.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1u, arrayLayer, 1u };

	VkDependencyInfo dep{};
	dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &toAtt;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

	VkRenderingAttachmentInfo colorAtt{};
	colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	colorAtt.imageView = targetView;
	colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colorAtt.loadOp = clearColor ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
	colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	if (clearRgba != nullptr) {
		colorAtt.clearValue.color = { { clearRgba[0], clearRgba[1], clearRgba[2], clearRgba[3] } };
	}

	VkRenderingInfo ri{};
	ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	ri.renderArea = { {0, 0}, targetExtent };
	ri.layerCount = 1;
	ri.colorAttachmentCount = 1;
	ri.pColorAttachments = &colorAtt;

	ctx.fn.vkCmdBeginRendering(cmd, &ri);

	if (vertCount > 0 && indxCount > 0) {
		const VkViewport vp = desc.hasViewport
			? desc.viewport
			: VkViewport{ 0.0f, 0.0f, static_cast<float>(targetExtent.width), static_cast<float>(targetExtent.height), 0.0f, 1.0f };
		const VkRect2D sc = desc.hasScissor
			? desc.scissor
			: VkRect2D{ {0, 0}, targetExtent };

		ctx.fn.vkCmdSetViewport(cmd, 0, 1, &vp);
		ctx.fn.vkCmdSetScissor(cmd, 0, 1, &sc);
		ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
		SetLineWidth(ctx, cmd, LineWidth(desc));
		ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1, &texCache.bindlessSet, 0, nullptr);

		const VkDeviceSize zeroOff = 0;
		ctx.fn.vkCmdBindVertexBuffers(cmd, 0, 1, &offscreenVertBuf.buffer, &zeroOff);
		ctx.fn.vkCmdBindIndexBuffer(cmd, offscreenIndxBuf.buffer, 0, VK_INDEX_TYPE_UINT32);

		VkUiPushConstants pc{};
		std::memcpy(pc.mvp, desc.mvp, sizeof(desc.mvp));
		std::memcpy(pc.colorMod, desc.colorMod, sizeof(desc.colorMod));
		std::memcpy(pc.srcClamp, desc.srcClamp, sizeof(desc.srcClamp));
		pc.texSlot = desc.texSlot;
		pc.mode = static_cast<uint32_t>(desc.mode);
		pc.flags = desc.flags;
		pc.alphaRef = desc.alphaRef;

		ctx.fn.vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			0, sizeof(VkUiPushConstants), &pc);
		ctx.fn.vkCmdDrawIndexed(cmd, indxCount, 1u, 0u, 0, 0u);
	}

	ctx.fn.vkCmdEndRendering(cmd);

	// Transition target subresource back to SHADER_READ_ONLY_OPTIMAL
	VkImageMemoryBarrier2 toRead{};
	toRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
	toRead.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	toRead.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	toRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	toRead.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	toRead.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	toRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	toRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	toRead.image = targetImage;
	toRead.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1u, arrayLayer, 1u };

	dep.pImageMemoryBarriers = &toRead;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

	return ctx.EndOneShot(cmd);
}

} // namespace RecoilVk

#endif // HEADLESS
