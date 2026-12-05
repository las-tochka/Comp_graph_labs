#pragma once

#include <cstdint>

#include <vulkan/vulkan_core.h>

#include <vk_mem_alloc.h>

struct GLFWwindow;

namespace graphics::internal {

struct Context {
	VkPhysicalDevice physical_device;
	VkDevice device;

	VmaAllocator allocator;

	VkQueue graphics_queue;
	uint32_t graphics_queue_index;

	VkFormat swapchain_format;
	VkExtent2D swapchain_extent;

	VkRenderPass render_pass;

	VkImage shadow_depth_image = VK_NULL_HANDLE;
	VmaAllocation shadow_depth_allocation = nullptr;
	VkImageView shadow_depth_image_view = VK_NULL_HANDLE;
	VkSampler shadow_sampler = VK_NULL_HANDLE;
	VkSampler shadow_raw_sampler = VK_NULL_HANDLE;
	VkFormat shadow_depth_format = VK_FORMAT_UNDEFINED;
	VkExtent2D shadow_extent = { 1024, 1024 };
	VkImageLayout shadow_image_layout = VK_IMAGE_LAYOUT_UNDEFINED;

	VkImage spot_shadow_depth_image = VK_NULL_HANDLE;
	VmaAllocation spot_shadow_depth_allocation = nullptr;
	VkImageView spot_shadow_depth_image_view = VK_NULL_HANDLE;
	VkImageLayout spot_shadow_image_layout = VK_IMAGE_LAYOUT_UNDEFINED;

	VkCommandPool   staging_command_pool = VK_NULL_HANDLE;
    VkCommandBuffer staging_command_buffer = VK_NULL_HANDLE;
};

struct FrameData {
	VkFramebuffer framebuffer;
	VkCommandBuffer command_buffer;
};

extern Context context;

bool initialize(GLFWwindow* const window);
void shutdown();

void resize(uint32_t width, uint32_t height);

FrameData prepare();
void submitAndPresent();

bool beginStagingCommand();
bool endStagingCommandAndSubmit();
} // namespace graphics::internal