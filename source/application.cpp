#include "application.hpp"

#include <imgui.h>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_PERLIN_IMPLEMENTATION
#include <stb_perlin.h>

// cmake -S . -B build-vs -G "Visual Studio 17 2022" -A x64
// cmake --build build-vs --config Debug --parallel 4
namespace application {
namespace {
constexpr float PI = 3.14159265358979323846f;
constexpr uint32_t MAJOR_SEGMENTS = 64;
constexpr uint32_t MINOR_SEGMENTS = 24;
constexpr float MAJOR_RADIUS = 1.0f;
constexpr float MINOR_RADIUS = 0.38f;

struct Vertex {
    float position[3];
    float color[3];
    float normal[3];
    float texCoord[2];
};

struct Texture {
    VkImage       image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView   view = VK_NULL_HANDLE;
    VkSampler     sampler = VK_NULL_HANDLE;
};

std::vector<Texture> textures;
int selected_material[2] = {0, 0};

std::vector<const char*> texture_paths;
std::vector<std::string> texture_names;
VkDescriptorSetLayout material_descriptor_set_layout = VK_NULL_HANDLE;
std::vector<VkDescriptorSet> material_descriptor_sets;
Texture black_texture;
Texture specular_texture;
Texture emissive_texture;
Texture floor_texture;
VkDescriptorSet floor_material_descriptor_set = VK_NULL_HANDLE;

struct SceneData {
    float view[16];
    float proj[16];
    float cameraPos[4];
    float ambient[4];
    float dirLightDir[4];
    float dirLightColor[4];
    int   pointLightCountPacked[4];
    int   spotLightCountPacked[4];
    float lightViewProj[16];
    float shadowParams[4];
    float spotLightViewProj[16];
    float spotShadowParams[4];
};
static_assert(offsetof(SceneData, lightViewProj) == 224, "SceneData std140 layout mismatch");
static_assert(offsetof(SceneData, shadowParams) == 288, "SceneData std140 layout mismatch");
static_assert(offsetof(SceneData, spotLightViewProj) == 304, "SceneData std140 layout mismatch");
static_assert(offsetof(SceneData, spotShadowParams) == 368, "SceneData std140 layout mismatch");
static_assert(sizeof(SceneData) == 384, "SceneData std140 size mismatch");

struct ObjectData {
    float model[16];
    float normalMatrix[16];
    float albedo[4];
    float specColor[4];
};

struct PointLight {
    float position[4];
    float color[4];
    float attenuation[4];
};

struct SpotLight {
    float position[4];
    float direction[4];
    float color[4];
    float attenuation[4];
    float angles[4];
};

constexpr uint32_t MAX_POINT_LIGHTS = 64;
constexpr uint32_t MAX_SPOT_LIGHTS = 32;

struct ObjectPushConstants {
    int   useTricky;
    float time;
    int   uvDebugMode;
    float pad0;
};
static_assert(sizeof(ObjectPushConstants) == 16, "push constant size must be 16");

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;
uint32_t vertex_count = 0;
VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_allocation = VK_NULL_HANDLE;
VkDeviceSize uniform_buffer_stride = 0;
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_sets[2]{};
VkDescriptorPool material_descriptor_pool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipelineLayout shadow_pipeline_layout = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
VkShaderModule vertex_shader = VK_NULL_HANDLE;
VkShaderModule fragment_shader = VK_NULL_HANDLE;
VkBuffer vertex_buffer_static = VK_NULL_HANDLE;
VmaAllocation vertex_allocation_static = VK_NULL_HANDLE;
VkBuffer floor_vertex_buffer = VK_NULL_HANDLE;
VmaAllocation floor_vertex_allocation = VK_NULL_HANDLE;
VkBuffer point_lights_buffer = VK_NULL_HANDLE;
VmaAllocation point_lights_allocation = VK_NULL_HANDLE;
std::vector<PointLight> point_lights;
VkBuffer spot_lights_buffer = VK_NULL_HANDLE;
VmaAllocation spot_lights_allocation = VK_NULL_HANDLE;
std::vector<SpotLight> spot_lights;

uint32_t index_count = 0;

VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;
VkBuffer index_buffer_static = VK_NULL_HANDLE;
VmaAllocation index_allocation_static = VK_NULL_HANDLE;
VkBuffer floor_index_buffer = VK_NULL_HANDLE;
VmaAllocation floor_index_allocation = VK_NULL_HANDLE;
uint32_t floor_index_count = 0;

uint32_t cube_index_count = 0;
VkBuffer cube_index_buffer = VK_NULL_HANDLE;
VmaAllocation cube_index_allocation = VK_NULL_HANDLE;

uint32_t cone_index_count = 0;
VkBuffer cone_index_buffer = VK_NULL_HANDLE;
VmaAllocation cone_index_allocation = VK_NULL_HANDLE;

float static_color_center[3] = {0.2f, 0.1f, 0.1f};
float static_color_edge[3]   = {0.8f, 0.2f, 0.2f};

float position[3] = {0.0f, 0.0f, 0.0f};
float rotation[3] = {0.0f, 0.0f, 0.0f};
float scale[3] = {1.0f, 1.0f, 1.0f};
float tint[3] = {0.25f, 0.75f, 1.0f};
bool perspective = true;
bool animation = true;
float animation_speed = 3.0f;
double previous_time = 0.0;
float animation_time = 0.0f;
float orbit_radius = 1.0f;
int uv_debug_mode = 0;
bool tricky_sampling = false;


float tilt_degrees = 30.0f;
float orbit_angle = 0.0f;
bool orbit_enabled = true;

float static_position[3] = {3.0f, 0.0f, 0.0f};
float static_rotation[3] = {0.0f, 0.0f, 0.0f};
float static_scale[3]   = {0.6f, 0.6f, 0.6f};
float static_tint[3]    = {1.0f, 0.6f, 0.25f};
float static_brightness = 3.0f;

VkBuffer scene_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation scene_uniform_allocation = VK_NULL_HANDLE;
VkDescriptorSetLayout scene_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
VkDescriptorSetLayout shadow_map_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorSet shadow_map_descriptor_set = VK_NULL_HANDLE;
VkDescriptorPool shadow_map_descriptor_pool = VK_NULL_HANDLE;

VkDescriptorSetLayout model_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorSet       model_descriptor_set        = VK_NULL_HANDLE;
VkDescriptorPool      model_descriptor_pool       = VK_NULL_HANDLE;

float camera_position[3] = {0.0f, 0.0f, 5.0f};
float camera_yaw   = -90.0f;
float camera_pitch =   0.0f;
float camera_fov   =  60.0f;
float camera_near  =   0.1f;
float camera_far   = 100.0f;

float dir_light_direction[3] = {-0.5f, -1.0f, -0.3f};
float dir_light_color[3]     = {1.0f, 1.0f, 1.0f};
float dir_light_intensity    = 1.0f;
float shadow_ortho_size = 12.0f;
float shadow_depth_bias = 0.001f;
float spot_shadow_depth_bias = 0.001f;
float shadow_fade_radius = 0.2f;
float spot_shadow_fade_radius = 0.02f;

float ambient_color[3]     = {0.1f, 0.1f, 0.12f};
float ambient_intensity    = 1.0f;

float material_albedo[3]    = {1.0f, 1.0f, 1.0f};
float material_spec_color[3]= {1.0f, 1.0f, 1.0f};
float material_shininess    = 32.0f;


float proc_color_center[3] = {0.35f, 0.35f, 0.35f};
float proc_color_edge[3]   = {1.00f, 1.00f, 1.00f};
int proc_color_mode = 0;
bool vertex_colors_dirty = false;


VkPipeline gizmo_pipeline = VK_NULL_HANDLE;
VkPipelineLayout gizmo_pipeline_layout = VK_NULL_HANDLE;
VkShaderModule gizmo_vertex_shader = VK_NULL_HANDLE;
VkShaderModule gizmo_fragment_shader = VK_NULL_HANDLE;

VkBuffer cube_vertex_buffer = VK_NULL_HANDLE;
VmaAllocation cube_vertex_allocation = VK_NULL_HANDLE;
VkBuffer cone_vertex_buffer = VK_NULL_HANDLE;
VmaAllocation cone_vertex_allocation = VK_NULL_HANDLE;
uint32_t cube_vertex_count = 0;
uint32_t cone_vertex_count = 0;

bool show_light_gizmos = true;

using Mat4 = std::array<float, 16>;
Mat4 identity() {
    Mat4 m{};
    m[0] = m[5] = m[10] = m[15] = 1.0f;
    return m;
}
Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k)
                r[c * 4 + row] += a[k * 4 + row] * b[c * 4 + k];
    return r;
}
Mat4 translation(float x, float y, float z) {
    Mat4 m = identity(); m[12] = x; m[13] = y; m[14] = z; return m;
}
Mat4 scaling(float x, float y, float z) {
    Mat4 m{}; m[0] = x; m[5] = y; m[10] = z; m[15] = 1.0f; return m;
}
Mat4 rotateX(float a) {
    Mat4 m = identity(); float c = std::cos(a), s = std::sin(a);
    m[5] = c; m[9] = -s; m[6] = s; m[10] = c; return m;
}
Mat4 rotateY(float a) {
    Mat4 m = identity(); float c = std::cos(a), s = std::sin(a);
    m[0] = c; m[8] = s; m[2] = -s; m[10] = c; return m;
}
Mat4 rotateZ(float a) {
    Mat4 m = identity(); float c = std::cos(a), s = std::sin(a);
    m[0] = c; m[4] = -s; m[1] = s; m[5] = c; return m;
}

Mat4 perspectiveMatrix(float fovDeg, float aspect, float zNear, float zFar) {
    const float f = 1.0f / std::tan(fovDeg * PI / 360.0f);
    Mat4 m{};
    m[0] = f / aspect;
    m[5] = -f;
    m[10] = zFar / (zNear - zFar);
    m[11] = -1.0f;
    m[14] = (zFar * zNear) / (zNear - zFar);
    return m;
}

Mat4 orthoMatrix(float fovDeg, float aspect, float zNear, float zFar) {
    const float halfHeight = std::tan(fovDeg * PI / 360.0f) * 2.5f;
    const float halfWidth  = halfHeight * aspect;
    Mat4 m = identity();

    m[0] = 1.0f / halfWidth;
    m[5] = -1.0f / halfHeight;
    m[10] = 1.0f / (zNear - zFar);
    m[14] = zNear / (zNear - zFar);
    return m;
}

Mat4 shadowOrthoMatrix(float halfExtent, float zNear, float zFar) {
    Mat4 m = identity();
    m[0] = 1.0f / halfExtent;
    m[5] = -1.0f / halfExtent;
    m[10] = 1.0f / (zNear - zFar);
    m[14] = zNear / (zNear - zFar);
    return m;
}

Mat4 lookAt(const float eye[3], float yawDeg, float pitchDeg) {
    const float yaw   = yawDeg   * PI / 180.0f;
    const float pitch = pitchDeg * PI / 180.0f;
    float fx = std::cos(pitch) * std::cos(yaw);
    float fy = std::sin(pitch);
    float fz = std::cos(pitch) * std::sin(yaw);
    float rx =  fz, ry = 0.0f, rz = -fx;
    float rlen = std::sqrt(rx*rx + ry*ry + rz*rz);
    if (rlen < 1e-6f) { rx = 1.0f; ry = 0.0f; rz = 0.0f; rlen = 1.0f; }
    rx /= rlen; ry /= rlen; rz /= rlen;
    float ux = ry*fz - rz*fy;
    float uy = rz*fx - rx*fz;
    float uz = rx*fy - ry*fx;

    Mat4 m = identity();
    m[0] = rx;  m[4] = ry;  m[8]  = rz;  m[12] = -(rx*eye[0] + ry*eye[1] + rz*eye[2]);
    m[1] = ux;  m[5] = -uy;  m[9]  = uz;  m[13] = -(ux*eye[0] + uy*eye[1] + uz*eye[2]);
    m[2] = -fx; m[6] = -fy; m[10] = -fz; m[14] =  (fx*eye[0] + fy*eye[1] + fz*eye[2]);
    return m;
}

bool setupDefaultScene() {
    point_lights.clear();
    PointLight defaultLight{};
    defaultLight.position[0] =  2.0f;
    defaultLight.position[1] =  2.0f;
    defaultLight.position[2] =  2.0f;
    defaultLight.position[3] =  1.0f;
    defaultLight.color[0] = 1.0f;
    defaultLight.color[1] = 0.6f;
    defaultLight.color[2] = 0.3f;
    defaultLight.color[3] = 3.0f;
    defaultLight.attenuation[0] = 1.0f;
    defaultLight.attenuation[1] = 0.09f;
    defaultLight.attenuation[2] = 0.032f;
    defaultLight.attenuation[3] = 0.0f;
    point_lights.push_back(defaultLight);
    spot_lights.clear();
    SpotLight spot{};
    spot.position[0] = -2.0f;
    spot.position[1] =  3.0f;
    spot.position[2] =  3.0f;
    spot.position[3] =  1.0f;
    spot.direction[0] =  0.5f;
    spot.direction[1] = -1.0f;
    spot.direction[2] = -1.0f;
    spot.direction[3] =  0.0f;
    {
        float dx = spot.direction[0], dy = spot.direction[1], dz = spot.direction[2];
        float len = std::sqrt(dx*dx + dy*dy + dz*dz);
        if (len > 1e-6f) { spot.direction[0] = dx/len; spot.direction[1] = dy/len; spot.direction[2] = dz/len; }
    }
    spot.color[0] = 0.7f;
    spot.color[1] = 0.8f;
    spot.color[2] = 1.0f;
    spot.color[3] = 4.0f;
    spot.attenuation[0] = 1.0f;
    spot.attenuation[1] = 0.09f;
    spot.attenuation[2] = 0.032f;
    spot.attenuation[3] = 0.0f;
    constexpr float DEG2RAD = PI / 180.0f;
    spot.angles[0] = std::cos(20.0f * DEG2RAD);
    spot.angles[1] = std::cos(30.0f * DEG2RAD);
    spot.angles[2] = 0.0f;
    spot.angles[3] = 0.0f;
    spot_lights.push_back(spot);
    return true;
}

std::vector<uint32_t> readSpirv(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) { std::cerr << "Cannot open shader: " << path << '\n'; return {}; }
    const auto size = file.tellg();
    if (size <= 0) return {};
    std::vector<uint32_t> code(static_cast<size_t>(size) / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(code.data()), size);
    return code;
}
VkShaderModule createShader(const char* path) {
    auto code = readSpirv(path);
    if (code.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code.size() * sizeof(uint32_t);
    ci.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(graphics::internal::context.device, &ci, nullptr, &module) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return module;
}

static bool createDeviceLocalBuffer(const void* data, VkDeviceSize size,
                                    VkBufferUsageFlags usage,
                                    VkBuffer& out_buffer,
                                    VmaAllocation& out_allocation) {
    auto& ctx = graphics::internal::context;

    VkBufferCreateInfo dst_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    dst_info.size = size;
    dst_info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    dst_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo dst_alloc{};
    dst_alloc.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    if (vmaCreateBuffer(ctx.allocator, &dst_info, &dst_alloc,
                        &out_buffer, &out_allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create device-local buffer\n";
        return false;
    }

    VkBufferCreateInfo staging_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    staging_info.size = size;
    staging_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    staging_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo staging_alloc{};
    staging_alloc.usage = VMA_MEMORY_USAGE_CPU_ONLY;
    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VmaAllocation staging_allocation = VK_NULL_HANDLE;
    if (vmaCreateBuffer(ctx.allocator, &staging_info, &staging_alloc,
                        &staging_buffer, &staging_allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create staging buffer\n";
        vmaDestroyBuffer(ctx.allocator, out_buffer, out_allocation);
        out_buffer = VK_NULL_HANDLE;
        out_allocation = VK_NULL_HANDLE;
        return false;
    }

    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator, staging_allocation, &mapped);
    std::memcpy(mapped, data, static_cast<size_t>(size));
    vmaUnmapMemory(ctx.allocator, staging_allocation);

    if (!graphics::internal::beginStagingCommand()) {
        vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);
        vmaDestroyBuffer(ctx.allocator, out_buffer, out_allocation);
        out_buffer = VK_NULL_HANDLE; out_allocation = VK_NULL_HANDLE;
        return false;
    }
    VkCommandBuffer cmd = ctx.staging_command_buffer;

    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = size;
    vkCmdCopyBuffer(cmd, staging_buffer, out_buffer, 1, &region);

    VkPipelineStageFlags dst_stage = 0;
    VkAccessFlags dst_access = 0;
    if (usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) {
        dst_stage |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
        dst_access |= VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
    }
    if (usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) {
        dst_stage |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
        dst_access |= VK_ACCESS_INDEX_READ_BIT;
    }
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = dst_access;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = out_buffer;
    barrier.offset = 0;
    barrier.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT, dst_stage,
        0, 0, nullptr, 1, &barrier, 0, nullptr);

    if (!graphics::internal::endStagingCommandAndSubmit()) {
        vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);
        vmaDestroyBuffer(ctx.allocator, out_buffer, out_allocation);
        out_buffer = VK_NULL_HANDLE; out_allocation = VK_NULL_HANDLE;
        return false;
    }
    vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);
    return true;
}

static bool createTextureFromPixels(const void* pixels, uint32_t w, uint32_t h, Texture& out) {
    auto& ctx = graphics::internal::context;
    const VkDeviceSize image_size = static_cast<VkDeviceSize>(w) * h * 4;

    VkBufferCreateInfo staging_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    staging_info.size = image_size;
    staging_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    staging_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo staging_alloc{};
    staging_alloc.usage = VMA_MEMORY_USAGE_CPU_ONLY;
    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VmaAllocation staging_allocation = VK_NULL_HANDLE;
    if (vmaCreateBuffer(ctx.allocator, &staging_info, &staging_alloc,
                        &staging_buffer, &staging_allocation, nullptr) != VK_SUCCESS) {
        return false;
    }
    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator, staging_allocation, &mapped);
    std::memcpy(mapped, pixels, static_cast<size_t>(image_size));
    vmaUnmapMemory(ctx.allocator, staging_allocation);

    VkImageCreateInfo img_info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    img_info.imageType = VK_IMAGE_TYPE_2D;
    img_info.extent = {w, h, 1};
    img_info.mipLevels = 1;
    img_info.arrayLayers = 1;
    img_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    img_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    img_info.samples = VK_SAMPLE_COUNT_1_BIT;
    img_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo img_alloc{};
    img_alloc.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    if (vmaCreateImage(ctx.allocator, &img_info, &img_alloc,
                       &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);
        return false;
    }

    if (!graphics::internal::beginStagingCommand()) {
        vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);
        vmaDestroyImage(ctx.allocator, out.image, out.allocation);
        return false;
    }
    VkCommandBuffer cmd = ctx.staging_command_buffer;

    VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_dst.image = out.image;
    to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    to_dst.srcAccessMask = 0;
    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &to_dst);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {w, h, 1};
    vkCmdCopyBufferToImage(cmd, staging_buffer, out.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier to_shader = to_dst;
    to_shader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_shader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    to_shader.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_shader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &to_shader);

    if (!graphics::internal::endStagingCommandAndSubmit()) {
        vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);
        vmaDestroyImage(ctx.allocator, out.image, out.allocation);
        return false;
    }
    vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);

    VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = out.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &view_info, nullptr, &out.view) != VK_SUCCESS) {
        vmaDestroyImage(ctx.allocator, out.image, out.allocation);
        return false;
    }

    VkSamplerCreateInfo sampler_info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.maxLod = 0.0f;
    if (vkCreateSampler(ctx.device, &sampler_info, nullptr, &out.sampler) != VK_SUCCESS) {
        vkDestroyImageView(ctx.device, out.view, nullptr);
        vmaDestroyImage(ctx.allocator, out.image, out.allocation);
        return false;
    }
    return true;
}

static bool createTextureFromFile(const char* path, Texture& out) {
    int w = 0, h = 0, ch = 0;
    stbi_uc* pixels = stbi_load(path, &w, &h, &ch, STBI_rgb_alpha);
    if (!pixels) {
        std::cerr << "Failed to load texture: " << path
                  << " (" << stbi_failure_reason() << ")\n";
        return false;
    }
    bool ok = createTextureFromPixels(pixels, w, h, out);
    stbi_image_free(pixels);
    return ok;
}

static bool createBlackTexture(Texture& out) {
    auto& ctx = graphics::internal::context;
    uint32_t black = 0xFF000000u;

    VkBufferCreateInfo staging_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    staging_info.size = sizeof(black);
    staging_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VmaAllocationCreateInfo staging_alloc{};
    staging_alloc.usage = VMA_MEMORY_USAGE_CPU_ONLY;
    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VmaAllocation staging_allocation = VK_NULL_HANDLE;
    vmaCreateBuffer(ctx.allocator, &staging_info, &staging_alloc,
                    &staging_buffer, &staging_allocation, nullptr);
    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator, staging_allocation, &mapped);
    std::memcpy(mapped, &black, sizeof(black));
    vmaUnmapMemory(ctx.allocator, staging_allocation);

    VkImageCreateInfo img_info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    img_info.imageType = VK_IMAGE_TYPE_2D;
    img_info.extent = {1, 1, 1};
    img_info.mipLevels = 1;
    img_info.arrayLayers = 1;
    img_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    img_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    img_info.samples = VK_SAMPLE_COUNT_1_BIT;
    img_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo img_alloc{};
    img_alloc.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    vmaCreateImage(ctx.allocator, &img_info, &img_alloc,
                   &out.image, &out.allocation, nullptr);

    graphics::internal::beginStagingCommand();
    VkCommandBuffer cmd = ctx.staging_command_buffer;

    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = out.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &b);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {1, 1, 1};
    vkCmdCopyBufferToImage(cmd, staging_buffer, out.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &b);
    graphics::internal::endStagingCommandAndSubmit();
    vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);

    VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = out.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCreateImageView(ctx.device, &view_info, nullptr, &out.view);

    VkSamplerCreateInfo sampler_info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    vkCreateSampler(ctx.device, &sampler_info, nullptr, &out.sampler);
    return true;
}

static bool createSpecularTextureFromCPU(uint32_t w, uint32_t h, Texture& out) {
    auto& ctx = graphics::internal::context;

    std::vector<uint8_t> pixels(w * h * 4, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float fx = (float)x / w * 8.0f;
            float fy = (float)y / h * 8.0f;
            float cx = fx - std::floor(fx) - 0.5f;
            float cy = fy - std::floor(fy) - 0.5f;
            float d2 = cx*cx + cy*cy;
            if ((((int)std::floor(fx) + (int)std::floor(fy)) & 1) == 0) {
                float v = std::clamp(1.0f - d2 * 4.0f, 0.0f, 1.0f);
                uint8_t b = static_cast<uint8_t>(v * 255.0f);
                size_t i = (static_cast<size_t>(y) * w + x) * 4;
                pixels[i + 0] = b;
                pixels[i + 1] = b;
                pixels[i + 2] = b;
                pixels[i + 3] = 255;
            } else {
                size_t i = (static_cast<size_t>(y) * w + x) * 4;
                pixels[i + 3] = 255;
            }
        }
    }
    return createTextureFromPixels(pixels.data(), w, h, out);
}

static bool createEmissiveTextureFromPerlin(uint32_t w, uint32_t h, Texture& out) {
    std::vector<uint8_t> pixels(w * h * 4, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float fx = (float)x / w * 2.0f;
            float fy = (float)y / h * 2.0f;
            float n = stb_perlin_noise3(fx, fy, 0.0f, 0, 0, 0) * 0.5f + 0.5f;
            n = n * n;
            float r = std::clamp(n * 1.2f, 0.0f, 1.0f);
            float g = std::clamp(n * 0.8f, 0.0f, 1.0f);
            float b = std::clamp(n * 0.3f, 0.0f, 1.0f);
            size_t i = (static_cast<size_t>(y) * w + x) * 4;
            pixels[i + 0] = static_cast<uint8_t>(r * 255.0f);
            pixels[i + 1] = static_cast<uint8_t>(g * 255.0f);
            pixels[i + 2] = static_cast<uint8_t>(b * 255.0f);
            pixels[i + 3] = 255;
        }
    }
    return createTextureFromPixels(pixels.data(), w, h, out);
}

static bool createMaterialDescriptors() {
    auto& ctx = graphics::internal::context;
    const uint32_t n = static_cast<uint32_t>(textures.size());

    VkDescriptorSetLayoutBinding bindings[3]{};
    bindings[0].binding = 0; bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[0].descriptorCount = 1; bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[1].binding = 1; bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorCount = 1; bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[2].binding = 2; bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[2].descriptorCount = 1; bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 3;
    layout_info.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx.device, &layout_info, nullptr,
                                    &material_descriptor_set_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create material descriptor set layout\n";
        return false;
    }

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    pool_size.descriptorCount = (n + 1) * 3;
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = n + 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(ctx.device, &pool_info, nullptr,
                               &material_descriptor_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create material descriptor pool\n";
        return false;
    }

    std::vector<VkDescriptorSetLayout> layouts(n, material_descriptor_set_layout);
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = material_descriptor_pool;
    alloc_info.descriptorSetCount = n;
    alloc_info.pSetLayouts = layouts.data();
    material_descriptor_sets.resize(n);
    if (vkAllocateDescriptorSets(ctx.device, &alloc_info,
                                 material_descriptor_sets.data()) != VK_SUCCESS) {
        std::cerr << "Failed to allocate material descriptor sets\n";
        return false;
    }

    for (uint32_t i = 0; i < n; ++i) {
        const Texture& albedo   = textures[i];
        const Texture& specular = (i == 0 && specular_texture.image) ? specular_texture : black_texture;
        const Texture& emissive = (i == 0 && emissive_texture.image) ? emissive_texture : black_texture;

        VkDescriptorImageInfo infos[3]{};
        infos[0].sampler = albedo.sampler;   infos[0].imageView = albedo.view;
        infos[1].sampler = specular.sampler; infos[1].imageView = specular.view;
        infos[2].sampler = emissive.sampler; infos[2].imageView = emissive.view;
        for (auto& info : infos) info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkWriteDescriptorSet writes[3]{};
        for (int b = 0; b < 3; ++b) {
            writes[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[b].dstSet = material_descriptor_sets[i];
            writes[b].dstBinding = static_cast<uint32_t>(b);
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[b].pImageInfo = &infos[b];
        }
        vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);
    }

    VkDescriptorSetAllocateInfo floor_alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    floor_alloc_info.descriptorPool = material_descriptor_pool;
    floor_alloc_info.descriptorSetCount = 1;
    floor_alloc_info.pSetLayouts = &material_descriptor_set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &floor_alloc_info,
                                 &floor_material_descriptor_set) != VK_SUCCESS) {
        std::cerr << "Failed to allocate floor material descriptor set\n";
        return false;
    }

    VkDescriptorImageInfo floor_infos[3]{};
    floor_infos[0].sampler = floor_texture.sampler;
    floor_infos[0].imageView = floor_texture.view;
    floor_infos[1].sampler = black_texture.sampler;
    floor_infos[1].imageView = black_texture.view;
    floor_infos[2].sampler = black_texture.sampler;
    floor_infos[2].imageView = black_texture.view;
    for (auto& info : floor_infos) info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet floor_writes[3]{};
    for (uint32_t binding = 0; binding < 3; ++binding) {
        floor_writes[binding] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        floor_writes[binding].dstSet = floor_material_descriptor_set;
        floor_writes[binding].dstBinding = binding;
        floor_writes[binding].descriptorCount = 1;
        floor_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        floor_writes[binding].pImageInfo = &floor_infos[binding];
    }
    vkUpdateDescriptorSets(ctx.device, 3, floor_writes, 0, nullptr);
    return true;
}

bool createCubeGeometry() {
    auto& ctx = graphics::internal::context;
    const float s = 0.5f;
    Vertex verts[24];
    auto setV = [&](int idx, float x, float y, float z, float u, float v) {
        verts[idx] = Vertex{};
        verts[idx].position[0] = x; verts[idx].position[1] = y; verts[idx].position[2] = z;
        verts[idx].color[0] = 1.0f; verts[idx].color[1] = 1.0f; verts[idx].color[2] = 1.0f;
        verts[idx].normal[0] = 0.0f; verts[idx].normal[1] = 0.0f; verts[idx].normal[2] = 0.0f;
        verts[idx].texCoord[0] = u; verts[idx].texCoord[1] = v;
    };
    // +X
    setV(0,  s, -s, -s, 0, 1); setV(1,  s,  s, -s, 0, 0); setV(2,  s,  s,  s, 1, 0); setV(3,  s, -s,  s, 1, 1);
    // -X
    setV(4, -s, -s,  s, 0, 1); setV(5, -s,  s,  s, 0, 0); setV(6, -s,  s, -s, 1, 0); setV(7, -s, -s, -s, 1, 1);
    // +Y
    setV(8, -s,  s, -s, 0, 1); setV(9,  s,  s, -s, 0, 0); setV(10, s,  s,  s, 1, 0); setV(11,-s,  s,  s, 1, 1);
    // -Y
    setV(12,-s, -s,  s, 0, 1); setV(13, s, -s,  s, 0, 0); setV(14, s, -s, -s, 1, 0); setV(15,-s, -s, -s, 1, 1);
    // +Z
    setV(16,-s, -s,  s, 0, 1); setV(17, s, -s,  s, 0, 0); setV(18, s,  s,  s, 1, 0); setV(19,-s,  s,  s, 1, 1);
    // -Z
    setV(20, s, -s, -s, 0, 1); setV(21,-s, -s, -s, 0, 0); setV(22,-s,  s, -s, 1, 0); setV(23, s,  s, -s, 1, 1);

    uint32_t idx[48];
    const uint32_t face_offsets[6] = {0, 4, 8, 12, 16, 20};
    for (int f = 0; f < 6; ++f) {
        uint32_t b = face_offsets[f];
        uint32_t* out = &idx[f * 8];
        
        out[0] = b + 0; out[1] = b + 1;
        out[2] = b + 1; out[3] = b + 2;
        out[4] = b + 2; out[5] = b + 3;
        out[6] = b + 3; out[7] = b + 0;
    }

    if (!createDeviceLocalBuffer(verts, sizeof(verts),
                                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                 cube_vertex_buffer, cube_vertex_allocation)) return false;
    if (!createDeviceLocalBuffer(idx, sizeof(idx),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                 cube_index_buffer, cube_index_allocation)) return false;

    cube_vertex_count = 24;
    cube_index_count = 48;
    return true;
}

bool createConeGeometry() {
    auto& ctx = graphics::internal::context;
    constexpr int SEGMENTS = 16;
    constexpr float LEN = 1.0f;

    std::vector<Vertex> verts;
    std::vector<uint32_t> indices;
    verts.reserve(1 + SEGMENTS);
    indices.reserve(SEGMENTS * 4);

    Vertex apex{};
    apex.position[0] = 0; apex.position[1] = 0; apex.position[2] = 0;
    apex.color[0] = apex.color[1] = apex.color[2] = 1.0f;
    apex.texCoord[0] = 0.5f; apex.texCoord[1] = 0.0f;
    verts.push_back(apex);

    for (int i = 0; i < SEGMENTS; ++i) {
        float a = 2.0f * PI * i / SEGMENTS;
        Vertex b{};
        b.position[0] = std::cos(a);
        b.position[1] = -LEN;
        b.position[2] = std::sin(a);
        b.color[0] = b.color[1] = b.color[2] = 1.0f;
        b.texCoord[0] = static_cast<float>(i) / SEGMENTS;
        b.texCoord[1] = 1.0f;
        verts.push_back(b);
    }

    for (int i = 0; i < SEGMENTS; ++i) {
        int i0 = 1 + i;
        int i1 = 1 + ((i + 1) % SEGMENTS);
        
        indices.push_back(0);
        indices.push_back(static_cast<uint32_t>(i0));
        
        indices.push_back(static_cast<uint32_t>(i0));
        indices.push_back(static_cast<uint32_t>(i1));
    }

    if (!createDeviceLocalBuffer(verts.data(), verts.size() * sizeof(Vertex),
                                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                 cone_vertex_buffer, cone_vertex_allocation)) return false;
    if (!createDeviceLocalBuffer(indices.data(), indices.size() * sizeof(uint32_t),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                 cone_index_buffer, cone_index_allocation)) return false;

    cone_vertex_count = static_cast<uint32_t>(verts.size());
    cone_index_count  = static_cast<uint32_t>(indices.size());
    return true;
}

std::array<float, 3> computeVertexColor(const Vertex& v) {
    const float maxR = MAJOR_RADIUS + MINOR_RADIUS;
    float nx = (v.position[0] / maxR + 1.0f) * 0.5f;
    float ny = (v.position[1] / MINOR_RADIUS + 1.0f) * 0.5f;
    float nz = (v.position[2] / maxR + 1.0f) * 0.5f;

    float t = 0.0f;
    if (proc_color_mode == 0) {
        t = (nx + ny + nz) / 3.0f;
    } else {
        float dx = v.position[0];
        float dy = v.position[1];
        float dz = v.position[2];
        float dist = std::sqrt(dx*dx + dy*dy + dz*dz);
        t = (dist / maxR);
    }
    return {
        proc_color_center[0] + (proc_color_edge[0] - proc_color_center[0]) * t,
        proc_color_center[1] + (proc_color_edge[1] - proc_color_center[1]) * t,
        proc_color_center[2] + (proc_color_edge[2] - proc_color_center[2]) * t
    };
}

bool createTorus() {
    std::vector<Vertex> vertices_dynamic;
    std::vector<Vertex> vertices_static;
    std::vector<uint32_t> indices;

    const uint32_t quads = MAJOR_SEGMENTS * MINOR_SEGMENTS;
    vertices_dynamic.reserve(quads * 4);
    vertices_static.reserve(quads * 4);
    indices.reserve(quads * 6);
    auto makeVertex = [](float u, float v, float u_frac, float v_frac,
                         float* c_center, float* c_edge, int mode) {
        const float cu = std::cos(u), su = std::sin(u);
        const float cv = std::cos(v), sv = std::sin(v);
        Vertex out{};
        out.position[0] = (MAJOR_RADIUS + MINOR_RADIUS * cv) * cu;
        out.position[1] = MINOR_RADIUS * sv;
        out.position[2] = (MAJOR_RADIUS + MINOR_RADIUS * cv) * su;
        
        {
            float nx = cv * cu;
            float ny = sv;
            float nz = cv * su;
            const float len = std::sqrt(nx*nx + ny*ny + nz*nz);
            if (len > 1e-6f) { nx /= len; ny /= len; nz /= len; }
            out.normal[0] = nx;
            out.normal[1] = ny;
            out.normal[2] = nz;
        }

        out.texCoord[0] = u_frac;
        out.texCoord[1] = v_frac;

        const float maxR = MAJOR_RADIUS + MINOR_RADIUS;
        float nx = (out.position[0] / maxR + 1.0f) * 0.5f;
        float ny = (out.position[1] / MINOR_RADIUS + 1.0f) * 0.5f;
        float nz = (out.position[2] / maxR + 1.0f) * 0.5f;

        float t = 0.0f;
        if (mode == 0) {
            t = (nx + ny + nz) / 3.0f;
        } else {
            float dist = std::sqrt(out.position[0]*out.position[0] + 
                                   out.position[1]*out.position[1] + 
                                   out.position[2]*out.position[2]);
            t = (dist / maxR); 
        }
        out.color[0] = c_center[0] + (c_edge[0] - c_center[0]) * t;
        out.color[1] = c_center[1] + (c_edge[1] - c_center[1]) * t;
        out.color[2] = c_center[2] + (c_edge[2] - c_center[2]) * t;
        
        return out;
    };

    for (uint32_t i = 0; i < MAJOR_SEGMENTS; ++i) {
        const float u0  = 2.0f * PI * i / MAJOR_SEGMENTS;
        const float u1  = 2.0f * PI * (i + 1) / MAJOR_SEGMENTS;
        const float uf0 = static_cast<float>(i)     / MAJOR_SEGMENTS;
        const float uf1 = static_cast<float>(i + 1) / MAJOR_SEGMENTS;
        for (uint32_t j = 0; j < MINOR_SEGMENTS; ++j) {
            const float v0  = 2.0f * PI * j / MINOR_SEGMENTS;
            const float v1  = 2.0f * PI * (j + 1) / MINOR_SEGMENTS;
            const float vf0 = static_cast<float>(j)     / MINOR_SEGMENTS;
            const float vf1 = static_cast<float>(j + 1) / MINOR_SEGMENTS;

            const uint32_t base = static_cast<uint32_t>(vertices_dynamic.size());

            vertices_dynamic.push_back(makeVertex(u0, v0, uf0, vf0, proc_color_center,   proc_color_edge,   proc_color_mode));
            vertices_dynamic.push_back(makeVertex(u1, v0, uf1, vf0, proc_color_center,   proc_color_edge,   proc_color_mode));
            vertices_dynamic.push_back(makeVertex(u1, v1, uf1, vf1, proc_color_center,   proc_color_edge,   proc_color_mode));
            vertices_dynamic.push_back(makeVertex(u0, v1, uf0, vf1, proc_color_center,   proc_color_edge,   proc_color_mode));

            vertices_static.push_back(makeVertex(u0, v0, uf0, vf0, static_color_center, static_color_edge, proc_color_mode));
            vertices_static.push_back(makeVertex(u1, v0, uf1, vf0, static_color_center, static_color_edge, proc_color_mode));
            vertices_static.push_back(makeVertex(u1, v1, uf1, vf1, static_color_center, static_color_edge, proc_color_mode));
            vertices_static.push_back(makeVertex(u0, v1, uf0, vf1, static_color_center, static_color_edge, proc_color_mode));

            indices.push_back(base + 0); indices.push_back(base + 1); indices.push_back(base + 2);
            indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 3);
        }
    }
    
    vertex_count = static_cast<uint32_t>(vertices_dynamic.size());
    index_count = static_cast<uint32_t>(indices.size());

    auto& ctx = graphics::internal::context;

    if (vertex_buffer)        { vmaDestroyBuffer(ctx.allocator, vertex_buffer, vertex_allocation);               vertex_buffer = VK_NULL_HANDLE; vertex_allocation = VK_NULL_HANDLE; }
    if (vertex_buffer_static) { vmaDestroyBuffer(ctx.allocator, vertex_buffer_static, vertex_allocation_static); vertex_buffer_static = VK_NULL_HANDLE; vertex_allocation_static = VK_NULL_HANDLE; }
    if (index_buffer)         { vmaDestroyBuffer(ctx.allocator, index_buffer, index_allocation);                 index_buffer = VK_NULL_HANDLE; index_allocation = VK_NULL_HANDLE; }
    if (index_buffer_static)  { vmaDestroyBuffer(ctx.allocator, index_buffer_static, index_allocation_static);   index_buffer_static = VK_NULL_HANDLE; index_allocation_static = VK_NULL_HANDLE; }

    if (!createDeviceLocalBuffer(vertices_dynamic.data(),
                                 vertices_dynamic.size() * sizeof(Vertex),
                                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                 vertex_buffer, vertex_allocation)) return false;
    if (!createDeviceLocalBuffer(vertices_static.data(),
                                 vertices_static.size() * sizeof(Vertex),
                                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                 vertex_buffer_static, vertex_allocation_static)) return false;
    if (!createDeviceLocalBuffer(indices.data(),
                                 indices.size() * sizeof(uint32_t),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                 index_buffer, index_allocation)) return false;
    if (!createDeviceLocalBuffer(indices.data(),
                                 indices.size() * sizeof(uint32_t),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                 index_buffer_static, index_allocation_static)) return false;

    return true;
}

bool createFloorGeometry() {
    constexpr float halfExtent = 4.0f;
    Vertex vertices[4]{};
    const float positions[4][3] = {
        {-halfExtent, 0.0f, -halfExtent},
        {-halfExtent, 0.0f,  halfExtent},
        { halfExtent, 0.0f,  halfExtent},
        { halfExtent, 0.0f, -halfExtent},
    };
    const float texCoords[4][2] = {
        {0.0f, 0.0f},
        {0.0f, 1.0f},
        {1.0f, 1.0f},
        {1.0f, 0.0f},
    };
    for (uint32_t i = 0; i < 4; ++i) {
        std::copy(positions[i], positions[i] + 3, vertices[i].position);
        std::fill(vertices[i].color, vertices[i].color + 3, 1.0f);
        vertices[i].normal[1] = 1.0f;
        std::copy(texCoords[i], texCoords[i] + 2, vertices[i].texCoord);
    }

    const uint32_t indices[] = {0, 1, 2, 0, 2, 3};
    floor_index_count = static_cast<uint32_t>(sizeof(indices) / sizeof(indices[0]));
    if (!createDeviceLocalBuffer(vertices, sizeof(vertices),
                                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                 floor_vertex_buffer, floor_vertex_allocation)) {
        return false;
    }
    if (!createDeviceLocalBuffer(indices, sizeof(indices),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                 floor_index_buffer, floor_index_allocation)) {
        return false;
    }
    return true;
}

bool createPointLightsBuffer() {
    auto& ctx = graphics::internal::context;

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = sizeof(PointLight) * MAX_POINT_LIGHTS;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    if (vmaCreateBuffer(ctx.allocator, &bufferInfo, &allocInfo,
                        &point_lights_buffer, &point_lights_allocation,
                        nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create point lights storage buffer\n";
        return false;
    }
    return true;
}

bool createSpotLightsBuffer() {
    auto& ctx = graphics::internal::context;

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = sizeof(SpotLight) * MAX_SPOT_LIGHTS;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    if (vmaCreateBuffer(ctx.allocator, &bufferInfo, &allocInfo,
                        &spot_lights_buffer, &spot_lights_allocation,
                        nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create spot lights storage buffer\n";
        return false;
    }
    return true;
}

bool createSceneDescriptors() {
    auto& ctx = graphics::internal::context;

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = sizeof(SceneData);
    bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    if (vmaCreateBuffer(ctx.allocator, &bufferInfo, &allocInfo,
                        &scene_uniform_buffer, &scene_uniform_allocation,
                        nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create scene uniform buffer\n";
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[3]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 3;
    layoutInfo.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr,
                                    &scene_descriptor_set_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create scene descriptor set layout\n";
        return false;
    }

    VkDescriptorPoolSize poolSizes[2]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = 3;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[1].descriptorCount = 2;

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 3;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr,
                               &descriptor_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = descriptor_pool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &scene_descriptor_set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &setInfo, &scene_descriptor_set) != VK_SUCCESS) {
        std::cerr << "Failed to allocate scene descriptor set\n";
        return false;
    }

    VkDescriptorBufferInfo sceneBufInfo{};
    sceneBufInfo.buffer = scene_uniform_buffer;
    sceneBufInfo.offset = 0;
    sceneBufInfo.range  = sizeof(SceneData);

    VkDescriptorBufferInfo pointBufInfo{};
    pointBufInfo.buffer = point_lights_buffer;
    pointBufInfo.offset = 0;
    pointBufInfo.range  = VK_WHOLE_SIZE;

    VkDescriptorBufferInfo spotBufInfo{};
    spotBufInfo.buffer = spot_lights_buffer;
    spotBufInfo.offset = 0;
    spotBufInfo.range  = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[3]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[0].dstSet = scene_descriptor_set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &sceneBufInfo;

    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[1].dstSet = scene_descriptor_set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &pointBufInfo;

    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[2].dstSet = scene_descriptor_set;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &spotBufInfo;

    vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);
    return true;
}

void destroyShadowMapDescriptors() {
    auto& ctx = graphics::internal::context;
    if (shadow_map_descriptor_pool) {
        vkDestroyDescriptorPool(ctx.device, shadow_map_descriptor_pool, nullptr);
        shadow_map_descriptor_pool = VK_NULL_HANDLE;
        shadow_map_descriptor_set = VK_NULL_HANDLE;
    }
    if (shadow_map_descriptor_set_layout) {
        vkDestroyDescriptorSetLayout(ctx.device, shadow_map_descriptor_set_layout, nullptr);
        shadow_map_descriptor_set_layout = VK_NULL_HANDLE;
    }
}
bool createShadowMapDescriptors() {
    auto& ctx = graphics::internal::context;
    if (ctx.shadow_depth_image_view == VK_NULL_HANDLE ||
        ctx.spot_shadow_depth_image_view == VK_NULL_HANDLE ||
        ctx.shadow_sampler == VK_NULL_HANDLE ||
        ctx.shadow_raw_sampler == VK_NULL_HANDLE) {
        std::cerr << "Shadow map image view or sampler is unavailable\n";
        destroyShadowMapDescriptors();
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 4;
    layoutInfo.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr,
                                    &shadow_map_descriptor_set_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow map descriptor set layout\n";
        destroyShadowMapDescriptors();
        return false;
    }

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSize.descriptorCount = 4;

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr,
                               &shadow_map_descriptor_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow map descriptor pool\n";
        destroyShadowMapDescriptors();
        return false;
    }

    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = shadow_map_descriptor_pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &shadow_map_descriptor_set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &allocInfo,
                                 &shadow_map_descriptor_set) != VK_SUCCESS) {
        std::cerr << "Failed to allocate shadow map descriptor set\n";
        destroyShadowMapDescriptors();
        return false;
    }

    // binding 0: сравнение глубины для солнечной карты
    // binding 1: сравнение глубины для карты прожектора
    // binding 2: «сырая» глубина солнечной карты (для затухания тени)
    // binding 3: «сырая» глубина карты прожектора (для затухания тени)
    VkDescriptorImageInfo imageInfos[4]{};
    imageInfos[0].sampler = ctx.shadow_sampler;
    imageInfos[0].imageView = ctx.shadow_depth_image_view;
    imageInfos[1].sampler = ctx.shadow_sampler;
    imageInfos[1].imageView = ctx.spot_shadow_depth_image_view;
    imageInfos[2].sampler = ctx.shadow_raw_sampler;
    imageInfos[2].imageView = ctx.shadow_depth_image_view;
    imageInfos[3].sampler = ctx.shadow_raw_sampler;
    imageInfos[3].imageView = ctx.spot_shadow_depth_image_view;
    for (auto& imageInfo : imageInfos) {
        imageInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    }

    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = shadow_map_descriptor_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &imageInfos[i];
    }
    vkUpdateDescriptorSets(ctx.device, 4, writes, 0, nullptr);
    return true;
}

bool createModelDescriptors() {
    auto& ctx = graphics::internal::context;

    VkPhysicalDeviceProperties deviceProperties{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &deviceProperties);
    const VkDeviceSize alignment = std::max<VkDeviceSize>(
        1, deviceProperties.limits.minUniformBufferOffsetAlignment);
    uniform_buffer_stride = ((sizeof(ObjectData) + alignment - 1) / alignment) * alignment;

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = uniform_buffer_stride * 3;
    bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    if (vmaCreateBuffer(ctx.allocator, &bufferInfo, &allocInfo,
                        &uniform_buffer, &uniform_allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create model uniform buffer\n";
        return false;
    }

    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &binding;
    if (vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr,
                                    &model_descriptor_set_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create model descriptor set layout\n";
        return false;
    }

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    pool_size.descriptorCount = 1;

    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(ctx.device, &pool_info, nullptr,
                               &model_descriptor_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create model descriptor pool\n";
        return false;
    }

    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = model_descriptor_pool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &model_descriptor_set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &setInfo, &model_descriptor_set) != VK_SUCCESS) {
        std::cerr << "Failed to allocate model descriptor set\n";
        return false;
    }

    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = uniform_buffer;
    bufInfo.offset = 0;
    bufInfo.range  = sizeof(ObjectData);

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = model_descriptor_set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    write.pBufferInfo = &bufInfo;
    vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
    return true;
}

bool createGizmoPipeline() {
    auto& ctx = graphics::internal::context;
    gizmo_vertex_shader   = createShader("shaders/gizmo.vert.spv");
    gizmo_fragment_shader = createShader("shaders/gizmo.frag.spv");
    if (!gizmo_vertex_shader || !gizmo_fragment_shader) {
        std::cerr << "Failed to load gizmo shaders\n";
        return false;
    }

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(float) * 16 + sizeof(float) * 4;

    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 0;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    if (vkCreatePipelineLayout(ctx.device, &layoutInfo, nullptr, &gizmo_pipeline_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create gizmo pipeline layout\n";
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;   stages[0].module = gizmo_vertex_shader;   stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = gizmo_fragment_shader; stages[1].pName = "main";

    VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[3] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, position))},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, color))},
        {2, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, normal))},
    };
    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInput.vertexBindingDescriptionCount = 1; vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 3; vertexInput.pVertexAttributeDescriptions = attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;

    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1; viewport.scissorCount = 1;

    VkDynamicState dynStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2; dynamic.pDynamicStates = dynStates;

    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE; depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState blendAtt{};
    blendAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1; blend.pAttachments = &blendAtt;

    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pi.stageCount = 2; pi.pStages = stages;
    pi.pVertexInputState = &vertexInput; pi.pInputAssemblyState = &assembly;
    pi.pViewportState = &viewport; pi.pRasterizationState = &raster;
    pi.pMultisampleState = &ms; pi.pDepthStencilState = &depth;
    pi.pColorBlendState = &blend; pi.pDynamicState = &dynamic;
    pi.layout = gizmo_pipeline_layout; pi.renderPass = ctx.render_pass; pi.subpass = 0;

    if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &gizmo_pipeline) != VK_SUCCESS) {
        std::cerr << "Failed to create gizmo graphics pipeline\n";
        return false;
    }
    return true;
}

bool createPipeline() {
    auto& ctx = graphics::internal::context;
    vertex_shader = createShader("shaders/torus.vert.spv");
    fragment_shader = createShader("shaders/torus.frag.spv");
    if (!vertex_shader || !fragment_shader) return false;

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset = 0;
    pushRange.size = 16;
    VkDescriptorSetLayout setLayouts[] = {
        scene_descriptor_set_layout,
        model_descriptor_set_layout,
        material_descriptor_set_layout,
        shadow_map_descriptor_set_layout
    };
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 4;
    layoutInfo.pSetLayouts = setLayouts;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    if (vkCreatePipelineLayout(ctx.device, &layoutInfo, nullptr, &pipeline_layout) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vertex_shader; stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fragment_shader; stages[1].pName = "main";

    VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[4] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, position))},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, color))},
        {2, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, normal))},
        {3, 0, VK_FORMAT_R32G32_SFLOAT,    static_cast<uint32_t>(offsetof(Vertex, texCoord))},
    };
    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInput.vertexBindingDescriptionCount = 1; vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 4; vertexInput.pVertexAttributeDescriptions = attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1; viewport.scissorCount = 1;
    VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2; dynamic.pDynamicStates = dynamicStates;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL; raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE; depth.depthWriteEnable = VK_TRUE; depth.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState blendAttachment{};
    blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1; blend.pAttachments = &blendAttachment;
    VkGraphicsPipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipelineInfo.stageCount = 2; pipelineInfo.pStages = stages;
    pipelineInfo.pVertexInputState = &vertexInput; pipelineInfo.pInputAssemblyState = &assembly;
    pipelineInfo.pViewportState = &viewport; pipelineInfo.pRasterizationState = &raster;
    pipelineInfo.pMultisampleState = &multisample; pipelineInfo.pDepthStencilState = &depth;
    pipelineInfo.pColorBlendState = &blend; pipelineInfo.pDynamicState = &dynamic;
    pipelineInfo.layout = pipeline_layout; pipelineInfo.renderPass = ctx.render_pass; pipelineInfo.subpass = 0;
    return vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) == VK_SUCCESS;
}

void destroyShadowPipelineResources() {
    auto& ctx = graphics::internal::context;
    if (shadow_pipeline) {
        vkDestroyPipeline(ctx.device, shadow_pipeline, nullptr);
        shadow_pipeline = VK_NULL_HANDLE;
    }
    if (shadow_pipeline_layout) {
        vkDestroyPipelineLayout(ctx.device, shadow_pipeline_layout, nullptr);
        shadow_pipeline_layout = VK_NULL_HANDLE;
    }
}

bool createShadowPipeline() {
    auto& ctx = graphics::internal::context;
    VkShaderModule shadow_vertex_shader = createShader("shaders/shadow.vert.spv");
    if (!shadow_vertex_shader) {
        std::cerr << "Failed to load shadow vertex shader\n";
        destroyShadowPipelineResources();
        return false;
    }

    VkDescriptorSetLayout setLayouts[] = {model_descriptor_set_layout};
    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(float) * 16;

    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = setLayouts;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    if (vkCreatePipelineLayout(ctx.device, &layoutInfo, nullptr,
                               &shadow_pipeline_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow pipeline layout\n";
        vkDestroyShaderModule(ctx.device, shadow_vertex_shader, nullptr);
        destroyShadowPipelineResources();
        return false;
    }

    VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    renderingInfo.colorAttachmentCount = 0;
    renderingInfo.pColorAttachmentFormats = nullptr;
    renderingInfo.depthAttachmentFormat = ctx.shadow_depth_format;
    renderingInfo.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;

    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    stage.module = shadow_vertex_shader;
    stage.pName = "main";

    VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription positionAttribute{
        0, 0, VK_FORMAT_R32G32B32_SFLOAT,
        static_cast<uint32_t>(offsetof(Vertex, position))
    };
    VkPipelineVertexInputStateCreateInfo vertexInput{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO
    };
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 1;
    vertexInput.pVertexAttributeDescriptions = &positionAttribute;

    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO
    };
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport viewportState{};
    viewportState.width = static_cast<float>(ctx.shadow_extent.width);
    viewportState.height = static_cast<float>(ctx.shadow_extent.height);
    viewportState.minDepth = 0.0f;
    viewportState.maxDepth = 1.0f;
    VkRect2D scissorState{{0, 0}, ctx.shadow_extent};
    VkPipelineViewportStateCreateInfo viewport{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO
    };
    viewport.viewportCount = 1;
    viewport.pViewports = &viewportState;
    viewport.scissorCount = 1;
    viewport.pScissors = &scissorState;

    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO
    };
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO
    };
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO
    };
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendStateCreateInfo blend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO
    };
    blend.attachmentCount = 0;
    blend.pAttachments = nullptr;

    VkGraphicsPipelineCreateInfo pipelineInfo{
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO
    };
    pipelineInfo.pNext = &renderingInfo;
    pipelineInfo.stageCount = 1;
    pipelineInfo.pStages = &stage;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &assembly;
    pipelineInfo.pViewportState = &viewport;
    pipelineInfo.pRasterizationState = &raster;
    pipelineInfo.pMultisampleState = &multisample;
    pipelineInfo.pDepthStencilState = &depth;
    pipelineInfo.pColorBlendState = &blend;
    pipelineInfo.layout = shadow_pipeline_layout;
    pipelineInfo.renderPass = VK_NULL_HANDLE;

    const VkResult pipelineResult = vkCreateGraphicsPipelines(
        ctx.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &shadow_pipeline);
    vkDestroyShaderModule(ctx.device, shadow_vertex_shader, nullptr);
    if (pipelineResult != VK_SUCCESS) {
        std::cerr << "Failed to create shadow graphics pipeline\n";
        destroyShadowPipelineResources();
        return false;
    }
    return true;
}
} // namespace

bool initialize() {
    if (!createTorus()) { std::cerr << "Failed to create torus vertex buffer\n"; return false; }
    if (!createFloorGeometry()) { shutdown(); return false; }
    if (!createBlackTexture(black_texture)) { shutdown(); return false; }
    textures.clear();
    texture_names.clear();
    texture_paths.clear();
    const char* paths[] = { "textures/owl.png", "textures/sea.png", "textures/sky.jpg" };
    for (const char* p : paths) {
        Texture t{};
        if (!createTextureFromFile(p, t)) {
            std::cerr << "Skipping texture " << p << "\n";
            continue;
        }
        textures.push_back(t);
        texture_paths.push_back(p);
        std::string name(p);
        size_t slash = name.find_last_of("/\\");
        if (slash != std::string::npos) name = name.substr(slash + 1);
        size_t dot = name.find_last_of('.');
        if (dot != std::string::npos) name = name.substr(0, dot);
        texture_names.push_back(name);
    }
    if (textures.empty()) {
        std::cerr << "No textures loaded; falling back to black\n";
        textures.push_back(black_texture);
        texture_names.push_back("black");
    }
    const uint8_t floorPixel[4] = {160, 160, 160, 255};
    if (!createTextureFromPixels(floorPixel, 1, 1, floor_texture)) {
        std::cerr << "Failed to create neutral floor texture\n";
        floor_texture = Texture{};
        shutdown();
        return false;
    }
    if (!createSpecularTextureFromCPU(256, 256, specular_texture)) {
        std::cerr << "Failed to create procedural specular texture\n";
    }
    if (!createEmissiveTextureFromPerlin(256, 256, emissive_texture)) {
        std::cerr << "Failed to create Perlin emissive texture\n";
    }

    if (!createMaterialDescriptors()) { shutdown(); return false; }
    if (!createPointLightsBuffer()) { shutdown(); return false; }
    if (!createSpotLightsBuffer())  { shutdown(); return false; }
    if (!createSceneDescriptors()) {
        shutdown(); return false;
    }
    if (!createModelDescriptors()) {
        shutdown(); return false;
    }
    if (!createShadowMapDescriptors()) {
        shutdown(); return false;
    }
    if (!createPipeline()) {
        std::cerr << "Failed to create graphics pipeline. Check shaders and glslc.\n";
        shutdown(); return false;
    }
    if (!createShadowPipeline()) {
        shutdown(); return false;
    }
    if (!createCubeGeometry()) { shutdown(); return false; }
    if (!createConeGeometry()) { shutdown(); return false; }
    if (!createGizmoPipeline()) { shutdown(); return false; }
    if (!setupDefaultScene()) {
        std::cerr << "Failed to create default scene. Check pointlight.\n";
        shutdown(); return false;
    }
    return true;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkQueueWaitIdle(ctx.graphics_queue);

    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (pipeline_layout) vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
    destroyShadowPipelineResources();
    destroyShadowMapDescriptors();

    if (scene_uniform_buffer) vmaDestroyBuffer(ctx.allocator, scene_uniform_buffer, scene_uniform_allocation);
    if (scene_descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, scene_descriptor_set_layout, nullptr);
    if (descriptor_pool) vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr);

    if (model_descriptor_pool) {
        vkDestroyDescriptorPool(ctx.device, model_descriptor_pool, nullptr);
        model_descriptor_pool = VK_NULL_HANDLE;
    }
    if (model_descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, model_descriptor_set_layout, nullptr);

    if (vertex_shader) vkDestroyShaderModule(ctx.device, vertex_shader, nullptr);
    if (fragment_shader) vkDestroyShaderModule(ctx.device, fragment_shader, nullptr);

    if (uniform_buffer) vmaDestroyBuffer(ctx.allocator, uniform_buffer, uniform_allocation);
    if (vertex_buffer_static) vmaDestroyBuffer(ctx.allocator, vertex_buffer_static, vertex_allocation_static);
    if (vertex_buffer) vmaDestroyBuffer(ctx.allocator, vertex_buffer, vertex_allocation);
    if (floor_vertex_buffer) {
        vmaDestroyBuffer(ctx.allocator, floor_vertex_buffer, floor_vertex_allocation);
        floor_vertex_buffer = VK_NULL_HANDLE;
        floor_vertex_allocation = VK_NULL_HANDLE;
    }
    if (point_lights_buffer) vmaDestroyBuffer(ctx.allocator, point_lights_buffer, point_lights_allocation);
    if (spot_lights_buffer) vmaDestroyBuffer(ctx.allocator, spot_lights_buffer, spot_lights_allocation);

    if (gizmo_pipeline) vkDestroyPipeline(ctx.device, gizmo_pipeline, nullptr);
    if (gizmo_pipeline_layout) vkDestroyPipelineLayout(ctx.device, gizmo_pipeline_layout, nullptr);
    if (gizmo_vertex_shader) vkDestroyShaderModule(ctx.device, gizmo_vertex_shader, nullptr);
    if (gizmo_fragment_shader) vkDestroyShaderModule(ctx.device, gizmo_fragment_shader, nullptr);

    if (cube_vertex_buffer) vmaDestroyBuffer(ctx.allocator, cube_vertex_buffer, cube_vertex_allocation);
    if (cone_vertex_buffer) vmaDestroyBuffer(ctx.allocator, cone_vertex_buffer, cone_vertex_allocation);
    if (index_buffer)        vmaDestroyBuffer(ctx.allocator, index_buffer, index_allocation);
    if (index_buffer_static) vmaDestroyBuffer(ctx.allocator, index_buffer_static, index_allocation_static);
    if (cube_index_buffer)   vmaDestroyBuffer(ctx.allocator, cube_index_buffer, cube_index_allocation);
    if (cone_index_buffer)   vmaDestroyBuffer(ctx.allocator, cone_index_buffer, cone_index_allocation);
    if (floor_index_buffer) {
        vmaDestroyBuffer(ctx.allocator, floor_index_buffer, floor_index_allocation);
        floor_index_buffer = VK_NULL_HANDLE;
        floor_index_allocation = VK_NULL_HANDLE;
    }
    floor_index_count = 0;

    if (material_descriptor_pool) {
        vkDestroyDescriptorPool(ctx.device, material_descriptor_pool, nullptr);
        material_descriptor_pool = VK_NULL_HANDLE;
        floor_material_descriptor_set = VK_NULL_HANDLE;
    }
    if (material_descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, material_descriptor_set_layout, nullptr);

    for (auto& t : textures) {
        if (t.sampler) vkDestroySampler(ctx.device, t.sampler, nullptr);
        if (t.view)    vkDestroyImageView(ctx.device, t.view, nullptr);
        if (t.image)   vmaDestroyImage(ctx.allocator, t.image, t.allocation);
    }
    textures.clear();

    if (black_texture.sampler) vkDestroySampler(ctx.device, black_texture.sampler, nullptr);
    if (black_texture.view)    vkDestroyImageView(ctx.device, black_texture.view, nullptr);
    if (black_texture.image)   vmaDestroyImage(ctx.allocator, black_texture.image, black_texture.allocation);
    black_texture = Texture{};

    if (specular_texture.sampler) vkDestroySampler(ctx.device, specular_texture.sampler, nullptr);
    if (specular_texture.view)    vkDestroyImageView(ctx.device, specular_texture.view, nullptr);
    if (specular_texture.image)   vmaDestroyImage(ctx.allocator, specular_texture.image, specular_texture.allocation);
    specular_texture = Texture{};

    if (emissive_texture.sampler) vkDestroySampler(ctx.device, emissive_texture.sampler, nullptr);
    if (emissive_texture.view)    vkDestroyImageView(ctx.device, emissive_texture.view, nullptr);
    if (emissive_texture.image)   vmaDestroyImage(ctx.allocator, emissive_texture.image, emissive_texture.allocation);
    emissive_texture = Texture{};

    if (floor_texture.sampler) vkDestroySampler(ctx.device, floor_texture.sampler, nullptr);
    if (floor_texture.view)    vkDestroyImageView(ctx.device, floor_texture.view, nullptr);
    if (floor_texture.image)   vmaDestroyImage(ctx.allocator, floor_texture.image, floor_texture.allocation);
    floor_texture = Texture{};
}

void update(double time) {
    if (selected_material[0] < 0 || selected_material[0] >= (int)textures.size()) selected_material[0] = 0;
    if (selected_material[1] < 0 || selected_material[1] >= (int)textures.size()) selected_material[1] = 0;
    if (previous_time == 0.0) previous_time = time;
    float delta = static_cast<float>(std::clamp(time - previous_time, 0.0, 0.1));
    previous_time = time;
    if (animation) {
        animation_time += delta * animation_speed;
        rotation[1] += delta * animation_speed * 50.0f;
        if (orbit_enabled) {
            orbit_angle += delta * animation_speed * 0.8f;
            constexpr float TWO_PI = 2.0f * PI;
            orbit_angle = std::fmod(orbit_angle, TWO_PI);
        if (orbit_angle < 0.0f) orbit_angle += TWO_PI;
    }
        rotation[0] = tilt_degrees;
    }
    if (!ImGui::GetIO().WantCaptureKeyboard) {
        const float moveSpeed = 3.0f * delta;
        const float yawRad   = camera_yaw   * PI / 180.0f;
        const float pitchRad = camera_pitch * PI / 180.0f;

        float fx = std::cos(pitchRad) * std::cos(yawRad);
        float fy = std::sin(pitchRad);
        float fz = std::cos(pitchRad) * std::sin(yawRad);

        float rx =  fz, ry = 0.0f, rz = -fx;
        float rlen = std::sqrt(rx*rx + ry*ry + rz*rz);
        if (rlen > 1e-6f) { rx /= rlen; ry /= rlen; rz /= rlen; }

        if (ImGui::IsKeyDown(ImGuiKey_W)) {
            camera_position[0] += fx * moveSpeed;
            camera_position[1] += fy * moveSpeed;
            camera_position[2] += fz * moveSpeed;
        }
        if (ImGui::IsKeyDown(ImGuiKey_S)) {
            camera_position[0] -= fx * moveSpeed;
            camera_position[1] -= fy * moveSpeed;
            camera_position[2] -= fz * moveSpeed;
        }
        if (ImGui::IsKeyDown(ImGuiKey_D)) {
            camera_position[0] += rx * moveSpeed;
            camera_position[1] += ry * moveSpeed;
            camera_position[2] += rz * moveSpeed;
        }
        if (ImGui::IsKeyDown(ImGuiKey_A)) {
            camera_position[0] -= rx * moveSpeed;
            camera_position[1] -= ry * moveSpeed;
            camera_position[2] -= rz * moveSpeed;
        }
        if (ImGui::IsKeyDown(ImGuiKey_Q)) camera_position[1] -= moveSpeed;
        if (ImGui::IsKeyDown(ImGuiKey_E)) camera_position[1] += moveSpeed;
    }
    ImGui::Begin("Torus controls");
    ImGui::Separator();
    ImGui::Text("Position");
    ImGui::SliderFloat3("XYZ##position", position, -3.0f, 100.0f);
    ImGui::Text("Rotation (degrees)");
    ImGui::SliderFloat3("XYZ##rotation", rotation, -180.0f, 180.0f);
    ImGui::Text("Scale");
    ImGui::SliderFloat3("XYZ##scale", scale, 0.1f, 2.5f);
    ImGui::Separator();
    ImGui::ColorEdit3("Object color", tint);
    ImGui::Separator();
    if (ImGui::CollapsingHeader("Procedural Vertex Colors")) {
        if (ImGui::Combo("Mode", &proc_color_mode, "Axis gradient\0Distance gradient\0")) {
            vertex_colors_dirty = true;
        }
        if (ImGui::ColorEdit3("Color Center", proc_color_center)) {
            vertex_colors_dirty = true;
        }
        if (ImGui::ColorEdit3("Color Edge", proc_color_edge)) {
            vertex_colors_dirty = true;
        }
        ImGui::TextWrapped("Note: Final color = Tint * VertexColor");
    }
    ImGui::Separator();
    ImGui::Text("Tricky sampling (dynamic torus)");
    ImGui::Checkbox("Enable##tricky", &tricky_sampling);
    ImGui::TextWrapped("Multiple texture samples with time-modulated UV + color modulation.");
    ImGui::Separator();
    ImGui::Text("Materials");
    const char* names[32] = {};
    for (size_t i = 0; i < texture_names.size() && i < 32; ++i) names[i] = texture_names[i].c_str();
    if (ImGui::Combo("Material (dynamic)", &selected_material[0], names, (int)texture_names.size())) {}
    if (ImGui::Combo("Material (static)", &selected_material[1], names, (int)texture_names.size())) {}
    ImGui::Separator();
    ImGui::Combo("UV debug", &uv_debug_mode, "Off\0Show UV\0");
    ImGui::Separator();
    ImGui::Checkbox("Animate", &animation);
    ImGui::SliderFloat("Animation speed", &animation_speed, 0.0f, 3.0f);
    ImGui::SliderFloat("Orbit_radius", &orbit_radius, -10.0f, 10.0f);
    ImGui::SliderFloat("Tilt (deg)", &tilt_degrees, -180.0f, 180.0f);
    ImGui::Checkbox("Orbit motion", &orbit_enabled);
    ImGui::SliderFloat("Orbit phase", &orbit_angle, 0.0f, 6.2831853f);
    if (ImGui::Button("Reset transforms")) {
        position[0] = position[1] = position[2] = 0.0f;
        rotation[0] = rotation[1] = rotation[2] = 0.0f;
        scale[0] = scale[1] = scale[2] = 1.0f;
        tilt_degrees = 30.0f;
        orbit_angle  = 0.0f;
    }
    ImGui::Separator();
    ImGui::Text("Second (static) torus");
    ImGui::SliderFloat3("Pos##static",   static_position, -5.0f, 5.0f);
    ImGui::SliderFloat3("Rot##static",   static_rotation, -180.0f, 180.0f);
    ImGui::SliderFloat3("Scale##static", static_scale,     0.1f, 2.5f);
    ImGui::ColorEdit3 ("Color##static",  static_tint);
    ImGui::SliderFloat("Brightness##static", &static_brightness, 1.0f, 10.0f);
    if (vertex_colors_dirty) {
        createTorus();
        vertex_colors_dirty = false;
    }
    ImGui::Text("Lighting & Camera");

    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Position##cam", camera_position, -20.0f, 20.0f);
        ImGui::SliderFloat("Yaw##cam",   &camera_yaw,   -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch##cam", &camera_pitch,  -89.0f,  89.0f);
        ImGui::SliderFloat("FOV##cam",   &camera_fov,      5.0f, 120.0f);
        ImGui::SliderFloat("Near##cam",  &camera_near,   0.01f,   5.0f);
        ImGui::SliderFloat("Far##cam",   &camera_far,     10.0f, 500.0f);
        if (ImGui::RadioButton("Perspective##cam", perspective)) perspective = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("Orthographic##cam", !perspective)) perspective = false;
        if (ImGui::Button("Reset camera##cam")) {
            camera_position[0] = 0.0f; camera_position[1] = 0.0f; camera_position[2] = 5.0f;
            camera_yaw   = -90.0f;
            camera_pitch =   0.0f;
            camera_fov   =  60.0f;
            camera_near  =   0.1f;
            camera_far   = 100.0f;
        }
    }

    if (ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Count: %d / %u", (int)point_lights.size(), MAX_POINT_LIGHTS);

        if (ImGui::Button("Add point light")) {
            if (point_lights.size() < MAX_POINT_LIGHTS) {
                PointLight pl{};
                pl.position[0] = 2.0f;
                pl.position[1] = 2.0f;
                pl.position[2] = 2.0f;
                pl.position[3] = 1.0f;
                pl.color[0] = 1.0f; pl.color[1] = 1.0f; pl.color[2] = 1.0f;
                pl.color[3] = 2.0f;
                pl.attenuation[0] = 1.0f;
                pl.attenuation[1] = 0.0f;
                pl.attenuation[2] = 1.0f;
                pl.attenuation[3] = 0.0f;
                point_lights.push_back(pl);
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Remove last") && !point_lights.empty()) {
            point_lights.pop_back();
        }

        for (int i = 0; i < (int)point_lights.size(); ++i) {
            ImGui::PushID(i);
            if (ImGui::TreeNode((void*)(intptr_t)i, "Point light #%d", i)) {
                ImGui::SliderFloat3("Position##pl",  point_lights[i].position, -10.0f, 10.0f);
                ImGui::ColorEdit3 ("Color##pl",     point_lights[i].color);
                ImGui::SliderFloat("Intensity##pl", &point_lights[i].color[3], 0.0f, 20.0f);
                ImGui::SliderFloat("Constant##pl",  &point_lights[i].attenuation[0], 0.001f, 2.0f);
                ImGui::SliderFloat("Quadratic##pl", &point_lights[i].attenuation[2], 0.0f, 2.0f);
                bool doRemove = ImGui::Button("Remove##pl");
                ImGui::TreePop();

                if (doRemove) {
                    point_lights.erase(point_lights.begin() + i);
                    ImGui::PopID();
                    break;
                }
            }
            ImGui::PopID();       
        }
    }

    ImGui::Text("Count: %d / %u", (int)spot_lights.size(), MAX_SPOT_LIGHTS);

    if (ImGui::Button("Add spot light")) {
        if (spot_lights.size() < MAX_SPOT_LIGHTS) {
            SpotLight sl{};
            sl.position[0] = 0.0f; sl.position[1] = 3.0f; sl.position[2] = 3.0f;
            sl.position[3] = 1.0f;
            sl.direction[0] = 0.0f; sl.direction[1] = -1.0f; sl.direction[2] = -1.0f;
            sl.direction[3] = 0.0f;
            {
                float dx = sl.direction[0], dy = sl.direction[1], dz = sl.direction[2];
                float len = std::sqrt(dx*dx + dy*dy + dz*dz);
                if (len > 1e-6f) { sl.direction[0]=dx/len; sl.direction[1]=dy/len; sl.direction[2]=dz/len; }
            }
            sl.color[0] = 1.0f; sl.color[1] = 1.0f; sl.color[2] = 1.0f;
            sl.color[3] = 3.0f;
            sl.attenuation[0] = 1.0f;
            sl.attenuation[1] = 0.0f;
            sl.attenuation[2] = 1.0f;
            sl.attenuation[3] = 0.0f;
            constexpr float DEG2RAD = PI / 180.0f;
            sl.angles[0] = std::cos(20.0f * DEG2RAD);
            sl.angles[1] = std::cos(30.0f * DEG2RAD);
            sl.angles[2] = 0.0f;
            sl.angles[3] = 0.0f;
            spot_lights.push_back(sl);
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Remove last##spot") && !spot_lights.empty()) {
        spot_lights.pop_back();
    }

    for (int i = 0; i < (int)spot_lights.size(); ++i) {
        ImGui::PushID(1000 + i);
        if (ImGui::TreeNode((void*)(intptr_t)i, "Spot light #%d", i)) {
            ImGui::SliderFloat3("Position##sl",  spot_lights[i].position, -10.0f, 10.0f);
            ImGui::SliderFloat3("Direction##sl", spot_lights[i].direction, -1.0f, 1.0f);
            
            {
                float dx = spot_lights[i].direction[0],
                    dy = spot_lights[i].direction[1],
                    dz = spot_lights[i].direction[2];
                float len = std::sqrt(dx*dx + dy*dy + dz*dz);
                if (len > 1e-6f) {
                    spot_lights[i].direction[0] = dx/len;
                    spot_lights[i].direction[1] = dy/len;
                    spot_lights[i].direction[2] = dz/len;
                }
            }
            ImGui::ColorEdit3 ("Color##sl",     spot_lights[i].color);
            ImGui::SliderFloat("Intensity##sl", &spot_lights[i].color[3], 0.0f, 20.0f);

            constexpr float RAD2DEG = 180.0f / PI;
            constexpr float DEG2RAD = PI / 180.0f;
            float outerDeg = std::acos(std::clamp(spot_lights[i].angles[1], -1.0f, 1.0f)) * RAD2DEG;
            float innerDeg = std::acos(std::clamp(spot_lights[i].angles[0], -1.0f, 1.0f)) * RAD2DEG;

            if (ImGui::SliderFloat("Outer angle (deg)##sl", &outerDeg, 1.0f, 89.0f)) {
                spot_lights[i].angles[1] = std::cos(outerDeg * DEG2RAD);
            }

            float softnessPct = 0.0f;
            if (outerDeg > 0.01f) {
                softnessPct = (1.0f - (innerDeg / outerDeg)) * 100.0f;
            }
            softnessPct = std::clamp(softnessPct, 0.0f, 100.0f);

            if (ImGui::SliderFloat("Edge Softness (%%)##sl", &softnessPct, 0.0f, 100.0f, "%.0f%%")) {
                innerDeg = outerDeg * (1.0f - softnessPct / 100.0f);
                if (innerDeg >= outerDeg) {
                    innerDeg = outerDeg - 0.1f;
                }
                spot_lights[i].angles[0] = std::cos(innerDeg * DEG2RAD);
            }

            ImGui::SliderFloat("Constant##sl",  &spot_lights[i].attenuation[0], 0.001f, 2.0f);
            ImGui::SliderFloat("Quadratic##sl", &spot_lights[i].attenuation[2], 0.0f, 2.0f);

            bool doRemove = ImGui::Button("Remove##sl");
            ImGui::TreePop();

            if (doRemove) {
                spot_lights.erase(spot_lights.begin() + i);
                ImGui::PopID();
                break;
            }
        }
        ImGui::PopID();
    }
    ImGui::Checkbox("Show light gizmos", &show_light_gizmos);
    ImGui::Separator();

    if (ImGui::CollapsingHeader("Ambient", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Color##amb", ambient_color);
        ImGui::SliderFloat("Intensity##amb", &ambient_intensity, 0.0f, 2.0f);
    }

    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Direction##dir", dir_light_direction, -1.0f, 1.0f);
        ImGui::ColorEdit3("Color##dir", dir_light_color);
        ImGui::SliderFloat("Intensity##dir", &dir_light_intensity, 0.0f, 5.0f);
    }

    if (ImGui::CollapsingHeader("Shadow mapping", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Shadow coverage", &shadow_ortho_size, 2.0f, 20.0f, "%.1f");
        ImGui::SliderFloat("Shadow depth bias", &shadow_depth_bias, 0.0f, 0.01f, "%.5f");
        ImGui::SliderFloat("Spotlight depth bias", &spot_shadow_depth_bias, 0.0f, 0.01f, "%.5f");
        ImGui::SliderFloat("Shadow fade radius", &shadow_fade_radius, 0.0f, 0.2f);
        ImGui::SliderFloat("Spotlight fade radius", &spot_shadow_fade_radius, 0.0f, 2.0f);
    }

    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Albedo##mat", material_albedo);
        ImGui::ColorEdit3("Spec color##mat", material_spec_color);
        ImGui::SliderFloat("Shininess##mat", &material_shininess, 1.0f, 256.0f);
    }
    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    if (!fd.command_buffer || !fd.framebuffer || !pipeline) return;
    auto& ctx = graphics::internal::context;

    const float aspect = static_cast<float>(ctx.swapchain_extent.width) /
                        std::max(1.0f, static_cast<float>(ctx.swapchain_extent.height));

    const float ox = orbit_enabled ? orbit_radius * std::cos(orbit_angle) : 0.0f;
    const float oz = orbit_enabled ? orbit_radius * std::sin(orbit_angle) : 0.0f;

    Mat4 orbitT = translation(ox, 0.0f, oz);
    Mat4 userT  = translation(position[0], position[1], position[2]);
    Mat4 rotM   = multiply(rotateZ(rotation[2] * PI / 180.0f),
                multiply(rotateY(rotation[1] * PI / 180.0f),
                multiply(rotateX(rotation[0] * PI / 180.0f),
                        scaling(scale[0], scale[1], scale[2]))));
    Mat4 model = multiply(orbitT, multiply(userT, rotM));

    Mat4 staticModel = multiply(translation(static_position[0], static_position[1], static_position[2]),
                        multiply(rotateZ(static_rotation[2] * PI / 180.0f),
                        multiply(rotateY(static_rotation[1] * PI / 180.0f),
                        multiply(rotateX(static_rotation[0] * PI / 180.0f),
                                scaling(static_scale[0], static_scale[1], static_scale[2])))));
    Mat4 floorModel = translation(0.5f, -1.5f, 0.0f);

    const float sceneCenter[3] = {0.5f, 0.0f, 0.0f};
    float lightForward[3] = {
        dir_light_direction[0],
        dir_light_direction[1],
        dir_light_direction[2]
    };
    float lightDirectionLength = std::sqrt(
        lightForward[0] * lightForward[0] +
        lightForward[1] * lightForward[1] +
        lightForward[2] * lightForward[2]);
    if (lightDirectionLength < 1e-6f) {
        lightForward[0] = -0.5f;
        lightForward[1] = -1.0f;
        lightForward[2] = -0.3f;
        lightDirectionLength = std::sqrt(
            lightForward[0] * lightForward[0] +
            lightForward[1] * lightForward[1] +
            lightForward[2] * lightForward[2]);
    }
    for (float& component : lightForward) {
        component /= lightDirectionLength;
    }

    constexpr float lightDistance = 15.0f;
    const float lightPosition[3] = {
        sceneCenter[0] - lightForward[0] * lightDistance,
        sceneCenter[1] - lightForward[1] * lightDistance,
        sceneCenter[2] - lightForward[2] * lightDistance
    };
    const float lightYaw = std::atan2(lightForward[2], lightForward[0]) * 180.0f / PI;
    const float lightPitch = std::asin(std::clamp(lightForward[1], -1.0f, 1.0f)) * 180.0f / PI;
    Mat4 lightView = lookAt(lightPosition, lightYaw, lightPitch);
    Mat4 lightProjection = shadowOrthoMatrix(shadow_ortho_size * 0.5f, 0.1f, 30.0f);
    Mat4 lightViewProj = multiply(lightProjection, lightView);

    constexpr float spotShadowNear = 0.1f;
    constexpr float spotShadowFar = 40.0f;
    Mat4 spotLightViewProj = identity();
    if (!spot_lights.empty()) {
        const SpotLight& spot = spot_lights.front();
        const glm::vec3 spotPosition(spot.position[0], spot.position[1], spot.position[2]);
        glm::vec3 spotDirection(spot.direction[0], spot.direction[1], spot.direction[2]);
        const float spotDirectionLength = glm::length(spotDirection);
        if (spotDirectionLength > 1e-6f) {
            spotDirection /= spotDirectionLength;
        } else {
            spotDirection = glm::vec3(0.0f, -1.0f, 0.0f);
        }

        glm::vec3 up(0.0f, 1.0f, 0.0f);
        if (std::fabs(glm::dot(spotDirection, up)) > 0.999f) {
            up = glm::vec3(0.0f, 0.0f, 1.0f);
        }
        const glm::mat4 glmSpotView =
            glm::lookAt(spotPosition, spotPosition + spotDirection, up);
        Mat4 spotView{};
        for (uint32_t column = 0; column < 4; ++column) {
            for (uint32_t row = 0; row < 4; ++row) {
                spotView[column * 4 + row] = glmSpotView[column][row];
            }
        }

        const float outerAngle = std::acos(std::clamp(spot.angles[1], -1.0f, 1.0f));
        const float spotFov = std::clamp(2.0f * outerAngle * 180.0f / PI, 2.0f, 178.0f);
        const Mat4 spotProjection =
            perspectiveMatrix(spotFov, 1.0f, spotShadowNear, spotShadowFar);
        spotLightViewProj = multiply(spotProjection, spotView);
    }

    Mat4 view = lookAt(camera_position, camera_yaw, camera_pitch);
    Mat4 proj = perspective
        ? perspectiveMatrix(camera_fov, aspect, camera_near, camera_far)
        : orthoMatrix    (camera_fov, aspect, camera_near, camera_far);

    SceneData scene{};
    std::copy(view.begin(), view.end(), scene.view);
    std::copy(proj.begin(), proj.end(), scene.proj);
    scene.cameraPos[0] = camera_position[0];
    scene.cameraPos[1] = camera_position[1];
    scene.cameraPos[2] = camera_position[2];
    scene.cameraPos[3] = 1.0f;
    scene.ambient[0] = ambient_color[0] * ambient_intensity;
    scene.ambient[1] = ambient_color[1] * ambient_intensity;
    scene.ambient[2] = ambient_color[2] * ambient_intensity;
    scene.ambient[3] = 1.0f;
    scene.dirLightDir[0] = dir_light_direction[0];
    scene.dirLightDir[1] = dir_light_direction[1];
    scene.dirLightDir[2] = dir_light_direction[2];
    scene.dirLightDir[3] = 0.0f;
    scene.dirLightColor[0] = dir_light_color[0];
    scene.dirLightColor[1] = dir_light_color[1];
    scene.dirLightColor[2] = dir_light_color[2];
    scene.dirLightColor[3] = dir_light_intensity;

    scene.pointLightCountPacked[0] = static_cast<int>(point_lights.size());
    scene.pointLightCountPacked[1] = 0;
    scene.pointLightCountPacked[2] = 0;
    scene.pointLightCountPacked[3] = 0;

    scene.spotLightCountPacked[0] = static_cast<int>(spot_lights.size());
    scene.spotLightCountPacked[1] = 0;
    scene.spotLightCountPacked[2] = 0;
    scene.spotLightCountPacked[3] = 0;
    std::copy(lightViewProj.begin(), lightViewProj.end(), scene.lightViewProj);
    scene.shadowParams[0] = shadow_depth_bias;
    scene.shadowParams[1] = shadow_fade_radius;
    std::copy(spotLightViewProj.begin(), spotLightViewProj.end(), scene.spotLightViewProj);
    scene.spotShadowParams[0] = spot_shadow_depth_bias;
    scene.spotShadowParams[1] = spot_shadow_fade_radius;
    auto makeNormalMatrix = [](const Mat4& m) {
        float a = m[0], b = m[4], c = m[8];
        float d = m[1], e = m[5], f = m[9];
        float g = m[2], h = m[6], i = m[10];
        float det = a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g);
        Mat4 n = identity();
        if (std::fabs(det) < 1e-8f) return n;
        float inv = 1.0f / det;
        float A =  (e*i - f*h) * inv;
        float B = -(b*i - c*h) * inv;
        float C =  (b*f - c*e) * inv;
        float D = -(d*i - f*g) * inv;
        float E =  (a*i - c*g) * inv;
        float F = -(a*f - c*d) * inv;
        float G =  (d*h - e*g) * inv;
        float H = -(a*h - b*g) * inv;
        float I =  (a*e - b*d) * inv;
        n[0] = A; n[4] = D; n[8]  = G;
        n[1] = B; n[5] = E; n[9]  = H;
        n[2] = C; n[6] = F; n[10] = I;
        return n;
    };

    ObjectData objectData[3]{};
    std::copy(model.begin(), model.end(), objectData[0].model);
    {
        Mat4 nm = makeNormalMatrix(model);
        std::copy(nm.begin(), nm.end(), objectData[0].normalMatrix);
    }
    objectData[0].albedo[0] = material_albedo[0] * tint[0];
    objectData[0].albedo[1] = material_albedo[1] * tint[1];
    objectData[0].albedo[2] = material_albedo[2] * tint[2];
    objectData[0].albedo[3] = 1.0f;
    objectData[0].specColor[0] = material_spec_color[0];
    objectData[0].specColor[1] = material_spec_color[1];
    objectData[0].specColor[2] = material_spec_color[2];
    objectData[0].specColor[3] = material_shininess;

    std::copy(staticModel.begin(), staticModel.end(), objectData[1].model);
    {
        Mat4 nm = makeNormalMatrix(staticModel);
        std::copy(nm.begin(), nm.end(), objectData[1].normalMatrix);
    }
    objectData[1].albedo[0] = material_albedo[0] * static_tint[0] * static_brightness;
    objectData[1].albedo[1] = material_albedo[1] * static_tint[1] * static_brightness;
    objectData[1].albedo[2] = material_albedo[2] * static_tint[2] * static_brightness;
    objectData[1].albedo[3] = 1.0f;
    objectData[1].specColor[0] = material_spec_color[0];
    objectData[1].specColor[1] = material_spec_color[1];
    objectData[1].specColor[2] = material_spec_color[2];
    objectData[1].specColor[3] = material_shininess;

    std::copy(floorModel.begin(), floorModel.end(), objectData[2].model);
    {
        Mat4 nm = makeNormalMatrix(floorModel);
        std::copy(nm.begin(), nm.end(), objectData[2].normalMatrix);
    }
    objectData[2].albedo[0] = 1.0f;
    objectData[2].albedo[1] = 1.0f;
    objectData[2].albedo[2] = 1.0f;
    objectData[2].albedo[3] = 1.0f;
    objectData[2].specColor[0] = 0.2f;
    objectData[2].specColor[1] = 0.2f;
    objectData[2].specColor[2] = 0.2f;
    objectData[2].specColor[3] = 16.0f;

    bool sceneReady = false, modelReady = false;
    void* mapped = nullptr;

    if (vmaMapMemory(ctx.allocator, scene_uniform_allocation, &mapped) == VK_SUCCESS) {
        std::memcpy(mapped, &scene, sizeof(SceneData));
        if (vmaFlushAllocation(ctx.allocator, scene_uniform_allocation, 0, sizeof(SceneData)) == VK_SUCCESS)
            sceneReady = true;
        vmaUnmapMemory(ctx.allocator, scene_uniform_allocation);
    } else {
        std::cerr << "Failed to map scene uniform buffer\n";
    }

    bool pointLightsReady = false;
    if (!point_lights.empty()) {
        if (vmaMapMemory(ctx.allocator, point_lights_allocation, &mapped) == VK_SUCCESS) {
            std::memcpy(mapped, point_lights.data(),
                        sizeof(PointLight) * point_lights.size());
            if (vmaFlushAllocation(ctx.allocator, point_lights_allocation, 0,
                                sizeof(PointLight) * point_lights.size()) == VK_SUCCESS) {
                pointLightsReady = true;
            } else {
                std::cerr << "Failed to flush point lights buffer\n";
            }
            vmaUnmapMemory(ctx.allocator, point_lights_allocation);
        } else {
            std::cerr << "Failed to map point lights buffer\n";
        }
    } else {
        pointLightsReady = true;
    }

    bool spotLightsReady = false;
    if (!spot_lights.empty()) {
        if (vmaMapMemory(ctx.allocator, spot_lights_allocation, &mapped) == VK_SUCCESS) {
            std::memcpy(mapped, spot_lights.data(), sizeof(SpotLight) * spot_lights.size());
            if (vmaFlushAllocation(ctx.allocator, spot_lights_allocation, 0,
                                sizeof(SpotLight) * spot_lights.size()) == VK_SUCCESS) {
                spotLightsReady = true;
            } else {
                std::cerr << "Failed to flush spot lights buffer\n";
            }
            vmaUnmapMemory(ctx.allocator, spot_lights_allocation);
        } else {
            std::cerr << "Failed to map spot lights buffer\n";
        }
    } else {
        spotLightsReady = true;
    }

    if (vmaMapMemory(ctx.allocator, uniform_allocation, &mapped) == VK_SUCCESS) {
        auto* bytes = static_cast<uint8_t*>(mapped);
        std::memcpy(bytes, &objectData[0], sizeof(ObjectData));
        std::memcpy(bytes + uniform_buffer_stride, &objectData[1], sizeof(ObjectData));
        std::memcpy(bytes + uniform_buffer_stride * 2, &objectData[2], sizeof(ObjectData));
        if (vmaFlushAllocation(ctx.allocator, uniform_allocation, 0,
                            uniform_buffer_stride * 3) == VK_SUCCESS)
            modelReady = true;
        vmaUnmapMemory(ctx.allocator, uniform_allocation);
    } else {
        std::cerr << "Failed to map model uniform buffer\n";
    }

    VkCommandBuffer cmd = fd.command_buffer;
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) return;

    const bool shadowImagePreviouslyRead =
        ctx.shadow_image_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkImageMemoryBarrier shadowToAttachment{
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER
    };
    shadowToAttachment.srcAccessMask = shadowImagePreviouslyRead
        ? VK_ACCESS_SHADER_READ_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
        : 0;
    shadowToAttachment.dstAccessMask =
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    shadowToAttachment.oldLayout = ctx.shadow_image_layout;
    shadowToAttachment.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    shadowToAttachment.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shadowToAttachment.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shadowToAttachment.image = ctx.shadow_depth_image;
    shadowToAttachment.subresourceRange = {
        .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    vkCmdPipelineBarrier(
        cmd,
        shadowImagePreviouslyRead
            ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
            : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &shadowToAttachment);

    VkRenderingAttachmentInfo shadowDepthAttachment{
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO
    };
    shadowDepthAttachment.imageView = ctx.shadow_depth_image_view;
    shadowDepthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    shadowDepthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    shadowDepthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    shadowDepthAttachment.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo shadowRenderingInfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
    shadowRenderingInfo.renderArea = {{0, 0}, ctx.shadow_extent};
    shadowRenderingInfo.layerCount = 1;
    shadowRenderingInfo.colorAttachmentCount = 0;
    shadowRenderingInfo.pColorAttachments = nullptr;
    shadowRenderingInfo.pDepthAttachment = &shadowDepthAttachment;
    shadowRenderingInfo.pStencilAttachment = nullptr;

    vkCmdBeginRendering(cmd, &shadowRenderingInfo);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
    vkCmdPushConstants(cmd, shadow_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                       0, sizeof(lightViewProj), lightViewProj.data());

    if (sceneReady && modelReady && pointLightsReady && spotLightsReady) {
        VkDeviceSize shadowVertexOffset = 0;

        uint32_t modelOffset = 0;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                shadow_pipeline_layout, 0, 1,
                                &model_descriptor_set, 1, &modelOffset);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &shadowVertexOffset);
        vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);

        modelOffset = static_cast<uint32_t>(uniform_buffer_stride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                shadow_pipeline_layout, 0, 1,
                                &model_descriptor_set, 1, &modelOffset);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer_static, &shadowVertexOffset);
        vkCmdBindIndexBuffer(cmd, index_buffer_static, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);
    }

    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier shadowToReadOnly{
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER
    };
    shadowToReadOnly.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    shadowToReadOnly.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    shadowToReadOnly.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    shadowToReadOnly.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    shadowToReadOnly.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shadowToReadOnly.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shadowToReadOnly.image = ctx.shadow_depth_image;
    shadowToReadOnly.subresourceRange = shadowToAttachment.subresourceRange;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &shadowToReadOnly);
    ctx.shadow_image_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

    const bool spotShadowPreviouslyRead =
        ctx.spot_shadow_image_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkImageMemoryBarrier spotShadowToAttachment{
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER
    };
    spotShadowToAttachment.srcAccessMask = spotShadowPreviouslyRead
        ? VK_ACCESS_SHADER_READ_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
        : 0;
    spotShadowToAttachment.dstAccessMask =
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    spotShadowToAttachment.oldLayout = ctx.spot_shadow_image_layout;
    spotShadowToAttachment.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    spotShadowToAttachment.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    spotShadowToAttachment.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    spotShadowToAttachment.image = ctx.spot_shadow_depth_image;
    spotShadowToAttachment.subresourceRange = shadowToAttachment.subresourceRange;
    vkCmdPipelineBarrier(
        cmd,
        spotShadowPreviouslyRead
            ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
            : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &spotShadowToAttachment);

    VkRenderingAttachmentInfo spotShadowDepthAttachment{
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO
    };
    spotShadowDepthAttachment.imageView = ctx.spot_shadow_depth_image_view;
    spotShadowDepthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    spotShadowDepthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    spotShadowDepthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    spotShadowDepthAttachment.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo spotShadowRenderingInfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
    spotShadowRenderingInfo.renderArea = {{0, 0}, ctx.shadow_extent};
    spotShadowRenderingInfo.layerCount = 1;
    spotShadowRenderingInfo.colorAttachmentCount = 0;
    spotShadowRenderingInfo.pColorAttachments = nullptr;
    spotShadowRenderingInfo.pDepthAttachment = &spotShadowDepthAttachment;
    spotShadowRenderingInfo.pStencilAttachment = nullptr;

    vkCmdBeginRendering(cmd, &spotShadowRenderingInfo);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
    vkCmdPushConstants(cmd, shadow_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                       0, sizeof(spotLightViewProj), spotLightViewProj.data());
    if (!spot_lights.empty() &&
        sceneReady && modelReady && pointLightsReady && spotLightsReady) {
        VkDeviceSize spotVertexOffset = 0;

        uint32_t modelOffset = 0;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                shadow_pipeline_layout, 0, 1,
                                &model_descriptor_set, 1, &modelOffset);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &spotVertexOffset);
        vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);

        modelOffset = static_cast<uint32_t>(uniform_buffer_stride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                shadow_pipeline_layout, 0, 1,
                                &model_descriptor_set, 1, &modelOffset);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer_static, &spotVertexOffset);
        vkCmdBindIndexBuffer(cmd, index_buffer_static, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);
    }
    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier spotShadowToReadOnly{
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER
    };
    spotShadowToReadOnly.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    spotShadowToReadOnly.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    spotShadowToReadOnly.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    spotShadowToReadOnly.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    spotShadowToReadOnly.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    spotShadowToReadOnly.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    spotShadowToReadOnly.image = ctx.spot_shadow_depth_image;
    spotShadowToReadOnly.subresourceRange = spotShadowToAttachment.subresourceRange;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &spotShadowToReadOnly);
    ctx.spot_shadow_image_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

    VkClearValue clears[2]{};
    clears[0].color = {{0.035f, 0.045f, 0.07f, 1.0f}};
    clears[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = ctx.render_pass; pass.framebuffer = fd.framebuffer;
    pass.renderArea.extent = ctx.swapchain_extent;
    pass.clearValueCount = 2; pass.pClearValues = clears;
    vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{};
    vp.width = static_cast<float>(ctx.swapchain_extent.width);
    vp.height = static_cast<float>(ctx.swapchain_extent.height);
    vp.minDepth = 0.0f; vp.maxDepth = 1.0f;
    VkRect2D scissor{{0, 0}, ctx.swapchain_extent};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    if (sceneReady && modelReady && pointLightsReady && spotLightsReady) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                0, 1, &scene_descriptor_set, 0, nullptr);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                3, 1, &shadow_map_descriptor_set, 0, nullptr);

        VkDeviceSize offset = 0;

        ObjectPushConstants pc0{};
        pc0.useTricky   = tricky_sampling ? 1 : 0;
        pc0.time        = animation_time;
        pc0.uvDebugMode = uv_debug_mode;

        uint32_t off0 = 0;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                1, 1, &model_descriptor_set, 1, &off0);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                2, 1, &material_descriptor_sets[selected_material[0]], 0, nullptr);
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                        0, sizeof(pc0), &pc0);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &offset);
        vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);

        ObjectPushConstants pc1{};
        pc1.useTricky   = 0;
        pc1.time        = animation_time;
        pc1.uvDebugMode = uv_debug_mode;

        uint32_t off1 = static_cast<uint32_t>(uniform_buffer_stride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                1, 1, &model_descriptor_set, 1, &off1);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                2, 1, &material_descriptor_sets[selected_material[1]], 0, nullptr);
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                        0, sizeof(pc1), &pc1);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer_static, &offset);
        vkCmdBindIndexBuffer(cmd, index_buffer_static, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);

        ObjectPushConstants floorPc{};
        floorPc.time = animation_time;
        uint32_t floorOffset = static_cast<uint32_t>(uniform_buffer_stride * 2);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                1, 1, &model_descriptor_set, 1, &floorOffset);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                2, 1, &floor_material_descriptor_set, 0, nullptr);
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(floorPc), &floorPc);
        vkCmdBindVertexBuffers(cmd, 0, 1, &floor_vertex_buffer, &offset);
        vkCmdBindIndexBuffer(cmd, floor_index_buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, floor_index_count, 1, 0, 0, 0);
    }

    if (show_light_gizmos) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gizmo_pipeline);

        VkDeviceSize offset = 0;
        struct PushData { float mvp[16]; float color[4]; } push{};

        vkCmdBindVertexBuffers(cmd, 0, 1, &cube_vertex_buffer, &offset);
        vkCmdBindIndexBuffer(cmd, cube_index_buffer, 0, VK_INDEX_TYPE_UINT32);
        for (const auto& pl : point_lights) {
            Mat4 m = translation(pl.position[0], pl.position[1], pl.position[2]);
            Mat4 mvp = multiply(proj, multiply(view, m));
            std::copy(mvp.begin(), mvp.end(), push.mvp);
            push.color[0] = pl.color[0];
            push.color[1] = pl.color[1];
            push.color[2] = pl.color[2];
            push.color[3] = 1.0f;
            vkCmdPushConstants(cmd, gizmo_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                            0, sizeof(push), &push);
            vkCmdDrawIndexed(cmd, cube_index_count, 1, 0, 0, 0);
        }

        vkCmdBindVertexBuffers(cmd, 0, 1, &cone_vertex_buffer, &offset);
        vkCmdBindIndexBuffer(cmd, cone_index_buffer, 0, VK_INDEX_TYPE_UINT32);
        for (const auto& sl : spot_lights) {
            const float length = 2.0f;
            float outerAngle = std::acos(std::clamp(sl.angles[1], -1.0f, 1.0f));
            float radius = std::tan(outerAngle) * length;
            if (radius > 5.0f) radius = 5.0f;
            if (radius < 0.05f) radius = 0.05f;

            float dirX = sl.direction[0], dirY = sl.direction[1], dirZ = sl.direction[2];
            float dLen = std::sqrt(dirX*dirX + dirY*dirY + dirZ*dirZ);
            if (dLen < 1e-6f) { dirY = -1.0f; dLen = 1.0f; }
            dirX /= dLen; dirY /= dLen; dirZ /= dLen;

            float fx = -dirX, fy = -dirY, fz = -dirZ;
            float ux = 0.0f, uy = 1.0f, uz = 0.0f;
            float rx = fy*uz - fz*uy;
            float ry = fz*ux - fx*uz;
            float rz = fx*uy - fy*ux;
            float rlen = std::sqrt(rx*rx + ry*ry + rz*rz);
            if (rlen < 1e-6f) { rx = 1.0f; ry = 0.0f; rz = 0.0f; rlen = 1.0f; }
            rx /= rlen; ry /= rlen; rz /= rlen;

            float up2x = dirY*rz - dirZ*ry;
            float up2y = dirZ*rx - dirX*rz;
            float up2z = dirX*ry - dirY*rx;

            Mat4 rot = identity();
            rot[0] = rx * radius;    rot[4] = -dirX * length;  rot[8]  = up2x * radius;
            rot[1] = ry * radius;    rot[5] = -dirY * length;  rot[9]  = up2y * radius;
            rot[2] = rz * radius;    rot[6] = -dirZ * length;  rot[10] = up2z * radius;

            Mat4 m = multiply(translation(sl.position[0], sl.position[1], sl.position[2]), rot);
            Mat4 mvp = multiply(proj, multiply(view, m));
            std::copy(mvp.begin(), mvp.end(), push.mvp);
            push.color[0] = 1.0f; push.color[1] = 1.0f; push.color[2] = 1.0f; push.color[3] = 1.0f;
            vkCmdPushConstants(cmd, gizmo_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                            0, sizeof(push), &push);
            vkCmdDrawIndexed(cmd, cone_index_count, 1, 0, 0, 0);
        }
    }
    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}
} // namespace application
