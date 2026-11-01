#include "application.hpp"

#include <imgui.h>
#include <vk_mem_alloc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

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
};
struct SceneData {
    float view[16];
    float proj[16];
    float cameraPos[4];      // xyz + w unused
    float ambient[4];        // rgb + intensity в .w
    float dirLightDir[4];    // xyz (нормализованный, ОТ источника) + w unused
    float dirLightColor[4];  // rgb + intensity в .w
};

struct ObjectData {
    float model[16];
    float normalMatrix[16];  // mat4 ради выравнивания std140; используется верх 3x3
    float albedo[4];         // rgb + alpha
    float specColor[4];      // rgb + shininess в .w
};

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;
uint32_t vertex_count = 0;
VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_allocation = VK_NULL_HANDLE;
VkDeviceSize uniform_buffer_stride = 0;
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_sets[2]{};
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkShaderModule vertex_shader = VK_NULL_HANDLE;
VkShaderModule fragment_shader = VK_NULL_HANDLE;
VkBuffer vertex_buffer_static = VK_NULL_HANDLE;
VmaAllocation vertex_allocation_static = VK_NULL_HANDLE;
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


float tilt_degrees = 30.0f;
float orbit_angle = 0.0f;
bool orbit_enabled = true;

float static_position[3] = {3.0f, 0.0f, 0.0f};
float static_rotation[3] = {0.0f, 0.0f, 0.0f};
float static_scale[3]   = {0.6f, 0.6f, 0.6f};
float static_tint[3]    = {1.0f, 0.6f, 0.25f};
float static_brightness = 3.0f;

// --- NEW: scene descriptor ---
VkBuffer scene_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation scene_uniform_allocation = VK_NULL_HANDLE;
VkDescriptorSetLayout scene_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;

// --- NEW: model descriptor (текущий переименовываем) ---
VkDescriptorSetLayout model_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorSet model_descriptor_sets[2]{};

// --- NEW: камера (используется и в шаге 4, но view/proj нужны уже сейчас) ---
float camera_position[3] = {0.0f, 0.0f, 5.0f};
float camera_yaw   = -90.0f;   // градусы, смотрим в -Z
float camera_pitch =   0.0f;
float camera_fov   =  60.0f;   // градусы
float camera_near  =   0.1f;
float camera_far   = 100.0f;

// --- NEW: направленный свет ---
float dir_light_direction[3] = {-0.5f, -1.0f, -0.3f}; // направление ОТ источника (куда светит)
float dir_light_color[3]     = {1.0f, 1.0f, 1.0f};
float dir_light_intensity    = 1.0f;

// --- NEW: ambient ---
float ambient_color[3]     = {0.1f, 0.1f, 0.12f};
float ambient_intensity    = 1.0f;

// --- NEW: материал (общий для обоих торов; можно развести позже) ---
float material_albedo[3]    = {1.0f, 1.0f, 1.0f};
float material_spec_color[3]= {1.0f, 1.0f, 1.0f};
float material_shininess    = 32.0f;


float proc_color_center[3] = {0.35f, 0.35f, 0.35f};
float proc_color_edge[3]   = {1.00f, 1.00f, 1.00f};
int proc_color_mode = 0;
bool vertex_colors_dirty = false;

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
    m[5] = -f;                                  // flip Y как в текущем коде
    m[10] = zFar / (zNear - zFar);
    m[11] = -1.0f;
    m[14] = (zFar * zNear) / (zNear - zFar);
    return m;
}

Mat4 orthoMatrix(float fovDeg, float aspect, float zNear, float zFar) {
    // орто: используем fovDeg как "вертикальный размер" через tan, чтобы UI FOV работал и тут
    const float halfHeight = std::tan(fovDeg * PI / 360.0f) * 2.5f;
    const float halfWidth  = halfHeight * aspect;
    Mat4 m = identity();

    m[0] = 1.0f / halfWidth;
    m[5] = -1.0f / halfHeight;                  // flip Y
    m[10] = 1.0f / (zNear - zFar);
    m[14] = zNear / (zNear - zFar);
    return m;
}

Mat4 lookAt(const float eye[3], float yawDeg, float pitchDeg) {
    // Строим forward из yaw/pitch (правша, forward = -Z при yaw=0,pitch=0)
    const float yaw   = yawDeg   * PI / 180.0f;
    const float pitch = pitchDeg * PI / 180.0f;
    float fx = std::cos(pitch) * std::cos(yaw);
    float fy = std::sin(pitch);
    float fz = std::cos(pitch) * std::sin(yaw);
    // forward, right, up
    float rx =  fz, ry = 0.0f, rz = -fx;        // right = forward × worldUp(0,1,0)
    float rlen = std::sqrt(rx*rx + ry*ry + rz*rz);
    if (rlen < 1e-6f) { rx = 1.0f; ry = 0.0f; rz = 0.0f; rlen = 1.0f; }
    rx /= rlen; ry /= rlen; rz /= rlen;
    // up = right × forward
    float ux = ry*fz - rz*fy;
    float uy = rz*fx - rx*fz;
    float uz = rx*fy - ry*fx;

    Mat4 m = identity();
    m[0] = rx;  m[4] = ry;  m[8]  = rz;  m[12] = -(rx*eye[0] + ry*eye[1] + rz*eye[2]);
    m[1] = ux;  m[5] = uy;  m[9]  = uz;  m[13] = -(ux*eye[0] + uy*eye[1] + uz*eye[2]);
    m[2] = -fx; m[6] = -fy; m[10] = -fz; m[14] =  (fx*eye[0] + fy*eye[1] + fz*eye[2]);
    return m;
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
        t = (dist / maxR); // 0..1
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
    vertices_dynamic.reserve(MAJOR_SEGMENTS * MINOR_SEGMENTS * 6);
    vertices_static.reserve(MAJOR_SEGMENTS * MINOR_SEGMENTS * 6);

    auto makeVertex = [](float u, float v, float* c_center, float* c_edge, int mode) {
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
        const float u0 = 2.0f * PI * i / MAJOR_SEGMENTS;
        const float u1 = 2.0f * PI * (i + 1) / MAJOR_SEGMENTS;
        for (uint32_t j = 0; j < MINOR_SEGMENTS; ++j) {
            const float v0 = 2.0f * PI * j / MINOR_SEGMENTS;
            const float v1 = 2.0f * PI * (j + 1) / MINOR_SEGMENTS;
            
            // Генерируем для первого (динамического) тора
            Vertex a1 = makeVertex(u0, v0, proc_color_center, proc_color_edge, proc_color_mode);
            Vertex b1 = makeVertex(u1, v0, proc_color_center, proc_color_edge, proc_color_mode);
            Vertex c1 = makeVertex(u1, v1, proc_color_center, proc_color_edge, proc_color_mode);
            Vertex d1 = makeVertex(u0, v1, proc_color_center, proc_color_edge, proc_color_mode);
            vertices_dynamic.insert(vertices_dynamic.end(), {a1, b1, c1, a1, c1, d1});

            // Генерируем для второго (статического) тора
            Vertex a2 = makeVertex(u0, v0, static_color_center, static_color_edge, proc_color_mode);
            Vertex b2 = makeVertex(u1, v0, static_color_center, static_color_edge, proc_color_mode);
            Vertex c2 = makeVertex(u1, v1, static_color_center, static_color_edge, proc_color_mode);
            Vertex d2 = makeVertex(u0, v1, static_color_center, static_color_edge, proc_color_mode);
            vertices_static.insert(vertices_static.end(), {a2, b2, c2, a2, c2, d2});
        }
    }
    
    vertex_count = static_cast<uint32_t>(vertices_dynamic.size());
    auto& ctx = graphics::internal::context;

    // Создаем буферы, если их еще нет
    if (!vertex_buffer) {
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = vertices_dynamic.size() * sizeof(Vertex);
        bufferInfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
        
        vmaCreateBuffer(ctx.allocator, &bufferInfo, &allocInfo, &vertex_buffer, &vertex_allocation, nullptr);
        vmaCreateBuffer(ctx.allocator, &bufferInfo, &allocInfo, &vertex_buffer_static, &vertex_allocation_static, nullptr);
    }

    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator, vertex_allocation, &mapped);
    std::memcpy(mapped, vertices_dynamic.data(), vertices_dynamic.size() * sizeof(Vertex));
    vmaUnmapMemory(ctx.allocator, vertex_allocation);

    vmaMapMemory(ctx.allocator, vertex_allocation_static, &mapped);
    std::memcpy(mapped, vertices_static.data(), vertices_static.size() * sizeof(Vertex));
    vmaUnmapMemory(ctx.allocator, vertex_allocation_static);

    return true;
}
bool createSceneDescriptors() {
    auto& ctx = graphics::internal::context;

    // --- Scene UBO ---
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

    // --- Scene layout: binding 0 = UBO ---
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &binding;
    if (vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr,
                                    &scene_descriptor_set_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create scene descriptor set layout\n";
        return false;
    }

    // --- Pool: 1 scene set + 2 model sets ---
    VkDescriptorPoolSize poolSizes[1]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = 3;   // 1 scene + 2 model
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 3;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr,
                               &descriptor_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    // --- Allocate scene set ---
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = descriptor_pool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &scene_descriptor_set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &setInfo, &scene_descriptor_set) != VK_SUCCESS) {
        std::cerr << "Failed to allocate scene descriptor set\n";
        return false;
    }

    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = scene_uniform_buffer;
    bufInfo.offset = 0;
    bufInfo.range  = sizeof(SceneData);

    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = scene_descriptor_set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &bufInfo;
    vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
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
    bufferInfo.size = uniform_buffer_stride * 2;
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
    binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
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

    const VkDescriptorSetLayout layouts[] = {model_descriptor_set_layout, model_descriptor_set_layout};
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = descriptor_pool;
    setInfo.descriptorSetCount = 2;
    setInfo.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(ctx.device, &setInfo, model_descriptor_sets) != VK_SUCCESS) {
        std::cerr << "Failed to allocate model descriptor sets\n";
        return false;
    }

    VkDescriptorBufferInfo bufInfos[2]{};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        bufInfos[i].buffer = uniform_buffer;
        bufInfos[i].offset = uniform_buffer_stride * i;
        bufInfos[i].range  = sizeof(ObjectData);
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = model_descriptor_sets[i];
        writes[i].dstBinding = 0;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[i].pBufferInfo = &bufInfos[i];
    }
    vkUpdateDescriptorSets(ctx.device, 2, writes, 0, nullptr);
    return true;
}

bool createPipeline() {
    auto& ctx = graphics::internal::context;
    vertex_shader = createShader("shaders/torus.vert.spv");
    fragment_shader = createShader("shaders/torus.frag.spv");
    if (!vertex_shader || !fragment_shader) return false;

    VkDescriptorSetLayout setLayouts[] = {scene_descriptor_set_layout, model_descriptor_set_layout};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 2;
    layoutInfo.pSetLayouts = setLayouts;
    if (vkCreatePipelineLayout(ctx.device, &layoutInfo, nullptr, &pipeline_layout) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vertex_shader; stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fragment_shader; stages[1].pName = "main";

    VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[3] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, position))},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, color))},
        {2, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, normal))}   // NEW
    };
    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInput.vertexBindingDescriptionCount = 1; vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 3; vertexInput.pVertexAttributeDescriptions = attributes;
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
} // namespace

bool initialize() {
    if (!createTorus()) { std::cerr << "Failed to create torus vertex buffer\n"; return false; }
    if (!createSceneDescriptors()) {
        shutdown(); return false;
    }
    if (!createModelDescriptors()) {
        shutdown(); return false;
    }
    if (!createPipeline()) {
        std::cerr << "Failed to create graphics pipeline. Check shaders and glslc.\n";
        shutdown(); return false;
    }
    return true;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkQueueWaitIdle(ctx.graphics_queue);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (pipeline_layout) vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
    if (scene_uniform_buffer) vmaDestroyBuffer(ctx.allocator, scene_uniform_buffer, scene_uniform_allocation);
    if (scene_descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, scene_descriptor_set_layout, nullptr);
    if (descriptor_pool) vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr);
    if (model_descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, model_descriptor_set_layout, nullptr);
    if (vertex_shader) vkDestroyShaderModule(ctx.device, vertex_shader, nullptr);
    if (fragment_shader) vkDestroyShaderModule(ctx.device, fragment_shader, nullptr);
    if (uniform_buffer) vmaDestroyBuffer(ctx.allocator, uniform_buffer, uniform_allocation);
    if (vertex_buffer_static) vmaDestroyBuffer(ctx.allocator, vertex_buffer_static, vertex_allocation_static);
    if (vertex_buffer) vmaDestroyBuffer(ctx.allocator, vertex_buffer, vertex_allocation);
}

void update(double time) {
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
    // WASD-камера (только когда ImGui не захватывает клавиатуру)
    if (!ImGui::GetIO().WantCaptureKeyboard) {
        const float moveSpeed = 3.0f * delta;   // delta уже есть в update()
        const float yawRad   = camera_yaw   * PI / 180.0f;
        const float pitchRad = camera_pitch * PI / 180.0f;

        // forward (куда смотрит камера) — та же формула, что в lookAt
        float fx = std::cos(pitchRad) * std::cos(yawRad);
        float fy = std::sin(pitchRad);
        float fz = std::cos(pitchRad) * std::sin(yawRad);

        // right = forward × worldUp(0,1,0)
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
        if (ImGui::IsKeyDown(ImGuiKey_Q)) camera_position[1] -= moveSpeed; // вниз
        if (ImGui::IsKeyDown(ImGuiKey_E)) camera_position[1] += moveSpeed; // вверх
    }
    ImGui::Begin("Torus controls");
    ImGui::Separator();
    ImGui::Text("Position");
    ImGui::SliderFloat3("XYZ##position", position, -3.0f, 3.0f);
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

    if (ImGui::CollapsingHeader("Ambient", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Color##amb", ambient_color);
        ImGui::SliderFloat("Intensity##amb", &ambient_intensity, 0.0f, 2.0f);
    }

    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Direction##dir", dir_light_direction, -1.0f, 1.0f);
        ImGui::ColorEdit3("Color##dir", dir_light_color);
        ImGui::SliderFloat("Intensity##dir", &dir_light_intensity, 0.0f, 5.0f);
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

    Mat4 view = lookAt(camera_position, camera_yaw, camera_pitch);
    Mat4 proj = perspective
        ? perspectiveMatrix(camera_fov, aspect, camera_near, camera_far)
        : orthoMatrix    (camera_fov, aspect, camera_near, camera_far);

    // --- SceneData ---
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

    // --- ObjectData для двух торов ---
    auto makeNormalMatrix = [](const Mat4& m) {
        // Для матриц с равномерным/неравномерным масштабом и только поворотом+масштабом
        // (без сдвига) достаточно взять верхнюю 3x3 и обратить/транспонировать.
        // Универсально: inverse-transpose. Считаем численно для 3x3.
        float a = m[0], b = m[4], c = m[8];
        float d = m[1], e = m[5], f = m[9];
        float g = m[2], h = m[6], i = m[10];
        float det = a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g);
        Mat4 n = identity();
        if (std::fabs(det) < 1e-8f) return n;
        float inv = 1.0f / det;
        // inverse
        float A =  (e*i - f*h) * inv;
        float B = -(b*i - c*h) * inv;
        float C =  (b*f - c*e) * inv;
        float D = -(d*i - f*g) * inv;
        float E =  (a*i - c*g) * inv;
        float F = -(a*f - c*d) * inv;
        float G =  (d*h - e*g) * inv;
        float H = -(a*h - b*g) * inv;
        float I =  (a*e - b*d) * inv;
        // transpose (inverse уже посчитан; для normalMatrix нужен transpose(inverse))
        // inverse хранится по столбцам: (A,D,G) (B,E,H) (C,F,I)
        n[0] = A; n[4] = D; n[8]  = G;
        n[1] = B; n[5] = E; n[9]  = H;
        n[2] = C; n[6] = F; n[10] = I;
        return n;
    };

    ObjectData objectData[2]{};
    // тор 0 (динамический)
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

    // тор 1 (статический)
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

    bool sceneReady = false, modelReady = false;
    void* mapped = nullptr;

    // Scene
    if (vmaMapMemory(ctx.allocator, scene_uniform_allocation, &mapped) == VK_SUCCESS) {
        std::memcpy(mapped, &scene, sizeof(SceneData));
        if (vmaFlushAllocation(ctx.allocator, scene_uniform_allocation, 0, sizeof(SceneData)) == VK_SUCCESS)
            sceneReady = true;
        vmaUnmapMemory(ctx.allocator, scene_uniform_allocation);
    } else {
        std::cerr << "Failed to map scene uniform buffer\n";
    }

    // Model
    if (vmaMapMemory(ctx.allocator, uniform_allocation, &mapped) == VK_SUCCESS) {
        auto* bytes = static_cast<uint8_t*>(mapped);
        std::memcpy(bytes, &objectData[0], sizeof(ObjectData));
        std::memcpy(bytes + uniform_buffer_stride, &objectData[1], sizeof(ObjectData));
        if (vmaFlushAllocation(ctx.allocator, uniform_allocation, 0,
                            uniform_buffer_stride * 2) == VK_SUCCESS)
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
    if (sceneReady && modelReady) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                0, 1, &scene_descriptor_set, 0, nullptr);

        VkDeviceSize offset = 0;
        // тор 0
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                1, 1, &model_descriptor_sets[0], 0, nullptr);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &offset);
        vkCmdDraw(cmd, vertex_count, 1, 0, 0);

        // тор 1
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                1, 1, &model_descriptor_sets[1], 0, nullptr);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer_static, &offset);
        vkCmdDraw(cmd, vertex_count, 1, 0, 0);
    }
    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

} // namespace application
