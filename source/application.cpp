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
    float cameraPos[4];
    float ambient[4];
    float dirLightDir[4];
    float dirLightColor[4];
    int   pointLightCountPacked[4];
    int   spotLightCountPacked[4];
};

struct ObjectData {
    float model[16];
    float normalMatrix[16];  // mat4 ради выравнивания std140; используется верх 3x3
    float albedo[4];         // rgb + alpha
    float specColor[4];      // rgb + shininess в .w
};

struct PointLight {
    float position[4];   // xyz + w unused (выравнивание std430)
    float color[4];      // rgb + intensity в .w
    float attenuation[4];// constant, linear, quadratic, w unused
};

struct SpotLight {
    float position[4];    // xyz + w unused
    float direction[4];   // xyz (куда светит, нормализованный) + w unused
    float color[4];       // rgb + intensity в .w
    float attenuation[4]; // constant, linear, quadratic, w unused
    float angles[4];      // innerCos, outerCos, w unused, w unused
};

constexpr uint32_t MAX_POINT_LIGHTS = 64;   // верхняя граница ёмкости буфера
constexpr uint32_t MAX_SPOT_LIGHTS = 32;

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
VkBuffer point_lights_buffer = VK_NULL_HANDLE;
VmaAllocation point_lights_allocation = VK_NULL_HANDLE;
std::vector<PointLight> point_lights;
VkBuffer spot_lights_buffer = VK_NULL_HANDLE;
VmaAllocation spot_lights_allocation = VK_NULL_HANDLE;
std::vector<SpotLight> spot_lights;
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


// --- Gizmo visualization ---
VkPipeline gizmo_pipeline = VK_NULL_HANDLE;
VkPipelineLayout gizmo_pipeline_layout = VK_NULL_HANDLE;
VkShaderModule gizmo_vertex_shader = VK_NULL_HANDLE;
VkShaderModule gizmo_fragment_shader = VK_NULL_HANDLE;

VkBuffer cube_vertex_buffer = VK_NULL_HANDLE;   // для point light
VmaAllocation cube_vertex_allocation = VK_NULL_HANDLE;
VkBuffer cone_vertex_buffer = VK_NULL_HANDLE;   // для spot light (линии)
VmaAllocation cone_vertex_allocation = VK_NULL_HANDLE;
uint32_t cube_vertex_count = 0;
uint32_t cone_vertex_count = 0;

bool show_light_gizmos = true;   // глобальный переключатель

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
    // направление — вниз-вправо на тор
    spot.direction[0] =  0.5f;
    spot.direction[1] = -1.0f;
    spot.direction[2] = -1.0f;
    spot.direction[3] =  0.0f;
    // нормализуем direction
    {
        float dx = spot.direction[0], dy = spot.direction[1], dz = spot.direction[2];
        float len = std::sqrt(dx*dx + dy*dy + dz*dz);
        if (len > 1e-6f) { spot.direction[0] = dx/len; spot.direction[1] = dy/len; spot.direction[2] = dz/len; }
    }
    spot.color[0] = 0.7f;
    spot.color[1] = 0.8f;
    spot.color[2] = 1.0f;
    spot.color[3] = 4.0f;   // intensity
    spot.attenuation[0] = 1.0f;
    spot.attenuation[1] = 0.09f;
    spot.attenuation[2] = 0.032f;
    spot.attenuation[3] = 0.0f;
    // углы: внутренний 20°, внешний 30° — в косинусах
    constexpr float DEG2RAD = PI / 180.0f;
    spot.angles[0] = std::cos(20.0f * DEG2RAD);   // innerCos
    spot.angles[1] = std::cos(30.0f * DEG2RAD);   // outerCos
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

bool createCubeGeometry() {
    auto& ctx = graphics::internal::context;
    // 36 вершин (6 граней × 2 треугольника × 3 вершины), без индексов
    const float s = 0.5f;   // half-size
    Vertex verts[36];
    auto setV = [&](int idx, float x, float y, float z) {
        verts[idx] = Vertex{};
        verts[idx].position[0] = x;
        verts[idx].position[1] = y;
        verts[idx].position[2] = z;
        // color/normal не используются gizmo-шейдером, но заполним корректно
        verts[idx].color[0] = 1.0f;
        verts[idx].color[1] = 1.0f;
        verts[idx].color[2] = 1.0f;
    };
    // 6 граней, каждая — 2 треугольника
    // +X
    setV(0,  s, -s, -s); setV(1,  s,  s, -s); setV(2,  s,  s,  s);
    setV(3,  s, -s, -s); setV(4,  s,  s,  s); setV(5,  s, -s,  s);
    // -X
    setV(6, -s, -s,  s); setV(7, -s,  s,  s); setV(8, -s,  s, -s);
    setV(9, -s, -s,  s); setV(10,-s,  s, -s); setV(11,-s, -s, -s);
    // +Y
    setV(12,-s,  s, -s); setV(13, s,  s, -s); setV(14, s,  s,  s);
    setV(15,-s,  s, -s); setV(16, s,  s,  s); setV(17,-s,  s,  s);
    // -Y
    setV(18,-s, -s,  s); setV(19, s, -s,  s); setV(20, s, -s, -s);
    setV(21,-s, -s,  s); setV(22, s, -s, -s); setV(23,-s, -s, -s);
    // +Z
    setV(24,-s, -s,  s); setV(25, s, -s,  s); setV(26, s,  s,  s);
    setV(27,-s, -s,  s); setV(28, s,  s,  s); setV(29,-s,  s,  s);
    // -Z
    setV(30, s, -s, -s); setV(31,-s, -s, -s); setV(32,-s,  s, -s);
    setV(33, s, -s, -s); setV(34,-s,  s, -s); setV(35, s,  s, -s);

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sizeof(verts);
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    if (vmaCreateBuffer(ctx.allocator, &bi, &ai, &cube_vertex_buffer,
                        &cube_vertex_allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create cube vertex buffer\n";
        return false;
    }
    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator, cube_vertex_allocation, &mapped);
    std::memcpy(mapped, verts, sizeof(verts));
    vmaUnmapMemory(ctx.allocator, cube_vertex_allocation);
    cube_vertex_count = 36;
    return true;
}

bool createConeGeometry() {
    auto& ctx = graphics::internal::context;
    // Конус: вершина в (0,0,0), основание на расстоянии L по направлению -Z (в локальных коорд.)
    // Потом в render() повернём model-матрицей так, чтобы конус смотрел по direction spot light.
    // Для простоты: основание на плоскости z = -length, радиус r = length * tan(outerAngle).
    // Но у нас углы разные, поэтому нарисуем "единичный" конус (length=1, radius=1) и масштабируем в render.
    constexpr int SEGMENTS = 16;
    constexpr float LEN = 1.0f;
    // радиус = tan(outerAngle) * LEN; передадим в render через scale (x,z = radius, y = LEN)
    // Здесь рисуем конус: вершина (0,0,0) → (0,-1,-1) ... используем -Y как ось конуса (как в spot light direction по умолчанию)

    std::vector<Vertex> verts;
    // Линии: от вершины к точкам основания
    for (int i = 0; i < SEGMENTS; ++i) {
        float a0 = 2.0f * PI * i / SEGMENTS;
        float a1 = 2.0f * PI * (i + 1) / SEGMENTS;

        // Вершина конуса
        Vertex apex{}; apex.position[0]=0; apex.position[1]=0; apex.position[2]=0;
        apex.color[0]=apex.color[1]=apex.color[2]=1.0f;

        // Точка основания на окружности (плоскость XZ, y = -LEN)
        Vertex base0{};
        base0.position[0] = std::cos(a0);
        base0.position[1] = -LEN;
        base0.position[2] = std::sin(a0);
        base0.color[0]=base0.color[1]=base0.color[2]=1.0f;

        Vertex base1{};
        base1.position[0] = std::cos(a1);
        base1.position[1] = -LEN;
        base1.position[2] = std::sin(a1);
        base1.color[0]=base1.color[1]=base1.color[2]=1.0f;

        // Ребро: apex → base0
        verts.push_back(apex); verts.push_back(base0);
        // Ребро: base0 → base1 (окружность основания)
        verts.push_back(base0); verts.push_back(base1);
    }

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = verts.size() * sizeof(Vertex);
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    if (vmaCreateBuffer(ctx.allocator, &bi, &ai, &cone_vertex_buffer,
                        &cone_vertex_allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create cone vertex buffer\n";
        return false;
    }
    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator, cone_vertex_allocation, &mapped);
    std::memcpy(mapped, verts.data(), bi.size);
    vmaUnmapMemory(ctx.allocator, cone_vertex_allocation);
    cone_vertex_count = static_cast<uint32_t>(verts.size());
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
    // binding 0: scene UBO
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    // binding 1: point lights SSBO
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;   // только frag читает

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
    poolSizes[0].descriptorCount = 3;   // 1 scene + 2 model
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[1].descriptorCount = 2;   // point lights

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 3;
    poolInfo.poolSizeCount = 2;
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

    // binding 0: UBO
    VkDescriptorBufferInfo sceneBufInfo{};
    sceneBufInfo.buffer = scene_uniform_buffer;
    sceneBufInfo.offset = 0;
    sceneBufInfo.range  = sizeof(SceneData);

    // binding 1: SSBO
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

bool createGizmoPipeline() {
    auto& ctx = graphics::internal::context;
    gizmo_vertex_shader   = createShader("shaders/gizmo.vert.spv");
    gizmo_fragment_shader = createShader("shaders/gizmo.frag.spv");
    if (!gizmo_vertex_shader || !gizmo_fragment_shader) {
        std::cerr << "Failed to load gizmo shaders\n";
        return false;
    }

    // Push constants: mvp (64) + color (16) = 80 байт
    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(float) * 16 + sizeof(float) * 4;   // 80

    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 0;   // gizmo не использует дескрипторы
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
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;   // и для куба (line), и для конуса (line) — единый топология
    // Хотите куб «сплошным»? Тогда нужно 2 pipeline (TRIANGLE_LIST и LINE_LIST). Для простоты — LINE_LIST для обоих.

    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1; viewport.scissorCount = 1;

    VkDynamicState dynStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2; dynamic.pDynamicStates = dynStates;

    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;   // не LINE — топология уже LINE_LIST
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 2.0f;   // толщина линий — заметнее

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
    if (!createPointLightsBuffer()) { shutdown(); return false; }
    if (!createSpotLightsBuffer())  { shutdown(); return false; }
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
    if (scene_uniform_buffer) vmaDestroyBuffer(ctx.allocator, scene_uniform_buffer, scene_uniform_allocation);
    if (scene_descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, scene_descriptor_set_layout, nullptr);
    if (descriptor_pool) vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr);
    if (model_descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, model_descriptor_set_layout, nullptr);
    if (vertex_shader) vkDestroyShaderModule(ctx.device, vertex_shader, nullptr);
    if (fragment_shader) vkDestroyShaderModule(ctx.device, fragment_shader, nullptr);
    if (uniform_buffer) vmaDestroyBuffer(ctx.allocator, uniform_buffer, uniform_allocation);
    if (vertex_buffer_static) vmaDestroyBuffer(ctx.allocator, vertex_buffer_static, vertex_allocation_static);
    if (vertex_buffer) vmaDestroyBuffer(ctx.allocator, vertex_buffer, vertex_allocation);
    if (point_lights_buffer) vmaDestroyBuffer(ctx.allocator, point_lights_buffer, point_lights_allocation);
    if (spot_lights_buffer) vmaDestroyBuffer(ctx.allocator, spot_lights_buffer, spot_lights_allocation);
    if (gizmo_pipeline) vkDestroyPipeline(ctx.device, gizmo_pipeline, nullptr);
    if (gizmo_pipeline_layout) vkDestroyPipelineLayout(ctx.device, gizmo_pipeline_layout, nullptr);
    if (gizmo_vertex_shader) vkDestroyShaderModule(ctx.device, gizmo_vertex_shader, nullptr);
    if (gizmo_fragment_shader) vkDestroyShaderModule(ctx.device, gizmo_fragment_shader, nullptr);
    if (cube_vertex_buffer) vmaDestroyBuffer(ctx.allocator, cube_vertex_buffer, cube_vertex_allocation);
    if (cone_vertex_buffer) vmaDestroyBuffer(ctx.allocator, cone_vertex_buffer, cone_vertex_allocation);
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
                ImGui::SliderFloat("Intensity##pl", &point_lights[i].color[3], 0.0f, 10.0f);
                ImGui::SliderFloat("Constant##pl",  &point_lights[i].attenuation[0], 0.001f, 2.0f);
                ImGui::SliderFloat("Quadratic##pl", &point_lights[i].attenuation[2], 0.0f, 2.0f);
                bool doRemove = ImGui::Button("Remove##pl");
                ImGui::TreePop();               // ← TreePop ВСЕГДА внутри if(TreeNode)

                if (doRemove) {
                    point_lights.erase(point_lights.begin() + i);
                    ImGui::PopID();             // ← PopID перед break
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
            sl.angles[0] = std::cos(20.0f * DEG2RAD);   // inner 20°
            sl.angles[1] = std::cos(30.0f * DEG2RAD);   // outer 30°
            sl.angles[2] = 0.0f;
            sl.angles[3] = 0.0f;
            spot_lights.push_back(sl);
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Remove last##spot") && !spot_lights.empty()) {
        spot_lights.pop_back();
    }

    // --- Цикл с логикой удаления как у point lights ---
    for (int i = 0; i < (int)spot_lights.size(); ++i) {
        ImGui::PushID(1000 + i);   // 1000 + i чтобы ID не конфликтовали
        if (ImGui::TreeNode((void*)(intptr_t)i, "Spot light #%d", i)) {
            ImGui::SliderFloat3("Position##sl",  spot_lights[i].position, -10.0f, 10.0f);
            ImGui::SliderFloat3("Direction##sl", spot_lights[i].direction, -1.0f, 1.0f);
            
            // нормализация direction после редактирования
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

            // 2. Слайдер для Внешнего угла (задаёт общий размер пятна)
            if (ImGui::SliderFloat("Outer angle (deg)##sl", &outerDeg, 1.0f, 89.0f)) {
                spot_lights[i].angles[1] = std::cos(outerDeg * DEG2RAD);
            }

            // 3. Вычисляем текущий процент мягкости (0% = резкий край, 100% = очень мягкий)
            float softnessPct = 0.0f;
            if (outerDeg > 0.01f) {
                softnessPct = (1.0f - (innerDeg / outerDeg)) * 100.0f;
            }
            // Ограничиваем на случай мелких погрешностей float
            softnessPct = std::clamp(softnessPct, 0.0f, 100.0f);

            // 4. Слайдер для Мягкости (задаёт внутренний угол как процент от внешнего)
            if (ImGui::SliderFloat("Edge Softness (%%)##sl", &softnessPct, 0.0f, 100.0f, "%.0f%%")) {
                // innerDeg = outerDeg * (1 - softness/100)
                innerDeg = outerDeg * (1.0f - softnessPct / 100.0f);
                // Чтобы край не был совсем резким (чтобы smoothstep не сломался),
                // оставляем зазор хотя бы в 0.1 градуса
                if (innerDeg >= outerDeg) {
                    innerDeg = outerDeg - 0.1f;
                }
                spot_lights[i].angles[0] = std::cos(innerDeg * DEG2RAD);
            }

            ImGui::SliderFloat("Constant##sl",  &spot_lights[i].attenuation[0], 0.001f, 2.0f);
            ImGui::SliderFloat("Quadratic##sl", &spot_lights[i].attenuation[2], 0.0f, 2.0f);

            // --- ЛОГИКА УДАЛЕНИЯ КАК У POINT LIGHTS ---
            bool doRemove = ImGui::Button("Remove##sl");
            ImGui::TreePop();               // ← TreePop ВСЕГДА внутри if(TreeNode)

            if (doRemove) {
                spot_lights.erase(spot_lights.begin() + i);
                ImGui::PopID();             // ← PopID перед break
                break;                      // ← break, так как вектор изменился
            }
        }
        ImGui::PopID();                     // ← PopID в обычном проходе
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

    // --- Point lights: обновить scene.pointLightCountPacked ---
    scene.pointLightCountPacked[0] = static_cast<int>(point_lights.size());
    scene.pointLightCountPacked[1] = 0;
    scene.pointLightCountPacked[2] = 0;
    scene.pointLightCountPacked[3] = 0;

    scene.spotLightCountPacked[0] = static_cast<int>(spot_lights.size());
    scene.spotLightCountPacked[1] = 0;
    scene.spotLightCountPacked[2] = 0;
    scene.spotLightCountPacked[3] = 0;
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
        pointLightsReady = true;   // 0 источников — писать нечего, это ок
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
    if (sceneReady && modelReady && pointLightsReady && spotLightsReady) {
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
    if (show_light_gizmos) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gizmo_pipeline);

        VkDeviceSize offset = 0;
        struct PushData { float mvp[16]; float color[4]; } push{};

        // --- Point light gizmos (cube) ---
        vkCmdBindVertexBuffers(cmd, 0, 1, &cube_vertex_buffer, &offset);
        for (const auto& pl : point_lights) {
            // model = translate(pl.position)
            Mat4 m = translation(pl.position[0], pl.position[1], pl.position[2]);
            Mat4 mvp = multiply(proj, multiply(view, m));
            std::copy(mvp.begin(), mvp.end(), push.mvp);
            push.color[0] = pl.color[0];
            push.color[1] = pl.color[1];
            push.color[2] = pl.color[2];
            push.color[3] = 1.0f;
            vkCmdPushConstants(cmd, gizmo_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                            0, sizeof(push), &push);
            vkCmdDraw(cmd, cube_vertex_count, 1, 0, 0);
        }

        // --- Spot light gizmos (cone) ---
        vkCmdBindVertexBuffers(cmd, 0, 1, &cone_vertex_buffer, &offset);
        for (const auto& sl : spot_lights) {
            // построим model: translate(spot.position) * rotate(-Y → direction) * scale(radius, length, radius)
            // 1) длина конуса: от 1 до 2 единиц, чтобы был заметен
            const float length = 2.0f;
            // 2) outerCos → угол → radius = tan(outerAngle) * length
            float outerAngle = std::acos(std::clamp(sl.angles[1], -1.0f, 1.0f));
            float radius = std::tan(outerAngle) * length;
            if (radius > 5.0f) radius = 5.0f;   // ограничим, чтобы не «разъехалось»
            if (radius < 0.05f) radius = 0.05f;

            // 3) поворот: локальная -Y → direction spot light
            float dirX = sl.direction[0], dirY = sl.direction[1], dirZ = sl.direction[2];
            float dLen = std::sqrt(dirX*dirX + dirY*dirY + dirZ*dirZ);
            if (dLen < 1e-6f) { dirY = -1.0f; dLen = 1.0f; }
            dirX /= dLen; dirY /= dLen; dirZ /= dLen;

            // Строим ортонормальный базис: forward = direction, up = любой перпендикуляр
            // Локальная -Y должна стать direction, значит forward = -direction
            float fx = -dirX, fy = -dirY, fz = -dirZ;
            // right = forward × worldUp
            float ux = 0.0f, uy = 1.0f, uz = 0.0f;
            float rx = fy*uz - fz*uy;
            float ry = fz*ux - fx*uz;
            float rz = fx*uy - fy*ux;
            float rlen = std::sqrt(rx*rx + ry*ry + rz*rz);
            if (rlen < 1e-6f) { rx = 1.0f; ry = 0.0f; rz = 0.0f; rlen = 1.0f; }
            rx /= rlen; ry /= rlen; rz /= rlen;
            // up = right × forward
            float upx = ry*fz - rz*fy;
            float upy = rz*fx - rx*fz;
            float upz = rx*fy - ry*fx;

            // Матрица поворота (right, up, forward) — но forward = -Y_local, а нам нужно, чтобы
            // локальная -Y (0,-1,0) стала direction. Значит direction = forward_rotated.
            // Если forward_local = (0,0,-1), то после поворота forward = (fx,fy,fz).
            // У нас локальная ось конуса = -Y (0,-1,0). Значит поворот должен отобразить (0,-1,0) → (dirX,dirY,dirZ).
            // Проще: строим матрицу, где 2-й столбец = -direction (т.к. -Y_local ↦ direction).
            // Но для полноты сделаем через базис: up = -direction, forward = что-то перпендикулярное.
            // Для простоты используем уже посчитанные right и пересчитываем up:
            // direction_new = -Y_local. right_new = right_old. up_new = direction × right.
            float up2x = dirY*rz - dirZ*ry;
            float up2y = dirZ*rx - dirX*rz;
            float up2z = dirX*ry - dirY*rx;

            // mvp = proj * view * translate(pos) * [right, -direction, up2] * scale
            // Внимание: столбцы матрицы поворота — это образы базисных векторов.
            // Локальная X → right, локальная Y → -direction (т.к. конус в -Y_local), локальная Z → up2
            Mat4 rot = identity();
            rot[0] = rx * radius;    rot[4] = -dirX * length;  rot[8]  = up2x * radius;
            rot[1] = ry * radius;    rot[5] = -dirY * length;  rot[9]  = up2y * radius;
            rot[2] = rz * radius;    rot[6] = -dirZ * length;  rot[10] = up2z * radius;

            Mat4 m = multiply(translation(sl.position[0], sl.position[1], sl.position[2]), rot);
            Mat4 mvp = multiply(proj, multiply(view, m));
            std::copy(mvp.begin(), mvp.end(), push.mvp);
            // Цвет конуса — белый (по требованию: «белыми линиями конус»)
            push.color[0] = 1.0f; push.color[1] = 1.0f; push.color[2] = 1.0f; push.color[3] = 1.0f;
            vkCmdPushConstants(cmd, gizmo_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                            0, sizeof(push), &push);
            vkCmdDraw(cmd, cone_vertex_count, 1, 0, 0);
        }
    }
    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

} // namespace application
