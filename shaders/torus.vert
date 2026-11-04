#version 450
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec3 inNormal;
layout(location = 3) in vec2 inTexCoord;

layout(location = 0) out vec3 vColor;
layout(location = 1) out vec3 vWorldPos;
layout(location = 2) out vec3 vWorldNormal;
layout(location = 3) out vec2 vTexCoord;

layout(set = 0, binding = 0) uniform SceneData {
    mat4 view;
    mat4 proj;
    vec4 cameraPos;
    vec4 ambient;
    vec4 dirLightDir;
    vec4 dirLightColor;
} scene;

layout(set = 1, binding = 0) uniform ObjectData {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specColor;
} obj;

void main() {
    vec4 worldPos = obj.model * vec4(inPosition, 1.0);
    gl_Position   = scene.proj * scene.view * worldPos;

    vWorldPos    = worldPos.xyz;
    vWorldNormal = mat3(obj.normalMatrix) * inNormal;
    vColor       = inColor;
    vTexCoord    = inTexCoord;
}