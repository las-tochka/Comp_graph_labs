#version 450

layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0) uniform ObjectData {
    mat4 model;
} objectData;

layout(push_constant) uniform ShadowPushConstants {
    mat4 lightViewProj;
} shadow;

void main() {
    gl_Position = shadow.lightViewProj * objectData.model * vec4(inPosition, 1.0);
}
