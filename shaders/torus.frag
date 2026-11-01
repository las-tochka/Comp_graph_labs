#version 450
layout(location = 0) in vec3 vColor;
layout(location = 1) in vec3 vWorldPos;
layout(location = 2) in vec3 vWorldNormal;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SceneData {
    mat4 view;
    mat4 proj;
    vec4 cameraPos;
    vec4 ambient;
    vec4 dirLightDir;     // xyz = направление, куда светит; w = unused
    vec4 dirLightColor;   // rgb + intensity в .w
} scene;

layout(set = 1, binding = 0) uniform ObjectData {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specColor;       // rgb + shininess в .w
} obj;

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 lightColor,
                vec3 albedo, vec3 specColor, float shininess)
{
    float NdotL = max(dot(N, L), 0.0);
    vec3 diffuse = albedo * NdotL;
    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float specFactor = (NdotL > 0.0) ? pow(NdotH, shininess) : 0.0;
    vec3 specular = specColor * specFactor;
    return (diffuse + specular) * lightColor;
}

void main() {
    vec3 N = normalize(vWorldNormal);
    vec3 V = normalize(scene.cameraPos.xyz - vWorldPos);

    // Ambient
    vec3 color = scene.ambient.rgb * obj.albedo.rgb * vColor;

    // Directional: dirLightDir = "куда светит", поэтому L = -dir
    vec3 L = normalize(-scene.dirLightDir.xyz);
    vec3 lightColor = scene.dirLightColor.rgb * scene.dirLightColor.a;
    color += blinnPhong(N, V, L, lightColor,
                        obj.albedo.rgb * vColor,
                        obj.specColor.rgb,
                        obj.specColor.a);

    outColor = vec4(color, obj.albedo.a);
}