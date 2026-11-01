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
    vec4 dirLightDir;
    vec4 dirLightColor;
    ivec4 pointLightCountPacked;
    ivec4 spotLightCountPacked;   // NEW
} scene;

struct PointLight {
    vec4 position;     // xyz + w unused
    vec4 color;        // rgb + intensity в .w
    vec4 attenuation;  // constant, linear, quadratic, w unused
};
layout(set = 0, binding = 1) readonly buffer PointLights {
    PointLight lights[];
} pointLights;

struct SpotLight {
    vec4 position;
    vec4 direction;    // xyz = куда светит (нормализовано)
    vec4 color;        // rgb + intensity
    vec4 attenuation;  // c, l, q
    vec4 angles;       // innerCos, outerCos
};
layout(set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight lights[];
} spotLights;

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

    int pointCount = scene.pointLightCountPacked.x;
    for (int i = 0; i < pointCount; ++i) {
        vec3 lightPos  = pointLights.lights[i].position.xyz;
        vec3 lightCol  = pointLights.lights[i].color.rgb;
        float lightInt = pointLights.lights[i].color.w;
        float c = pointLights.lights[i].attenuation.x;
        float l = pointLights.lights[i].attenuation.y;
        float q = pointLights.lights[i].attenuation.z;

        vec3 toLight = lightPos - vWorldPos;
        float dist   = length(toLight);
        vec3 L       = toLight / max(dist, 1e-4);

        // Затухание по закону обратных квадратов (плюс c/l для настройки)
        float atten = 1.0 / max(c + l * dist + q * dist * dist, 1e-4);

        vec3 radiance = lightCol * lightInt * atten;
        color += blinnPhong(N, V, L, radiance,
                            obj.albedo.rgb * vColor,
                            obj.specColor.rgb,
                            obj.specColor.a);
    }
    int spotCount = scene.spotLightCountPacked.x;
    for (int i = 0; i < spotCount; ++i) {
        vec3 spotPos  = spotLights.lights[i].position.xyz;
        vec3 spotDir  = normalize(spotLights.lights[i].direction.xyz);
        vec3 spotCol  = spotLights.lights[i].color.rgb;
        float spotInt = spotLights.lights[i].color.w;
        float c = spotLights.lights[i].attenuation.x;
        float l = spotLights.lights[i].attenuation.y;
        float q = spotLights.lights[i].attenuation.z;
        float innerCos = spotLights.lights[i].angles.x;
        float outerCos = spotLights.lights[i].angles.y;

        vec3 toLight = spotPos - vWorldPos;
        float dist   = length(toLight);
        vec3 L       = toLight / max(dist, 1e-4);

        // cos угла между направлением прожектора и направлением НА фрагмент:
        // spotDir — куда светит, -L — от фрагмента к источнику (или L — от фрагмента к источнику).
        // Нам нужен угол между направлением света и вектором ОТ источника К фрагменту.
        // Вектор от источника к фрагменту = -L (в нормализованном виде).
        float cosTheta = dot(spotDir, -L);

        // Мягкий край: smoothstep(outer, inner, cosTheta)
        // При cosTheta >= innerCos → 1 (полная яркость)
        // При innerCos > cosTheta > outerCos → плавный спад
        // При cosTheta <= outerCos → 0
        float spotFactor = smoothstep(outerCos, innerCos, cosTheta);

        if (spotFactor <= 0.0) continue;

        // Затухание 1/d²
        float atten = 1.0 / max(c + l * dist + q * dist * dist, 1e-4);

        vec3 radiance = spotCol * spotInt * atten * spotFactor;
        color += blinnPhong(N, V, L, radiance,
                            obj.albedo.rgb * vColor,
                            obj.specColor.rgb,
                            obj.specColor.a);
    }
    outColor = vec4(color, obj.albedo.a);
}