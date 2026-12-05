#version 450
layout(location = 0) in vec3 vColor;
layout(location = 1) in vec3 vWorldPos;
layout(location = 2) in vec3 vWorldNormal;
layout(location = 4) in vec4 vLightClipPos;
layout(location = 5) in vec4 vSpotLightClipPos;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SceneData {
    mat4 view;
    mat4 proj;
    vec4 cameraPos;
    vec4 ambient;
    vec4 dirLightDir;
    vec4 dirLightColor;
    ivec4 pointLightCountPacked;
    ivec4 spotLightCountPacked;
    mat4 lightViewProj;
    vec4 shadowParams;
    mat4 spotLightViewProj;
    vec4 spotShadowParams;
} scene;

struct PointLight {
    vec4 position;
    vec4 color;
    vec4 attenuation;
};
layout(set = 0, binding = 1) readonly buffer PointLights {
    PointLight lights[];
} pointLights;

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    vec4 attenuation;
    vec4 angles;
};
layout(set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight lights[];
} spotLights;

layout(set = 1, binding = 0) uniform ObjectData {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specColor;
} obj;

layout(set = 2, binding = 0) uniform sampler2D albedoTex;
layout(set = 2, binding = 1) uniform sampler2D specularTex;
layout(set = 2, binding = 2) uniform sampler2D emissiveTex;
layout(set = 3, binding = 0) uniform sampler2DShadow shadowMap;
layout(set = 3, binding = 1) uniform sampler2DShadow spotShadowMap;
layout(set = 3, binding = 2) uniform sampler2D shadowMapRaw;
layout(set = 3, binding = 3) uniform sampler2D spotShadowMapRaw;
layout(location = 3) in vec2 vTexCoord;

layout(push_constant) uniform PushConstants {
    int   useTricky;
    float time;
    int   uvDebugMode;
    float pad0;
} pc;

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 lightColor,
                vec3 albedo, vec3 specColor, float shininess,
                float specMask)
{
    float NdotL = max(dot(N, L), 0.0);
    vec3 diffuse = albedo * NdotL;
    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float specFactor = (NdotL > 0.0) ? pow(NdotH, shininess) : 0.0;
    vec3 specular = specColor * specFactor * specMask;   // ← маска
    return (diffuse + specular) * lightColor;
}
float shadowVisibility(vec4 lightClipPos) {
    if (lightClipPos.w <= 0.0) return 1.0;

    vec3 lightNdc = lightClipPos.xyz / lightClipPos.w;
    if (any(lessThan(lightNdc, vec3(-1.0, -1.0, 0.0))) ||
        any(greaterThan(lightNdc, vec3(1.0, 1.0, 1.0)))) {
        return 1.0;
    }

    vec2 shadowUV = lightNdc.xy * 0.5 + 0.5;
    float refZ = lightNdc.z - scene.shadowParams.x;

    float shadow = texture(shadowMap, vec3(shadowUV, refZ));
    if (shadow >= 0.999) return 1.0;

    float occluderZ = texture(shadowMapRaw, shadowUV).r;

    // Фрагмент дальше окклюдера → refZ > occluderZ → dist > 0
    float dist = max(refZ - occluderZ, 0.0);

    float radius = scene.shadowParams.y;
    float fade = (radius > 0.0) ? clamp(dist / radius, 0.0, 1.0) : 0.0;
    return mix(shadow, 1.0, fade);
}

float spotShadowVisibility(vec4 lightClipPos) {
    if (lightClipPos.w <= 0.0) return 1.0;

    vec3 lightNdc = lightClipPos.xyz / lightClipPos.w;
    if (any(lessThan(lightNdc, vec3(-1.0, -1.0, 0.0))) ||
        any(greaterThan(lightNdc, vec3(1.0, 1.0, 1.0)))) {
        return 1.0;
    }

    vec2 shadowUV = lightNdc.xy * 0.5 + 0.5;
    float refZ = lightNdc.z - scene.spotShadowParams.x;

    float shadow = texture(spotShadowMap, vec3(shadowUV, refZ));
    if (shadow >= 0.999) return 1.0;

    float occluderZ = texture(spotShadowMapRaw, shadowUV).r;
    float dist = max(occluderZ - refZ, 0.0);

    float radius = scene.spotShadowParams.y;
    float fade = (radius > 0.0) ? clamp(dist / radius, 0.0, 1.0) : 0.0;
    return mix(shadow, 1.0, fade);
}

vec3 sampleAlbedo(vec2 uv) {
    if (pc.useTricky == 0) {
        return texture(albedoTex, uv).rgb;
    }
    vec2 uv1 = uv + 0.05 * vec2(sin(pc.time + uv.y * 6.2831),
                                cos(pc.time + uv.x * 6.2831));
    vec2 uv2 = uv * 2.0 - vec2(pc.time * 0.1, pc.time * 0.13);

    vec3 c1 = texture(albedoTex, uv1).rgb;
    vec3 c2 = texture(albedoTex, uv2).rgb;

    float modFactor = 0.5 + 0.5 * sin(pc.time * 2.0 + uv.x * 10.0);
    return mix(c1, c2, 0.5) * modFactor;
}

void main() {
    vec3 N = normalize(vWorldNormal);
    vec3 V = normalize(scene.cameraPos.xyz - vWorldPos);

    vec3 texColor = sampleAlbedo(vTexCoord);
    float specMask = texture(specularTex, vTexCoord).r;    // 0..1
    vec3 emissive  = texture(emissiveTex,  vTexCoord).rgb; // 0..1

    vec3 color = scene.ambient.rgb * texColor;

    vec3 L = normalize(-scene.dirLightDir.xyz);
    vec3 lightColor = scene.dirLightColor.rgb * scene.dirLightColor.a;
    float visibility = shadowVisibility(vLightClipPos);
    color += visibility * blinnPhong(N, V, L, lightColor, texColor,
                                     obj.specColor.rgb, obj.specColor.a, specMask);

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

        float atten = 1.0 / max(c + l * dist + q * dist * dist, 1e-4);

        vec3 radiance = lightCol * lightInt * atten;
        color += blinnPhong(N, V, L, radiance,
                            texColor,
                            obj.specColor.rgb,
                            obj.specColor.a,
                            specMask);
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

        float cosTheta = dot(spotDir, -L);

        float spotFactor = smoothstep(outerCos, innerCos, cosTheta);

        if (spotFactor <= 0.0) continue;

        float atten = 1.0 / max(c + l * dist + q * dist * dist, 1e-4);

        vec3 radiance = spotCol * spotInt * atten * spotFactor;
        float visibility = (i == 0) ? spotShadowVisibility(vSpotLightClipPos) : 1.0;
        color += visibility * blinnPhong(N, V, L, radiance,
                                         texColor,
                                         obj.specColor.rgb,
                                         obj.specColor.a,
                                         specMask);
    }
    color += emissive;
    if (pc.uvDebugMode == 1) {
        vec2 grid = floor(vTexCoord * 10.0);
        float checker = mod(grid.x + grid.y, 2.0);
        outColor = vec4(vec3(checker), 1.0);
        return;
    }
    outColor = vec4(color, obj.albedo.a);
}