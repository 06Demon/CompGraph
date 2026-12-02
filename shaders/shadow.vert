#version 450

layout(location = 0) in vec3 inPosition;

layout(push_constant) uniform PushConstants {
    float time;
    int useNonTrivial;
    int shadowMapIndex;
} pc;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    vec4 cameraPos;
    vec4 ambient;
    vec4 dirDirection;
    vec4 dirColor;
    uint pointLightCount;
    uint spotLightCount;
    int shadowSpotIndex;
    uint directionalShadows;
    mat4 shadowViewProj[2];
} scene;

layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec4 albedo;
    vec4 specular;
} model;

void main() {
    vec4 worldPos = model.model * vec4(inPosition, 1.0);
    gl_Position = scene.shadowViewProj[pc.shadowMapIndex] * worldPos;
}
