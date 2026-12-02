#include "application.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>

#include <imgui.h>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace application {

namespace {

constexpr float PI = 3.14159265f;
constexpr uint32_t MAX_POINT_LIGHTS = 16;
constexpr uint32_t MAX_SPOT_LIGHTS  = 16;

constexpr uint32_t MODEL_COUNT  = 3;
constexpr uint32_t MAX_TEXTURES = 16;
constexpr uint32_t FLOOR_MODEL = MODEL_COUNT;
constexpr uint32_t SCENE_MODEL_COUNT = MODEL_COUNT + 1;
constexpr uint32_t FLOOR_INDEX_COUNT = 6;
constexpr uint32_t SHADOW_MAP_COUNT = 2;
constexpr VkExtent2D SHADOW_EXTENT{2048, 2048};

struct PushConstants {
    float time;
    int useNonTrivial;
    int shadowMapIndex;
};

struct Mat4 { float m[16]; };

Mat4 identity() {
    Mat4 r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
}

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k)
                s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    return r;
}

Mat4 perspective(float fovyRad, float aspect, float zn, float zf) {
    Mat4 r{};
    const float t = 1.0f / std::tan(fovyRad * 0.5f);
    r.m[0]  = t / aspect;
    r.m[5]  = -t;
    r.m[10] = zf / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = zn * zf / (zn - zf);
    return r;
}

Mat4 ortho(float l, float r_, float b, float t, float n, float f) {
    Mat4 m = identity();
    m.m[0]  =  2.0f / (r_ - l);
    m.m[5]  = -2.0f / (t - b);
    m.m[10] =  1.0f / (n - f);
    m.m[12] = -(r_ + l) / (r_ - l);
    m.m[13] =  (t + b) / (t - b);
    m.m[14] =  n / (n - f);
    return m;
}

Mat4 lookAt(const float eye[3], const float center[3], const float up[3]) {
    float f[3] = { center[0]-eye[0], center[1]-eye[1], center[2]-eye[2] };
    auto norm = [](float v[3]) {
        const float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        if (l > 1e-6f) { v[0]/=l; v[1]/=l; v[2]/=l; }
    };
    norm(f);
    float s[3] = { f[1]*up[2] - f[2]*up[1], f[2]*up[0] - f[0]*up[2], f[0]*up[1] - f[1]*up[0] };
    norm(s);
    float u[3] = { s[1]*f[2] - s[2]*f[1], s[2]*f[0] - s[0]*f[2], s[0]*f[1] - s[1]*f[0] };

    Mat4 r = identity();
    r.m[0]=s[0]; r.m[4]=s[1]; r.m[8]=s[2];    r.m[12]=-(s[0]*eye[0]+s[1]*eye[1]+s[2]*eye[2]);
    r.m[1]=u[0]; r.m[5]=u[1]; r.m[9]=u[2];    r.m[13]=-(u[0]*eye[0]+u[1]*eye[1]+u[2]*eye[2]);
    r.m[2]=-f[0];r.m[6]=-f[1];r.m[10]=-f[2];  r.m[14]= (f[0]*eye[0]+f[1]*eye[1]+f[2]*eye[2]);
    return r;
}

Mat4 lightView(const float position[3], const float direction[3]) {
    const float target[3] = {
        position[0] + direction[0],
        position[1] + direction[1],
        position[2] + direction[2],
    };
    const float upY[3] = { 0.0f, 1.0f, 0.0f };
    const float upZ[3] = { 0.0f, 0.0f, 1.0f };
    return lookAt(position, target, std::abs(direction[1]) > 0.99f ? upZ : upY);
}

Mat4 translate(float x, float y, float z) {
    Mat4 r = identity();
    r.m[12]=x; r.m[13]=y; r.m[14]=z;
    return r;
}

Mat4 scaleM(float x, float y, float z) {
    Mat4 r = identity();
    r.m[0]=x; r.m[5]=y; r.m[10]=z;
    return r;
}

Mat4 rotateEuler(float rx, float ry, float rz) {
    const float cx=std::cos(rx), sx=std::sin(rx);
    const float cy=std::cos(ry), sy=std::sin(ry);
    const float cz=std::cos(rz), sz=std::sin(rz);
    Mat4 r = identity();
    r.m[0]  =  cy*cz;
    r.m[1]  =  cx*sz + sx*sy*cz;
    r.m[2]  =  sx*sz - cx*sy*cz;
    r.m[4]  = -cy*sz;
    r.m[5]  =  cx*cz - sx*sy*sz;
    r.m[6]  =  sx*cz + cx*sy*sz;
    r.m[8]  =  sy;
    r.m[9]  = -sx*cy;
    r.m[10] =  cx*cy;
    return r;
}

struct Vertex {
    float pos[3];
    float normal[3];
    float texCoord[2];
};

constexpr float PHI = 1.6180339887498949f;

const float icoVerts[12][3] = {
    {-1.0f,  PHI, 0.0f}, { 1.0f,  PHI, 0.0f},
    {-1.0f, -PHI, 0.0f}, { 1.0f, -PHI, 0.0f},
    { 0.0f, -1.0f,  PHI}, { 0.0f,  1.0f,  PHI},
    { 0.0f, -1.0f, -PHI}, { 0.0f,  1.0f, -PHI},
    { PHI, 0.0f, -1.0f}, { PHI, 0.0f,  1.0f},
    {-PHI, 0.0f, -1.0f}, {-PHI, 0.0f,  1.0f},
};

const int icoFaces[20][3] = {
    { 0, 11,  5}, { 0,  5,  1}, { 0,  1,  7}, { 0,  7, 10}, { 0, 10, 11},
    { 1,  5,  9}, { 5, 11,  4}, {11, 10,  2}, {10,  7,  6}, { 7,  1,  8},
    { 3,  9,  4}, { 3,  4,  2}, { 3,  2,  6}, { 3,  6,  8}, { 3,  8,  9},
    { 4,  9,  5}, { 2,  4, 11}, { 6,  2, 10}, { 8,  6,  7}, { 9,  8,  1},
};

std::vector<Vertex> buildIcosahedronVertices() {
    std::vector<Vertex> out;
    out.reserve(60);
    constexpr float s = 0.5f;

    for (int f = 0; f < 20; ++f) {
        const int i0 = icoFaces[f][0];
        const int i1 = icoFaces[f][1];
        const int i2 = icoFaces[f][2];

        float v0[3] = { icoVerts[i0][0]*s, icoVerts[i0][1]*s, icoVerts[i0][2]*s };
        float v1[3] = { icoVerts[i1][0]*s, icoVerts[i1][1]*s, icoVerts[i1][2]*s };
        float v2[3] = { icoVerts[i2][0]*s, icoVerts[i2][1]*s, icoVerts[i2][2]*s };

        float e1[3] = { v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2] };
        float e2[3] = { v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2] };

        float n[3] = {
            e1[1]*e2[2] - e1[2]*e2[1],
            e1[2]*e2[0] - e1[0]*e2[2],
            e1[0]*e2[1] - e1[1]*e2[0],
        };
        float len = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
        if (len > 1e-6f) {
            n[0] /= len; n[1] /= len; n[2] /= len;
        }

        for (int k = 0; k < 3; ++k) {
            const int vi = icoFaces[f][k];
            Vertex v{};
            v.pos[0] = icoVerts[vi][0] * s;
            v.pos[1] = icoVerts[vi][1] * s;
            v.pos[2] = icoVerts[vi][2] * s;

            v.normal[0] = n[0];
            v.normal[1] = n[1];
            v.normal[2] = n[2];

            const float plen = std::sqrt(
                v.pos[0]*v.pos[0] + v.pos[1]*v.pos[1] + v.pos[2]*v.pos[2]);
            float nx = 0.0f, ny = 0.0f, nz = 0.0f;
            if (plen > 1e-6f) {
                nx = v.pos[0] / plen;
                ny = v.pos[1] / plen;
                nz = v.pos[2] / plen;
            }
            ny = std::clamp(ny, -1.0f, 1.0f);

            v.texCoord[0] = 0.5f + std::atan2(nz, nx) / (2.0f * PI);
            v.texCoord[1] = 0.5f - std::asin(ny) / PI;

            out.push_back(v);
        }
    }
    return out;
}

struct PointLightGPU {
    float position[4];
    float color[4];
};

struct SpotLightGPU {
    float position[4];
    float direction[4];
    float color[4];
    float params[4];
};

struct SceneUBO {
    float viewProj[16];
    float cameraPos[4];
    float ambient[4];
    float dirDirection[4];
    float dirColor[4];
    uint32_t pointLightCount;
    uint32_t spotLightCount;
    int32_t shadowSpotIndex;
    uint32_t directionalShadows;
    Mat4 shadowViewProj[SHADOW_MAP_COUNT];
};

struct ModelUBO {
    float model[16];
    float albedo[4];
    float specular[4];
};

struct PointLightData {
    float position[3] = { 0.0f, 0.0f, 0.0f };
    float color[3]    = { 1.0f, 1.0f, 1.0f };
    float intensity   = 1.0f;
};

struct SpotLightData {
    float position[3] = { 0.0f, 0.0f, 0.0f };
    float direction[3] = { 0.0f, -1.0f, 0.0f };
    float color[3]    = { 1.0f, 1.0f, 1.0f };
    float intensity   = 1.0f;
    float innerAngle  = 20.0f;
    float outerAngle  = 30.0f;
    float range       = 10.0f;
};

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    std::string name;
};

struct ShadowMap {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

VkBuffer vertexBuffer = VK_NULL_HANDLE; VmaAllocation vertexAlloc = VK_NULL_HANDLE;
VkBuffer indexBuffer  = VK_NULL_HANDLE; VmaAllocation indexAlloc  = VK_NULL_HANDLE;
VkBuffer sceneUBO = VK_NULL_HANDLE; VmaAllocation sceneUBOAlloc = VK_NULL_HANDLE;
VkBuffer modelUBO = VK_NULL_HANDLE; VmaAllocation modelUBOAlloc = VK_NULL_HANDLE;
VkBuffer pointLightBuffer = VK_NULL_HANDLE; VmaAllocation pointLightAlloc = VK_NULL_HANDLE;
VkBuffer spotLightBuffer = VK_NULL_HANDLE; VmaAllocation spotLightAlloc = VK_NULL_HANDLE;

VkDescriptorSetLayout sceneSetLayout = VK_NULL_HANDLE;
VkDescriptorSetLayout modelSetLayout = VK_NULL_HANDLE;
VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet sceneSet = VK_NULL_HANDLE;
std::vector<VkDescriptorSet> materialSets;

VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline shadowPipeline = VK_NULL_HANDLE;
VkSampler shadowSampler = VK_NULL_HANDLE;
VkFormat shadowFormat = VK_FORMAT_UNDEFINED;
ShadowMap shadowMaps[SHADOW_MAP_COUNT];
bool shadowMapsReady = false;

VkSampler textureSampler = VK_NULL_HANDLE;
std::vector<Texture> albedoTextures;
std::vector<Texture> specularTextures;
std::vector<Texture> emissiveTextures;

uint32_t icosahedronIndexCount = 0;
uint32_t modelUBOStride = 0;

bool usePerspective = true;
float cameraPos[3] = { 4.0f, 3.8f, 5.8f };
float cameraYaw = -34.6f;
float cameraPitch = -31.0f;
float cameraFov = 60.0f;

float currentTime = 0.0f;
bool useNonTrivialSampling = false;

float objPosition[MODEL_COUNT][3] = {
    { 0.0f, 0.0f, 0.0f },
    { 1.8f, 0.0f, 0.0f },
    { -1.8f, 0.0f, 0.0f },
};
float objRotation[MODEL_COUNT][3] = {};
float objScale[MODEL_COUNT][3] = {
    { 1.0f, 1.0f, 1.0f },
    { 1.0f, 1.0f, 1.0f },
    { 1.0f, 1.0f, 1.0f },
};
int selectedAlbedo[SCENE_MODEL_COUNT] = {};
int selectedSpecular[SCENE_MODEL_COUNT] = {};
int selectedEmissive[SCENE_MODEL_COUNT] = {};

float albedo[3] = { 1.0f, 1.0f, 1.0f };
float specularColor[3] = { 1.0f, 1.0f, 1.0f };
float shininess = 32.0f;

float ambientColor[3] = { 0.35f, 0.35f, 0.35f };
float ambientIntensity = 0.3f;

float dirLightDirection[3] = { -0.85f, -1.0f, 0.65f };
float dirLightColor[3] = { 1.0f, 1.0f, 1.0f };
float dirLightIntensity = 1.0f;

bool directionalShadows = true;
float shadowProjectionWidth = 18.0f;
float shadowDepthBias = 8.0f;
float shadowSlopeBias = 3.25f;
int shadowSpotIndex = 0;

std::vector<PointLightData> pointLights;
std::vector<SpotLightData> spotLights{
    {{ -2.4f, 2.4f, -1.4f }, { 0.45f, -1.0f, 0.3f }, { 0.65f, 0.8f, 1.0f },
     10.0f, 22.0f, 39.0f, 15.0f},
};

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
    if (alignment == 0) return value;
    return (value + alignment - 1) / alignment * alignment;
}

std::vector<char> readFile(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "Problem with open " << path << "\n"; return {}; }
    const size_t n = size_t(f.tellg());
    std::vector<char> buf(n);
    f.seekg(0);
    f.read(buf.data(), n);
    return buf;
}

VkShaderModule createShaderModule(VkDevice dev, const std::vector<char>& code) {
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule m = VK_NULL_HANDLE;
    vkCreateShaderModule(dev, &ci, nullptr, &m);
    return m;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& outBuf, VmaAllocation& outAlloc) {
    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = size;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
              | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    return vmaCreateBuffer(graphics::internal::context.allocator, &ci, &aci,
                           &outBuf, &outAlloc, nullptr) == VK_SUCCESS;
}

void uploadBuffer(VkBuffer, VmaAllocation alloc, const void* data, size_t size) {
    void* mapped = nullptr;
    vmaMapMemory(graphics::internal::context.allocator, alloc, &mapped);
    std::memcpy(mapped, data, size);
    vmaFlushAllocation(graphics::internal::context.allocator, alloc, 0, size);
    vmaUnmapMemory(graphics::internal::context.allocator, alloc);
}

void uploadBufferAt(VkBuffer, VmaAllocation alloc, const void* data,
                    size_t size, size_t offset) {
    void* mapped = nullptr;
    vmaMapMemory(graphics::internal::context.allocator, alloc, &mapped);
    std::memcpy(static_cast<char*>(mapped) + offset, data, size);
    vmaFlushAllocation(graphics::internal::context.allocator, alloc, offset, size);
    vmaUnmapMemory(graphics::internal::context.allocator, alloc);
}

void copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size) {
    auto& ctx = graphics::internal::context;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = ctx.graphics_queue_index;
    vkCreateCommandPool(ctx.device, &pci, nullptr, &pool);

    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    vkAllocateCommandBuffers(ctx.device, &ai, &cb);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);

    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = size;
    vkCmdCopyBuffer(cb, src, dst, 1, &region);

    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = dst;
    barrier.offset = 0;
    barrier.size = VK_WHOLE_SIZE;

    vkCmdPipelineBarrier(
        cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
        0, 0, nullptr, 1, &barrier, 0, nullptr);

    vkEndCommandBuffer(cb);

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.graphics_queue);

    vkDestroyCommandPool(ctx.device, pool, nullptr);
}

bool createDeviceLocalBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                             const void* data, VkBuffer& outBuf,
                             VmaAllocation& outAlloc) {
    auto& ctx = graphics::internal::context;

    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = size;
    ci.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateBuffer(ctx.allocator, &ci, &aci, &outBuf, &outAlloc, nullptr) != VK_SUCCESS)
        return false;

    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAlloc = VK_NULL_HANDLE;
    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, stagingAlloc)) {
        vmaDestroyBuffer(ctx.allocator, outBuf, outAlloc);
        outBuf = VK_NULL_HANDLE;
        outAlloc = VK_NULL_HANDLE;
        return false;
    }

    uploadBuffer(staging, stagingAlloc, data, size_t(size));
    copyBuffer(staging, outBuf, size);
    vmaDestroyBuffer(ctx.allocator, staging, stagingAlloc);

    return true;
}

void transitionImageLayout(VkCommandBuffer cb, VkImage image,
                           VkImageLayout oldLayout, VkImageLayout newLayout) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;

    VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkPipelineStageFlags dstStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
        newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
               newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dstStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    }

    vkCmdPipelineBarrier(
        cb, srcStage, dstStage, 0,
        0, nullptr, 0, nullptr, 1, &barrier);
}

bool createTextureFromPixels(const uint8_t* pixels, int w, int h,
                             const char* name, Texture& out) {
    auto& ctx = graphics::internal::context;
    const VkDeviceSize imageSize = VkDeviceSize(w) * VkDeviceSize(h) * 4u;

    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAlloc = VK_NULL_HANDLE;
    if (!createBuffer(imageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      staging, stagingAlloc)) return false;

    uploadBuffer(staging, stagingAlloc, pixels, size_t(imageSize));

    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R8G8B8A8_SRGB;
    ci.extent = { uint32_t(w), uint32_t(h), 1 };
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateImage(ctx.allocator, &ci, &aci, &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(ctx.allocator, staging, stagingAlloc);
        return false;
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = ctx.graphics_queue_index;
    vkCreateCommandPool(ctx.device, &pci, nullptr, &pool);

    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    vkAllocateCommandBuffers(ctx.device, &ai, &cb);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);

    transitionImageLayout(cb, out.image,
                          VK_IMAGE_LAYOUT_UNDEFINED,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = { 0, 0, 0 };
    region.imageExtent = { uint32_t(w), uint32_t(h), 1 };

    vkCmdCopyBufferToImage(cb, staging, out.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &region);

    transitionImageLayout(cb, out.image,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    vkEndCommandBuffer(cb);

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.graphics_queue);

    vkDestroyCommandPool(ctx.device, pool, nullptr);
    vmaDestroyBuffer(ctx.allocator, staging, stagingAlloc);

    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = out.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R8G8B8A8_SRGB;
    vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.baseMipLevel = 0;
    vci.subresourceRange.levelCount = 1;
    vci.subresourceRange.baseArrayLayer = 0;
    vci.subresourceRange.layerCount = 1;

    if (vkCreateImageView(ctx.device, &vci, nullptr, &out.view) != VK_SUCCESS) {
        vmaDestroyImage(ctx.allocator, out.image, out.allocation);
        out.image = VK_NULL_HANDLE;
        out.allocation = VK_NULL_HANDLE;
        return false;
    }

    out.name = name ? name : "";
    return true;
}

bool createTexture(const char* path, Texture& out) {
    int w = 0, h = 0, channels = 0;
    stbi_uc* pixels = stbi_load(path, &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels) {
        std::cerr << "Failed to load texture: " << path << "\n";
        return false;
    }

    const bool ok = createTextureFromPixels(pixels, w, h, path, out);
    stbi_image_free(pixels);
    return ok;
}

float fade(float t) { return t * t * t * (t * (t * 6 - 15) + 10); }
float lerp(float a, float b, float t) { return a + t * (b - a); }
float grad(int hash, float x, float y) {
    int h = hash & 7;
    float u = h < 4 ? x : y;
    float v = h < 4 ? y : x;
    return ((h & 1) ? -u : u) + ((h & 2) ? -2.0f * v : 2.0f * v);
}
int p[512];
void initPerlin() {
    for (int i = 0; i < 256; ++i) p[i] = i;
    for (int i = 255; i > 0; --i) {
        int j = std::rand() % (i + 1);
        std::swap(p[i], p[j]);
    }
    for (int i = 0; i < 256; ++i) p[256 + i] = p[i];
}
float perlin2D(float x, float y) {
    int X = (int)std::floor(x) & 255;
    int Y = (int)std::floor(y) & 255;
    x -= std::floor(x);
    y -= std::floor(y);
    float u = fade(x);
    float v = fade(y);
    int aa = p[p[X] + Y];
    int ab = p[p[X] + Y + 1];
    int ba = p[p[X + 1] + Y];
    int bb = p[p[X + 1] + Y + 1];
    float res = lerp(
        lerp(grad(aa, x, y), grad(ba, x - 1, y), u),
        lerp(grad(ab, x, y - 1), grad(bb, x - 1, y - 1), u),
        v);
    return res * 0.5f + 0.5f;
}

void createPerlinTexture(int w, int h, const char* name, Texture& out) {
    std::vector<uint8_t> pixels(w * h * 4);
    std::srand(1337);
    initPerlin();

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float nx = (float)x / w * 8.0f;
            float ny = (float)y / h * 8.0f;
            float n = 0.0f;
            float amp = 0.5f;
            float freq = 1.0f;
            for (int o = 0; o < 4; ++o) {
                n += perlin2D(nx * freq, ny * freq) * amp;
                amp *= 0.5f;
                freq *= 2.0f;
            }
            n = n > 0.6f ? (n - 0.6f) / 0.4f : 0.0f;
            
            int idx = (y * w + x) * 4;
            pixels[idx + 0] = (uint8_t)(n * 255);
            pixels[idx + 1] = (uint8_t)(n * 120);
            pixels[idx + 2] = (uint8_t)(n * 255);
            pixels[idx + 3] = 255;
        }
    }
    createTextureFromPixels(pixels.data(), w, h, name, out);
}

bool createShadowMaps() {
    const auto& ctx = graphics::internal::context;
    constexpr VkFormat formats[] = { VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM };
    constexpr VkFormatFeatureFlags2 requiredFeatures =
        VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;

    for (VkFormat format : formats) {
        VkFormatProperties3 features{};
        features.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
        VkFormatProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
        properties.pNext = &features;
        vkGetPhysicalDeviceFormatProperties2(ctx.physical_device, format, &properties);
        if ((features.optimalTilingFeatures & requiredFeatures) == requiredFeatures) {
            shadowFormat = format;
            break;
        }
    }
    if (shadowFormat == VK_FORMAT_UNDEFINED) {
        std::cerr << "No depth format supports shadow map sampling\n";
        return false;
    }

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = shadowFormat;
    imageInfo.extent = { SHADOW_EXTENT.width, SHADOW_EXTENT.height, 1 };
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = shadowFormat;
    viewInfo.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };

    for (ShadowMap& map : shadowMaps) {
        if (vmaCreateImage(ctx.allocator, &imageInfo, &allocationInfo,
                           &map.image, &map.allocation, nullptr) != VK_SUCCESS)
            return false;

        viewInfo.image = map.image;
        if (vkCreateImageView(ctx.device, &viewInfo, nullptr, &map.view) != VK_SUCCESS)
            return false;
    }

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_NEAREST;
    samplerInfo.minFilter = VK_FILTER_NEAREST;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.compareEnable = VK_TRUE;
    samplerInfo.compareOp = VK_COMPARE_OP_LESS;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    return vkCreateSampler(ctx.device, &samplerInfo, nullptr, &shadowSampler) == VK_SUCCESS;
}

void setViewport(VkCommandBuffer cb, VkExtent2D extent) {
    const VkViewport viewport{ 0.0f, 0.0f, float(extent.width), float(extent.height), 0.0f, 1.0f };
    const VkRect2D scissor{ { 0, 0 }, extent };
    vkCmdSetViewport(cb, 0, 1, &viewport);
    vkCmdSetScissor(cb, 0, 1, &scissor);
}

void drawScene(VkCommandBuffer cb, PushConstants constants) {
    constexpr VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    vkCmdPushConstants(cb, pipelineLayout, stages, 0, sizeof(constants), &constants);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                            0, 1, &sceneSet, 0, nullptr);

    for (uint32_t model = 0; model < SCENE_MODEL_COUNT; ++model) {
        const bool floor = model == FLOOR_MODEL;
        if (floor && constants.useNonTrivial) {
            constants.useNonTrivial = 0;
            vkCmdPushConstants(cb, pipelineLayout, stages, 0, sizeof(constants), &constants);
        }

        const uint32_t dynamicOffset = model * modelUBOStride;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                1, 1, &materialSets[model], 1, &dynamicOffset);
        const uint32_t count = floor ? FLOOR_INDEX_COUNT : icosahedronIndexCount;
        const uint32_t first = floor ? icosahedronIndexCount : 0;
        vkCmdDrawIndexed(cb, count, 1, first, 0, 0);
    }
}

void renderShadowMaps(VkCommandBuffer cb) {
    constexpr VkPipelineStageFlags depthStages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    constexpr VkImageLayout writeLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    constexpr VkImageLayout readLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkImageMemoryBarrier barriers[SHADOW_MAP_COUNT]{};
    for (uint32_t i = 0; i < SHADOW_MAP_COUNT; ++i) {
        auto& barrier = barriers[i];
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = shadowMapsReady ? VK_ACCESS_SHADER_READ_BIT : 0;
        barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barrier.oldLayout = shadowMapsReady ? readLayout : VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = writeLayout;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = shadowMaps[i].image;
        barrier.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    }
    vkCmdPipelineBarrier(cb, shadowMapsReady ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                                             : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         depthStages, 0, 0, nullptr, 0, nullptr, SHADOW_MAP_COUNT, barriers);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
    setViewport(cb, SHADOW_EXTENT);
    vkCmdSetDepthBias(cb, shadowDepthBias, 0.0f, shadowSlopeBias);

    VkRenderingAttachmentInfo depthAttachment{};
    depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depthAttachment.imageLayout = writeLayout;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depthAttachment.clearValue.depthStencil = { 1.0f, 0 };

    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea = { { 0, 0 }, SHADOW_EXTENT };
    rendering.layerCount = 1;
    rendering.pDepthAttachment = &depthAttachment;

    for (uint32_t i = 0; i < SHADOW_MAP_COUNT; ++i) {
        depthAttachment.imageView = shadowMaps[i].view;
        vkCmdBeginRendering(cb, &rendering);
        if (i == 0 || shadowSpotIndex >= 0)
            drawScene(cb, { 0.0f, 0, int(i) });
        vkCmdEndRendering(cb);
    }

    for (auto& barrier : barriers) {
        barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = writeLayout;
        barrier.newLayout = readLayout;
    }
    vkCmdPipelineBarrier(cb, depthStages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, SHADOW_MAP_COUNT, barriers);
    shadowMapsReady = true;
}

} // namespace

bool initialize() {
    auto& ctx = graphics::internal::context;
    VkDevice dev = ctx.device;

    stbi_set_flip_vertically_on_load(false);

    std::vector<Vertex> vertices = buildIcosahedronVertices();
    std::vector<uint32_t> indices(vertices.size());
    for (uint32_t i = 0; i < uint32_t(indices.size()); ++i)
        indices[i] = i;
    icosahedronIndexCount = uint32_t(indices.size());

    constexpr float floorHalfSize = 6.0f;
    constexpr float floorY = -1.05f;
    constexpr float floorTiles = 3.0f;
    const uint32_t floorVertex = uint32_t(vertices.size());
    vertices.insert(vertices.end(), {
        {{ -floorHalfSize, floorY, -floorHalfSize }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f }},
        {{ -floorHalfSize, floorY,  floorHalfSize }, { 0.0f, 1.0f, 0.0f }, { 0.0f, floorTiles }},
        {{  floorHalfSize, floorY,  floorHalfSize }, { 0.0f, 1.0f, 0.0f }, { floorTiles, floorTiles }},
        {{  floorHalfSize, floorY, -floorHalfSize }, { 0.0f, 1.0f, 0.0f }, { floorTiles, 0.0f }},
    });
    indices.insert(indices.end(), {
        floorVertex, floorVertex + 1, floorVertex + 2,
        floorVertex, floorVertex + 2, floorVertex + 3,
    });

    if (!createDeviceLocalBuffer(
            vertices.size() * sizeof(Vertex),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            vertices.data(),
            vertexBuffer, vertexAlloc)) return false;

    if (!createDeviceLocalBuffer(
            indices.size() * sizeof(uint32_t),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            indices.data(),
            indexBuffer, indexAlloc)) return false;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &props);
    const VkDeviceSize minUboAlign = props.limits.minUniformBufferOffsetAlignment;
    modelUBOStride = uint32_t(alignUp(sizeof(ModelUBO), minUboAlign));

    if (!createBuffer(SCENE_MODEL_COUNT * modelUBOStride,
                      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      modelUBO, modelUBOAlloc)) return false;

    if (!createBuffer(sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      sceneUBO, sceneUBOAlloc)) return false;

    if (!createBuffer(MAX_POINT_LIGHTS * sizeof(PointLightGPU),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      pointLightBuffer, pointLightAlloc)) return false;

    if (!createBuffer(MAX_SPOT_LIGHTS * sizeof(SpotLightGPU),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      spotLightBuffer, spotLightAlloc)) return false;
    if (!createShadowMaps()) return false;

    {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.minLod = 0.0f;
        sci.maxLod = 0.0f;
        sci.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        if (vkCreateSampler(dev, &sci, nullptr, &textureSampler) != VK_SUCCESS)
            return false;
    }

    {
        Texture tBlack{};
        uint8_t black[4] = { 0, 0, 0, 255 };
        createTextureFromPixels(black, 1, 1, "black_default", tBlack);
        specularTextures.push_back(tBlack);
        
        Texture tEmissiveBlack{};
        createTextureFromPixels(black, 1, 1, "black_default", tEmissiveBlack);
        emissiveTextures.push_back(tEmissiveBlack);
    }

    {
        Texture tPerlin{};
        createPerlinTexture(256, 256, "perlin_noise", tPerlin);
        emissiveTextures.push_back(tPerlin);
    }

    const char* texturePaths[] = {
        "textures/fabric.png",
        "textures/ice.png",
        "textures/metal.png",
        "textures/gold.png",
        "textures/badmet.png",
        "textures/stone.png",
    };

    for (const char* path : texturePaths) {
        if (albedoTextures.size() >= MAX_TEXTURES) break;
        Texture t{};
        if (createTexture(path, t))
            albedoTextures.push_back(t);
    }

    const char* specularPaths[] = {
        "textures/metal_spec.png",
        "textures/stone_spec.png",
    };

    for (const char* path : specularPaths) {
        Texture t{};
        if (createTexture(path, t))
            specularTextures.push_back(t);
    }

    if (albedoTextures.empty()) {
        const uint8_t white[4] = { 255, 255, 255, 255 };
        Texture fallback{};
        if (!createTextureFromPixels(white, 1, 1, "white_fallback", fallback))
            return false;
        albedoTextures.push_back(fallback);
    }

    for (uint32_t i = 0; i < MODEL_COUNT; ++i) {
        selectedAlbedo[i] = int(i % albedoTextures.size());
        selectedSpecular[i] = 0;
        selectedEmissive[i] = 0;
    }
    const auto floorTexture = std::find_if(albedoTextures.begin(), albedoTextures.end(),
        [](const Texture& texture) { return texture.name == "textures/stone.png"; });
    if (floorTexture != albedoTextures.end())
        selectedAlbedo[FLOOR_MODEL] = int(floorTexture - albedoTextures.begin());

    {
        VkDescriptorSetLayoutBinding bindings[4]{};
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

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[3].descriptorCount = SHADOW_MAP_COUNT;
        bindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 4;
        ci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(dev, &ci, nullptr, &sceneSetLayout) != VK_SUCCESS)
            return false;
    }

    {
        VkDescriptorSetLayoutBinding bindings[4]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[3].descriptorCount = 1;
        bindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 4;
        ci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(dev, &ci, nullptr, &modelSetLayout) != VK_SUCCESS)
            return false;
    }

    const uint32_t materialCount = SCENE_MODEL_COUNT;

    {
        VkDescriptorPoolSize sizes[4] = {
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, materialCount },
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, materialCount * 3 + SHADOW_MAP_COUNT },
        };

        VkDescriptorPoolCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        ci.maxSets = 1 + materialCount;
        ci.poolSizeCount = 4;
        ci.pPoolSizes = sizes;
        if (vkCreateDescriptorPool(dev, &ci, nullptr, &descriptorPool) != VK_SUCCESS)
            return false;
    }

    {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = descriptorPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &sceneSetLayout;
        if (vkAllocateDescriptorSets(dev, &ai, &sceneSet) != VK_SUCCESS)
            return false;
    }

    {
        std::vector<VkDescriptorSetLayout> layouts(materialCount, modelSetLayout);
        materialSets.resize(materialCount);

        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = descriptorPool;
        ai.descriptorSetCount = materialCount;
        ai.pSetLayouts = layouts.data();
        if (vkAllocateDescriptorSets(dev, &ai, materialSets.data()) != VK_SUCCESS)
            return false;
    }

    {
        VkDescriptorBufferInfo sceneInfo{ sceneUBO, 0, sizeof(SceneUBO) };
        VkDescriptorBufferInfo pointInfo{ pointLightBuffer, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo spotInfo{ spotLightBuffer, 0, VK_WHOLE_SIZE };
        VkDescriptorImageInfo shadowInfo[SHADOW_MAP_COUNT]{};
        for (uint32_t i = 0; i < SHADOW_MAP_COUNT; ++i) {
            shadowInfo[i] = { shadowSampler, shadowMaps[i].view,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
        }

        VkWriteDescriptorSet writes[4]{};

        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = sceneSet;
        writes[0].dstBinding = 0;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].descriptorCount = 1;
        writes[0].pBufferInfo = &sceneInfo;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = sceneSet;
        writes[1].dstBinding = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].descriptorCount = 1;
        writes[1].pBufferInfo = &pointInfo;

        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = sceneSet;
        writes[2].dstBinding = 2;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[2].descriptorCount = 1;
        writes[2].pBufferInfo = &spotInfo;

        writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[3].dstSet = sceneSet;
        writes[3].dstBinding = 3;
        writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[3].descriptorCount = SHADOW_MAP_COUNT;
        writes[3].pImageInfo = shadowInfo;

        vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);
    }

    {
        VkDescriptorSetLayout layouts[2] = { sceneSetLayout, modelSetLayout };
        VkPushConstantRange pushConstantRange{};
        pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        pushConstantRange.offset = 0;
        pushConstantRange.size = sizeof(PushConstants);

        VkPipelineLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        ci.setLayoutCount = 2;
        ci.pSetLayouts = layouts;
        ci.pushConstantRangeCount = 1;
        ci.pPushConstantRanges = &pushConstantRange;
        if (vkCreatePipelineLayout(dev, &ci, nullptr, &pipelineLayout) != VK_SUCCESS)
            return false;
    }

    auto vertCode = readFile("shaders/icosahedron.vert.spv");
    auto fragCode = readFile("shaders/icosahedron.frag.spv");
    auto shadowCode = readFile("shaders/shadow.vert.spv");
    if (vertCode.empty() || fragCode.empty() || shadowCode.empty()) return false;

    VkShaderModule vertMod = createShaderModule(dev, vertCode);
    VkShaderModule fragMod = createShaderModule(dev, fragCode);

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertMod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragMod;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vib{ 0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX };

    VkVertexInputAttributeDescription via[3]{};
    via[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos) };
    via[1] = { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal) };
    via[2] = { 2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, texCoord) };

    VkPipelineVertexInputStateCreateInfo visci{};
    visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    visci.vertexBindingDescriptionCount = 1;
    visci.pVertexBindingDescriptions = &vib;
    visci.vertexAttributeDescriptionCount = 3;
    visci.pVertexAttributeDescriptions = via;

    VkPipelineInputAssemblyStateCreateInfo iasci{};
    iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vsci.viewportCount = 1;
    vsci.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rsci{};
    rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rsci.polygonMode = VK_POLYGON_MODE_FILL;
    rsci.cullMode = VK_CULL_MODE_NONE;
    rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rsci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msci{};
    msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo dsci{};
    dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    dsci.depthTestEnable = VK_TRUE;
    dsci.depthWriteEnable = VK_TRUE;
    dsci.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
                       | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    cba.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo cbci{};
    cbci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbci.attachmentCount = 1;
    cbci.pAttachments = &cba;

    VkDynamicState dynStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS,
    };
    VkPipelineDynamicStateCreateInfo dstateci{};
    dstateci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dstateci.dynamicStateCount = 2;
    dstateci.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &visci;
    pci.pInputAssemblyState = &iasci;
    pci.pViewportState = &vsci;
    pci.pRasterizationState = &rsci;
    pci.pMultisampleState = &msci;
    pci.pDepthStencilState = &dsci;
    pci.pColorBlendState = &cbci;
    pci.pDynamicState = &dstateci;
    pci.layout = pipelineLayout;
    pci.renderPass = ctx.render_pass;
    pci.subpass = 0;

    VkResult pr = VK_ERROR_INITIALIZATION_FAILED;
    if (vertMod && fragMod)
        pr = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline);
    vkDestroyShaderModule(dev, vertMod, nullptr);
    vkDestroyShaderModule(dev, fragMod, nullptr);
    if (pr != VK_SUCCESS) { std::cerr << "Problem with pipeline\n"; return false; }

    const VkShaderModule shadowMod = createShaderModule(dev, shadowCode);
    if (!shadowMod) return false;

    stages[0].module = shadowMod;
    visci.vertexAttributeDescriptionCount = 1;
    rsci.depthBiasEnable = VK_TRUE;
    dsci.depthCompareOp = VK_COMPARE_OP_LESS;
    dstateci.dynamicStateCount = 3;

    VkPipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    renderingInfo.depthAttachmentFormat = shadowFormat;

    pci.pNext = &renderingInfo;
    pci.stageCount = 1;
    pci.pColorBlendState = nullptr;
    pci.renderPass = VK_NULL_HANDLE;

    pr = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &shadowPipeline);
    vkDestroyShaderModule(dev, shadowMod, nullptr);
    if (pr != VK_SUCCESS)
        std::cerr << "Problem with shadow pipeline\n";
    return pr == VK_SUCCESS;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkDeviceWaitIdle(ctx.device);
    VkDevice dev = ctx.device;

    if (shadowPipeline)        vkDestroyPipeline(dev, shadowPipeline, nullptr);
    if (pipeline)              vkDestroyPipeline(dev, pipeline, nullptr);
    if (pipelineLayout)        vkDestroyPipelineLayout(dev, pipelineLayout, nullptr);
    if (descriptorPool)        vkDestroyDescriptorPool(dev, descriptorPool, nullptr);
    if (modelSetLayout)        vkDestroyDescriptorSetLayout(dev, modelSetLayout, nullptr);
    if (sceneSetLayout)        vkDestroyDescriptorSetLayout(dev, sceneSetLayout, nullptr);

    if (shadowSampler) vkDestroySampler(dev, shadowSampler, nullptr);
    for (ShadowMap& map : shadowMaps) {
        if (map.view) vkDestroyImageView(dev, map.view, nullptr);
        if (map.image) vmaDestroyImage(ctx.allocator, map.image, map.allocation);
    }

    for (Texture& t : albedoTextures) {
        if (t.view) vkDestroyImageView(dev, t.view, nullptr);
        if (t.image) vmaDestroyImage(ctx.allocator, t.image, t.allocation);
    }
    albedoTextures.clear();

    for (Texture& t : specularTextures) {
        if (t.view) vkDestroyImageView(dev, t.view, nullptr);
        if (t.image) vmaDestroyImage(ctx.allocator, t.image, t.allocation);
    }
    specularTextures.clear();

    for (Texture& t : emissiveTextures) {
        if (t.view) vkDestroyImageView(dev, t.view, nullptr);
        if (t.image) vmaDestroyImage(ctx.allocator, t.image, t.allocation);
    }
    emissiveTextures.clear();

    if (textureSampler) vkDestroySampler(dev, textureSampler, nullptr);

    if (vertexBuffer)     vmaDestroyBuffer(ctx.allocator, vertexBuffer, vertexAlloc);
    if (indexBuffer)      vmaDestroyBuffer(ctx.allocator, indexBuffer, indexAlloc);
    if (sceneUBO)         vmaDestroyBuffer(ctx.allocator, sceneUBO, sceneUBOAlloc);
    if (modelUBO)         vmaDestroyBuffer(ctx.allocator, modelUBO, modelUBOAlloc);
    if (pointLightBuffer) vmaDestroyBuffer(ctx.allocator, pointLightBuffer, pointLightAlloc);
    if (spotLightBuffer)  vmaDestroyBuffer(ctx.allocator, spotLightBuffer, spotLightAlloc);
}

void update([[maybe_unused]] double time) {
    currentTime = (float)time;
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab 4 - Shadow Mapping");

    if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Directional shadow", &directionalShadows);
        ImGui::SliderFloat("Ortho width", &shadowProjectionWidth, 2.0f, 35.0f,
                           "%.3f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Depth bias", &shadowDepthBias, 0.0f, 32.0f);
        ImGui::SliderFloat("Slope bias", &shadowSlopeBias, 0.0f, 6.0f);
    }

    if (ImGui::CollapsingHeader("Camera")) {
        ImGui::SliderFloat3("Position", cameraPos, -10.0f, 10.0f);
        ImGui::SliderFloat("Yaw", &cameraYaw, -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch", &cameraPitch, -89.0f, 89.0f);
        ImGui::SliderFloat("FOV", &cameraFov, 30.0f, 120.0f);

        if (ImGui::RadioButton("Perspective", usePerspective)) usePerspective = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("Orthographic", !usePerspective)) usePerspective = false;
    }

    ImGui::Checkbox("Enable Non-Trivial Sampling", &useNonTrivialSampling);

    std::vector<const char*> albedoNames;
    albedoNames.reserve(albedoTextures.size());
    for (const Texture& t : albedoTextures) albedoNames.push_back(t.name.c_str());

    std::vector<const char*> specNames;
    specNames.reserve(specularTextures.size());
    for (const Texture& t : specularTextures) specNames.push_back(t.name.c_str());

    std::vector<const char*> emisNames;
    emisNames.reserve(emissiveTextures.size());
    for (const Texture& t : emissiveTextures) emisNames.push_back(t.name.c_str());

    if (ImGui::CollapsingHeader("Models")) {
        for (uint32_t i = 0; i < MODEL_COUNT; ++i) {
            ImGui::PushID(int(i));
            ImGui::Text("Model %u", i);

            ImGui::SliderFloat3("Position", objPosition[i], -5.0f, 5.0f);
            ImGui::SliderFloat3("Rotation", objRotation[i], -180.0f, 180.0f);
            ImGui::SliderFloat3("Scale", objScale[i], 0.1f, 3.0f);

            if (!albedoNames.empty())
                ImGui::Combo("Albedo Map", &selectedAlbedo[i], albedoNames.data(), int(albedoNames.size()));

            if (!specNames.empty())
                ImGui::Combo("Specular Map", &selectedSpecular[i], specNames.data(), int(specNames.size()));

            if (!emisNames.empty())
                ImGui::Combo("Emissive Map", &selectedEmissive[i], emisNames.data(), int(emisNames.size()));

            if (ImGui::Button("Reset model")) {
                objPosition[i][0] = objPosition[i][1] = objPosition[i][2] = 0.0f;
                objRotation[i][0] = objRotation[i][1] = objRotation[i][2] = 0.0f;
                objScale[i][0] = objScale[i][1] = objScale[i][2] = 1.0f;
            }

            ImGui::Separator();
            ImGui::PopID();
        }
        ImGui::Combo("Floor albedo", &selectedAlbedo[FLOOR_MODEL],
                     albedoNames.data(), int(albedoNames.size()));
    }

    if (ImGui::CollapsingHeader("Material")) {
        ImGui::ColorEdit3("Albedo tint", albedo);
        ImGui::ColorEdit3("Specular", specularColor);
        ImGui::SliderFloat("Shininess", &shininess, 1.0f, 256.0f);
    }

    if (ImGui::CollapsingHeader("Ambient & Directional")) {
        ImGui::ColorEdit3("Ambient color", ambientColor);
        ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0.0f, 1.0f);

        ImGui::Separator();
        ImGui::SliderFloat3("Dir direction", dirLightDirection, -1.0f, 1.0f);
        ImGui::ColorEdit3("Dir color", dirLightColor);
        ImGui::SliderFloat("Dir intensity", &dirLightIntensity, 0.0f, 5.0f);
    }

    if (ImGui::CollapsingHeader("Point lights")) {
        if (ImGui::Button("Add point") && pointLights.size() < MAX_POINT_LIGHTS) {
            pointLights.push_back(PointLightData{});
        }

        for (int i = 0; i < (int)pointLights.size(); ++i) {
            ImGui::PushID(i);
            ImGui::Separator();
            ImGui::Text("Point %d", i);
            ImGui::SameLine();
            if (ImGui::Button("Remove")) {
                pointLights.erase(pointLights.begin() + i);
                ImGui::PopID();
                --i;
                continue;
            }

            ImGui::SliderFloat3("Position##point", pointLights[i].position, -10.0f, 10.0f);
            ImGui::ColorEdit3("Color##point", pointLights[i].color);
            ImGui::SliderFloat("Intensity##point", &pointLights[i].intensity, 0.0f, 10.0f);
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Add spot") && spotLights.size() < MAX_SPOT_LIGHTS) {
            spotLights.push_back(SpotLightData{});
        }

        for (int i = 0; i < (int)spotLights.size(); ++i) {
            ImGui::PushID(1000 + i);
            ImGui::Separator();
            ImGui::Text("Spot %d", i);
            ImGui::SameLine();
            if (ImGui::Button("Remove")) {
                if (shadowSpotIndex == i)
                    shadowSpotIndex = -1;
                else if (shadowSpotIndex > i)
                    --shadowSpotIndex;
                spotLights.erase(spotLights.begin() + i);
                ImGui::PopID();
                --i;
                continue;
            }

            bool castsShadow = shadowSpotIndex == i;
            if (ImGui::Checkbox("Cast shadow", &castsShadow))
                shadowSpotIndex = castsShadow ? i : -1;

            ImGui::SliderFloat3("Position##spot", spotLights[i].position, -10.0f, 10.0f);
            ImGui::SliderFloat3("Direction##spot", spotLights[i].direction, -1.0f, 1.0f);
            ImGui::ColorEdit3("Color##spot", spotLights[i].color);
            ImGui::SliderFloat("Intensity##spot", &spotLights[i].intensity, 0.0f, 10.0f);
            ImGui::SliderFloat("Inner angle##spot", &spotLights[i].innerAngle, 0.0f, 89.0f);
            ImGui::SliderFloat("Outer angle##spot", &spotLights[i].outerAngle, 0.0f, 89.0f,
                               "%.3f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Range##spot", &spotLights[i].range, 0.1f, 50.0f,
                               "%.3f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::PopID();
        }
    }

    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    auto& ctx = graphics::internal::context;
    VkDevice dev = ctx.device;

    const float aspect = float(ctx.swapchain_extent.width) / float(ctx.swapchain_extent.height);

    Mat4 proj;
    if (usePerspective) {
        proj = perspective(cameraFov * PI / 180.0f, aspect, 0.1f, 100.0f);
    } else {
        const float halfH = 1.5f;
        const float halfW = halfH * aspect;
        proj = ortho(-halfW, halfW, -halfH, halfH, 0.1f, 100.0f);
    }

    const float yaw = cameraYaw * PI / 180.0f;
    const float pitch = cameraPitch * PI / 180.0f;
    const float forward[3] = {
        std::cos(pitch) * std::sin(yaw),
        std::sin(pitch),
        -std::cos(pitch) * std::cos(yaw),
    };
    const float target[3] = {
        cameraPos[0] + forward[0],
        cameraPos[1] + forward[1],
        cameraPos[2] + forward[2],
    };
    const float up[3] = { 0.0f, 1.0f, 0.0f };
    const Mat4 view = lookAt(cameraPos, target, up);

    const Mat4 viewProj = multiply(proj, view);

    SceneUBO scene{};
    std::memcpy(scene.viewProj, viewProj.m, sizeof(scene.viewProj));
    scene.cameraPos[0] = cameraPos[0];
    scene.cameraPos[1] = cameraPos[1];
    scene.cameraPos[2] = cameraPos[2];
    scene.cameraPos[3] = 1.0f;

    scene.ambient[0] = ambientColor[0];
    scene.ambient[1] = ambientColor[1];
    scene.ambient[2] = ambientColor[2];
    scene.ambient[3] = ambientIntensity;

    float dir[3] = { dirLightDirection[0], dirLightDirection[1], dirLightDirection[2] };
    float dirLen = std::sqrt(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2]);
    if (dirLen > 1e-6f) {
        dir[0] /= dirLen; dir[1] /= dirLen; dir[2] /= dirLen;
    } else {
        dir[0] = 0.0f; dir[1] = -1.0f; dir[2] = 0.0f;
    }

    scene.dirDirection[0] = dir[0];
    scene.dirDirection[1] = dir[1];
    scene.dirDirection[2] = dir[2];
    scene.dirDirection[3] = dirLightIntensity;

    scene.dirColor[0] = dirLightColor[0];
    scene.dirColor[1] = dirLightColor[1];
    scene.dirColor[2] = dirLightColor[2];
    scene.dirColor[3] = 1.0f;

    scene.pointLightCount = uint32_t(pointLights.size());
    scene.spotLightCount  = uint32_t(spotLights.size());
    scene.directionalShadows = directionalShadows;
    scene.shadowSpotIndex = shadowSpotIndex;

    const float sunPosition[3] = { -dir[0] * 22.0f, -dir[1] * 22.0f, -dir[2] * 22.0f };
    const float shadowHalfWidth = shadowProjectionWidth * 0.5f;
    const Mat4 sunProjection = ortho(-shadowHalfWidth, shadowHalfWidth,
                                     -shadowHalfWidth, shadowHalfWidth, 0.1f, 45.0f);
    scene.shadowViewProj[0] = multiply(sunProjection, lightView(sunPosition, dir));

    for (uint32_t mi = 0; mi < MODEL_COUNT; ++mi) {
        const float rx = objRotation[mi][0] * PI / 180.0f;
        const float ry = objRotation[mi][1] * PI / 180.0f;
        const float rz = objRotation[mi][2] * PI / 180.0f;

        const Mat4 modelMat = multiply(
            translate(objPosition[mi][0], objPosition[mi][1], objPosition[mi][2]),
            multiply(rotateEuler(rx, ry, rz),
                     scaleM(objScale[mi][0], objScale[mi][1], objScale[mi][2])));

        ModelUBO model{};
        std::memcpy(model.model, modelMat.m, sizeof(model.model));
        model.albedo[0] = albedo[0];
        model.albedo[1] = albedo[1];
        model.albedo[2] = albedo[2];
        model.albedo[3] = 1.0f;
        model.specular[0] = specularColor[0];
        model.specular[1] = specularColor[1];
        model.specular[2] = specularColor[2];
        model.specular[3] = shininess;

        uploadBufferAt(modelUBO, modelUBOAlloc, &model, sizeof(model),
                       size_t(mi) * modelUBOStride);
    }

    ModelUBO floor{};
    const Mat4 floorTransform = identity();
    std::memcpy(floor.model, floorTransform.m, sizeof(floor.model));
    std::fill_n(floor.albedo, 4, 1.0f);
    floor.specular[3] = shininess;
    uploadBufferAt(modelUBO, modelUBOAlloc, &floor, sizeof(floor),
                   size_t(FLOOR_MODEL) * modelUBOStride);

    std::vector<PointLightGPU> pointGPU(pointLights.size());
    for (size_t i = 0; i < pointLights.size(); ++i) {
        pointGPU[i].position[0] = pointLights[i].position[0];
        pointGPU[i].position[1] = pointLights[i].position[1];
        pointGPU[i].position[2] = pointLights[i].position[2];
        pointGPU[i].position[3] = 1.0f;

        pointGPU[i].color[0] = pointLights[i].color[0];
        pointGPU[i].color[1] = pointLights[i].color[1];
        pointGPU[i].color[2] = pointLights[i].color[2];
        pointGPU[i].color[3] = pointLights[i].intensity;
    }
    if (!pointGPU.empty()) {
        uploadBuffer(pointLightBuffer, pointLightAlloc,
                     pointGPU.data(), pointGPU.size() * sizeof(PointLightGPU));
    }

    std::vector<SpotLightGPU> spotGPU(spotLights.size());
    for (size_t i = 0; i < spotLights.size(); ++i) {
        spotGPU[i].position[0] = spotLights[i].position[0];
        spotGPU[i].position[1] = spotLights[i].position[1];
        spotGPU[i].position[2] = spotLights[i].position[2];
        spotGPU[i].position[3] = 1.0f;

        float d[3] = { spotLights[i].direction[0], spotLights[i].direction[1], spotLights[i].direction[2] };
        float dl = std::sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
        if (dl > 1e-6f) { d[0]/=dl; d[1]/=dl; d[2]/=dl; }
        else { d[0]=0.0f; d[1]=-1.0f; d[2]=0.0f; }

        spotGPU[i].direction[0] = d[0];
        spotGPU[i].direction[1] = d[1];
        spotGPU[i].direction[2] = d[2];
        spotGPU[i].direction[3] = 0.0f;

        spotGPU[i].color[0] = spotLights[i].color[0];
        spotGPU[i].color[1] = spotLights[i].color[1];
        spotGPU[i].color[2] = spotLights[i].color[2];
        spotGPU[i].color[3] = spotLights[i].intensity;

        const float inner = spotLights[i].innerAngle * PI / 180.0f;
        const float outer = spotLights[i].outerAngle * PI / 180.0f;
        spotGPU[i].params[0] = std::cos(inner);
        spotGPU[i].params[1] = std::cos(outer);
        spotGPU[i].params[2] = spotLights[i].range;
        spotGPU[i].params[3] = 0.0f;

        if (int(i) == shadowSpotIndex) {
            const float spotFov = 2.0f * std::max(outer, 0.5f * PI / 180.0f);
            const Mat4 spotProjection = perspective(spotFov, 1.0f, 0.01f, spotLights[i].range);
            scene.shadowViewProj[1] = multiply(spotProjection, lightView(spotLights[i].position, d));
        }
    }
    if (!spotGPU.empty()) {
        uploadBuffer(spotLightBuffer, spotLightAlloc,
                     spotGPU.data(), spotGPU.size() * sizeof(SpotLightGPU));
    }

    uploadBuffer(sceneUBO, sceneUBOAlloc, &scene, sizeof(scene));

    for (uint32_t mi = 0; mi < SCENE_MODEL_COUNT; ++mi) {
        VkDescriptorBufferInfo modelInfo{ modelUBO, 0, sizeof(ModelUBO) };
        VkDescriptorImageInfo albInfo{textureSampler, albedoTextures[selectedAlbedo[mi]].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo specInfo{textureSampler, specularTextures[selectedSpecular[mi]].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo emisInfo{textureSampler, emissiveTextures[selectedEmissive[mi]].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        VkWriteDescriptorSet writes[4]{};

        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = materialSets[mi];
        writes[0].dstBinding = 0;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        writes[0].descriptorCount = 1;
        writes[0].pBufferInfo = &modelInfo;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = materialSets[mi];
        writes[1].dstBinding = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[1].descriptorCount = 1;
        writes[1].pImageInfo = &albInfo;

        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = materialSets[mi];
        writes[2].dstBinding = 2;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[2].descriptorCount = 1;
        writes[2].pImageInfo = &specInfo;

        writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[3].dstSet = materialSets[mi];
        writes[3].dstBinding = 3;
        writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[3].descriptorCount = 1;
        writes[3].pImageInfo = &emisInfo;

        vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);
    }

    VkCommandBuffer cb = fd.command_buffer;
    vkResetCommandBuffer(cb, 0);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);

    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &vertexBuffer, &offset);
    vkCmdBindIndexBuffer(cb, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
    renderShadowMaps(cb);

    VkClearValue clears[2]{};
    clears[0].color = { { 0.1f, 0.1f, 0.15f, 1.0f } };
    clears[1].depthStencil = { 1.0f, 0 };

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = ctx.render_pass;
    rpbi.framebuffer = fd.framebuffer;
    rpbi.renderArea = { { 0, 0 }, ctx.swapchain_extent };
    rpbi.clearValueCount = 2;
    rpbi.pClearValues = clears;

    vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    setViewport(cb, ctx.swapchain_extent);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    drawScene(cb, { currentTime, useNonTrivialSampling ? 1 : 0, 0 });

    vkCmdEndRenderPass(cb);
    vkEndCommandBuffer(cb);
}

} // namespace application