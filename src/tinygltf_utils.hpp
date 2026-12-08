/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/*-------------------------------------------------------------------------------------------------
# namespace `tinygltf::utils`
> Utility functions for extracting structs from tinygltf's representation of glTF.
-------------------------------------------------------------------------------------------------*/

#include <algorithm>
#include <array>
#include <tinygltf/json.hpp>  // nlohmann::json, for the Value <-> JSON pair below
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tinygltf/tiny_gltf.h>
#include <glm/glm.hpp>
#include <glm/gtx/transform.hpp>
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtc/type_ptr.hpp>

#define KHR_MATERIALS_VARIANTS_EXTENSION_NAME "KHR_materials_variants"
#define EXT_MESH_GPU_INSTANCING_EXTENSION_NAME "EXT_mesh_gpu_instancing"
#define EXT_MESH_OPACITY_MICROMAP_EXTENSION_NAME "EXT_mesh_opacity_micromap"
#define EXT_TEXTURE_WEBP_EXTENSION_NAME "EXT_texture_webp"
#define EXTENSION_ATTRIB_IRAY "NV_attributes_iray"
#define MSFT_TEXTURE_DDS_NAME "MSFT_texture_dds"
#define KHR_LIGHTS_PUNCTUAL_EXTENSION_NAME "KHR_lights_punctual"
#define KHR_ANIMATION_POINTER "KHR_animation_pointer"

// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Vendor/EXT_lights_ies/README.md
// Root-level profile list lives at extensions.EXT_lights_ies.lights[] (uri | bufferView + mimeType).
// The reference (which profile a light uses, plus a multiplier/color tint) lives on the *node*,
// at node.extensions.EXT_lights_ies, alongside that node's KHR_lights_punctual point/spot light.
#define EXT_LIGHTS_IES_EXTENSION_NAME "EXT_lights_ies"
struct EXT_lights_ies_profile
{
  std::string uri;              // external file (relative to the glTF), or a data: URI
  int         bufferView = -1;  // embedded alternative to uri; mimeType must be application/x-ies-lm-63
  std::string mimeType;
  std::string name;
};
struct EXT_lights_ies_ref
{
  int       light      = -1;  // index into extensions.EXT_lights_ies.lights[], -1 = not present
  float     multiplier = 1.0f;
  glm::vec3 color      = {1.0f, 1.0f, 1.0f};
};

// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_specular/README.md
#define KHR_MATERIALS_SPECULAR_EXTENSION_NAME "KHR_materials_specular"
struct KHR_materials_specular
{
  float                 specularFactor       = 1.0f;
  tinygltf::TextureInfo specularTexture      = {};
  glm::vec3             specularColorFactor  = {1.0f, 1.0f, 1.0f};
  tinygltf::TextureInfo specularColorTexture = {};
};

// https://github.com/KhronosGroup/glTF/tree/master/extensions/2.0/Khronos/KHR_texture_transform
#define KHR_TEXTURE_TRANSFORM_EXTENSION_NAME "KHR_texture_transform"
struct KHR_texture_transform
{
  glm::vec2 offset      = {0.0f, 0.0f};
  float     rotation    = 0.0f;
  glm::vec2 scale       = {1.0f, 1.0f};
  int       texCoord    = 0;
  glm::mat3 uvTransform = glm::mat3(1);  // Computed transform of offset, rotation, scale
  void      updateTransform()
  {
    // Compute combined transformation matrix
    float cosR  = cos(rotation);
    float sinR  = sin(rotation);
    float tx    = offset.x;
    float ty    = offset.y;
    float sx    = scale.x;
    float sy    = scale.y;
    uvTransform = glm::mat3(sx * cosR, sx * sinR, tx, -sy * sinR, sy * cosR, ty, 0, 0, 1);
  }
};

// https://github.com/KhronosGroup/glTF/blob/master/extensions/2.0/Khronos/KHR_materials_clearcoat/README.md
#define KHR_MATERIALS_CLEARCOAT_EXTENSION_NAME "KHR_materials_clearcoat"
struct KHR_materials_clearcoat
{
  float                 factor           = 0.0f;
  tinygltf::TextureInfo texture          = {};
  float                 roughnessFactor  = 0.0f;
  tinygltf::TextureInfo roughnessTexture = {};
  tinygltf::TextureInfo normalTexture    = {};
};

// https://github.com/KhronosGroup/glTF/blob/master/extensions/2.0/Khronos/KHR_materials_sheen/README.md
#define KHR_MATERIALS_SHEEN_EXTENSION_NAME "KHR_materials_sheen"
struct KHR_materials_sheen
{
  glm::vec3             sheenColorFactor      = {0.0f, 0.0f, 0.0f};
  tinygltf::TextureInfo sheenColorTexture     = {};
  float                 sheenRoughnessFactor  = 0.0f;
  tinygltf::TextureInfo sheenRoughnessTexture = {};
};

// https://github.com/DassaultSystemes-Technology/glTF/tree/KHR_materials_volume/extensions/2.0/Khronos/KHR_materials_transmission
#define KHR_MATERIALS_TRANSMISSION_EXTENSION_NAME "KHR_materials_transmission"
struct KHR_materials_transmission
{
  float                 factor  = 0.0f;
  tinygltf::TextureInfo texture = {};
};

// https://github.com/KhronosGroup/glTF/tree/master/extensions/2.0/Khronos/KHR_materials_unlit
#define KHR_MATERIALS_UNLIT_EXTENSION_NAME "KHR_materials_unlit"
struct KHR_materials_unlit
{
  int active = 0;
};

// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_anisotropy/README.md
#define KHR_MATERIALS_ANISOTROPY_EXTENSION_NAME "KHR_materials_anisotropy"
struct KHR_materials_anisotropy
{
  float                 anisotropyStrength = 0.0f;
  float                 anisotropyRotation = 0.0f;
  tinygltf::TextureInfo anisotropyTexture  = {};
};


// https://github.com/DassaultSystemes-Technology/glTF/tree/KHR_materials_ior/extensions/2.0/Khronos/KHR_materials_ior
#define KHR_MATERIALS_IOR_EXTENSION_NAME "KHR_materials_ior"
struct KHR_materials_ior
{
  float ior = 1.5f;
};

// https://github.com/DassaultSystemes-Technology/glTF/tree/KHR_materials_volume/extensions/2.0/Khronos/KHR_materials_volume
#define KHR_MATERIALS_VOLUME_EXTENSION_NAME "KHR_materials_volume"
struct KHR_materials_volume
{
  float                 thicknessFactor     = 0;
  tinygltf::TextureInfo thicknessTexture    = {};
  float                 attenuationDistance = std::numeric_limits<float>::max();
  glm::vec3             attenuationColor    = {1.0f, 1.0f, 1.0f};
};

// https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_scatter
#define KHR_MATERIALS_SCATTER_EXTENSION_NAME "KHR_materials_scatter"
// Earlier draft name, still read (never written) for backward compatibility.
#define KHR_MATERIALS_VOLUME_SCATTER_EXTENSION_NAME "KHR_materials_volume_scatter"
struct KHR_materials_scatter
{
  float                 scatterStrengthFactor    = 0.0f;
  tinygltf::TextureInfo scatterStrengthTexture   = {};
  glm::vec3             multiscatterColorFactor  = {1.0f, 1.0f, 1.0f};
  tinygltf::TextureInfo multiscatterColorTexture = {};
  float                 scatterAnisotropy        = 0.0f;
};


// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_texture_basisu/README.md
#define KHR_TEXTURE_BASISU_EXTENSION_NAME "KHR_texture_basisu"
struct KHR_texture_basisu
{
  tinygltf::TextureInfo source;
};

// https://github.com/KhronosGroup/glTF/issues/948
#define KHR_MATERIALS_DISPLACEMENT_EXTENSION_NAME "KHR_materials_displacement"
struct KHR_materials_displacement
{
  float                 displacementGeometryFactor  = 1.0f;
  float                 displacementGeometryOffset  = 0.0f;
  tinygltf::TextureInfo displacementGeometryTexture = {};
};


// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_emissive_strength/README.md
#define KHR_MATERIALS_EMISSIVE_STRENGTH_EXTENSION_NAME "KHR_materials_emissive_strength"
struct KHR_materials_emissive_strength
{
  float emissiveStrength = 1.0;
};

// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_iridescence/README.md
#define KHR_MATERIALS_IRIDESCENCE_EXTENSION_NAME "KHR_materials_iridescence"
struct KHR_materials_iridescence
{
  float                 iridescenceFactor           = 0.0f;
  tinygltf::TextureInfo iridescenceTexture          = {};
  float                 iridescenceIor              = 1.3f;
  float                 iridescenceThicknessMinimum = 100.f;
  float                 iridescenceThicknessMaximum = 400.f;
  tinygltf::TextureInfo iridescenceThicknessTexture = {};
};

// https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_dispersion
#define KHR_MATERIALS_DISPERSION_EXTENSION_NAME "KHR_materials_dispersion"
struct KHR_materials_dispersion
{
  float dispersion = 0.0f;
};

// https://github.com/KhronosGroup/glTF/pull/2410
#define KHR_NODE_VISIBILITY_EXTENSION_NAME "KHR_node_visibility"
struct KHR_node_visibility
{
  bool visible = true;
};

// https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_node_hoverability
#define KHR_NODE_HOVERABILITY_EXTENSION_NAME "KHR_node_hoverability"
struct KHR_node_hoverability
{
  bool hoverable = true;
};

// https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_node_selectability
#define KHR_NODE_SELECTABILITY_EXTENSION_NAME "KHR_node_selectability"
struct KHR_node_selectability
{
  bool selectable = true;
};

// Vendor: a node whose mesh does not cast shadows (USD `primvars:doNotCastShadows`). It is still
// seen by camera, reflection and refraction rays; only shadow rays pass through it.
#define NV_NODE_SHADOW_CASTING_EXTENSION_NAME "NV_node_shadow_casting"
struct NV_node_shadow_casting
{
  bool castShadows = true;
};

// https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_interactivity
#define KHR_INTERACTIVITY_EXTENSION_NAME "KHR_interactivity"

#define KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS_EXTENSION_NAME "KHR_materials_pbrSpecularGlossiness"
struct KHR_materials_pbrSpecularGlossiness
{
  glm::vec4             diffuseFactor             = glm::vec4(1.0f);
  glm::vec3             specularFactor            = glm::vec3(1.0f);
  float                 glossinessFactor          = 1.0f;
  tinygltf::TextureInfo diffuseTexture            = {};
  tinygltf::TextureInfo specularGlossinessTexture = {};
};


// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_diffuse_transmission
#define KHR_MATERIALS_DIFFUSE_TRANSMISSION_EXTENSION_NAME "KHR_materials_diffuse_transmission"
struct KHR_materials_diffuse_transmission
{
  float                 diffuseTransmissionFactor       = 0.0f;
  tinygltf::TextureInfo diffuseTransmissionTexture      = {};
  glm::vec3             diffuseTransmissionColorFactor  = {1.0f, 1.0f, 1.0f};
  tinygltf::TextureInfo diffuseTransmissionColorTexture = {};
};

// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_retroreflection/README.md
#define KHR_MATERIALS_RETROREFLECTION_EXTENSION_NAME "KHR_materials_retroreflection"
struct KHR_materials_retroreflection
{
  float                 retroreflectionFactor  = 0.0f;
  tinygltf::TextureInfo retroreflectionTexture = {};
};

// EXT_DLSS_NR: per-material DLSS Neural Rendering control mask.
// Multiplied against the global NR strength values; default (1,1,1,1) leaves global values unchanged.
// R=intensity, G=local tone strength, B=local structure strength, A=global tone strength.
#define EXT_DLSS_NR_EXTENSION_NAME "EXT_DLSS_NR"
struct EXT_DLSS_NR
{
  glm::vec4 nrMask = {1.0f, 1.0f, 1.0f, 1.0f};
};

// https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Vendor/EXT_meshopt_compression
// Both EXT and KHR variants use the same data format; we support either extension name.
#define KHR_MESHOPT_COMPRESSION_EXTENSION_NAME "KHR_meshopt_compression"
#define EXT_MESHOPT_COMPRESSION_EXTENSION_NAME "EXT_meshopt_compression"
struct KHR_meshopt_compression
{
  enum KHR_meshopt_compression_mode
  {
    MESHOPT_COMPRESSION_MODE_INVALID,
    MESHOPT_COMPRESSION_MODE_ATTRIBUTES,
    MESHOPT_COMPRESSION_MODE_TRIANGLES,
    MESHOPT_COMPRESSION_MODE_INDICES,
  };
  enum KHR_meshopt_compression_filter
  {
    MESHOPT_COMPRESSION_FILTER_NONE,
    MESHOPT_COMPRESSION_FILTER_OCTAHEDRAL,
    MESHOPT_COMPRESSION_FILTER_QUATERNION,
    MESHOPT_COMPRESSION_FILTER_EXPONENTIAL,
    MESHOPT_COMPRESSION_FILTER_COLOR,  // EXT_meshopt_compression v1: YCoCg-encoded RGBA
  };
  int                            buffer{-1};
  size_t                         byteOffset{0};
  size_t                         byteLength{0};
  size_t                         byteStride{0};
  size_t                         count{0};
  KHR_meshopt_compression_mode   compressionMode   = MESHOPT_COMPRESSION_MODE_INVALID;
  KHR_meshopt_compression_filter compressionFilter = MESHOPT_COMPRESSION_FILTER_NONE;
};

namespace tinygltf {

namespace utils {

/*-------------------------------------------------------------------------------------------------
## Function `encodePathAsUri` / `decodePathFromUri`
> Round-trip a filesystem-path-shaped string through `tinygltf::URIDecode`.

`tinygltf::URIDecode` uses `dlib::urldecode`, which treats **two** characters specially:
`'+'` -> `' '` and `'%HH'` -> byte `HH`. Every other byte (including path separators, spaces,
UTF-8 bytes) passes through unchanged.

`encodePathAsUri` escapes exactly those two characters (`'%'` -> `"%25"`, `'+'` -> `"%2B"`)
so a filesystem path can be safely stored in `tinygltf::Image::uri` / `tinygltf::File::uri`
etc. and later decoded back to the same bytes by `URIDecode`.

Intentionally NOT a general RFC-3986 URI encoder: it deliberately leaves `':'`, `'/'`, `'\\'`,
whitespace, and non-ASCII UTF-8 alone, so downstream code that inspects `.uri` as a
filesystem-path-shaped string continues to work.

`decodePathFromUri` is a thin wrapper around `tinygltf::URIDecode`, provided as the paired
inverse so both directions are discoverable at call sites.
-------------------------------------------------------------------------------------------------*/
inline std::string encodePathAsUri(std::string_view path)
{
  std::string out;
  out.reserve(path.size() + 8);
  for(char c : path)
  {
    if(c == '%')
      out += "%25";
    else if(c == '+')
      out += "%2B";
    else
      out += c;
  }
  return out;
}

inline std::string decodePathFromUri(const std::string& uri)
{
  std::string decoded;
  tinygltf::URIDecode(uri, &decoded, nullptr);
  return decoded;
}

/*-------------------------------------------------------------------------------------------------
## Function `getValue<T>`
> Gets the value of type T for the attribute `name`.

This function retrieves the value of the specified attribute from a tinygltf::Value
and stores it in the provided result variable.

Parameters:
- value: The `tinygltf::Value` from which to retrieve the attribute.
- name: The name of the attribute to retrieve.
- result: The variable to store the retrieved value in.
-------------------------------------------------------------------------------------------------*/
template <typename T>
inline void getValue(const tinygltf::Value& value, const std::string& name, T& result)
{
  if(value.Has(name))
  {
    result = value.Get(name).Get<T>();
  }
}

/*-------------------------------------------------------------------------------------------------
## Function `getValue(..., float& result)`
> Specialization of `getValue()` for float type.

Retrieves the value of the specified attribute as a float and stores it in the result variable.
-------------------------------------------------------------------------------------------------*/
template <>
inline void getValue(const tinygltf::Value& value, const std::string& name, float& result)
{
  if(value.Has(name))
  {
    result = static_cast<float>(value.Get(name).Get<double>());
  }
}

/*-------------------------------------------------------------------------------------------------
## Function `getValue(..., tinygltf::TextureInfo& result)`
> Specialization of `getValue()` for `gltf::Texture` type.

Retrieves the texture attribute values and stores them in the result variable.
-------------------------------------------------------------------------------------------------*/
template <>
inline void getValue(const tinygltf::Value& value, const std::string& name, tinygltf::TextureInfo& result)
{
  if(value.Has(name))
  {
    const auto& t = value.Get(name);
    getValue(t, "index", result.index);
    getValue(t, "texCoord", result.texCoord);
    getValue(t, "extensions", result.extensions);
    if(t.Has("extras"))
      result.extras = t.Get("extras");  // preserve per-binding metadata across a round-trip
  }
}


/*-------------------------------------------------------------------------------------------------
## Function `setValue<T>`
> Sets attribute `key` to value `val`.
-------------------------------------------------------------------------------------------------*/
template <typename T>
inline void setValue(tinygltf::Value& value, const std::string& key, const T& val)
{
  value.Get<tinygltf::Value::Object>()[key] = tinygltf::Value(val);
}


/*-------------------------------------------------------------------------------------------------
## Function `setValue(... tinygltf::TextureInfo)`
> Sets attribute `key` to a JSON object with an `index` and `texCoord` set from
> the members of `textureInfo`.
-------------------------------------------------------------------------------------------------*/
inline void setValue(tinygltf::Value& value, const std::string& key, const tinygltf::TextureInfo& textureInfo)
{
  // index == -1 means "no texture" — omit the key entirely so the serialized glTF stays valid.
  if(textureInfo.index < 0)
    return;
  // Build a proper OBJECT_TYPE Value: writing through Get<Object>() alone leaves the entry NULL_TYPE,
  // so a later Has()/Get() (which require IsObject()) reads nothing back and the assignment is lost.
  tinygltf::Value::Object t;
  t["index"]    = tinygltf::Value(textureInfo.index);
  t["texCoord"] = tinygltf::Value(textureInfo.texCoord);
  // Preserve per-binding texture extensions (e.g. KHR_texture_transform) instead of dropping them.
  if(!textureInfo.extensions.empty())
    t["extensions"] = tinygltf::Value(textureInfo.extensions);
  // Preserve per-binding extras metadata too (paired with the reader above).
  if(textureInfo.extras.Type() != tinygltf::NULL_TYPE)
    t["extras"] = textureInfo.extras;
  value.Get<tinygltf::Value::Object>()[key] = tinygltf::Value(std::move(t));
}


/*-------------------------------------------------------------------------------------------------
## Function `getArrayValue<T>`
> Gets the value of type T for the attribute `name`.

This function retrieves the array value of the specified attribute from a `tinygltf::Value`
and stores it in the provided result variable. It is used for types such as `glm::vec3`, `glm::vec4`, `glm::mat4`, etc.

Parameters:
- value: The `tinygltf::Value` from which to retrieve the attribute.
- name: The name of the attribute to retrieve.
- result: The variable to store the retrieved array value in.
-------------------------------------------------------------------------------------------------*/
template <class T>
inline void getArrayValue(const tinygltf::Value& value, const std::string& name, T& result)
{
  if(value.Has(name))
  {
    // Read at the component precision of T: narrowing through float would round double targets
    // (e.g. camera::eye into a dvec3), so they would not round-trip a save/reload unchanged.
    using Component   = typename T::value_type;
    const auto& v     = value.Get(name).Get<tinygltf::Value::Array>();
    const auto  count = std::min(v.size(), sizeof(T) / sizeof(Component));
    std::transform(v.begin(), v.begin() + count, glm::value_ptr(result),
                   [](const tinygltf::Value& v) { return static_cast<Component>(v.Get<double>()); });
  }
}

/*-------------------------------------------------------------------------------------------------
## Function `setArrayValue<T>`
> Sets attribute `name` of the given `value` to an array with the first
> `numElements` elements from the `array` pointer.
-------------------------------------------------------------------------------------------------*/
template <typename T>
inline void setArrayValue(tinygltf::Value& value, const std::string& name, uint32_t numElem, T* array)
{
  tinygltf::Value::Array arrayValue(numElem);
  for(uint32_t n = 0; n < numElem; n++)
  {
    arrayValue[n] = tinygltf::Value(array[n]);
  }
  value.Get<tinygltf::Value::Object>()[name] = tinygltf::Value(arrayValue);
}


/*-------------------------------------------------------------------------------------------------
## Function `convertToTinygltfValue`
> Converts a vector of elements to a `tinygltf::Value`.

This function converts a given array of float elements into a `tinygltf::Value::Array`,
suitable for use within the tinygltf library.

Parameters:
- numElements: The number of elements in the array.
- elements: A pointer to the array of float elements.

Returns:
- A `tinygltf::Value` representing the array of elements.
-------------------------------------------------------------------------------------------------*/
tinygltf::Value convertToTinygltfValue(int numElements, const float* elements);

// Same as convertToTinygltfValue(int, const float*), but takes doubles.
tinygltf::Value convertToTinygltfValue(int numElements, const double* elements);

/*-------------------------------------------------------------------------------------------------
## Function `getNodeTRS`
> Retrieves the translation, rotation, and scale of a GLTF node.

This function extracts the translation, rotation, and scale (TRS) properties
from the given GLTF node. If the node has a matrix defined, it decomposes
the matrix to obtain these properties. Otherwise, it directly retrieves
the TRS values from the node's properties.

Parameters:
- node: The GLTF node from which to extract the TRS properties.
- translation: Output parameter for the translation vector.
- rotation: Output parameter for the rotation quaternion.
- scale: Output parameter for the scale vector.
-------------------------------------------------------------------------------------------------*/
void getNodeTRS(const tinygltf::Node& node, glm::vec3& translation, glm::quat& rotation, glm::vec3& scale);


/*-------------------------------------------------------------------------------------------------
* ## Function `setNodeTRS`
> Sets the translation, rotation, and scale of a GLTF node.

This function sets the translation, rotation, and scale (TRS) properties of
the given GLTF node using the provided values.

Parameters:
- node: The GLTF node to modify.
- translation: The translation vector to set.
- rotation: The rotation quaternion to set.
- scale: The scale vector to set.
-------------------------------------------------------------------------------------------------*/
void setNodeTRS(tinygltf::Node& node, const glm::vec3& translation, const glm::quat& rotation, const glm::vec3& scale);


/*-------------------------------------------------------------------------------------------------
* ## Function `getNodeMatrix`
> Retrieves the transformation matrix of a GLTF node.

This function computes the transformation matrix for the given GLTF node.
If the node has a direct matrix defined, it returns that matrix as defined in
the specification. Otherwise, it computes the matrix from the node's translation,
rotation, and scale (TRS) properties.

Parameters:
- node: The GLTF node for which to retrieve the transformation matrix.

Returns:
- The transformation matrix of the node.
-------------------------------------------------------------------------------------------------*/
glm::mat4 getNodeMatrix(const tinygltf::Node& node);


/*-------------------------------------------------------------------------------------------------
## Function `generatePrimitiveKey`
> Generates a unique key for a GLTF primitive based on its attributes.

This function creates a unique string key for the given GLTF primitive by
concatenating its attribute, index, mode and morph target accessors. This is
useful for caching the primitive data, thereby avoiding redundancy.

Parameters:
- primitive: The GLTF primitive for which to generate the key.

Returns:
- A unique string key representing the primitive's geometry.
-------------------------------------------------------------------------------------------------*/
std::string generatePrimitiveKey(const tinygltf::Primitive& primitive);


/*-------------------------------------------------------------------------------------------------
## Function `traverseSceneGraph`
> Traverses the scene graph and calls the provided functions for each element.

This utility function recursively traverses the scene graph starting from the
specified node ID. It calls the provided functions for cameras, lights, and
meshes when encountered. The traversal can be stopped early if any function
returns `true`.

Parameters:
- model: The GLTF model containing the scene graph.
- nodeID: The ID of the node to start traversal from.
- parentMat: The transformation matrix of the parent node.
- fctCam: Function to call when a camera is encountered. Can be `nullptr`.
- fctLight: Function to call when a light is encountered. Can be `nullptr`.
- fctMesh: Function to call when a mesh is encountered. Can be `nullptr`.
-------------------------------------------------------------------------------------------------*/
void traverseSceneGraph(const tinygltf::Model&                            model,
                        int                                               nodeID,
                        const glm::mat4&                                  parentMat,
                        const std::function<bool(int, const glm::mat4&)>& fctCam   = nullptr,
                        const std::function<bool(int, const glm::mat4&)>& fctLight = nullptr,
                        const std::function<bool(int, const glm::mat4&)>& fctMesh  = nullptr,
                        const std::function<bool(int, const glm::mat4&)>& anyNode  = nullptr);


/*-------------------------------------------------------------------------------------------------
## Function `getVertexCount`
> Returns the number of vertices in a primitive.

This function retrieves the number of vertices for the given GLTF primitive
by accessing the "POSITION" attribute in the model's accessors.

Parameters:
- model: The GLTF model containing the primitive data.
- primitive: The GLTF primitive for which to retrieve the vertex count.

Returns:
- The number of vertices in the primitive.
-------------------------------------------------------------------------------------------------*/
size_t getVertexCount(const tinygltf::Model& model, const tinygltf::Primitive& primitive);

/*-------------------------------------------------------------------------------------------------
## Function `getIndexCount`
> Returns the number of indices in a primitive.

This function retrieves the number of indices for the given GLTF primitive
by accessing the indices in the model's accessors. If no indices are present,
it returns the number of vertices instead.

Parameters:
- model: The GLTF model containing the primitive data.
- primitive: The GLTF primitive for which to retrieve the index count.

Returns:
- The number of indices in the primitive, or the number of vertices if no indices are present.
-------------------------------------------------------------------------------------------------*/
size_t getIndexCount(const tinygltf::Model& model, const tinygltf::Primitive& primitive);

/*-------------------------------------------------------------------------------------------------
## Function `hasElementName<MapType>`
> Check if the map has the specified element.

Can be used for extensions, extras, or any other map.
Returns `true` if the map has the specified element, `false` otherwise.
-------------------------------------------------------------------------------------------------*/
template <typename MapType>
bool hasElementName(const MapType& map, const std::string& key)
{
  return map.find(key) != map.end();
}


/*-------------------------------------------------------------------------------------------------
## Function `getElementValue<MapType>`
> Get the value of the specified element from the map.

Can be `extensions`, `extras`, or any other map.
Returns the value of the element.
-------------------------------------------------------------------------------------------------*/
template <typename MapType>
const typename MapType::mapped_type& getElementValue(const MapType& map, const std::string& key)
{
  return map.at(key);
}

/*-------------------------------------------------------------------------------------------------
## Function `findExtension<MapType>`
> Returns a pointer to the extension value if present, nullptr otherwise.

Combines hasElementName + getElementValue in a single lookup. Use for reading
extension data when the extension may be absent.
-------------------------------------------------------------------------------------------------*/
template <typename MapType>
const typename MapType::mapped_type* findExtension(const MapType& map, const std::string& key)
{
  auto it = map.find(key);
  return (it != map.end()) ? &it->second : nullptr;
}

/*-------------------------------------------------------------------------------------------------
## Function `ensureExtension<MapType>`
> Ensures the extension exists and returns a reference. Creates an empty object if absent.

Use for writing extension data. Avoids the repetitive 4-line ensure block in setters.
-------------------------------------------------------------------------------------------------*/
template <typename MapType>
typename MapType::mapped_type& ensureExtension(MapType& map, const std::string& key)
{
  auto it = map.find(key);
  if(it == map.end())
  {
    it = map.emplace(key, tinygltf::Value(tinygltf::Value::Object())).first;
  }
  return it->second;
}


// ScalarTypeGetter<T> returns the type of a single element (scalar) of T if
// T is a GLM vector, or T itself otherwise.
// We use this template specialization trick here, because T::value_type can
// only be constructed if T is a GLM vector.
template <typename T, bool isVector = std::is_class_v<T>>
struct ScalarTypeGetter
{
  using type = T::value_type;
};

template <typename T>
struct ScalarTypeGetter<T, false>
{
  using type = T;
};

/*-------------------------------------------------------------------------------------------------
## Function `isAccessorSimple<T>`
Returns whether the data an accessor points to can be directly used as an array of T.

Specifically, an accessor is simple if it:
* has type T (i.e. doesn't need type conversion)
* and is closely packed
* and is not a sparse accessor.

`T` must be `float`, `uint32_t`, `int32_t`, or a GLM vector or matrix type.
-----------------------------------------------------------------------------------------------*/
// The glTF component type matching T's scalar type (float, uint32_t or int32_t).
template <typename T>
constexpr int gltfComponentTypeOf()
{
  using ScalarType = ScalarTypeGetter<T>::type;
  return std::is_same_v<ScalarType, float>    ? TINYGLTF_COMPONENT_TYPE_FLOAT :
         std::is_same_v<ScalarType, uint32_t> ? TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT :
                                                TINYGLTF_COMPONENT_TYPE_INT;
}

/*-------------------------------------------------------------------------------------------------
## Function `canReadAccessor<T>`
> True if `getAccessorData<T>` can read `accessor`: the accessor has as many components as `T`, and
> its component type is `T`'s own or one it converts (8/16-bit integers, float64).

glTF 2.1 defines component types it does not convert (float16, 64-bit integers, and 32-bit
integers read as float). Check before relying on the data, instead of getting an empty span back.
-------------------------------------------------------------------------------------------------*/
template <typename T>
bool canReadAccessor(const tinygltf::Accessor& accessor)
{
  using ScalarType           = ScalarTypeGetter<T>::type;
  constexpr int nbComponents = sizeof(T) / sizeof(ScalarType);
  if(nbComponents != tinygltf::GetNumComponentsInType(accessor.type))
    return false;
  switch(accessor.componentType)
  {
    case TINYGLTF_COMPONENT_TYPE_BYTE:
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
    case TINYGLTF_COMPONENT_TYPE_SHORT:
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
    case TINYGLTF_COMPONENT_TYPE_DOUBLE:
      return true;
    default:
      return accessor.componentType == gltfComponentTypeOf<T>();
  }
}

template <typename T>
bool isAccessorSimple(const tinygltf::Model& tmodel, const tinygltf::Accessor& accessor)
{
  // Sparse-only accessors (bufferView == -1) are never simple
  if(accessor.bufferView < 0)
  {
    return false;
  }
  const auto&   bufferView        = tmodel.bufferViews[accessor.bufferView];
  constexpr int gltfComponentType = gltfComponentTypeOf<T>();
  return (accessor.componentType == gltfComponentType)                          // Must not require conversion
         && (bufferView.byteStride == 0 || bufferView.byteStride == sizeof(T))  // Must not require re-packing
         && !accessor.sparse.isSparse;                                          // Must not be sparse
}

/*-------------------------------------------------------------------------------------------------
## Function `forEachSparseValue<T>`
> Calls a function (such as a lambda function) for each `(index, value)` pair in
> a sparse accessor.

It's only potentially called for indices from
`accessorFirstElement` through `accessorFirstElement + numElementsToProcess - 1`.
-------------------------------------------------------------------------------------------------*/
template <class T>
void forEachSparseValue(const tinygltf::Model&                            tmodel,
                        const tinygltf::Accessor&                         accessor,
                        size_t                                            accessorFirstElement,
                        size_t                                            numElementsToProcess,
                        std::function<void(size_t index, const T* value)> fn)
{
  if(!accessor.sparse.isSparse)
  {
    return;  // Nothing to do
  }

  const auto& idxs = accessor.sparse.indices;
  if(!(idxs.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE      //
       || idxs.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT  //
       || idxs.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT))
  {
    assert(!"Unsupported sparse accessor index type.");
    return;
  }

  const tinygltf::BufferView& idxBufferView = tmodel.bufferViews[idxs.bufferView];
  const unsigned char*        idxBuffer     = &tmodel.buffers[idxBufferView.buffer].data[idxBufferView.byteOffset];
  const size_t                idxBufferByteStride =
      idxBufferView.byteStride ? idxBufferView.byteStride : tinygltf::GetComponentSizeInBytes(idxs.componentType);
  if(idxBufferByteStride == size_t(-1))
    return;  // Invalid

  const auto&                 vals          = accessor.sparse.values;
  const tinygltf::BufferView& valBufferView = tmodel.bufferViews[vals.bufferView];
  const unsigned char*        valBuffer     = &tmodel.buffers[valBufferView.buffer].data[valBufferView.byteOffset];
  const size_t                valBufferByteStride = accessor.ByteStride(valBufferView);
  if(valBufferByteStride == size_t(-1))
    return;  // Invalid

  // Note that this could be faster for lots of small copies, since we could
  // binary search for the first sparse accessor index to use (since the
  // glTF specification requires the indices be sorted)!
  for(size_t pairIdx = 0; pairIdx < accessor.sparse.count; pairIdx++)
  {
    // Read the index from the index buffer, converting its type
    size_t               index = 0;
    const unsigned char* pIdx  = idxBuffer + idxBufferByteStride * pairIdx;
    switch(idxs.componentType)
    {
      case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
        index = *reinterpret_cast<const uint8_t*>(pIdx);
        break;
      case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
        index = *reinterpret_cast<const uint16_t*>(pIdx);
        break;
      case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:
        index = *reinterpret_cast<const uint32_t*>(pIdx);
        break;
    }

    // If it's not in range, skip it
    if(index < accessorFirstElement || (index - accessorFirstElement) >= numElementsToProcess)
    {
      continue;
    }

    fn(index, reinterpret_cast<const T*>(valBuffer + valBufferByteStride * pairIdx));
  }
}

/*-------------------------------------------------------------------------------------------------
The following 4 functions access accessor data. They all handle all types of accessors.

The `accessor` functions take an accessor as an argument; the `attribute`
functions load an accessor with a given name from an object.

The `get` functions return a pointer to the data and have a fast-path.
the `copy` functions always copy and output to a vector.

If the accessor is complex, the `get` functions can use an `std::vector`
for storage to unpack values; this vector must remain alive as long as the
span is in use.
They return a span with nullptr data and 0 length on error, or if the accessor
was complex and no temporary storage was provided.

The `copy` functions return true on success. This distinguishes between an
empty accessor and a failed copy.

`T` must be `float`, `uint32_t`, `int32_t`, or a GLM vector or matrix type.
-------------------------------------------------------------------------------------------------*/

/*-------------------------------------------------------------------------------------------------
## Function `getAccessorNormalizedValue`
> Converts a raw accessor value (e.g. from `accessor.minValues` / `accessor.maxValues`)
> to a normalized float following the glTF 2.0 spec.
>
> For signed normalized component types (`BYTE`, `SHORT`) the result is clamped to `-1.0`
> (raw `INT_MIN` is reserved by the spec and must not produce values < -1.0).
> Non-normalized or floating-point accessors return the value unchanged.
-------------------------------------------------------------------------------------------------*/
inline float getAccessorNormalizedValue(const tinygltf::Accessor& accessor, double rawValue)
{
  const float v = static_cast<float>(rawValue);
  if(!accessor.normalized)
    return v;
  switch(accessor.componentType)
  {
    case TINYGLTF_COMPONENT_TYPE_BYTE:
      return std::max(v / 127.f, -1.f);
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
      return v / 255.f;
    case TINYGLTF_COMPONENT_TYPE_SHORT:
      return std::max(v / 32767.f, -1.f);
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
      return v / 65535.f;
    default:
      return v;
  }
}

/*-------------------------------------------------------------------------------------------------
## Function `getPrimitivePositionBounds`
> Object-space AABB of a primitive, read from its `POSITION` accessor `min`/`max` (which the
> glTF spec requires) and normalized per `getAccessorNormalizedValue`.
>
> Returns false, leaving `bmin`/`bmax` untouched, when `POSITION` is missing, the accessor index
> is out of range, or either bound has fewer than three components.
-------------------------------------------------------------------------------------------------*/
inline bool getPrimitivePositionBounds(const tinygltf::Model& model, const tinygltf::Primitive& primitive, glm::vec3& bmin, glm::vec3& bmax)
{
  auto it = primitive.attributes.find("POSITION");
  if(it == primitive.attributes.end() || it->second < 0 || static_cast<size_t>(it->second) >= model.accessors.size())
    return false;
  const tinygltf::Accessor& accessor = model.accessors[it->second];
  if(accessor.minValues.size() < 3 || accessor.maxValues.size() < 3)
    return false;
  for(int i = 0; i < 3; ++i)
  {
    bmin[i] = getAccessorNormalizedValue(accessor, accessor.minValues[i]);
    bmax[i] = getAccessorNormalizedValue(accessor, accessor.maxValues[i]);
  }
  return true;
}

/*-------------------------------------------------------------------------------------------------
## Function `getAccessorData<T>`
> Returns a span with all the values of `accessor`.

Examples:
```
// Get a glTF primitive's indices.
const tinygltf::Accessor& indexAccessor = model.accessors[primitive.indices];
std::vector<uint32_t>     indexStorage;
std::span<const uint32_t> indices = getAccessorData<uint32_t>(model, indexAccessor, &indexStorage);

// The same, but returns null if the accessor is complex. Saves one line of code.
std::span<const uint32_t> indices = getAccessorData<uint32_t>(model, indexAccessor, nullptr);
```
-------------------------------------------------------------------------------------------------*/
template <typename T>
inline std::span<T> getAccessorData(tinygltf::Model& model, const tinygltf::Accessor& accessor, std::vector<T>* storageIfComplex)
{
  // The following block of code figures out how to access T.
  using ScalarType                 = ScalarTypeGetter<T>::type;
  constexpr bool toFloat           = std::is_same_v<ScalarType, float>;
  constexpr int  gltfComponentType = gltfComponentTypeOf<T>();
  // 1, 2, 3, 4, 16 for scalar, VEC2, VEC3, VEC4, MAT4, etc.
  constexpr int nbComponents = sizeof(T) / sizeof(ScalarType);

  // Wrong number of components, or a component type we don't convert (e.g. glTF 2.1 float16)
  if(!canReadAccessor<T>(accessor))
  {
    return {};  // Invalid
  }

  // Handle sparse-only accessors (bufferView == -1): per glTF spec, all elements
  // are zero-initialized, then sparse values are applied on top.
  if(accessor.bufferView < 0)
  {
    if(!storageIfComplex || !storageIfComplex->empty())
    {
      return {};
    }
    std::vector<T>& storageRef = *storageIfComplex;
    storageRef.resize(accessor.count, T{});  // Zero-initialize all elements

    // Apply sparse values on top
    forEachSparseValue<T>(model, accessor, 0, accessor.count,
                          [&storageRef](size_t index, const T* value) { storageRef[index] = *value; });

    return std::span<T>(storageRef.data(), storageRef.size());
  }

  tinygltf::BufferView& view        = model.bufferViews[accessor.bufferView];
  tinygltf::Buffer&     buffer      = model.buffers[view.buffer];
  unsigned char*        bufferBytes = &buffer.data[accessor.byteOffset + view.byteOffset];

  // Fast path: Can we return a pointer to the data directly?
  if(isAccessorSimple<T>(model, accessor))
  {
    T* bufferData = reinterpret_cast<T*>(bufferBytes);
    return std::span<T>(bufferData, accessor.count);
  }

  // The accessor is complex, so we need to unpack to storage.
  // It must exist, and be empty.
  if(!storageIfComplex || !storageIfComplex->empty())
  {
    return {};
  }

  std::vector<T>& storageRef = *storageIfComplex;
  storageRef.resize(accessor.count);


  const size_t byteStride = accessor.ByteStride(view);
  if(byteStride == size_t(-1))
  {
    return {};  // Invalid
  }

  // Copying the attributes
  if(accessor.componentType == gltfComponentType)
  {
    // No type conversion necessary.
    // Can we memcpy?
    assert(0 != byteStride);
    if(sizeof(T) == byteStride)
    {
      memcpy(storageRef.data(), bufferBytes, accessor.count * sizeof(T));
    }
    else
    {
      // Must copy one-by-one
      for(size_t i = 0; i < accessor.count; i++)
      {
        storageRef[i] = *reinterpret_cast<const T*>(bufferBytes + byteStride * i);
      }
    }

    // Handle sparse accessors by overwriting already copied elements.
    forEachSparseValue<T>(model, accessor, 0, accessor.count,
                          [&storageRef](size_t index, const T* value) { storageRef[index] = *value; });
  }
  else
  {
    // The component doesn't match T's scalar type and needs to be converted (canReadAccessor
    // checked it is one of the types handled below).
    const auto& copyElementFn = [&](size_t elementIdx, const unsigned char* pElement) {
      T vecValue{};

      for(int c = 0; c < nbComponents; c++)
      {
        ScalarType v{};

        switch(accessor.componentType)
        {
          case TINYGLTF_COMPONENT_TYPE_BYTE:
            v = static_cast<ScalarType>(*(reinterpret_cast<const char*>(pElement) + c));
            if constexpr(toFloat)
            {
              if(accessor.normalized)
              {
                v = std::max(v / 127.f, -1.f);
              }
            }
            break;
          case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
            v = static_cast<ScalarType>(*(reinterpret_cast<const unsigned char*>(pElement) + c));
            if constexpr(toFloat)
            {
              if(accessor.normalized)
              {
                v = v / 255.f;
              }
            }
            break;
          case TINYGLTF_COMPONENT_TYPE_SHORT:
            v = static_cast<ScalarType>(*(reinterpret_cast<const short*>(pElement) + c));
            if constexpr(toFloat)
            {
              if(accessor.normalized)
              {
                v = std::max(v / 32767.f, -1.f);
              }
            }
            break;
          case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
            v = static_cast<ScalarType>(*(reinterpret_cast<const unsigned short*>(pElement) + c));
            if constexpr(toFloat)
            {
              if(accessor.normalized)
              {
                v = v / 65535.f;
              }
            }
            break;
          case TINYGLTF_COMPONENT_TYPE_DOUBLE:
            // KHR_accessor_float64: doubles are never normalized (spec restricts `normalized` to integer types).
            v = static_cast<ScalarType>(*(reinterpret_cast<const double*>(pElement) + c));
            break;
        }

        if constexpr(nbComponents == 1)
        {
          vecValue = v;
        }
        else
        {
          glm::value_ptr(vecValue)[c] = v;
        }
      }

      storageRef[elementIdx] = vecValue;
    };

    for(size_t i = 0; i < accessor.count; i++)
    {
      copyElementFn(i, bufferBytes + byteStride * i);
    }

    forEachSparseValue<unsigned char>(model, accessor, 0, accessor.count, copyElementFn);
  }

  return std::span<T>(storageRef.data(), storageRef.size());
}

template <typename T>
inline std::span<const T> getAccessorData(const tinygltf::Model& model, const tinygltf::Accessor& accessor, std::vector<T>* storageIfComplex)
{
  return getAccessorData(const_cast<tinygltf::Model&>(model), accessor, storageIfComplex);
}

/*-------------------------------------------------------------------------------------------------
## Function `copyAccessorData<T>`
> Copies all the values of `accessor` to a vector. Returns true on success.

Example:
```
// Get a glTF primitive's indices.
std::vector<uint32_t> indices;
if(!copyAccessorData<uint32_t>(model, model.accessors[primitive.indices], indices))
{
  LOGE("Accessor was not valid!\n");
}
```
-------------------------------------------------------------------------------------------------*/
template <typename T>
inline bool copyAccessorData(const tinygltf::Model& model, const tinygltf::Accessor& accessor, std::vector<T>& output)
{
  if(!output.empty())
  {
    assert(!"Output must be empty!\n");
    return false;
  }

  std::span<const T> dataPointer = getAccessorData(model, accessor, &output);
  if(nullptr == dataPointer.data())
  {
    // Retrieving the accessor failed.
    return false;
  }

  if(output.empty())
  {
    // getAccessorData returned a raw pointer to the data. Make a copy:
    output.assign(dataPointer.begin(), dataPointer.end());
  }
  return true;
}

/*-------------------------------------------------------------------------------------------------
## Function `getAttributeData<T>`
> Returns a span with all the values of the primitive's attribute with the given name.

Examples:
```
// Get a glTF primitive's vertex positions.
std::vector<glm::vec3>     vertexStorage;
std::span<const glm::vec3> vertices = getAttributeData<glm::vec3>(model, primitive, "POSITION", &indexStorage);

// The same, but returns null if the accessor is complex. Saves one line of code.
std::span<const glm::vec3> vertices = getAttributeData<glm::vec3>(model, primitive, "POSITION", nullptr);
```
-------------------------------------------------------------------------------------------------*/
template <typename T>
inline std::span<T> getAttributeData3(tinygltf::Model&           model,
                                      const tinygltf::Primitive& primitive,
                                      const std::string&         attributeName,
                                      std::vector<T>*            storageIfComplex)
{
  const auto& it = primitive.attributes.find(attributeName);
  if(primitive.attributes.end() == it)
    return {};

  const tinygltf::Accessor& accessor = model.accessors.at(it->second);
  return getAccessorData(model, accessor, storageIfComplex);
}

template <typename T>
inline std::span<const T> getAttributeData3(const tinygltf::Model&     model,
                                            const tinygltf::Primitive& primitive,
                                            const std::string&         attributeName,
                                            std::vector<T>*            storageIfComplex)
{
  return getAttributeData3<T>(const_cast<tinygltf::Model&>(model), primitive, attributeName, storageIfComplex);
}

template <typename T>
inline std::span<T> getAttributeData3(tinygltf::Model&       model,
                                      const tinygltf::Value& attributes,
                                      const std::string&     attributeName,
                                      std::vector<T>*        storageIfComplex)
{
  if(!attributes.Has(attributeName))
    return {};

  const tinygltf::Accessor& accessor = model.accessors.at(attributes.Get(attributeName).GetNumberAsInt());
  return getAccessorData(model, accessor, storageIfComplex);
}

template <typename T>
inline std::span<const T> getAttributeData3(const tinygltf::Model& model,
                                            const tinygltf::Value& attributes,
                                            const std::string&     attributeName,
                                            std::vector<T>*        storageIfComplex)
{
  return getAttributeData3<T>(const_cast<tinygltf::Model&>(model), attributes, attributeName, storageIfComplex);
}

/*-------------------------------------------------------------------------------------------------
## Function `copyAttributeData<T>`
> Copies all the values of the primitive's attribute to a vector. Returns true on success.

Example:
```
// Get a glTF primitive's vertex positions.
std::vector<glm::vec3> vertices;
if(!copyAttributeData<glm::vec3>(model, primitive, "POSITION", vertices))
{
  LOGE("Accessor was not valid or attribute did not exist!\n");
}
```
-------------------------------------------------------------------------------------------------*/
template <typename T>
inline bool copyAttributeData(const tinygltf::Model&     model,
                              const tinygltf::Primitive& primitive,
                              const std::string&         attributeName,
                              std::vector<T>&            output)
{
  const auto& it = primitive.attributes.find(attributeName);
  if(primitive.attributes.end() == it)
  {
    return false;
  }

  const tinygltf::Accessor& accessor = model.accessors.at(it->second);
  return copyAccessorData<T>(model, accessor, output);
}

template <typename T>
inline bool copyAttributeData3(const tinygltf::Model& model,
                               const tinygltf::Value& attributes,
                               const std::string&     attributeName,
                               std::vector<T>&        output)
{
  if(!attributes.Has(attributeName))
  {
    return false;
  }

  const tinygltf::Accessor& accessor = model.accessors.at(attributes.Get(attributeName).GetNumberAsInt());
  return copyAccessorData<T>(model, accessor, output);
}


/*-------------------------------------------------------------------------------------------------
## Function `appendData<T>`
> Appends data from `inData` to the binary buffer `buffer` and returns the number
> of bytes of data added.

`T` should be a type like `std::vector`.
-------------------------------------------------------------------------------------------------*/
template <class T>
uint32_t appendData(tinygltf::Buffer& buffer, const T& inData)
{
  auto*    pData = reinterpret_cast<const char*>(inData.data());
  uint32_t len   = static_cast<uint32_t>(sizeof(inData[0]) * inData.size());
  buffer.data.insert(buffer.data.end(), pData, pData + len);
  return len;
}

/*-------------------------------------------------------------------------------------------------
## Function `appendAccessor`
> Appends tightly-packed bytes into `model.buffers[bufferIndex]`, pads to 4-byte alignment,
> creates a matching BufferView + Accessor, and returns the new accessor index.

`target` is the glTF bufferView target (`TINYGLTF_TARGET_ARRAY_BUFFER`,
`TINYGLTF_TARGET_ELEMENT_ARRAY_BUFFER`, or 0). The caller must ensure `bufferIndex` is valid.
-------------------------------------------------------------------------------------------------*/
int appendAccessor(tinygltf::Model& model, int bufferIndex, const void* data, size_t dataBytes, int componentType, int type, size_t count, int target = 0);


//--------------------------------------------------------------------------------------------------
// Materials
//--------------------------------------------------------------------------------------------------
KHR_materials_unlit        getUnlit(const tinygltf::Material& tmat);
void                       setUnlit(tinygltf::Material& tmat, const KHR_materials_unlit& unlit);
KHR_materials_specular     getSpecular(const tinygltf::Material& tmat);
void                       setSpecular(tinygltf::Material& tmat, const KHR_materials_specular& specular);
KHR_materials_clearcoat    getClearcoat(const tinygltf::Material& tmat);
void                       setClearcoat(tinygltf::Material& tmat, const KHR_materials_clearcoat& clearcoat);
KHR_materials_sheen        getSheen(const tinygltf::Material& tmat);
void                       setSheen(tinygltf::Material& tmat, const KHR_materials_sheen& sheen);
KHR_materials_transmission getTransmission(const tinygltf::Material& tmat);
void                       setTransmission(tinygltf::Material& tmat, const KHR_materials_transmission& transmission);
KHR_materials_anisotropy   getAnisotropy(const tinygltf::Material& tmat);
void                       setAnisotropy(tinygltf::Material& tmat, const KHR_materials_anisotropy& anisotropy);
KHR_materials_ior          getIor(const tinygltf::Material& tmat);
void                       setIor(tinygltf::Material& tmat, const KHR_materials_ior& ior);
KHR_materials_volume       getVolume(const tinygltf::Material& tmat);
void                       setVolume(tinygltf::Material& tmat, const KHR_materials_volume& volume);
KHR_materials_scatter      getScatter(const tinygltf::Material& tmat);
void                       setScatter(tinygltf::Material& tmat, const KHR_materials_scatter& scatter);
KHR_materials_displacement getDisplacement(const tinygltf::Material& tmat);
void                       setDisplacement(tinygltf::Material& tmat, const KHR_materials_displacement& displacement);
KHR_materials_emissive_strength getEmissiveStrength(const tinygltf::Material& tmat);
void setEmissiveStrength(tinygltf::Material& tmat, const KHR_materials_emissive_strength& emissiveStrength);

// Constant emissive radiance of a material: emissiveFactor * emissiveStrength. An emissive
// texture is not part of it (the shader multiplies this radiance by the texture at the sampled point).
// Returns vec3(0) when the material does not emit. Single source of truth for "is this an emissive area
// light" -- used by the GPU emitter upload and the CPU-side emitter transform tracking.
glm::vec3                 getConstantEmissiveRadiance(const tinygltf::Material& tmat);
KHR_materials_iridescence getIridescence(const tinygltf::Material& tmat);
void                      setIridescence(tinygltf::Material& tmat, const KHR_materials_iridescence& iridescence);
KHR_materials_dispersion  getDispersion(const tinygltf::Material& tmat);
void                      setDispersion(tinygltf::Material& tmat, const KHR_materials_dispersion& dispersion);
KHR_materials_pbrSpecularGlossiness getPbrSpecularGlossiness(const tinygltf::Material& tmat);
void setPbrSpecularGlossiness(tinygltf::Material& tmat, const KHR_materials_pbrSpecularGlossiness& dispersion);
KHR_materials_diffuse_transmission getDiffuseTransmission(const tinygltf::Material& tmat);
void setDiffuseTransmission(tinygltf::Material& tmat, const KHR_materials_diffuse_transmission& diffuseTransmission);
KHR_materials_retroreflection getRetroreflection(const tinygltf::Material& tmat);
void                          setRetroreflection(tinygltf::Material& tmat, const KHR_materials_retroreflection& retro);
EXT_DLSS_NR                   getExtDlssNr(const tinygltf::Material& tmat);
void                          setExtDlssNr(tinygltf::Material& tmat, const EXT_DLSS_NR& ext);


template <typename T>
inline KHR_texture_transform getTextureTransform(const T& tinfo)
{
  KHR_texture_transform gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tinfo.extensions, KHR_TEXTURE_TRANSFORM_EXTENSION_NAME))
  {
    tinygltf::utils::getArrayValue(*ext, "offset", gmat.offset);
    tinygltf::utils::getArrayValue(*ext, "scale", gmat.scale);
    tinygltf::utils::getValue(*ext, "rotation", gmat.rotation);
    tinygltf::utils::getValue(*ext, "texCoord", gmat.texCoord);

    gmat.updateTransform();
  }
  return gmat;
}

// True when this texture binding carries a KHR_texture_transform (i.e. a non-identity transform is
// explicitly present). Absence means identity.
template <typename T>
inline bool hasTextureTransform(const T& tinfo)
{
  return tinygltf::utils::findExtension(tinfo.extensions, KHR_TEXTURE_TRANSFORM_EXTENSION_NAME) != nullptr;
}

// Write offset / rotation / scale into the binding's KHR_texture_transform (creating it if absent).
// texCoord is intentionally not written: this renderer selects the UV set from the binding's own
// texCoord (see getTextureInfoImpl in gltf_material_cache.cpp), so the extension's texCoord is unused.
template <typename T>
inline void setTextureTransform(T& tinfo, const KHR_texture_transform& tt)
{
  tinygltf::Value& ext    = tinygltf::utils::ensureExtension(tinfo.extensions, KHR_TEXTURE_TRANSFORM_EXTENSION_NAME);
  glm::vec2        offset = tt.offset;
  glm::vec2        scale  = tt.scale;
  tinygltf::utils::setArrayValue(ext, "offset", 2, glm::value_ptr(offset));
  tinygltf::utils::setValue(ext, "rotation", tt.rotation);
  tinygltf::utils::setArrayValue(ext, "scale", 2, glm::value_ptr(scale));
}

// Drop the KHR_texture_transform from this binding (reverts to identity).
template <typename T>
inline void removeTextureTransform(T& tinfo)
{
  tinfo.extensions.erase(KHR_TEXTURE_TRANSFORM_EXTENSION_NAME);
}

/*-------------------------------------------------------------------------------------------------
## Function `getTextureImageIndex`
> Effective glTF image index for a texture: `texture.source`, overridden by extension `source`
> when present (`EXT_texture_webp`, `MSFT_texture_dds`, `KHR_texture_basisu`). If several apply,
> the last listed extension wins (same order as the implementation).
-------------------------------------------------------------------------------------------------*/
int getTextureImageIndex(const tinygltf::Texture& texture);

/*-------------------------------------------------------------------------------------------------
## Function `hasTextureImageSourceOverride`
> True when `getTextureImageIndex()` would return an extension's `source` rather than the base
> `texture.source` field (i.e. one of `EXT_texture_webp` / `MSFT_texture_dds` / `KHR_texture_basisu`
> is present). Editors that write `texture.source` directly should gate on this first -- the write
> would have no visible effect while an override extension is active.
-------------------------------------------------------------------------------------------------*/
bool hasTextureImageSourceOverride(const tinygltf::Texture& texture);

/*-------------------------------------------------------------------------------------------------
## Function `parsePointerIndexAndRest`
> Parses the integer segment starting at `path[start]`, up to the next '/' or the end of the
> string - the common "/prefix/<index>/rest..." shape JSON-Pointer-based resource addressing uses
> throughout this codebase (`KHR_animation_pointer`'s `AnimationPointerSystem`,
> `KHR_interactivity`'s `ScenePointerResolver`). Returns `{-1, {}}` if the segment isn't a valid,
> fully-consumed (possibly negative) integer. `rest` is the remaining sub-path from the terminating
> '/' onward (e.g. `"/translation"`), or empty if nothing follows.
-------------------------------------------------------------------------------------------------*/
std::pair<int, std::string> parsePointerIndexAndRest(const std::string& path, size_t start);

/*-------------------------------------------------------------------------------------------------
## Function `isBoolAnimationPointerPath`
> True for the small set of glTF Object Model pointer paths whose value is boolean but which
> `AnimationPointerSystem`'s shadow tree otherwise only stores as a plain animatable number
> (`.../visible` from `KHR_node_visibility`, `.../selectable` from `KHR_node_selectability`,
> `.../hoverable` from `KHR_node_hoverability`) - callers writing a bool through that shadow tree
> (`KHR_interactivity`'s `pointer/set`, `KHR_animation_pointer` channels) must special-case these
> paths to store a JSON boolean rather than a bare 0.0/1.0 number, or the later sync back into the
> `tinygltf::Model` extension (a `Get<bool>()` read) silently sees the wrong type and reads false.
-------------------------------------------------------------------------------------------------*/
bool isBoolAnimationPointerPath(const std::string& path);

/*-------------------------------------------------------------------------------------------------
## Function `getTextureImageSources`
> All distinct backing-image indices a texture *serializes*: the core `texture.source` plus any
> extension `source` (`EXT_texture_webp` / `MSFT_texture_dds` / `KHR_texture_basisu`). Unlike
> `getTextureImageIndex` (which returns only the effective one), this is what image ref-counting must
> use so a fallback `source` still counts as in-use when an override image is present.
-------------------------------------------------------------------------------------------------*/
std::vector<int> getTextureImageSources(const tinygltf::Texture& texture);

/*-------------------------------------------------------------------------------------------------
## Function `getTextureUiLabel`
> Short label for texture pickers / lists (texture name, else backing image name, else fallback).
> Uses `getTextureImageIndex` so WebP / DDS / BasisU textures resolve to the correct image.
-------------------------------------------------------------------------------------------------*/
std::string getTextureUiLabel(const tinygltf::Model& model, int textureIndex);

/*-------------------------------------------------------------------------------------------------
## Function `remapTextureExtensionImageSources`
> Rewrites `source` inside `EXT_texture_webp`, `MSFT_texture_dds`, and `KHR_texture_basisu` using
> the same index mapping as `texture.source` (compaction, and appending a merged model's textures).
> A source past the end of `imageRemap` is invalid and becomes -1.
-------------------------------------------------------------------------------------------------*/
void remapTextureExtensionImageSources(tinygltf::Texture& texture, const std::vector<int>& imageRemap);

/*-------------------------------------------------------------------------------------------------
> Retrieves the visibility of a node: the core glTF 2.1 `node.visible`. `KHR_node_visibility` is
promoted into it when a file loads (`promoteNodeVisibility`), so the extension never reaches the model.

Does not search up the node hierarchy, so e.g. if node A points to node B and
node A is set to invisible and node B is set to visible, then
`getNodeVisibility(B)` will return `KHR_node_visibility{true}` even though
node B would not be visible due to node A.
-------------------------------------------------------------------------------------------------*/
KHR_node_visibility getNodeVisibility(const tinygltf::Node& node);
void                setNodeVisibility(tinygltf::Node& node, const KHR_node_visibility& visibility);

/*-------------------------------------------------------------------------------------------------
> Moves every node's `KHR_node_visibility` into `node.visible`, then drops the extension from the
node and from `extensionsUsed` / `extensionsRequired`. Run once per loaded model.
-------------------------------------------------------------------------------------------------*/
void promoteNodeVisibility(tinygltf::Model& model);

/*-------------------------------------------------------------------------------------------------
> Moves every material's `KHR_materials_emissive_strength` into the core `material.emissiveStrength`
(glTF 2.1) and drops the extension, as `promoteNodeVisibility` does for nodes. Run once per loaded
model. `getEmissiveStrength` reads the core property.
-------------------------------------------------------------------------------------------------*/
void promoteEmissiveStrength(tinygltf::Model& model);

/*-------------------------------------------------------------------------------------------------
> For a file saved as glTF 2.1: writes what Khronos MR 19 promoted to core instead of its extension.
`EXT_texture_webp` becomes `texture.source` plus `image.mimeType` (kept when the texture has a
fallback `source`), and `KHR_mesh_quantization` leaves `extensionsUsed` / `extensionsRequired`.
Run on the copy being saved, before `syncExtensionsUsed`.
-------------------------------------------------------------------------------------------------*/
void demotePromotedExtensions(tinygltf::Model& model);

/*-------------------------------------------------------------------------------------------------
> Rewrites every stored `KHR_animation_pointer` target to its canonical path (`canonicalPointerPath`).
Run once per loaded model, after the promote functions above.
-------------------------------------------------------------------------------------------------*/
void promoteAnimationPointers(tinygltf::Model& model);

/*-------------------------------------------------------------------------------------------------
> Rewrites the legacy pointer `/nodes/N/extensions/KHR_node_visibility/visible` to the core
`/nodes/N/visible`, and `/materials/N/extensions/KHR_materials_emissive_strength/emissiveStrength` to
`/materials/N/emissiveStrength`; any other path is returned unchanged.
-------------------------------------------------------------------------------------------------*/
std::string canonicalPointerPath(const std::string& path);

/*-------------------------------------------------------------------------------------------------
> Retrieves the hoverability of a node using `KHR_node_hoverability`.

Like `getNodeVisibility`, this only reads the flag on the node itself and does
not walk the hierarchy; the spec's cascade rule (an ancestor with
`hoverable:false` disables the whole subtree) must be applied by the caller.
-------------------------------------------------------------------------------------------------*/
KHR_node_hoverability getNodeHoverability(const tinygltf::Node& node);
void                  setNodeHoverability(tinygltf::Node& node, const KHR_node_hoverability& hoverability);

/*-------------------------------------------------------------------------------------------------
> Retrieves the selectability of a node using `KHR_node_selectability`.

Like `getNodeVisibility`, this only reads the flag on the node itself and does
not walk the hierarchy; the spec's cascade rule (an ancestor with
`selectable:false` disables the whole subtree) must be applied by the caller.
-------------------------------------------------------------------------------------------------*/
KHR_node_selectability getNodeSelectability(const tinygltf::Node& node);
void                   setNodeSelectability(tinygltf::Node& node, const KHR_node_selectability& selectability);

/*-------------------------------------------------------------------------------------------------
## Function `getNodeShadowCasting` / `setNodeShadowCasting`
> Reads / writes `NV_node_shadow_casting` on one node. It applies to that node's own mesh only;
there is no cascade to children.
-------------------------------------------------------------------------------------------------*/
NV_node_shadow_casting getNodeShadowCasting(const tinygltf::Node& node);
void                   setNodeShadowCasting(tinygltf::Node& node, const NV_node_shadow_casting& shadowCasting);

/*-------------------------------------------------------------------------------------------------
## Function `getIesProfiles` / `getNodeIesLight` / `setNodeIesLight`
> EXT_lights_ies: `getIesProfiles` returns the root-level photometric-profile list
> (`extensions.EXT_lights_ies.lights[]`); `getNodeIesLight` returns the per-node reference
> into that list, or `{light: -1}` if the node has none; `setNodeIesLight` writes `multiplier`
> and `color` back (the `light` index is immutable — it refers to the loaded profile array).
-------------------------------------------------------------------------------------------------*/
std::vector<EXT_lights_ies_profile> getIesProfiles(const tinygltf::Model& model);
EXT_lights_ies_ref                  getNodeIesLight(const tinygltf::Node& node);
void                                setNodeIesLight(tinygltf::Node& node, const EXT_lights_ies_ref& ref);


/*-------------------------------------------------------------------------------------------------
## Function `createTangentAttribute`
 Create a tangent attribute for the primitive
-------------------------------------------------------------------------------------------------*/
void createTangentAttribute(tinygltf::Model& model, tinygltf::Primitive& primitive);

/*-------------------------------------------------------------------------------------------------
## Function `simpleCreateTangents`
Compute tangents based on the texture coordinates, using also position and normal attributes
-------------------------------------------------------------------------------------------------*/
void simpleCreateTangents(tinygltf::Model& model, tinygltf::Primitive& primitive);

/*------------------------------------------------------------------------------------------------*/
bool getMeshoptCompression(const tinygltf::BufferView& bview, KHR_meshopt_compression& mcomp);

/*-------------------------------------------------------------------------------------------------
## Function `syncExtensionsUsed`
> Reconciles the top-level `extensionsUsed` / `extensionsRequired` arrays with the extensions
> actually present in the model, per the glTF 2.0 "Specifying Extensions" rules.

Call before serializing (e.g. in `Scene::save()`), since tinygltf writes these arrays verbatim.

Behavior is intentionally asymmetric:
- `extensionsUsed` is recomputed from every object's `extensions` map (materials, texture infos,
  nodes, primitives, textures, animations, ...): missing names are added, stale names are dropped.
- `extensionsRequired` is preserved as authored and never grown -- "required" is a semantic
  judgment that cannot be derived from the data. Author-declared required names are also forced
  into `extensionsUsed` so the spec invariant `extensionsRequired` ⊆ `extensionsUsed` always holds,
  and footprint-less required extensions (e.g. `KHR_mesh_quantization`, which has no `extensions`
  entry anywhere) are not lost.
-------------------------------------------------------------------------------------------------*/
void syncExtensionsUsed(tinygltf::Model& model);


//--------------------------------------------------------------------------------------------------
// tinygltf::Value <-> nlohmann::json.
//
// The two are the same shape -- object, array, string, number, bool -- and tinygltf carries the
// second internally, but offers no conversion: it will only serialize a Value as part of a whole
// glTF document. Anything handling an extension's Value on its own needs these.
//
// Two callers so far, for opposite reasons. `sky_preset` writes one entry of an extension out as a
// file of its own; `AnimationPointerSystem` writes a JSON mirror back over a document-level
// extension after a pointer wrote into it.
//
// Integers stay integers rather than becoming doubles. An extension's counts and indices are
// written into files people open and edit, and `4.0` where `4` belongs reads as a mistake.
nlohmann::json  valueToJson(const tinygltf::Value& value);
tinygltf::Value valueFromJson(const nlohmann::json& json);

}  // namespace utils

}  // namespace tinygltf
