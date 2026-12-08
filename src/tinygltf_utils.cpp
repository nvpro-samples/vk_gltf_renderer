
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
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION
 * SPDX-License-Identifier: Apache-2.0
 */

//
// Utility functions for working with tinygltf models. Provides helpers
// for extension parsing (KHR_materials_*), morph target processing,
// mesh attribute access, normal/tangent recomputation, and other
// common operations on glTF model data.
//

#include "tinygltf_utils.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_set>

#include <glm/gtx/norm.hpp>
#include "nvutils/logger.hpp"
#include "nvutils/parallel_work.hpp"

#include "nvshaders/functions.h.slang"

namespace {

// Texture extensions that store the backing image index in `source` (see `getTextureImageIndex`).
const char* const kTextureImageSourceExtensionNames[] = {
    EXT_TEXTURE_WEBP_EXTENSION_NAME,
    MSFT_TEXTURE_DDS_NAME,
    KHR_TEXTURE_BASISU_EXTENSION_NAME,
};

// Recursively records extension names nested inside an extension's raw JSON value. This catches
// extensions living on extension-owned TextureInfo slots (e.g. KHR_texture_transform on a
// clearcoat/sheen/transmission texture), which are stored as opaque JSON inside mat.extensions[...]
// and are therefore invisible to a walk of the typed ExtensionMap members alone.
void collectNestedExtensionNames(const tinygltf::Value&           value,
                                 std::vector<std::string>&        discovered,
                                 std::unordered_set<std::string>& discoveredSet)
{
  if(value.IsObject())
  {
    for(const std::string& key : value.Keys())
    {
      const tinygltf::Value& child = value.Get(key);
      if(key == "extensions" && child.IsObject())
      {
        for(const std::string& extName : child.Keys())
        {
          if(discoveredSet.insert(extName).second)
            discovered.push_back(extName);
        }
      }
      collectNestedExtensionNames(child, discovered, discoveredSet);
    }
  }
  else if(value.IsArray())
  {
    for(size_t i = 0; i < value.ArrayLen(); i++)
      collectNestedExtensionNames(value.Get(i), discovered, discoveredSet);
  }
}

}  // namespace

KHR_materials_displacement tinygltf::utils::getDisplacement(const tinygltf::Material& tmat)
{
  KHR_materials_displacement gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_DISPLACEMENT_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "displacementGeometryTexture", gmat.displacementGeometryTexture);
    tinygltf::utils::getValue(*ext, "displacementGeometryFactor", gmat.displacementGeometryFactor);
    tinygltf::utils::getValue(*ext, "displacementGeometryOffset", gmat.displacementGeometryOffset);
  }
  return gmat;
}

void tinygltf::utils::setDisplacement(tinygltf::Material& tmat, const KHR_materials_displacement& displacement)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_DISPLACEMENT_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "displacementGeometryTexture", displacement.displacementGeometryTexture);
  tinygltf::utils::setValue(ext, "displacementGeometryFactor", displacement.displacementGeometryFactor);
  tinygltf::utils::setValue(ext, "displacementGeometryOffset", displacement.displacementGeometryOffset);
}

KHR_materials_emissive_strength tinygltf::utils::getEmissiveStrength(const tinygltf::Material& tmat)
{
  return KHR_materials_emissive_strength{static_cast<float>(tmat.emissiveStrength)};
}

void tinygltf::utils::setEmissiveStrength(tinygltf::Material& tmat, const KHR_materials_emissive_strength& emissiveStrength)
{
  tmat.emissiveStrength = emissiveStrength.emissiveStrength;
}

void tinygltf::utils::promoteEmissiveStrength(tinygltf::Model& model)
{
  for(size_t m = 0; m < model.materials.size(); m++)
  {
    tinygltf::Material&              material = model.materials[m];
    tinygltf::ExtensionMap::iterator it = material.extensions.find(KHR_MATERIALS_EMISSIVE_STRENGTH_EXTENSION_NAME);
    if(it == material.extensions.end())
      continue;
    // PROVISIONAL(Khronos MR 19): when a material has both, the extension wins, so a 2.0 reader
    // shows the same thing. The extension is dropped here, which removes the ambiguity.
    double strength = 1.0;
    tinygltf::utils::getValue(it->second, "emissiveStrength", strength);
    material.emissiveStrength = strength;
    material.extensions.erase(it);
  }
  std::erase(model.extensionsUsed, KHR_MATERIALS_EMISSIVE_STRENGTH_EXTENSION_NAME);
  std::erase(model.extensionsRequired, KHR_MATERIALS_EMISSIVE_STRENGTH_EXTENSION_NAME);
}

glm::vec3 tinygltf::utils::getConstantEmissiveRadiance(const tinygltf::Material& tmat)
{
  glm::vec3 radiance(0.0f);
  if(tmat.emissiveFactor.size() == 3)
    radiance = glm::make_vec3<double>(tmat.emissiveFactor.data());
  return radiance * getEmissiveStrength(tmat).emissiveStrength;
}


KHR_materials_volume tinygltf::utils::getVolume(const tinygltf::Material& tmat)
{
  KHR_materials_volume gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_VOLUME_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "thicknessFactor", gmat.thicknessFactor);
    tinygltf::utils::getValue(*ext, "thicknessTexture", gmat.thicknessTexture);
    tinygltf::utils::getValue(*ext, "attenuationDistance", gmat.attenuationDistance);
    tinygltf::utils::getArrayValue(*ext, "attenuationColor", gmat.attenuationColor);
  }
  return gmat;
}

void tinygltf::utils::setVolume(tinygltf::Material& tmat, const KHR_materials_volume& volume)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_VOLUME_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "thicknessFactor", volume.thicknessFactor);
  tinygltf::utils::setValue(ext, "thicknessTexture", volume.thicknessTexture);
  tinygltf::utils::setValue(ext, "attenuationDistance", volume.attenuationDistance);
  tinygltf::utils::setArrayValue(ext, "attenuationColor", 3, glm::value_ptr(volume.attenuationColor));
}

KHR_materials_scatter tinygltf::utils::getScatter(const tinygltf::Material& tmat)
{
  KHR_materials_scatter gmat;
  // Prefer the current extension name; fall back to the earlier draft name.
  const tinygltf::Value* ext    = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_SCATTER_EXTENSION_NAME);
  bool                   legacy = false;
  if(!ext)
  {
    ext    = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_VOLUME_SCATTER_EXTENSION_NAME);
    legacy = (ext != nullptr);
  }
  if(ext)
  {
    // The earlier KHR_materials_volume_scatter draft had no scatterStrengthFactor: scattering was
    // always at full strength. Default legacy assets to 1.0 (they still render as authored, e.g.
    // ScatteringSkull) while new KHR_materials_scatter assets default to 0.0 per spec.
    gmat.scatterStrengthFactor = legacy ? 1.0f : 0.0f;
    // ...and its multiscatterColor defaulted to black, which is what turned scattering off there.
    if(legacy)
      gmat.multiscatterColorFactor = glm::vec3(0.0f);
    tinygltf::utils::getValue(*ext, "scatterStrengthFactor", gmat.scatterStrengthFactor);
    gmat.scatterStrengthFactor = std::clamp(gmat.scatterStrengthFactor, 0.0f, 1.0f);
    tinygltf::utils::getValue(*ext, "scatterStrengthTexture", gmat.scatterStrengthTexture);
    tinygltf::utils::getArrayValue(*ext, "multiscatterColorFactor", gmat.multiscatterColorFactor);
    tinygltf::utils::getValue(*ext, "multiscatterColorTexture", gmat.multiscatterColorTexture);
    tinygltf::utils::getValue(*ext, "scatterAnisotropy", gmat.scatterAnisotropy);
    gmat.scatterAnisotropy = std::clamp(gmat.scatterAnisotropy, -0.999f, 0.999f);

    // Earlier draft used "multiscatterColor" instead of "multiscatterColorFactor".
    if(ext->Has("multiscatterColor"))
    {
      tinygltf::utils::getArrayValue(*ext, "multiscatterColor", gmat.multiscatterColorFactor);
    }
  }
  return gmat;
}

void tinygltf::utils::setScatter(tinygltf::Material& tmat, const KHR_materials_scatter& scatter)
{
  // Writing always migrates to the current extension name.
  tmat.extensions.erase(KHR_MATERIALS_VOLUME_SCATTER_EXTENSION_NAME);
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_SCATTER_EXTENSION_NAME);

  // An unassigned texture must not be written as "index": -1; drop the whole property instead, so
  // clearing a texture slot in the Inspector removes it from the saved asset.
  auto setOrEraseTexture = [&ext](const char* key, const tinygltf::TextureInfo& info) {
    if(info.index > -1)
      tinygltf::utils::setValue(ext, key, info);
    else
      ext.Get<tinygltf::Value::Object>().erase(key);
  };

  tinygltf::utils::setValue(ext, "scatterStrengthFactor", scatter.scatterStrengthFactor);
  setOrEraseTexture("scatterStrengthTexture", scatter.scatterStrengthTexture);
  tinygltf::utils::setArrayValue(ext, "multiscatterColorFactor", 3, glm::value_ptr(scatter.multiscatterColorFactor));
  setOrEraseTexture("multiscatterColorTexture", scatter.multiscatterColorTexture);
  tinygltf::utils::setValue(ext, "scatterAnisotropy", scatter.scatterAnisotropy);
}

KHR_materials_unlit tinygltf::utils::getUnlit(const tinygltf::Material& tmat)
{
  KHR_materials_unlit gmat;
  if(tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_UNLIT_EXTENSION_NAME))
  {
    gmat.active = 1;
  }
  return gmat;
}

void tinygltf::utils::setUnlit(tinygltf::Material& tmat, const KHR_materials_unlit& unlit)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_UNLIT_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "unlit", true);
}


KHR_materials_specular tinygltf::utils::getSpecular(const tinygltf::Material& tmat)
{
  KHR_materials_specular gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_SPECULAR_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "specularFactor", gmat.specularFactor);
    tinygltf::utils::getValue(*ext, "specularTexture", gmat.specularTexture);
    tinygltf::utils::getArrayValue(*ext, "specularColorFactor", gmat.specularColorFactor);
    tinygltf::utils::getValue(*ext, "specularColorTexture", gmat.specularColorTexture);
  }
  return gmat;
}

void tinygltf::utils::setSpecular(tinygltf::Material& tmat, const KHR_materials_specular& specular)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_SPECULAR_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "specularFactor", specular.specularFactor);
  tinygltf::utils::setValue(ext, "specularTexture", specular.specularTexture);
  tinygltf::utils::setValue(ext, "specularColorTexture", specular.specularColorTexture);
  tinygltf::utils::setArrayValue(ext, "specularColorFactor", 3, glm::value_ptr(specular.specularColorFactor));
}


KHR_materials_clearcoat tinygltf::utils::getClearcoat(const tinygltf::Material& tmat)
{
  KHR_materials_clearcoat gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_CLEARCOAT_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "clearcoatFactor", gmat.factor);
    tinygltf::utils::getValue(*ext, "clearcoatTexture", gmat.texture);
    tinygltf::utils::getValue(*ext, "clearcoatRoughnessFactor", gmat.roughnessFactor);
    tinygltf::utils::getValue(*ext, "clearcoatRoughnessTexture", gmat.roughnessTexture);
    tinygltf::utils::getValue(*ext, "clearcoatNormalTexture", gmat.normalTexture);
  }
  return gmat;
}

void tinygltf::utils::setClearcoat(tinygltf::Material& tmat, const KHR_materials_clearcoat& clearcoat)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_CLEARCOAT_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "clearcoatFactor", clearcoat.factor);
  tinygltf::utils::setValue(ext, "clearcoatRoughnessFactor", clearcoat.roughnessFactor);
  tinygltf::utils::setValue(ext, "clearcoatTexture", clearcoat.texture);
  tinygltf::utils::setValue(ext, "clearcoatRoughnessTexture", clearcoat.roughnessTexture);
  tinygltf::utils::setValue(ext, "clearcoatNormalTexture", clearcoat.normalTexture);
}

KHR_materials_sheen tinygltf::utils::getSheen(const tinygltf::Material& tmat)
{
  KHR_materials_sheen gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_SHEEN_EXTENSION_NAME))
  {
    tinygltf::utils::getArrayValue(*ext, "sheenColorFactor", gmat.sheenColorFactor);
    tinygltf::utils::getValue(*ext, "sheenColorTexture", gmat.sheenColorTexture);
    tinygltf::utils::getValue(*ext, "sheenRoughnessFactor", gmat.sheenRoughnessFactor);
    tinygltf::utils::getValue(*ext, "sheenRoughnessTexture", gmat.sheenRoughnessTexture);
  }
  return gmat;
}

void tinygltf::utils::setSheen(tinygltf::Material& tmat, const KHR_materials_sheen& sheen)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_SHEEN_EXTENSION_NAME);
  tinygltf::utils::setArrayValue(ext, "sheenColorFactor", 3, glm::value_ptr(sheen.sheenColorFactor));
  tinygltf::utils::setValue(ext, "sheenColorTexture", sheen.sheenColorTexture);
  tinygltf::utils::setValue(ext, "sheenRoughnessFactor", sheen.sheenRoughnessFactor);
  tinygltf::utils::setValue(ext, "sheenRoughnessTexture", sheen.sheenRoughnessTexture);
}


KHR_materials_transmission tinygltf::utils::getTransmission(const tinygltf::Material& tmat)
{
  KHR_materials_transmission gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_TRANSMISSION_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "transmissionFactor", gmat.factor);
    tinygltf::utils::getValue(*ext, "transmissionTexture", gmat.texture);
  }
  return gmat;
}

void tinygltf::utils::setTransmission(tinygltf::Material& tmat, const KHR_materials_transmission& transmission)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_TRANSMISSION_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "transmissionFactor", transmission.factor);
  tinygltf::utils::setValue(ext, "transmissionTexture", transmission.texture);
}

KHR_materials_anisotropy tinygltf::utils::getAnisotropy(const tinygltf::Material& tmat)
{
  KHR_materials_anisotropy gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_ANISOTROPY_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "anisotropyStrength", gmat.anisotropyStrength);
    tinygltf::utils::getValue(*ext, "anisotropyRotation", gmat.anisotropyRotation);
    tinygltf::utils::getValue(*ext, "anisotropyTexture", gmat.anisotropyTexture);
  }
  return gmat;
}

void tinygltf::utils::setAnisotropy(tinygltf::Material& tmat, const KHR_materials_anisotropy& anisotropy)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_ANISOTROPY_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "anisotropyStrength", anisotropy.anisotropyStrength);
  tinygltf::utils::setValue(ext, "anisotropyRotation", anisotropy.anisotropyRotation);
  tinygltf::utils::setValue(ext, "anisotropyTexture", anisotropy.anisotropyTexture);
}

KHR_materials_ior tinygltf::utils::getIor(const tinygltf::Material& tmat)
{
  KHR_materials_ior gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_IOR_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "ior", gmat.ior);
  }
  return gmat;
}

void tinygltf::utils::setIor(tinygltf::Material& tmat, const KHR_materials_ior& ior)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_IOR_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "ior", ior.ior);
}


KHR_materials_iridescence tinygltf::utils::getIridescence(const tinygltf::Material& tmat)
{
  KHR_materials_iridescence gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_IRIDESCENCE_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "iridescenceFactor", gmat.iridescenceFactor);
    tinygltf::utils::getValue(*ext, "iridescenceTexture", gmat.iridescenceTexture);
    tinygltf::utils::getValue(*ext, "iridescenceIor", gmat.iridescenceIor);
    tinygltf::utils::getValue(*ext, "iridescenceThicknessMinimum", gmat.iridescenceThicknessMinimum);
    tinygltf::utils::getValue(*ext, "iridescenceThicknessMaximum", gmat.iridescenceThicknessMaximum);
    tinygltf::utils::getValue(*ext, "iridescenceThicknessTexture", gmat.iridescenceThicknessTexture);
  }
  return gmat;
}

void tinygltf::utils::setIridescence(tinygltf::Material& tmat, const KHR_materials_iridescence& iridescence)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_IRIDESCENCE_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "iridescenceFactor", iridescence.iridescenceFactor);
  tinygltf::utils::setValue(ext, "iridescenceTexture", iridescence.iridescenceTexture);
  tinygltf::utils::setValue(ext, "iridescenceIor", iridescence.iridescenceIor);
  tinygltf::utils::setValue(ext, "iridescenceThicknessMinimum", iridescence.iridescenceThicknessMinimum);
  tinygltf::utils::setValue(ext, "iridescenceThicknessMaximum", iridescence.iridescenceThicknessMaximum);
  tinygltf::utils::setValue(ext, "iridescenceThicknessTexture", iridescence.iridescenceThicknessTexture);
}


KHR_materials_dispersion tinygltf::utils::getDispersion(const tinygltf::Material& tmat)
{
  KHR_materials_dispersion gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_DISPERSION_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "dispersion", gmat.dispersion);
  }
  return gmat;
}

void tinygltf::utils::setDispersion(tinygltf::Material& tmat, const KHR_materials_dispersion& dispersion)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_DISPERSION_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "dispersion", dispersion.dispersion);
}

KHR_materials_retroreflection tinygltf::utils::getRetroreflection(const tinygltf::Material& tmat)
{
  KHR_materials_retroreflection gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_RETROREFLECTION_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "retroreflectionFactor", gmat.retroreflectionFactor);
    tinygltf::utils::getValue(*ext, "retroreflectionTexture", gmat.retroreflectionTexture);
  }
  return gmat;
}

void tinygltf::utils::setRetroreflection(tinygltf::Material& tmat, const KHR_materials_retroreflection& retro)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_RETROREFLECTION_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "retroreflectionFactor", retro.retroreflectionFactor);
  tinygltf::utils::setValue(ext, "retroreflectionTexture", retro.retroreflectionTexture);
}

EXT_DLSS_NR tinygltf::utils::getExtDlssNr(const tinygltf::Material& tmat)
{
  EXT_DLSS_NR gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, EXT_DLSS_NR_EXTENSION_NAME))
  {
    tinygltf::utils::getArrayValue(*ext, "nrMask", gmat.nrMask);
  }
  return gmat;
}

void tinygltf::utils::setExtDlssNr(tinygltf::Material& tmat, const EXT_DLSS_NR& ext)
{
  tinygltf::Value& extVal = tinygltf::utils::ensureExtension(tmat.extensions, EXT_DLSS_NR_EXTENSION_NAME);
  tinygltf::utils::setArrayValue(extVal, "nrMask", 4, glm::value_ptr(ext.nrMask));
}

KHR_node_visibility tinygltf::utils::getNodeVisibility(const tinygltf::Node& node)
{
  return KHR_node_visibility{node.visible};
}

void tinygltf::utils::setNodeVisibility(tinygltf::Node& node, const KHR_node_visibility& visibility)
{
  node.visible = visibility.visible;
}

void tinygltf::utils::promoteNodeVisibility(tinygltf::Model& model)
{
  for(tinygltf::Node& node : model.nodes)
  {
    auto it = node.extensions.find(KHR_NODE_VISIBILITY_EXTENSION_NAME);
    if(it == node.extensions.end())
      continue;
    // When a node has both, the extension takes precedence over core `visible`, so a 2.0 reader
    // that only knows the extension shows the same thing (KHR_node_visibility true + visible false
    // is shown). The extension is dropped here, which removes the ambiguity.
    bool extVisible = true;
    tinygltf::utils::getValue(it->second, "visible", extVisible);
    node.visible = extVisible;
    node.extensions.erase(it);
  }
  std::erase(model.extensionsUsed, KHR_NODE_VISIBILITY_EXTENSION_NAME);
  std::erase(model.extensionsRequired, KHR_NODE_VISIBILITY_EXTENSION_NAME);
}

void tinygltf::utils::promoteAnimationPointers(tinygltf::Model& model)
{
  // Stored KHR_animation_pointer targets follow the promoted properties, so a saved file doesn't
  // target a removed extension (see canonicalPointerPath).
  for(size_t a = 0; a < model.animations.size(); a++)
  {
    tinygltf::Animation& animation = model.animations[a];
    for(size_t c = 0; c < animation.channels.size(); c++)
    {
      tinygltf::ExtensionMap&          targetExtensions = animation.channels[c].target_extensions;
      tinygltf::ExtensionMap::iterator ext              = targetExtensions.find("KHR_animation_pointer");
      if(ext == targetExtensions.end())
        continue;
      std::string pointer;
      tinygltf::utils::getValue(ext->second, "pointer", pointer);
      const std::string canonical = canonicalPointerPath(pointer);
      if(!pointer.empty() && canonical != pointer)
        tinygltf::utils::setValue(ext->second, "pointer", canonical);
    }
  }
}

void tinygltf::utils::demotePromotedExtensions(tinygltf::Model& model)
{
  // EXT_texture_webp: the image is referenced through texture.source and image.mimeType says WebP.
  // A texture that also has its own `source` keeps the extension: that source is the fallback image
  // and overwriting it would lose it.
  for(size_t t = 0; t < model.textures.size(); t++)
  {
    tinygltf::Texture&               texture = model.textures[t];
    tinygltf::ExtensionMap::iterator it      = texture.extensions.find(EXT_TEXTURE_WEBP_EXTENSION_NAME);
    if(it == texture.extensions.end())
      continue;
    if(texture.source >= 0)
      continue;
    int source = -1;
    tinygltf::utils::getValue(it->second, "source", source);
    if(source < 0 || source >= static_cast<int>(model.images.size()))
      continue;
    texture.source = source;
    if(model.images[source].mimeType.empty())
      model.images[source].mimeType = "image/webp";
    texture.extensions.erase(it);
  }
  // Quantized attributes need no declaration.
  std::erase(model.extensionsRequired, "KHR_mesh_quantization");
  std::erase(model.extensionsUsed, "KHR_mesh_quantization");
  // The WebP extension stays listed only while some texture still uses it (syncExtensionsUsed
  // prunes names that are no longer present, but keeps required ones).
  bool webpStillUsed = false;
  for(size_t t = 0; t < model.textures.size() && !webpStillUsed; t++)
    webpStillUsed = model.textures[t].extensions.contains(EXT_TEXTURE_WEBP_EXTENSION_NAME);
  if(!webpStillUsed)
    std::erase(model.extensionsRequired, EXT_TEXTURE_WEBP_EXTENSION_NAME);
}

std::string tinygltf::utils::canonicalPointerPath(const std::string& path)
{
  // KHR_node_visibility's pointer became the core node property.
  constexpr std::string_view kLegacy = "/extensions/KHR_node_visibility/visible";
  if(path.starts_with("/nodes/") && path.ends_with(kLegacy))
    return path.substr(0, path.size() - kLegacy.size()) + "/visible";
  // KHR_materials_emissive_strength's pointer became the core material property too.
  constexpr std::string_view kLegacyEmissive = "/extensions/KHR_materials_emissive_strength/emissiveStrength";
  if(path.starts_with("/materials/") && path.ends_with(kLegacyEmissive))
    return path.substr(0, path.size() - kLegacyEmissive.size()) + "/emissiveStrength";
  return path;
}

KHR_node_hoverability tinygltf::utils::getNodeHoverability(const tinygltf::Node& node)
{
  KHR_node_hoverability gnode;
  if(const auto* ext = tinygltf::utils::findExtension(node.extensions, KHR_NODE_HOVERABILITY_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "hoverable", gnode.hoverable);
  }
  return gnode;
}

void tinygltf::utils::setNodeHoverability(tinygltf::Node& node, const KHR_node_hoverability& hoverability)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(node.extensions, KHR_NODE_HOVERABILITY_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "hoverable", hoverability.hoverable);
}

KHR_node_selectability tinygltf::utils::getNodeSelectability(const tinygltf::Node& node)
{
  KHR_node_selectability gnode;
  if(const auto* ext = tinygltf::utils::findExtension(node.extensions, KHR_NODE_SELECTABILITY_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "selectable", gnode.selectable);
  }
  return gnode;
}

void tinygltf::utils::setNodeSelectability(tinygltf::Node& node, const KHR_node_selectability& selectability)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(node.extensions, KHR_NODE_SELECTABILITY_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "selectable", selectability.selectable);
}

NV_node_shadow_casting tinygltf::utils::getNodeShadowCasting(const tinygltf::Node& node)
{
  NV_node_shadow_casting gnode;
  if(const auto* ext = tinygltf::utils::findExtension(node.extensions, NV_NODE_SHADOW_CASTING_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "castShadows", gnode.castShadows);
  }
  return gnode;
}

void tinygltf::utils::setNodeShadowCasting(tinygltf::Node& node, const NV_node_shadow_casting& shadowCasting)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(node.extensions, NV_NODE_SHADOW_CASTING_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "castShadows", shadowCasting.castShadows);
}

std::vector<EXT_lights_ies_profile> tinygltf::utils::getIesProfiles(const tinygltf::Model& model)
{
  std::vector<EXT_lights_ies_profile> profiles;
  const auto&                         it = model.extensions.find(EXT_LIGHTS_IES_EXTENSION_NAME);
  if(it == model.extensions.end() || !it->second.Has("lights"))
    return profiles;

  const auto& lights = it->second.Get("lights");
  profiles.reserve(lights.ArrayLen());
  for(size_t i = 0; i < lights.ArrayLen(); i++)
  {
    const auto&            lightValue = lights.Get(int(i));
    EXT_lights_ies_profile profile;
    tinygltf::utils::getValue(lightValue, "uri", profile.uri);
    tinygltf::utils::getValue(lightValue, "bufferView", profile.bufferView);
    tinygltf::utils::getValue(lightValue, "mimeType", profile.mimeType);
    tinygltf::utils::getValue(lightValue, "name", profile.name);
    profiles.emplace_back(std::move(profile));
  }
  return profiles;
}

EXT_lights_ies_ref tinygltf::utils::getNodeIesLight(const tinygltf::Node& node)
{
  EXT_lights_ies_ref ref;
  if(const auto* ext = tinygltf::utils::findExtension(node.extensions, EXT_LIGHTS_IES_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "light", ref.light);
    tinygltf::utils::getValue(*ext, "multiplier", ref.multiplier);
    tinygltf::utils::getArrayValue(*ext, "color", ref.color);
  }
  return ref;
}

void tinygltf::utils::setNodeIesLight(tinygltf::Node& node, const EXT_lights_ies_ref& ref)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(node.extensions, EXT_LIGHTS_IES_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "multiplier", ref.multiplier);
  tinygltf::utils::setArrayValue(ext, "color", 3, glm::value_ptr(ref.color));
}

KHR_materials_pbrSpecularGlossiness tinygltf::utils::getPbrSpecularGlossiness(const tinygltf::Material& tmat)
{
  KHR_materials_pbrSpecularGlossiness gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS_EXTENSION_NAME))
  {
    tinygltf::utils::getArrayValue(*ext, "diffuseFactor", gmat.diffuseFactor);
    tinygltf::utils::getValue(*ext, "diffuseTexture", gmat.diffuseTexture);
    tinygltf::utils::getArrayValue(*ext, "specularFactor", gmat.specularFactor);
    tinygltf::utils::getValue(*ext, "glossinessFactor", gmat.glossinessFactor);
    tinygltf::utils::getValue(*ext, "specularGlossinessTexture", gmat.specularGlossinessTexture);
  }
  return gmat;
}

void tinygltf::utils::setPbrSpecularGlossiness(tinygltf::Material& tmat, const KHR_materials_pbrSpecularGlossiness& pbr)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_PBR_SPECULAR_GLOSSINESS_EXTENSION_NAME);
  tinygltf::utils::setArrayValue(ext, "diffuseFactor", 4, glm::value_ptr(pbr.diffuseFactor));
  tinygltf::utils::setArrayValue(ext, "specularFactor", 3, glm::value_ptr(pbr.specularFactor));
  tinygltf::utils::setValue(ext, "glossinessFactor", pbr.glossinessFactor);
  tinygltf::utils::setValue(ext, "diffuseTexture", pbr.diffuseTexture);
  tinygltf::utils::setValue(ext, "specularGlossinessTexture", pbr.specularGlossinessTexture);
}

//-------------------------------------------------------------------------------------------------
//
//


KHR_materials_diffuse_transmission tinygltf::utils::getDiffuseTransmission(const tinygltf::Material& tmat)
{
  KHR_materials_diffuse_transmission gmat;
  if(const auto* ext = tinygltf::utils::findExtension(tmat.extensions, KHR_MATERIALS_DIFFUSE_TRANSMISSION_EXTENSION_NAME))
  {
    tinygltf::utils::getValue(*ext, "diffuseTransmissionFactor", gmat.diffuseTransmissionFactor);
    tinygltf::utils::getValue(*ext, "diffuseTransmissionTexture", gmat.diffuseTransmissionTexture);
    tinygltf::utils::getArrayValue(*ext, "diffuseTransmissionColorFactor", gmat.diffuseTransmissionColorFactor);
    tinygltf::utils::getValue(*ext, "diffuseTransmissionColorTexture", gmat.diffuseTransmissionColorTexture);
  }
  return gmat;
}

void tinygltf::utils::setDiffuseTransmission(tinygltf::Material& tmat, const KHR_materials_diffuse_transmission& diffuseTransmission)
{
  tinygltf::Value& ext = tinygltf::utils::ensureExtension(tmat.extensions, KHR_MATERIALS_DIFFUSE_TRANSMISSION_EXTENSION_NAME);
  tinygltf::utils::setValue(ext, "diffuseTransmissionFactor", diffuseTransmission.diffuseTransmissionFactor);
  tinygltf::utils::setValue(ext, "diffuseTransmissionTexture", diffuseTransmission.diffuseTransmissionTexture);
  tinygltf::utils::setArrayValue(ext, "diffuseTransmissionColorFactor", 3,
                                 glm::value_ptr(diffuseTransmission.diffuseTransmissionColorFactor));
  tinygltf::utils::setValue(ext, "diffuseTransmissionColorTexture", diffuseTransmission.diffuseTransmissionColorTexture);
}

//-------------------------------------------------------------------------------------------------
//
//

bool tinygltf::utils::getMeshoptCompression(const tinygltf::BufferView& bview, KHR_meshopt_compression& mcomp)
{
  mcomp = {};

  // Support both KHR and EXT variants of meshopt compression (identical data format)
  const char* extName = nullptr;
  if(tinygltf::utils::hasElementName(bview.extensions, KHR_MESHOPT_COMPRESSION_EXTENSION_NAME))
  {
    extName = KHR_MESHOPT_COMPRESSION_EXTENSION_NAME;
  }
  else if(tinygltf::utils::hasElementName(bview.extensions, EXT_MESHOPT_COMPRESSION_EXTENSION_NAME))
  {
    extName = EXT_MESHOPT_COMPRESSION_EXTENSION_NAME;
  }

  if(extName)
  {
    const tinygltf::Value& ext = tinygltf::utils::getElementValue(bview.extensions, extName);
    tinygltf::utils::getValue(ext, "buffer", mcomp.buffer);
    int64_t byteOffset{0};
    int64_t byteLength{0};
    int64_t byteStride{0};
    int64_t count{0};
    tinygltf::utils::getValue(ext, "byteOffset", byteOffset);
    tinygltf::utils::getValue(ext, "byteLength", byteLength);
    tinygltf::utils::getValue(ext, "byteStride", byteStride);
    tinygltf::utils::getValue(ext, "count", count);
    mcomp.byteOffset = size_t(byteOffset);
    mcomp.byteLength = size_t(byteLength);
    mcomp.byteStride = size_t(byteStride);
    mcomp.count      = size_t(count);

    std::string filter;
    tinygltf::utils::getValue(ext, "filter", filter);
    if(filter == "NONE")
    {
      mcomp.compressionFilter = KHR_meshopt_compression::MESHOPT_COMPRESSION_FILTER_NONE;
    }
    else if(filter == "OCTAHEDRAL")
    {
      mcomp.compressionFilter = KHR_meshopt_compression::MESHOPT_COMPRESSION_FILTER_OCTAHEDRAL;
    }
    else if(filter == "QUATERNION")
    {
      mcomp.compressionFilter = KHR_meshopt_compression::MESHOPT_COMPRESSION_FILTER_QUATERNION;
    }
    else if(filter == "EXPONENTIAL")
    {
      mcomp.compressionFilter = KHR_meshopt_compression::MESHOPT_COMPRESSION_FILTER_EXPONENTIAL;
    }
    else if(filter == "COLOR")
    {
      mcomp.compressionFilter = KHR_meshopt_compression::MESHOPT_COMPRESSION_FILTER_COLOR;
    }


    std::string mode;
    tinygltf::utils::getValue(ext, "mode", mode);
    if(mode == "ATTRIBUTES")
    {
      mcomp.compressionMode = KHR_meshopt_compression::MESHOPT_COMPRESSION_MODE_ATTRIBUTES;
    }
    else if(mode == "TRIANGLES")
    {
      mcomp.compressionMode = KHR_meshopt_compression::MESHOPT_COMPRESSION_MODE_TRIANGLES;
    }
    else if(mode == "INDICES")
    {
      mcomp.compressionMode = KHR_meshopt_compression::MESHOPT_COMPRESSION_MODE_INDICES;
    }
    return true;
  }
  return false;
}

tinygltf::Value tinygltf::utils::convertToTinygltfValue(int numElements, const float* elements)
{
  tinygltf::Value::Array result;
  result.reserve(numElements);

  for(int i = 0; i < numElements; ++i)
  {
    result.emplace_back(static_cast<double>(elements[i]));
  }

  return tinygltf::Value(std::move(result));
}

tinygltf::Value tinygltf::utils::convertToTinygltfValue(int numElements, const double* elements)
{
  tinygltf::Value::Array result;
  result.reserve(numElements);

  for(int i = 0; i < numElements; ++i)
  {
    result.emplace_back(elements[i]);
  }

  return tinygltf::Value(std::move(result));
}

void tinygltf::utils::getNodeTRS(const tinygltf::Node& node, glm::vec3& translation, glm::quat& rotation, glm::vec3& scale)
{
  // Initialize translation, rotation, and scale to default values
  translation = glm::vec3(0.0f, 0.0f, 0.0f);
  rotation    = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
  scale       = glm::vec3(1.0f, 1.0f, 1.0f);

  // Check if the node has a matrix defined
  if(node.matrix.size() == 16)
  {
    glm::mat4 matrix = glm::make_mat4(node.matrix.data());
    glm::vec3 skew;
    glm::vec4 perspective;
    glm::decompose(matrix, scale, rotation, translation, skew, perspective);
    return;
  }

  // Retrieve translation if available
  if(node.translation.size() == 3)
  {
    translation = glm::make_vec3(node.translation.data());
  }

  // Retrieve rotation if available
  if(node.rotation.size() == 4)
  {
    rotation.x = float(node.rotation[0]);
    rotation.y = float(node.rotation[1]);
    rotation.z = float(node.rotation[2]);
    rotation.w = float(node.rotation[3]);
  }

  // Retrieve scale if available
  if(node.scale.size() == 3)
  {
    scale = glm::make_vec3(node.scale.data());
  }
}

// -------------------------------------------------------------------------------------------------
// Set the TRS components of a node
// If a component is equal to the default value, it is cleared from the node
void tinygltf::utils::setNodeTRS(tinygltf::Node& node, const glm::vec3& translation, const glm::quat& rotation, const glm::vec3& scale)
{
  // Use epsilon comparisons so near-default values from floating-point decomposition are omitted.
  const float kEps = 1e-6f;

  if(!glm::all(glm::epsilonEqual(translation, glm::vec3(0.0f), kEps)))
    node.translation = {translation.x, translation.y, translation.z};
  else
    node.translation.clear();

  if(!glm::all(glm::epsilonEqual(rotation, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), kEps)))
    node.rotation = {rotation.x, rotation.y, rotation.z, rotation.w};
  else
    node.rotation.clear();

  if(!glm::all(glm::epsilonEqual(scale, glm::vec3(1.0f), kEps)))
    node.scale = {scale.x, scale.y, scale.z};
  else
    node.scale.clear();
}

glm::mat4 tinygltf::utils::getNodeMatrix(const tinygltf::Node& node)
{
  if(node.matrix.size() == 16)
  {
    return glm::make_mat4(node.matrix.data());
  }

  glm::vec3 translation;
  glm::quat rotation;
  glm::vec3 scale;
  getNodeTRS(node, translation, rotation, scale);

  return glm::translate(glm::mat4(1.0f), translation) * glm::mat4_cast(rotation) * glm::scale(glm::mat4(1.0f), scale);
}

std::string tinygltf::utils::generatePrimitiveKey(const tinygltf::Primitive& primitive)
{
  std::stringstream o;
  for(const auto& kv : primitive.attributes)
  {
    o << kv.first << ":" << kv.second << " ";
  }
  o << "indices:" << primitive.indices << " mode:" << primitive.mode;
  // Morph targets are part of the geometry: primitives over the same base accessors with other
  // targets blend to other shapes.
  for(size_t t = 0; t < primitive.targets.size(); t++)
  {
    o << " target" << t << ":";
    for(const auto& kv : primitive.targets[t])
      o << kv.first << ":" << kv.second << " ";
  }
  return o.str();
}

void tinygltf::utils::traverseSceneGraph(const tinygltf::Model&                            model,
                                         int                                               nodeID,
                                         const glm::mat4&                                  parentMat,
                                         const std::function<bool(int, const glm::mat4&)>& fctCam /*= nullptr*/,
                                         const std::function<bool(int, const glm::mat4&)>& fctLight /*= nullptr*/,
                                         const std::function<bool(int, const glm::mat4&)>& fctMesh /*= nullptr*/,
                                         const std::function<bool(int, const glm::mat4&)>& anyNode)
{
  const auto& node     = model.nodes[nodeID];
  glm::mat4   worldMat = parentMat * tinygltf::utils::getNodeMatrix(node);

  if(node.camera > -1 && fctCam && fctCam(nodeID, worldMat))
  {
    return;
  }
  // A node can carry EXT_lights_ies with no KHR_lights_punctual (per spec: EXT_lights_ies is
  // standalone). Such a node must still be dispatched to fctLight or it's silently invisible
  // to every light-consuming pass (traversal simply never reaches it as a "light" node).
  if(fctLight && (node.light > -1 || tinygltf::utils::getNodeIesLight(node).light > -1) && fctLight(nodeID, worldMat))
  {
    return;
  }
  if(node.mesh > -1 && fctMesh && fctMesh(nodeID, worldMat))
  {
    return;
  }
  if(anyNode)
  {
    anyNode(nodeID, worldMat);
  }

  for(const auto& child : node.children)
  {
    traverseSceneGraph(model, child, worldMat, fctCam, fctLight, fctMesh, anyNode);
  }
}

size_t tinygltf::utils::getVertexCount(const tinygltf::Model& model, const tinygltf::Primitive& primitive)
{
  const tinygltf::Accessor& vertexAccessor = model.accessors.at(primitive.attributes.at("POSITION"));
  return vertexAccessor.count;
}

size_t tinygltf::utils::getIndexCount(const tinygltf::Model& model, const tinygltf::Primitive& primitive)
{
  if(primitive.indices > -1)
  {
    const tinygltf::Accessor& indexAccessor = model.accessors[primitive.indices];
    return indexAccessor.count;
  }
  // Return the vertex count when no indices are present
  return getVertexCount(model, primitive);
}

std::pair<int, std::string> tinygltf::utils::parsePointerIndexAndRest(const std::string& path, size_t start)
{
  size_t end = path.find('/', start);
  if(end == std::string::npos)
    end = path.size();
  int                    index  = -1;
  std::from_chars_result result = std::from_chars(path.data() + start, path.data() + end, index);
  if(result.ec != std::errc{} || result.ptr != path.data() + end)
    return {-1, {}};
  return {index, path.substr(end)};
}

bool tinygltf::utils::isBoolAnimationPointerPath(const std::string& path)
{
  return path.ends_with("/visible") || path.ends_with("/selectable") || path.ends_with("/hoverable");
}

int tinygltf::utils::getTextureImageIndex(const tinygltf::Texture& texture)
{
  int source_image = texture.source;

  for(const char* extName : kTextureImageSourceExtensionNames)
  {
    if(hasElementName(texture.extensions, extName))
    {
      const tinygltf::Value& ext = getElementValue(texture.extensions, extName);
      getValue(ext, "source", source_image);
    }
  }

  return source_image;
}

bool tinygltf::utils::hasTextureImageSourceOverride(const tinygltf::Texture& texture)
{
  for(const char* extName : kTextureImageSourceExtensionNames)
    if(hasElementName(texture.extensions, extName))
      return true;
  return false;
}

std::vector<int> tinygltf::utils::getTextureImageSources(const tinygltf::Texture& texture)
{
  std::vector<int> sources;
  auto             add = [&sources](int idx) {
    if(idx >= 0 && std::find(sources.begin(), sources.end(), idx) == sources.end())
      sources.push_back(idx);
  };

  add(texture.source);
  for(const char* extName : kTextureImageSourceExtensionNames)
  {
    if(hasElementName(texture.extensions, extName))
    {
      const tinygltf::Value& ext = getElementValue(texture.extensions, extName);
      int                    src = -1;
      getValue(ext, "source", src);
      add(src);
    }
  }
  return sources;
}

void tinygltf::utils::remapTextureExtensionImageSources(tinygltf::Texture& texture, const std::vector<int>& imageRemap)
{
  auto safeRemap = [&imageRemap](int oldIdx) -> int {
    return oldIdx < static_cast<int>(imageRemap.size()) ? imageRemap[oldIdx] : -1;  // past the end: invalid
  };

  for(const char* extName : kTextureImageSourceExtensionNames)
  {
    auto it = texture.extensions.find(extName);
    if(it == texture.extensions.end())
      continue;
    tinygltf::Value& ext = it->second;
    if(!ext.Has("source"))
      continue;
    const int idx = ext.Get("source").GetNumberAsInt();
    if(idx >= 0)
      ext.Get<tinygltf::Value::Object>()["source"] = tinygltf::Value(safeRemap(idx));
  }
}

std::string tinygltf::utils::getTextureUiLabel(const tinygltf::Model& model, int textureIndex)
{
  if(textureIndex < 0 || textureIndex >= static_cast<int>(model.textures.size()))
    return "None";

  const tinygltf::Texture& texture = model.textures[textureIndex];
  if(!texture.name.empty())
    return texture.name + " (tex " + std::to_string(textureIndex) + ")";

  const int imageIndex = getTextureImageIndex(texture);
  if(imageIndex >= 0 && imageIndex < static_cast<int>(model.images.size()))
  {
    const tinygltf::Image& image = model.images[imageIndex];
    if(!image.name.empty())
      return image.name + " (tex " + std::to_string(textureIndex) + ")";
  }

  return "Texture " + std::to_string(textureIndex);
}

int tinygltf::utils::appendAccessor(tinygltf::Model& model,
                                    int              bufferIndex,
                                    const void*      data,
                                    size_t           dataBytes,
                                    int              componentType,
                                    int              type,
                                    size_t           count,
                                    int              target)
{
  if(bufferIndex < 0 || bufferIndex >= static_cast<int>(model.buffers.size()))
  {
    LOGE("appendAccessor: invalid bufferIndex %d (buffers=%zu)\n", bufferIndex, model.buffers.size());
    std::abort();
  }
  if(data == nullptr && dataBytes != 0)
  {
    LOGE("appendAccessor: data is nullptr but dataBytes is non-zero\n");
    std::abort();
  }

  tinygltf::Buffer& buf = model.buffers[bufferIndex];

  const size_t currentOffset = buf.data.size();
  const size_t padding       = (4 - (currentOffset % 4)) % 4;  // keep 4-byte alignment
  buf.data.resize(currentOffset + padding);
  const size_t dataOffset = buf.data.size();
  buf.data.resize(dataOffset + dataBytes);
  if(dataBytes != 0)
    std::memcpy(buf.data.data() + dataOffset, data, dataBytes);

  tinygltf::BufferView bv;
  bv.buffer         = bufferIndex;
  bv.byteOffset     = dataOffset;
  bv.byteLength     = dataBytes;
  bv.byteStride     = 0;
  bv.target         = target;
  const int bvIndex = static_cast<int>(model.bufferViews.size());
  model.bufferViews.push_back(bv);

  tinygltf::Accessor acc;
  acc.bufferView     = bvIndex;
  acc.byteOffset     = 0;
  acc.componentType  = componentType;
  acc.type           = type;
  acc.count          = count;
  const int accIndex = static_cast<int>(model.accessors.size());
  model.accessors.push_back(acc);

  return accIndex;
}

// Creating missing tangent attribute
// This is to be set when a material has normalmap, but no tangents.
void tinygltf::utils::createTangentAttribute(tinygltf::Model& model, tinygltf::Primitive& primitive)
{
  // Already have tangents
  if(primitive.attributes.find("TANGENT") != primitive.attributes.end())
  {
    return;
  }

  // Create a new TANGENT attribute
  tinygltf::Accessor tangentAccessor{};
  tangentAccessor.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
  tangentAccessor.type          = TINYGLTF_TYPE_VEC4;
  tangentAccessor.count         = tinygltf::utils::getVertexCount(model, primitive);
  tangentAccessor.sparse        = {};

  tinygltf::BufferView tangentBufferView{};
  tangentBufferView.buffer     = 0;  // Assume using the first buffer
  tangentBufferView.byteOffset = model.buffers[0].data.size();
  tangentBufferView.byteLength = tangentAccessor.count * 4 * sizeof(float);

  model.buffers[0].data.resize(tangentBufferView.byteOffset + tangentBufferView.byteLength, 0);

  tangentAccessor.bufferView = static_cast<int32_t>(model.bufferViews.size());
  model.bufferViews.emplace_back(tangentBufferView);

  primitive.attributes["TANGENT"] = static_cast<int32_t>(model.accessors.size());
  model.accessors.emplace_back(tangentAccessor);
}


// Current implementation
// http://foundationsofgameenginedev.com/FGED2-sample.pdf
void tinygltf::utils::simpleCreateTangents(tinygltf::Model& model, tinygltf::Primitive& primitive)
{
  const size_t  indexCount  = tinygltf::utils::getIndexCount(model, primitive);
  const size_t  numVertices = tinygltf::utils::getVertexCount(model, primitive);
  const int32_t numFaces    = static_cast<int32_t>(indexCount / 3);

  std::vector<uint32_t>     indexStorage;
  std::vector<glm::vec3>    positionStorage;
  std::vector<glm::vec3>    normalStorage;
  std::vector<glm::vec2>    uvStorage;
  std::span<const uint32_t> indices;
  if(primitive.indices >= 0)
  {
    indices = getAccessorData(model, model.accessors[primitive.indices], &indexStorage);
  }
  else
  {
    // Non-indexed primitive: vertices are consumed in order.
    indexStorage.resize(numVertices);
    std::iota(indexStorage.begin(), indexStorage.end(), 0u);
    indices = indexStorage;
  }
  std::span<const glm::vec3> positions = getAttributeData3(model, primitive, "POSITION", &positionStorage);
  std::span<const glm::vec3> normals   = getAttributeData3(model, primitive, "NORMAL", &normalStorage);
  std::span<const glm::vec2> uvs       = getAttributeData3(model, primitive, "TEXCOORD_0", &uvStorage);
  // Must not be complex, since we write to it
  std::span<glm::vec4> tangents = getAttributeData3<glm::vec4>(model, primitive, "TANGENT", nullptr);

  if(tangents.data() == nullptr || positions.data() == nullptr || indices.size() < indexCount)
  {
    LOGE("Attributes are missing\n");
    return;
  }

  bool hasUV     = uvs.data() != nullptr;
  bool hasNormal = normals.data() != nullptr;

  // In case the normal is missing, we will compute it
  std::vector<glm::vec3> geoNormal;
  if(!hasNormal)
  {
    geoNormal.resize(numVertices);
  }


  for(int32_t i = 0; i < numFaces; i++)
  {
    // local index
    uint32_t i0 = indices[i * 3 + 0];
    uint32_t i1 = indices[i * 3 + 1];
    uint32_t i2 = indices[i * 3 + 2];

    const glm::vec3& p0 = positions[i0];
    const glm::vec3& p1 = positions[i1];
    const glm::vec3& p2 = positions[i2];
    glm::vec4&       t0 = tangents[i0];
    glm::vec4&       t1 = tangents[i1];
    glm::vec4&       t2 = tangents[i2];

    // Find the normal or create it
    glm::vec3 n0;
    if(hasNormal)
    {
      n0 = normals[i0];
    }
    else
    {
      geoNormal[i0] = geoNormal[i1] = geoNormal[i2] = glm::normalize(glm::cross(p1 - p0, p2 - p0));
      n0                                            = geoNormal[i0];
    }

    if(hasUV)
    {
      const glm::vec2& uv0 = uvs[i0];
      const glm::vec2& uv1 = uvs[i1];
      const glm::vec2& uv2 = uvs[i2];

      glm::vec3 edge1 = p1 - p0;
      glm::vec3 edge2 = p2 - p0;

      glm::vec2 deltaUV1 = uv1 - uv0;
      glm::vec2 deltaUV2 = uv2 - uv0;

      float f = 1.0F;
      float a = deltaUV1.x * deltaUV2.y - deltaUV2.x * deltaUV1.y;
      if(fabs(a) > 0.0F)  // Catch degenerated UV
      {
        f = 1.0f / a;
      }

      glm::vec3 tangent   = f * (deltaUV2.y * edge1 - deltaUV1.y * edge2);
      glm::vec3 bitangent = f * (deltaUV2.x * edge1 - deltaUV1.x * edge2);

      // Handedness calculation:
      float handedness = (glm::dot(glm::cross(tangent, bitangent), n0) > 0.0F) ? 1.0F : -1.0F;

      t0 = glm::vec4(tangent + glm::vec3(t0), handedness);
      t1 = glm::vec4(tangent + glm::vec3(t1), handedness);
      t2 = glm::vec4(tangent + glm::vec3(t2), handedness);
    }
    else
    {
      // No UVs, we will use the geometric normal to calculate the tangent
      t0 = t1 = t2 = shaderio::makeFastTangent(n0);
    }
  }


  // Ortho-normalize each tangent and apply the handedness.
  nvutils::parallel_batches(numVertices, [&](uint64_t i) {
    const uint32_t vertex = static_cast<uint32_t>(i);
    glm::vec4&     t0     = tangents[vertex];
    glm::vec3      n0;
    if(hasNormal)
    {
      n0 = normals[vertex];
    }
    else
    {
      n0 = geoNormal[i];
    }

    // Gram-Schmidt orthogonalize
    glm::vec3 ot0 = glm::normalize(glm::vec3(t0) - (glm::dot(n0, glm::vec3(t0)) * n0));

    // In case the tangent is invalid
    if(glm::length2(ot0) < 0.1F || glm::any(glm::isnan(ot0)))
      ot0 = glm::vec3(shaderio::makeFastTangent(n0));

    float handedness = t0.w;
    t0               = glm::vec4(ot0, handedness);
  });
}

void tinygltf::utils::syncExtensionsUsed(tinygltf::Model& model)
{
  // Extension names discovered by walking every object's `extensions` map.
  // Kept in traversal order (deduplicated) so newly added names have a stable position.
  std::vector<std::string>        discovered;
  std::unordered_set<std::string> discoveredSet;

  auto collect = [&discovered, &discoveredSet](const tinygltf::ExtensionMap& ext) {
    for(const auto& kv : ext)
    {
      if(discoveredSet.insert(kv.first).second)
        discovered.push_back(kv.first);
      // Also scan the extension's JSON for extensions nested on extension-owned texture infos.
      collectNestedExtensionNames(kv.second, discovered, discoveredSet);
    }
  };

  // Top-level and asset-level extensions (e.g. KHR_lights_punctual, KHR_materials_variants, XMP).
  collect(model.extensions);
  collect(model.asset.extensions);

  for(size_t i = 0; i < model.scenes.size(); i++)
    collect(model.scenes[i].extensions);

  for(size_t i = 0; i < model.nodes.size(); i++)
    collect(model.nodes[i].extensions);

  for(size_t i = 0; i < model.meshes.size(); i++)
  {
    const tinygltf::Mesh& mesh = model.meshes[i];
    collect(mesh.extensions);
    for(size_t p = 0; p < mesh.primitives.size(); p++)
      collect(mesh.primitives[p].extensions);  // KHR_draco_mesh_compression, KHR_materials_variants
  }

  // Materials carry object-level extensions (KHR_materials_*) and texture-info extensions
  // (KHR_texture_transform) on the typed PBR TextureInfo members below. Extensions nested on
  // extension-owned texture infos (e.g. a transform on a clearcoat texture) live as opaque JSON
  // inside mat.extensions and are picked up by collectNestedExtensionNames() via collect().
  for(size_t i = 0; i < model.materials.size(); i++)
  {
    const tinygltf::Material& mat = model.materials[i];
    collect(mat.extensions);
    collect(mat.pbrMetallicRoughness.extensions);
    collect(mat.pbrMetallicRoughness.baseColorTexture.extensions);
    collect(mat.pbrMetallicRoughness.metallicRoughnessTexture.extensions);
    collect(mat.normalTexture.extensions);
    collect(mat.occlusionTexture.extensions);
    collect(mat.emissiveTexture.extensions);
  }

  for(size_t i = 0; i < model.textures.size(); i++)
    collect(model.textures[i].extensions);  // EXT_texture_webp, MSFT_texture_dds, KHR_texture_basisu
  for(size_t i = 0; i < model.images.size(); i++)
    collect(model.images[i].extensions);
  for(size_t i = 0; i < model.samplers.size(); i++)
    collect(model.samplers[i].extensions);

  for(size_t i = 0; i < model.skins.size(); i++)
    collect(model.skins[i].extensions);

  for(size_t i = 0; i < model.animations.size(); i++)
  {
    const tinygltf::Animation& anim = model.animations[i];
    collect(anim.extensions);
    for(size_t c = 0; c < anim.channels.size(); c++)
    {
      collect(anim.channels[c].extensions);
      collect(anim.channels[c].target_extensions);  // KHR_animation_pointer lives on the channel target
    }
    for(size_t s = 0; s < anim.samplers.size(); s++)
      collect(anim.samplers[s].extensions);
  }

  for(size_t i = 0; i < model.accessors.size(); i++)
  {
    const tinygltf::Accessor& acc = model.accessors[i];
    collect(acc.extensions);
    if(acc.sparse.isSparse)
    {
      collect(acc.sparse.extensions);
      collect(acc.sparse.indices.extensions);
      collect(acc.sparse.values.extensions);
    }
  }

  for(size_t i = 0; i < model.bufferViews.size(); i++)
    collect(model.bufferViews[i].extensions);  // EXT/KHR_meshopt_compression
  for(size_t i = 0; i < model.buffers.size(); i++)
    collect(model.buffers[i].extensions);

  for(size_t i = 0; i < model.cameras.size(); i++)
  {
    const tinygltf::Camera& cam = model.cameras[i];
    collect(cam.extensions);
    collect(cam.perspective.extensions);
    collect(cam.orthographic.extensions);
  }

  for(size_t i = 0; i < model.lights.size(); i++)
    collect(model.lights[i].extensions);

  for(size_t i = 0; i < model.audioEmitters.size(); i++)
  {
    const tinygltf::AudioEmitter& emitter = model.audioEmitters[i];
    collect(emitter.extensions);
    collect(emitter.positional.extensions);
  }
  for(size_t i = 0; i < model.audioSources.size(); i++)
    collect(model.audioSources[i].extensions);

  // Recompute extensionsUsed:
  //  1. keep previously listed names that are still used (preserve original order),
  //  2. append newly discovered names (traversal order),
  //  3. force in any author-declared required name we could not detect. This keeps the
  //     spec invariant (extensionsRequired is a subset of extensionsUsed) and avoids losing
  //     footprint-less required extensions such as KHR_mesh_quantization, which has no
  //     `extensions` entry anywhere and is signaled only by quantized accessor types.
  std::vector<std::string>        newUsed;
  std::unordered_set<std::string> newUsedSet;
  auto                            addUsed = [&newUsed, &newUsedSet](const std::string& name) {
    if(newUsedSet.insert(name).second)
      newUsed.push_back(name);
  };

  for(size_t i = 0; i < model.extensionsUsed.size(); i++)
    if(discoveredSet.count(model.extensionsUsed[i]))
      addUsed(model.extensionsUsed[i]);
  for(size_t i = 0; i < discovered.size(); i++)
    addUsed(discovered[i]);
  for(size_t i = 0; i < model.extensionsRequired.size(); i++)
    addUsed(model.extensionsRequired[i]);

  // extensionsRequired is preserved as authored (deduplicated, order kept). We never add to it;
  // "required" cannot be inferred from the data. The loop above guarantees every entry is also
  // in extensionsUsed, so we simply keep the authored set.
  std::vector<std::string>        newRequired;
  std::unordered_set<std::string> newRequiredSet;
  for(size_t i = 0; i < model.extensionsRequired.size(); i++)
    if(newUsedSet.count(model.extensionsRequired[i]) && newRequiredSet.insert(model.extensionsRequired[i]).second)
      newRequired.push_back(model.extensionsRequired[i]);

  model.extensionsUsed     = std::move(newUsed);
  model.extensionsRequired = std::move(newRequired);
}

//--------------------------------------------------------------------------------------------------
// tinygltf::Value <-> nlohmann::json. See the header for why these live here rather than beside
// either caller.
//
nlohmann::json tinygltf::utils::valueToJson(const tinygltf::Value& value)
{
  switch(value.Type())
  {
    case tinygltf::OBJECT_TYPE: {
      nlohmann::json out = nlohmann::json::object();
      for(const auto& [key, child] : value.Get<tinygltf::Value::Object>())
        out[key] = valueToJson(child);
      return out;
    }
    case tinygltf::ARRAY_TYPE: {
      nlohmann::json out = nlohmann::json::array();
      for(size_t i = 0; i < value.ArrayLen(); ++i)
        out.push_back(valueToJson(value.Get(int(i))));
      return out;
    }
    case tinygltf::STRING_TYPE:
      return value.Get<std::string>();
    case tinygltf::BOOL_TYPE:
      return value.Get<bool>();
    case tinygltf::INT_TYPE:
      return value.Get<int>();
    case tinygltf::REAL_TYPE:
      return value.Get<double>();
    default:
      return nullptr;
  }
}

tinygltf::Value tinygltf::utils::valueFromJson(const nlohmann::json& json)
{
  if(json.is_object())
  {
    tinygltf::Value::Object out;
    for(auto it = json.begin(); it != json.end(); ++it)
      out.emplace(it.key(), valueFromJson(it.value()));
    return tinygltf::Value(std::move(out));
  }
  if(json.is_array())
  {
    tinygltf::Value::Array out;
    out.reserve(json.size());
    for(const auto& child : json)
      out.push_back(valueFromJson(child));
    return tinygltf::Value(std::move(out));
  }
  if(json.is_string())
    return tinygltf::Value(json.get<std::string>());
  if(json.is_boolean())
    return tinygltf::Value(json.get<bool>());
  // Integers stay integers -- see the header.
  if(json.is_number_integer())
    return tinygltf::Value(json.get<int>());
  if(json.is_number())
    return tinygltf::Value(json.get<double>());
  return {};
}
