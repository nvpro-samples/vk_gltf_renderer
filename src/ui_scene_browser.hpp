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

/*
 * UiSceneBrowser - Tabbed scene browser window
 *
 * Displays the glTF scene in two views:
 * - Scene Graph: Hierarchical tree view with scene transform
 * - Elements:    Data-driven per-category table (one ElementTypeDesc per glTF collection) with browse
 *                columns, click-to-sort, filter, and an Add/Duplicate/Delete/Rename toolbar. The
 *                registry and the generic list renderer live in ui_scene_browser_elements.cpp.
 * Asset-level metadata (version, generator) is shown above the tabs.
 */

#include <functional>
#include <string>
#include <vector>
#include <unordered_set>
#include <unordered_map>

#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <nvutils/bounding_box.hpp>

#include "scene_selection.hpp"
#include "gltf_scene_editor.hpp"  // nvvkgltf::PrimitiveKind, PrimitiveParams
#include "ui_host_services.hpp"
#include "ui_element_registry.hpp"  // ElementTypeDesc (data-driven Elements tab)

class UndoStack;

namespace nvvkgltf {
class Scene;
}

// Forward declarations (no need for full headers here)
namespace tinygltf {
class Node;      // Actually a struct, but forward declared as class in tinygltf
struct Sampler;  // glTF sampler (wrap/filter); used by the sampler editors
}  // namespace tinygltf

class UiSceneBrowser
{
public:
  enum class ViewTab
  {
    AssetInfo,   // Version, generator, metadata
    SceneGraph,  // Hierarchical tree view with scene transform
    Elements,    // Data-driven per-category table (registry) - editor-grade list
    Debug        // Debug information and tools
  };

  UiSceneBrowser() = default;

  void setScene(nvvkgltf::Scene* scene);
  void setSelection(SceneSelection* selection) { m_selection = selection; }
  void setUndoStack(UndoStack* undoStack) { m_undoStack = undoStack; }
  void setBbox(nvutils::Bbox bbox) { m_bbox = bbox; }
  // Called after a geometry-changing edit (e.g. adding a primitive) so the renderer can (re)create
  // the GPU vertex/index buffers and acceleration structures for the new geometry.
  void setGeometryChangedCallback(std::function<void()> cb) { m_onGeometryChanged = std::move(cb); }
  // Called at the start of every create action so a scene can be stood up on demand (e.g. the
  // menu-bar "Create" running with nothing loaded). No-op when a scene already exists.
  void setBeforeCreateCallback(std::function<void()> cb) { m_onBeforeCreate = std::move(cb); }
  // The viewport camera, which a new glTF camera (Create > Camera) starts from.
  void setCurrentViewCallback(std::function<nvvkgltf::RenderCamera()> cb) { m_getCurrentView = std::move(cb); }
  // Host services shared with the inspector: image file dialog, texture thumbnails, toasts. Enables
  // the Textures thumbnails, the image viewer's "Replace from file", and image-replace error toasts.
  void setHostServices(UiHostServices services) { m_host = std::move(services); }
  // Resolve a glTF image index to a bounded ImGui thumbnail (0 if none) for the Images panel.
  void setImageThumbnailCallback(std::function<ImTextureID(int)> cb) { m_getImageThumbnail = std::move(cb); }
  // Called when the user asks to open the glTF a node references (glTF 2.1 externalAsset). The
  // host defers the actual load, since it replaces the scene this panel is iterating.
  void setOpenSceneCallback(std::function<void(const std::filesystem::path&)> cb) { m_onOpenScene = std::move(cb); }
  void markCachesDirty();

  void render(bool* show = nullptr, bool isBusy = false);

  // Renders the "Add Primitive" size/subdivision modal (opened by requestAddPrimitive). Must be called
  // from an always-rendered top-level UI path -- NOT from render(), which is skipped when the Scene
  // Browser window is hidden/collapsed -- so the modal still surfaces when triggered from the menu bar.
  void showAddPrimitivePopup();
  // Same for the "Add Camera" name dialog (opened by requestAddCamera).
  void showAddCameraPopup();

  // Request the large image viewer for a glTF image index (e.g. from an inspector thumbnail click).
  void openImageViewer(int imageIndex);
  // Renders the image-viewer modal. Like showAddPrimitivePopup, call from an always-rendered top-level
  // path so it surfaces regardless of which Scene Browser tab is active or whether the window is shown.
  void showImageViewer();

  // Object-creation catalog (Empty Node + Mesh submenu + Light submenu), shared by the menu-bar
  // "Create" menu, the node context "Add Child" and the scene-root context "Add". parentIndex = -1
  // adds at the scene root. Defined in one place so meshes and lights stay in the same taxonomy.
  void renderCreateCatalog(int parentIndex);                         // bare items (inside the "Create" menu)
  void renderAddObjectMenu(int parentIndex, const char* menuLabel);  // wrapped in a submenu (context menus)

  // Selection synchronization (called from external picker)
  void focusOnSelection();  // Auto-expand/scroll to selection

  // Brings the scene cameras list forward: focuses the Scene Browser, selects its Elements tab and
  // the Cameras category. Applied on the next render(); the caller makes the window visible.
  void showSceneCameras()
  {
    m_showCamerasRequested = true;
    m_elementFilter[0]     = '\0';  // a stale filter would open the Cameras tab with no rows
  }

  // Shared state for delete requests (application owns the storage, renders the confirmation dialog)
  void setPendingDelete(int* nodeIndex, bool* openPopup)
  {
    m_pendingDeleteNode        = nodeIndex;
    m_openDeletePopupNextFrame = openPopup;
  }

private:
  //==================================================================================================
  // TAB RENDERING
  //==================================================================================================
  void renderAssetInfoTab();
  void renderAssetThumbnail();  // glTF 2.1 asset.thumbnail (or its placeholder) and the Capture button
  void renderSceneGraphTab();
  void collapseTree();  // forget every open row: retire the tree's id scope and the open-row caches

  //==================================================================================================
  // ELEMENTS TAB (data-driven, registry-backed) - see ui_scene_browser_elements.cpp
  //==================================================================================================
  void ensureElementRegistry();                            // build m_elementTypes once (lazy)
  void renderElementsTab();                                // icon tab bar + toolbar + table
  void renderElementToolbar(const ElementTypeDesc& desc);  // filter + Add / Duplicate / Delete / Rename
  void renderElementTable(const ElementTypeDesc& desc);    // clippered columnar table
  void renderElementRenameDialog();                        // modal rename via desc.rename
  void buildElementView(const ElementTypeDesc& desc, int tabIndex, int sortCol, bool sortAsc);  // lazy filtered/sorted index list
  void ensureElementStats();                                        // recompute derived stat tables on revision change
  int  selectedElementIndex(const ElementTypeDesc& desc) const;     // current selection within this category, or -1
  void beginElementRename(const ElementTypeDesc& desc, int index);  // seed + open the rename modal

  //==================================================================================================
  // TAB RENDERERS
  //==================================================================================================
  void renderDebugTab();

  //==================================================================================================
  // SCENE GRAPH HELPERS
  //==================================================================================================
  void renderSceneTransformUI(size_t sceneID);
  void rebuildSceneTransformNodes(size_t sceneID);  // Rebuild node list from current scene (handles dynamic changes)
  void markSceneTransformsDirty();           // Mark all scene transforms for rebuild (call after hierarchy changes)
  void applySceneTransform(size_t sceneID);  // Apply transform to root nodes
  // rowHeight > 0 pins the node's row to a fixed height (required of rows emitted from inside an
  // ImGuiListClipper); canVirtualizeChildren = false when this row is itself clipped, so a child
  // list never opens a second clipper nested inside the parent's.
  void renderNodeHierarchy(int nodeIdx, float rowHeight = 0.0f, bool canVirtualizeChildren = true);
  // Positions in `siblings` (the children of `parent`, or the scene roots for -1) of the rows a
  // virtualized level builds in full: the open ones and those a focus request is opening.
  std::vector<size_t> openSiblingRows(const std::vector<int>& siblings, int parent) const;
  // Same for the entries of nodeIdx's instance set: the open ones and the selected one.
  std::vector<size_t> openEntryRows(int nodeIdx) const;
  // entry >= 0: the row is entry `entry` of nodeIdx's instance set (glTF 2.1 placed content drawn
  // without a node of its own), read-only, its primitives selected through their render nodes.
  void renderMeshInHierarchy(int meshIdx, int nodeIdx, int entry = -1, float rowHeight = 0.0f);
  void renderPrimitiveInHierarchy(int primIdx, int meshIdx, int nodeIdx, int entry = -1);
  void renderLightInHierarchy(int lightIdx, int nodeIdx);
  void renderCameraInHierarchy(int cameraIdx);
  void renderImageViewer();  // Modal image viewer (large preview + metadata + replace/reload), opened from the Inspector

  //==================================================================================================
  // CONTEXT MENUS (Scene Graph tree)
  //==================================================================================================
  void showNodeContextMenu(int nodeIdx);
  // glTF 2.1: the "Make Editable" menu item (and its separator) for a read-only or placing node, in
  // the Scene Graph and Elements context menus. Nothing for any other node.
  void makeEditableMenuItem(int nodeIdx);
  void showMeshContextMenu(int meshIdx);
  void showPrimitiveContextMenu(int primIdx, int meshIdx, int nodeIdx);

  // Create-catalog building blocks (all take parentIndex; -1 = scene root):
  void renderAddPrimitiveItems(int parentIndex);  // one item per nvvkgltf::kPrimitiveKinds (Mesh)
  void renderAddLightItems(int parentIndex);      // one item per nvvkgltf::kLightKinds (Light)
  void addEmptyNode(int parentIndex);             // undoable empty-node creation
  void addLight(const char* lightType, const char* lightName, int parentIndex);  // undoable light creation
  void requestAddCamera(int parentIndex);  // asks for the name, then adds a camera looking through the viewport view
  void requestAddPrimitive(nvvkgltf::PrimitiveKind kind, int parentIndex);  // opens the size/subdiv popup

  //==================================================================================================
  // DIALOG RENDERING
  //==================================================================================================
  void renderRenameDialog();

  //==================================================================================================
  // ICON HELPERS
  //==================================================================================================
  const char* getNodeIcon(int nodeIdx) const;
  const char* getMaterialIcon(int matIdx) const;

  //==================================================================================================
  // HIERARCHY EXPANSION HELPERS
  //==================================================================================================
  void expandParentPath(int targetNodeIdx);

  //==================================================================================================
  // MEMBER VARIABLES
  //==================================================================================================
  nvvkgltf::Scene* m_scene     = nullptr;
  SceneSelection*  m_selection = nullptr;
  UndoStack*       m_undoStack = nullptr;
  nvutils::Bbox    m_bbox;

  ViewTab m_currentTab = ViewTab::SceneGraph;

  // UI state
  std::unordered_set<int> m_expandedNodes;     // Only force-open these nodes (from selection)
  bool                    m_doScroll = false;  // Auto-scroll to selection
  // Rows last seen open, so a virtualized level knows which siblings take more than one row without
  // asking ImGui about every one: node indices, and instance-set entries as (node << 32 | entry).
  std::unordered_set<int>      m_openNodes;
  std::unordered_set<uint64_t> m_openEntries;
  // ImGui id the scene-graph rows are scoped under. Bumped on unload so a new scene cannot inherit
  // the previous one's tree expansion, which is keyed by node index and would otherwise persist.
  int m_treeStateGeneration = 0;

  // Scene transform state (per scene)
  struct SceneTransformState
  {
    glm::vec3              translation = glm::vec3(0.0f);
    glm::quat              rotation    = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    glm::vec3              scale       = glm::vec3(1.0f);
    std::vector<int>       nodeIds;
    std::vector<glm::mat4> baselineLocal;
    bool                   needsRebuild = true;  // Rebuild node list when hierarchy changes
  };
  std::vector<SceneTransformState> m_sceneTransforms;

  // Performance caches: element → first node containing it

  //==================================================================================================
  // ELEMENTS TAB STATE (registry-backed list) - see ui_scene_browser_elements.cpp
  //==================================================================================================
  // Monotonic revision bumped by markCachesDirty() on every structural edit. Drives lazy rebuild of
  // the filtered/sorted view and the derived-stat tables below - nothing else invalidates them.
  uint64_t m_revision = 1;

  std::vector<ElementTypeDesc> m_elementTypes;  // built once by ensureElementRegistry()
  int                          m_activeElementTab     = 0;
  bool                         m_showCamerasRequested = false;  // set by showSceneCameras(), consumed on render
  char                         m_elementFilter[128]   = {};

  // Lazy view of the active category: filtered (+ sorted) element indices. Rebuilt only when the
  // (revision, tab, filter, sort) key changes; empty `rows` means "identity" (iterate 0..count).
  struct ElementView
  {
    uint64_t         builtRevision = 0;
    int              builtTab      = -1;
    std::string      builtFilter;
    int              builtSortCol = -1;
    bool             builtSortAsc = true;
    std::vector<int> rows;
    bool             identity = true;  // true => no filter/sort, iterate 0..count directly
  };
  ElementView m_elementView;

  // Derived per-element stat tables, recomputed once per revision by ensureElementStats().
  uint64_t         m_statsRevision = 0;
  std::vector<int> m_meshTriangles;     // per mesh: Σ triangles across its primitives
  std::vector<int> m_meshInstances;     // per mesh: number of nodes referencing it
  std::vector<int> m_materialRefs;      // per material: instanced primitive usages (the "Used by" column)
  std::vector<int> m_materialPrimRefs;  // per material: primitive references (0 => safe to delete)
  std::vector<int> m_imageRefs;         // per image: textures referencing it
  std::vector<int> m_samplerRefs;       // per sampler: textures referencing it
  std::vector<int> m_shapeRefs;         // per shape: node bounding volumes using it

  // Rename modal state for the Elements list (routes through the active descriptor's rename handler).
  int  m_elementRenameIndex       = -1;
  int  m_elementRenameTab         = -1;
  bool m_openElementRenamePopup   = false;
  char m_elementRenameBuffer[256] = {};

  // Dialog state
  struct RenameState
  {
    std::string* targetName  = nullptr;
    int          nodeIndex   = -1;  // >= 0 when renaming a node (for undo support)
    char         buffer[256] = {};
  };
  RenameState m_renameState;
  bool        m_openRenamePopupNextFrame = false;

  // Shared delete state (owned by renderer, written by context menu)
  int*  m_pendingDeleteNode        = nullptr;
  bool* m_openDeletePopupNextFrame = nullptr;

  // Add-primitive popup state (deferred-open pattern like rename/delete)
  std::function<void()>                             m_onGeometryChanged;
  std::function<void()>                             m_onBeforeCreate;  // ensure a scene exists before any create action
  std::function<nvvkgltf::RenderCamera()>           m_getCurrentView;  // the viewport camera
  std::function<void(const std::filesystem::path&)> m_onOpenScene;     // open a node's referenced glTF
  std::function<ImTextureID(int)>                   m_getImageThumbnail;  // image index -> ImGui thumbnail
  UiHostServices m_host;  // shared services (file dialog, texture thumbnails, toasts)

  // Image viewer modal state.
  int  m_viewerImageIndex = -1;     // image shown in the viewer (-1 = none)
  bool m_openImageViewer  = false;  // request to open the viewer next frame

  nvvkgltf::PrimitiveKind   m_pendingPrimitiveKind = nvvkgltf::PrimitiveKind::eCube;
  nvvkgltf::PrimitiveParams m_pendingPrimitiveParams;
  int                       m_pendingPrimitiveParent         = -1;
  bool                      m_openAddPrimitivePopupNextFrame = false;

  // "Add Camera" dialog: the view is captured when Add is clicked, the name is typed in the dialog.
  nvvkgltf::RenderCamera m_pendingCameraView;
  int                    m_pendingCameraParent = -1;
  char                   m_pendingCameraName[128]{};
  bool                   m_openAddCameraPopupNextFrame = false;
};
