# glTF 2.1 support

> **For contributors and agents.** Where glTF 2.1 stands in this renderer, how we work against a spec
> that is not final yet, and where 2.1 parsing comes from. The code is authoritative for behavior;
> this page is the map.

glTF 2.1 is a backward-compatible revision of glTF 2.0
([KhronosGroup/glTF#2585](https://github.com/KhronosGroup/glTF/issues/2585)). Its normative text and
schemas are still being written in the Khronos 3D Formats working group. We implement it ahead of
ratification on purpose: the renderer is a place to try the features out and to report problems back
to the working group. So parts of our implementation rest on draft text that may still change.

---

## 1. Status

| Feature | Khronos issue | State | Where |
|---|---|---|---|
| Load / save 2.1 assets (version policy, merger remapping) | [#2585](https://github.com/KhronosGroup/glTF/issues/2585) | Loads and round-trips the new properties; version policy done (§2). Merger remapping is done for `shapes` / `node.boundingVolume`. | `src/gltf_version.cpp`, `Scene::load` / `Scene::save` |
| External assets, unified `files` | [#2586](https://github.com/KhronosGroup/glTF/issues/2586), [#2590](https://github.com/KhronosGroup/glTF/issues/2590) | Mostly done: each file loaded once per scene, static content drawn as instance sets | [external_assets.md](external_assets.md) |
| Packaging (`files` aliases, embedded assets) | [#2589](https://github.com/KhronosGroup/glTF/issues/2589) | `uri` aliases only | [external_assets.md](external_assets.md) §9 |
| Promoted extensions (WebP, emissive strength, quantization, node visibility) | [#2592](https://github.com/KhronosGroup/glTF/issues/2592) | Node visibility: core `node.visible` (extension converted on load, `visible` animation path, saved as 2.1). WebP and quantization: a 2.1 save writes `texture.source` + `image.mimeType` and omits `KHR_mesh_quantization` (`demotePromotedExtensions`). Emissive strength: core `material.emissiveStrength` (extension converted on load by `promoteEmissiveStrength`; a non-default value saves as 2.1) | `tinygltf::utils::promoteNodeVisibility`, `findGltf21Feature` |
| GLB v3 (64-bit lengths, several BIN chunks) | [#2594](https://github.com/KhronosGroup/glTF/issues/2594), [#2611](https://github.com/KhronosGroup/glTF/issues/2611) | tinygltf reads single-chunk v3 (no test file yet); the renderer always writes v2 | `tiny_gltf.h` |
| New accessor component types, integer attributes | [#2596](https://github.com/KhronosGroup/glTF/issues/2596), [#2606](https://github.com/KhronosGroup/glTF/issues/2606) | Never crash: positions or indices the renderer can't read skip their primitive with a warning; other attributes it can't read are treated as absent; 32-bit integer custom attributes load. | `tinygltf::utils::canReadAccessor`, `primitiveGeometryError` (`src/gltf_scene.cpp`) |
| Non-sequential `TEXCOORD_n` / `COLOR_n` | [#2595](https://github.com/KhronosGroup/glTF/issues/2595) | Not started | `src/gltf_material_cache.cpp`, `src/gltf_create_tangent.cpp` |
| `uniqueIds` | [#2717](https://github.com/KhronosGroup/glTF/pull/2717) | Passed through, on purpose: the map (UID to JSON pointer) is parsed by the fork, kept on the model and written back, and counts as a 2.1 feature on save. Nothing else: it is not validated or shown, and the editor does not maintain it. A pointer is an index, so changing the topology of the scene (deleting, adding or reordering nodes, meshes, materials; compacting) can leave a pointer naming a different element or none. Editing a value (a color, a transform) is safe. Revisit once the design settles (Khronos glTF#2597). | `tests/test_gltf_2_1.cpp`, `gltf_2_1_samples/unique_ids` |
| Multiple scenes deprecation | [#2591](https://github.com/KhronosGroup/glTF/issues/2591) | Done: multi-scene files load and honor `scene`; saves keep every scene, with a warning when saved as 2.1 | `Scene::save`; test `RoundTripTest.MultipleScenes` |
| Shapes, bounding volumes | [#2588](https://github.com/KhronosGroup/glTF/issues/2588), [#2587](https://github.com/KhronosGroup/glTF/issues/2587) | Every shape type the draft defines round-trips (`.gltf` and `.glb`), including `convexMesh` and `mesh`, which hold a mesh index (`PROVISIONAL(Khronos PR 2636)`: the parameter block is the index only); the merger and the Elements tab's mesh merge keep that index right. The Elements tab lists the `shapes` array (type, used-by count) and the Inspector edits a selected shape -- its type and the parameters of that type, undoable, with links to the nodes that use it; nothing of a shape is drawn on its own (it has no placement: a node bounding volume places it, and an extension may). Shapes are never visible geometry. `node.boundingVolume`: shapes and node indices survive merges and external assets (the merger appends `shapes` and rebases the indices); an overlay draws the volumes colored by hierarchy depth (View > Bounding Volume of Selection / All Bounding Volumes); the Inspector edits a node's volume (the shape it names by index, as a link to that shape, then the shape's type and parameters through the same rows as the Shapes tab -- `shapeParameterRows`, the one place that knows what a shape of each type holds -- then its placement, plus add, recalculate and remove, all undoable; the selected node's volume is drawn automatically; adding a volume or editing a shared shape appends to the top-level `shapes` array, so one node's volume never changes another's); one pass writes a box volume on every node with content that has none, into the model, as a single undo step (Tools > Create Bounding Volumes, `addBoundingVolumesRecorded` + `CreateBoundingVolumesCommand`); what a node draws is asked of the scene, not read from `node.mesh` (`Scene::nodeOwnDrawnBounds`, the one place that knows about instancing and instance sets), and nodes a referenced asset owns are skipped, their content going into the editable placing node's box. Volumes are not used for culling or picking. | `src/gltf_bounding_volume_lines.cpp` (`buildBoundingVolumeLines`), `src/gizmo_overlay_vk.cpp`, `shapeParameterRows` / `renderShapeProperties` / `renderBoundingVolumeSection` in `src/ui_inspector.cpp`, `src/gltf_bounding_volumes.cpp` (`setBoundingVolumeState`), `SetBoundingVolumeCommand`, `EditShapeCommand`, `SceneMerger`; tests `Gltf21Test.BoundingVolumes_*`, `Gltf21Test.Shapes_*` |
| Thumbnails | [#2593](https://github.com/KhronosGroup/glTF/issues/2593) | `asset.thumbnail` is an index into `images`; any media type is allowed and a client may ignore it. The Scene Browser's Asset Info shows it (decoded once, by the same image path as a texture, and not in the render unless a material also uses the image: the thumbnail adds no material reference); an image the renderer cannot decode, or an index out of range, shows a placeholder, never an error. Asset Info also captures the viewport as the thumbnail (size and WebP, the default, or PNG are settings): the new image overwrites the previous thumbnail's image in place (appended instead when a texture also uses that image) and is made the thumbnail through the editor, so it is undoable and a save writes it like any image, Compact Scene keeps it (no texture uses it) and renumbers `asset.thumbnail` -- and, because `asset.thumbnail` is a 2.1 feature, the save declares 2.1 and the usual version prompt applies. A capture therefore never leaves the image it replaces behind; undo keeps the old bytes in the command and puts them back (the current thumbnail itself cannot be removed in Elements > Images, and removing another image renumbers `asset.thumbnail`). | `SceneEditor::setThumbnail`, `SetThumbnailCommand`, `GltfRenderer::captureThumbnail`, `encodeThumbnail` (`src/asset_thumbnail.cpp`), `UiSceneBrowser::renderAssetThumbnail`; tests `Gltf21Test.Thumbnail_*`, `Thumbnail.Encode_*`; `gltf_2_1_samples/thumbnails` |
| OpenEXR image textures (not in 2.0 or 2.1; a loader extension) | — | `PROVISIONAL(OpenEXR textures)`: an `.exr` image loads as a linear half-float material texture; a save keeps its bytes as loaded | `loadExr` in `src/gltf_image_loader.cpp`; [developer.md](developer.md) § OpenEXR material textures |

"Preserved" means the regression tests in `tests/test_gltf_2_1.cpp` check that the property comes
back unchanged after a save. Detailed task lists live in the project's issue tracker
(label `glTF-2.1`).

---

## 2. Versions: what loads, what a save declares

`src/gltf_version.{hpp,cpp}` owns both rules; every load (scene, external asset, merge) goes through
`loadGltfFile`, and `Scene::save` sets the version.

- **Loading** follows the 2.0 spec's "Versioning" and "Asset" sections: a file loads if its major
  version is ours, or, when it has a `minVersion`, if we support that minor version too. A newer
  minor version (2.x) loads with a warning: what we don't understand is ignored, and so lost on save.
  Malformed version strings, and a `minVersion` above `version`, are refused.
- **Saving** declares the lowest version the content needs: `"2.1"` when the model uses a 2.1
  feature (`findGltf21Feature`) or its `minVersion` asks for 2.1, otherwise `"2.0"`, so the file
  stays readable by 2.0-only clients. The loaded version is not kept: a newer minor version's unknown
  content is gone, and a 2.1 file whose 2.1 content was removed (e.g. by flattening external assets)
  is honestly 2.0. `minVersion` is kept.
  There is no 2.0 exporter: promoted extensions become core properties (2.1 syntax) and stay so.
  When a save would change the version (a 2.0 scene that now uses 2.1 content, edits included),
  File > Save / Save As asks first (`GltfRenderer::requestSave`: Save as 2.1 or Cancel); scripted
  saves (`--savefile`) only log a warning.
- The 2.1 feature list is `PROVISIONAL`: it follows the current draft and grows as the draft does.

---

## 3. Working against a draft spec: `PROVISIONAL` markers

We don't wait for the spec to be final. Where the draft is silent, ambiguous, or still under review,
pick the most likely reading, implement it, and **mark it**:

```cpp
// glTF 2.1 PROVISIONAL(Khronos MR 19): KHR_node_visibility takes precedence over core node.visible when a node has both.
```

- **Format:** `PROVISIONAL(<reference>): <the assumption>`. The reference is the Khronos issue or
  merge request whose outcome decides it, so the marker says when to come back.
- **Everywhere:** the same marker goes in C++/Slang comments, in `tests/gltf_2_1/generate_fixtures.py`,
  and in docs (as plain text or `<!-- PROVISIONAL(...) -->`).
- **Tested:** every provisional behavior gets a fixture and a test. When the spec settles the other
  way, a test fails instead of the behavior silently staying wrong.
- **Revisiting:** when a Khronos change merges, grep for its reference and resolve each hit. Delete
  the marker once the code matches the ratified text.

```bash
git grep -n "PROVISIONAL("
```

Plain `glTF 2.1:` comments mark 2.1 code that follows settled text; `PROVISIONAL` is only for
choices that may change.

---

## 4. tinygltf fork

2.1 parsing and serialization live in **our fork of tinygltf**,
[nvpro-samples/tinygltf](https://github.com/nvpro-samples/tinygltf) branch `nv/all-fixes`. It is
copied into `nvpro_core2/third_party/tinygltf` by the third-party sync rules
(`nvpro_core2/third_party/repro_rules.json`, which also record the fork commit currently vendored).

**Why a fork, and for how long.** Upstream ([syoyo/tinygltf](https://github.com/syoyo/tinygltf)) has
not reviewed our changes, and its successor, the pure-C "v3" API, is still experimental and changes
its API. The renderer is built on the C++ v2 header (`tiny_gltf.h`), so 2.1 support goes there. We
keep the fork until v3 is stable enough to port to, or upstream takes the changes.

**Rules for changes to the fork:**
- Additive only: new fields and parse/serialize code, with existing 2.0 behavior unchanged.
- Each 2.1 addition carries a `glTF 2.1` comment (or `PROVISIONAL(...)`), so a later port to v3 or
  upstream can find every one of them.
- Land the change on `nv/all-fixes`, then update the vendored copy in nvpro_core2 in a separate
  commit. Add a row to the patch log below.

**Patch log** (fork-only commits on `nv/all-fixes`):

| Commit | Change | Spec |
|---|---|---|
| `03e8c36` | `files`, `externalAssets`, `node.externalAsset`, file aliases | Khronos MR 18 |
| `580f925` | `uid` (since removed from the spec and the fork), `shapes`, new component types, `node.boundingVolume` | Khronos MR 6, 11, 17 |
| `1bdf3ca` | GLB v3 read and write (64-bit lengths, chunk encoding) | [#2594](https://github.com/KhronosGroup/glTF/issues/2594) |
| `107dbb9` | Shape / bounding-volume defaults, `operator==`, no `matrix` on bounding volumes | Khronos MR 17 |
| `0173613` | `plane` shape | Khronos MR 17 |
| `5bd5c48` | Bounding volume without `shape` fails to parse | Khronos MR 17 |
| `2314b0e` | Comments and trailing commas in JSON (not 2.1) | — |
| `f85f9ff` | CMake / MSVC warning fixes (not 2.1) | — |
| `830ab62` | Write `asset.minVersion` (it was parsed but never serialized) | glTF 2.0 "Asset" |
| `a76edf3` | Accept float16 / int64 / uint64 accessors (any file using one failed to load) | Khronos MR 6 |
| `89372b5` | `convexMesh` and `mesh` shapes (`MeshShape`: the mesh index), parsed, written and compared | Khronos PR 2636 |
| `7d91992` | Core `node.visible` (parsed, written when `false`, compared) | Khronos MR 19 |
| `007dea7` | Core `material.emissiveStrength` (parsed, written when not 1, compared) | Khronos MR 19 |

**Known gaps in the fork:**
- Several BIN chunks (`buffer.chunk`), and a JSON chunk that is not first, are not read.
- Khronos MR 19's core properties are all parsed (`node.visible`, `material.emissiveStrength`); WebP
  and quantization need no parsing.

---

## 5. Test fixtures

`tests/gltf_2_1/generate_fixtures.py` describes small `.gltf` files, one per feature area, that
`tests/test_gltf_2_1.cpp` loads and round-trips: `core_properties.gltf` groups the small core
properties (thumbnail, shapes, bounding volumes), and external assets get two folders
(`external/` for references, files and images; `placement/` for how placed content is drawn).
`exr_textures/` is not 2.1 but follows the same rule: a provisional loader extension gets a fixture. None of the official sample assets use 2.1 yet, so
these are the only regression coverage.

- **Generated at build time, never committed.** Only the script is in the repository. The test
  build runs it into `<build>/tests/gltf_2_1/` whenever it changes (`tests/CMakeLists.txt`), so the
  fixtures can't drift from their source. The build needs Python 3 for this; without it the 2.1
  tests skip. Buffers and images are `data:` URIs, so a file stands alone unless the feature is
  about referencing other files.
- **Minimal on purpose.** A fixture checks one feature area and is small enough to read. Polished
  showcase models belong in [glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets),
  where we intend to contribute them once the spec is ratified.
- **Adding one:** add a function to the script, add a test that loads the result, and name the
  feature in the test's comment. Building the tests regenerates the fixtures. To look at them in the
  renderer, generate them anywhere:

```bash
python tests/gltf_2_1/generate_fixtures.py out/gltf_2_1
```
