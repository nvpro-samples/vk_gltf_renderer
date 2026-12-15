# Test executable
set(TEST_NAME ${PROJECT_NAME}_tests)

# Common test utilities
set(TEST_COMMON_SOURCES
    common/test_utils.hpp
    common/test_utils.cpp
    test_main.cpp
)

# Test sources (will grow in each phase)
set(TEST_SOURCES
    ${TEST_COMMON_SOURCES}
    test_basic.cpp
    # Phase 2A: Validation and round-trip tests
    test_roundtrip.cpp
    test_features_preserved.cpp
    # Phase 2B: Model-primary architecture tests
    test_model_primary.cpp
    # Phase 2C: Basic editing operations tests
    test_basic_editing.cpp
    test_scene_cameras.cpp
    # Phase 2D.1: Basic index remapping tests
    test_index_remapping_basic.cpp
    # Phase 2D.2: Advanced index remapping tests
    test_index_remapping_advanced.cpp
    # Dirty flags and RenderNodes/RenderPrimitives
    test_dirty_flags_and_render_nodes.cpp
    # Node hierarchy operations (add, duplicate, reparent, delete)
    test_node_hierarchy_operations.cpp
    # Children order preservation test
    test_children_order_preservation.cpp
    # Animation and validation (empty sampler, compact, validator)
    test_animation_and_validation.cpp
    # Error paths and edge cases (bounds checks, merger failures, load failures)
    test_error_paths.cpp
    # MaterialCache conversion, incremental updates, topology change detection
    test_material_cache.cpp
    # Animation update, time advancement, wrapping, stability
    test_animation_update.cpp
    # Compute animation: deferred CPU allocation, CPU skinning, CPU morph targets
    test_compute_animation.cpp
    # Top-level extensionsUsed / extensionsRequired reconciliation on save
    test_extensions_metadata.cpp
    # KHR_materials_scatter host-side contract (defaults, clamping, legacy alias, round-trip)
    test_materials_scatter.cpp
    # KHR_materials_diffuse_transmission property names (spec key, legacy fallback, round-trip)
    test_materials_diffuse_transmission.cpp
    # Procedural primitives (plane/cube/sphere) + new/empty-scene workflow
    test_primitives.cpp
    # Agentic workflow bridge contract
    test_agentic_bridge.cpp
    # Geometry compaction preserves EXT_mesh_opacity_micromap payload
    test_opacity_micromap_compaction.cpp
    # KHR_interactivity behavior-graph engine (parsing, flow scheduling, node evaluation)
    test_interactivity_engine.cpp
    # KHR_interactivity Phase C: pointer/get, pointer/set against a real Scene
    test_interactivity_pointer.cpp
    # KHR_interactivity Phase E: event/onSelect, event/onHoverIn/onHoverOut bubbling
    test_interactivity_hover_select.cpp
    # AnimationPointerSystem: partial texture-extension writes preserve sibling fields
    test_animation_pointer.cpp
    # Primitive modes: strips and fans become triangle lists, points and lines are skipped
    test_primitive_modes.cpp
    # glTF 2.1 conformance against the generated fixtures in gltf_2_1/
    test_gltf_2_1.cpp
    # EXT_meshopt_compression decoding, including the v1 COLOR filter
    test_meshopt_decode.cpp
    # Image decoding (WebP path of the shared loader)
    test_image_loader.cpp
    # Overlay draw list: commands from style changes, the revision a GPU copy compares, the shape builders
    test_overlay_list.cpp
    ${CMAKE_SOURCE_DIR}/src/gizmo_overlay_list.cpp
    # Light and camera glyphs of the overlay: what is gathered from a scene, when the list is rebuilt, picking
    test_node_icons.cpp
    ${CMAKE_SOURCE_DIR}/src/gizmo_node_icons.cpp
    # Phase 1 (env pipeline): CPU-only unit test for nvvk::buildEnvAliasmap (Vose)
    test_alias_table.cpp
    # OMI_environment_sky serializer: round-trip incl. unmodelled-key passthrough
    test_environment_sky.cpp
    # Phase 5c: .sky.json presets -- round trip, the sun angle OMI has no field for, strangers' keys
    test_sky_preset.cpp
    ${CMAKE_SOURCE_DIR}/src/sky_preset.cpp
    # The live scene's sky sun: resolved on load, rebuild and SetSkySunCommand, never per frame
    test_sky_sun_scene.cpp
    ${CMAKE_SOURCE_DIR}/src/undo_redo.cpp
    ${CMAKE_SOURCE_DIR}/src/scene_selection.cpp
    # Phase 5a: NOAA sun position, checked against astronomy rather than recorded output
    test_sun_position.cpp
    ${CMAKE_SOURCE_DIR}/src/sun_position.cpp
    # File > Render Image: the recipe settings and the state of the render
    test_render_image.cpp
    # OptiX / OIDN auto-denoise schedule: interval multiples and the final image (header only)
    test_denoiser_schedule.cpp
    # Path tracer samples per frame: ending on stops, the Auto SPP controller (header only)
    test_sample_schedule.cpp
    # Scene feature detection: per-material sets and their promoted union (optimal-shader gates)
    test_scene_features.cpp
    ${CMAKE_SOURCE_DIR}/src/scene_feature_detection.cpp
    # Need tinygltf implementation
    ${CMAKE_SOURCE_DIR}/src/tiny_stb_implementation.cpp
    # Optional external generation bridge
    ${CMAKE_SOURCE_DIR}/src/agentic_bridge.cpp
    # Local glTF scene implementation
    ${CMAKE_SOURCE_DIR}/src/asset_thumbnail.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_environment_sky.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_compact_model.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_compact_scene.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_material_cache.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_bounding_volumes.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_bounding_volume_lines.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_editor.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_image_loader.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_animation.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_validator.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_version.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_merger.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_external_assets.cpp
    ${CMAKE_SOURCE_DIR}/src/tinygltf_converter.cpp
    ${CMAKE_SOURCE_DIR}/src/tinygltf_utils.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_animation_pointer.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_create_tangent.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_graph.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_instance.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_eval.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_pointer.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_scene_pointer.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_scene_animation.cpp
    # MikkTSpace for tangent generation
    ${CMAKE_SOURCE_DIR}/third_party/MikkTSpace/mikktspace.c
    # Phase-specific tests added here as we progress
)

# Create test executable
add_executable(${TEST_NAME} ${TEST_SOURCES})

# glTF 2.1 fixtures: generated into the build tree by gltf_2_1/generate_fixtures.py, never committed.
# Without Python the folder stays empty and test_gltf_2_1.cpp skips.
set(GLTF_2_1_FIXTURES_DIR ${CMAKE_CURRENT_BINARY_DIR}/gltf_2_1)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    set(GLTF_2_1_GENERATOR ${CMAKE_CURRENT_SOURCE_DIR}/gltf_2_1/generate_fixtures.py)
    add_custom_command(
        OUTPUT ${GLTF_2_1_FIXTURES_DIR}/.generated
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${GLTF_2_1_FIXTURES_DIR}
        COMMAND ${Python3_EXECUTABLE} -I ${GLTF_2_1_GENERATOR} ${GLTF_2_1_FIXTURES_DIR}
        DEPENDS ${GLTF_2_1_GENERATOR}
        COMMENT "Generating glTF 2.1 test fixtures"
        VERBATIM)
    add_custom_target(gltf_2_1_fixtures DEPENDS ${GLTF_2_1_FIXTURES_DIR}/.generated)
    set_target_properties(gltf_2_1_fixtures PROPERTIES FOLDER "Tests")
    add_dependencies(${TEST_NAME} gltf_2_1_fixtures)
else()
    message(WARNING "Python 3 not found: glTF 2.1 test fixtures are not generated and their tests will skip.")
endif()

# Add compile definitions for tinygltf
target_compile_definitions(${TEST_NAME} PRIVATE
    GLTF_SAMPLE_ASSETS_PATH="${GLTF_SAMPLE_ASSETS_PATH}"
    GLTF_2_1_FIXTURES_DIR="${GLTF_2_1_FIXTURES_DIR}"
)

# Add Draco support if enabled
if(USE_DRACO)
    target_include_directories(${TEST_NAME} PRIVATE
        ${draco_SOURCE_DIR}/src
        ${CMAKE_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(${TEST_NAME} PRIVATE draco::draco)
    target_compile_definitions(${TEST_NAME} PRIVATE TINYGLTF_ENABLE_DRACO)
endif()

# Link with main project libraries + gtest
target_link_libraries(${TEST_NAME} PRIVATE
    GTest::gtest
    GTest::gtest_main
    # Same libraries as main project
    nvpro2::nvutils
    nvpro2::nvvk
    nvpro2::nvapp
    nvpro2::nvgui
    nvpro2::nvslang
    nvpro2::nvshaders_host
    nvpro2::nvaftermath
    nvpro2::nvgpu_monitor
    # Additional dependencies for local gltf implementation
    tinygltf
    stb
    fmt
    glm
    nvimageformats
    webp
    tinyobjloader
    meshoptimizer
)

# RapidJSON (needed for tinygltf) - tinygltf expects rapidjson headers directly
# Main project uses: ${RapidJSON_SOURCE_DIR}/rapidjson-master/include/rapidjson
set(TEST_RAPIDJSON_INCLUDE_DIR ${CMAKE_BINARY_DIR}/_deps/RapidJSON-master/rapidjson-master/include/rapidjson)

# Include directories
target_include_directories(${TEST_NAME} PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_BINARY_DIR}/${PROJECT_NAME}
    ${CMAKE_SOURCE_DIR}/third_party/MikkTSpace
    ${TEST_RAPIDJSON_INCLUDE_DIR}
)

# Copy test resources
file(COPY ${CMAKE_SOURCE_DIR}/resources DESTINATION ${CMAKE_CURRENT_BINARY_DIR})

# Register with CTest
include(GoogleTest)
gtest_discover_tests(${TEST_NAME})

# Add to build
set_target_properties(${TEST_NAME} PROPERTIES
    FOLDER "Tests"
)

#####################################################################################
# Benchmark executable (separate from tests)
set(BENCHMARK_NAME ${PROJECT_NAME}_benchmarks)

add_executable(${BENCHMARK_NAME}
    benchmark_main.cpp
    common/test_utils.cpp
    # Need tinygltf implementation
    ${CMAKE_SOURCE_DIR}/src/tiny_stb_implementation.cpp
    # Local glTF scene implementation
    ${CMAKE_SOURCE_DIR}/src/gltf_animation_pointer.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_environment_sky.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_compact_model.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_compact_scene.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_bounding_volumes.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_editor.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_image_loader.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_animation.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_validator.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_version.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_merger.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_scene_external_assets.cpp
    ${CMAKE_SOURCE_DIR}/src/tinygltf_converter.cpp
    ${CMAKE_SOURCE_DIR}/src/tinygltf_utils.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_create_tangent.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_graph.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_instance.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_eval.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_pointer.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_scene_pointer.cpp
    ${CMAKE_SOURCE_DIR}/src/gltf_interactivity_scene_animation.cpp
    # MikkTSpace for tangent generation
    ${CMAKE_SOURCE_DIR}/third_party/MikkTSpace/mikktspace.c
)



# Add Draco support if enabled
if(USE_DRACO)
    target_include_directories(${BENCHMARK_NAME} PRIVATE
        ${draco_SOURCE_DIR}/src
        ${CMAKE_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(${BENCHMARK_NAME} PRIVATE draco::draco)
    target_compile_definitions(${BENCHMARK_NAME} PRIVATE TINYGLTF_ENABLE_DRACO)
endif()

target_link_libraries(${BENCHMARK_NAME} PRIVATE
    benchmark::benchmark
    benchmark::benchmark_main
    # Same libraries as test executable
    nvpro2::nvutils
    nvpro2::nvvk
    nvpro2::nvapp
    nvpro2::nvgui
    nvpro2::nvslang
    nvpro2::nvshaders_host
    nvpro2::nvaftermath
    nvpro2::nvgpu_monitor
    # Additional dependencies for local gltf implementation
    tinygltf
    stb
    fmt
    glm
    nvimageformats
    webp
    tinyobjloader
    meshoptimizer
)

target_include_directories(${BENCHMARK_NAME} PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_BINARY_DIR}/${PROJECT_NAME}
    ${CMAKE_SOURCE_DIR}/third_party/MikkTSpace
    ${TEST_RAPIDJSON_INCLUDE_DIR}
)

set_target_properties(${BENCHMARK_NAME} PROPERTIES
    FOLDER "Tests"
)
