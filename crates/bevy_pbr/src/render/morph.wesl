@if(MORPH_TARGETS) import package::render::mesh_types::{MorphAttributes, MorphDescriptor, MorphWeights};

@if(MORPH_TARGETS && SKINS_USE_UNIFORM_BUFFERS) {
@group(2) @binding(2) var<uniform> morph_weights: MorphWeights;
@group(2) @binding(3) var morph_targets: texture_3d<f32>;
@group(2) @binding(7) var<uniform> prev_morph_weights: MorphWeights;
}

@if(MORPH_TARGETS && !SKINS_USE_UNIFORM_BUFFERS) {
@group(2) @binding(2) var<storage> morph_weights: array<f32>;
// The morph targets of each mesh start with the index of the first displacement
// of each vertex, four to an element. The displacements follow. Each takes up
// three elements: position and target index, normal, and tangent.
@group(2) @binding(3) var<storage> morph_targets: array<vec4<u32>>;
@group(2) @binding(7) var<storage> prev_morph_weights: array<f32>;
@group(2) @binding(8) var<storage> morph_descriptors: array<MorphDescriptor>;
}

// The order of the vectors in a displacement. This must match
// `MorphAttributes` in crates/bevy_mesh/src/morph.rs.
@if(MORPH_TARGETS) {
const POSITION: u32 = 0u;
const NORMAL: u32 = 1u;
const TANGENT: u32 = 2u;
const VECTOR_COUNT: u32 = 3u;
}

@if(MORPH_TARGETS)
/// Returns the sum of the displacements of a vertex, each multiplied by the
/// current weight of its morph target.
fn morph_attributes(vertex_index: u32, descriptor_index: u32) -> MorphAttributes {
    var sum: MorphAttributes;
    let displacements = displacement_range(vertex_index, descriptor_index);
    for (var i = displacements.x; i < displacements.y; i ++) {
        let weight = weight_at(target_index(i, descriptor_index), descriptor_index);
        if weight == 0.0 {
            continue;
        }
        sum.position += weight * displacement(vertex_index, i, POSITION, descriptor_index);
        @if(VERTEX_NORMALS)
        sum.normal += weight * displacement(vertex_index, i, NORMAL, descriptor_index);
        @if(VERTEX_TANGENTS)
        sum.tangent += weight * displacement(vertex_index, i, TANGENT, descriptor_index);
    }
    return sum;
}

@if(MORPH_TARGETS)
/// Returns the sum of the position displacements of a vertex, each multiplied by
/// the weight that its morph target had in the previous frame.
fn morph_prev_position(vertex_index: u32, descriptor_index: u32) -> vec3<f32> {
    var sum = vec3(0.0);
    let displacements = displacement_range(vertex_index, descriptor_index);
    for (var i = displacements.x; i < displacements.y; i ++) {
        let weight = prev_weight_at(target_index(i, descriptor_index), descriptor_index);
        if weight == 0.0 {
            continue;
        }
        sum += weight * displacement(vertex_index, i, POSITION, descriptor_index);
    }
    return sum;
}

@if(MORPH_TARGETS && SKINS_USE_UNIFORM_BUFFERS) {
// Each layer of the texture stores the displacements of one morph target for
// every vertex, so the index of a displacement is the index of its target.
fn displacement_range(vertex_index: u32, descriptor_index: u32) -> vec2<u32> {
    return vec2(0u, u32(textureDimensions(morph_targets).z));
}

fn target_index(displacement_index: u32, descriptor_index: u32) -> u32 {
    return displacement_index;
}

fn weight_at(weight_index: u32, descriptor_index: u32) -> f32 {
    return morph_weights.weights[weight_index / 4u][weight_index % 4u];
}

fn prev_weight_at(weight_index: u32, descriptor_index: u32) -> f32 {
    return prev_morph_weights.weights[weight_index / 4u][weight_index % 4u];
}

fn displacement(
    vertex_index: u32,
    displacement_index: u32,
    vector_index: u32,
    descriptor_index: u32,
) -> vec3<f32> {
    let component_index = (VECTOR_COUNT * vertex_index + vector_index) * 3u;
    return vec3<f32>(
        morph_pixel(component_index, displacement_index),
        morph_pixel(component_index + 1u, displacement_index),
        morph_pixel(component_index + 2u, displacement_index),
    );
}

fn morph_pixel(component_index: u32, layer: u32) -> f32 {
    let width = u32(textureDimensions(morph_targets).x);
    let coord = vec2<u32>(component_index % width, component_index / width);
    // Due to https://gpuweb.github.io/gpuweb/wgsl/#texel-formats
    // While the texture stores a f32, the textureLoad returns a vec4<>, where
    // only the first component is set.
    return textureLoad(morph_targets, vec3(coord, layer), 0).r;
}
}

@if(MORPH_TARGETS && !SKINS_USE_UNIFORM_BUFFERS) {
fn displacement_range(vertex_index: u32, descriptor_index: u32) -> vec2<u32> {
    // Mesh instances without morph weights have no descriptor.
    if descriptor_index == 0xffffffffu {
        return vec2(0u);
    }
    return vec2(
        first_displacement(vertex_index, descriptor_index),
        first_displacement(vertex_index + 1u, descriptor_index),
    );
}

fn first_displacement(vertex_index: u32, descriptor_index: u32) -> u32 {
    let indices_offset = morph_descriptors[descriptor_index].indices_offset;
    return morph_targets[indices_offset + vertex_index / 4u][vertex_index % 4u];
}

fn target_index(displacement_index: u32, descriptor_index: u32) -> u32 {
    return displacement_vector(displacement_index, POSITION, descriptor_index).w;
}

fn weight_at(weight_index: u32, descriptor_index: u32) -> f32 {
    if weight_index >= morph_descriptors[descriptor_index].weight_count {
        return 0.0;
    }
    let weights_offset = morph_descriptors[descriptor_index].current_weights_offset;
    return morph_weights[weights_offset + weight_index];
}

fn prev_weight_at(weight_index: u32, descriptor_index: u32) -> f32 {
    if weight_index >= morph_descriptors[descriptor_index].weight_count {
        return 0.0;
    }
    let weights_offset = morph_descriptors[descriptor_index].prev_weights_offset;
    return prev_morph_weights[weights_offset + weight_index];
}

fn displacement(
    vertex_index: u32,
    displacement_index: u32,
    vector_index: u32,
    descriptor_index: u32,
) -> vec3<f32> {
    let vector = displacement_vector(displacement_index, vector_index, descriptor_index);
    return bitcast<vec3<f32>>(vector.xyz);
}

fn displacement_vector(
    displacement_index: u32,
    vector_index: u32,
    descriptor_index: u32,
) -> vec4<u32> {
    let displacements_offset = morph_descriptors[descriptor_index].displacements_offset;
    return morph_targets[displacements_offset + displacement_index * VECTOR_COUNT + vector_index];
}
}
