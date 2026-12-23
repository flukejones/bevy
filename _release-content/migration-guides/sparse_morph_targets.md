---
title: "Meshes store morph targets sparsely"
pull_requests: []
---

`Mesh` now stores its morph targets as `MorphTargets` instead of `Vec<MorphAttributes>`.
`MorphTargets` holds `MorphAttributes` only for the vertices that each target changes. Each
`MorphAttributes` has the index of its target in the new `target` field.

Collect `MorphTargets` from pairs of a vertex index and its `MorphAttributes`:

```rust
// Before
let mut attributes = Vec::new();
for target in &targets {
    for vertex in 0..vertex_count {
        attributes.push(MorphAttributes::from([
            target.positions[vertex],
            target.normals[vertex],
            target.tangents[vertex],
        ]));
    }
}
mesh.set_morph_targets(attributes);

// After
let mut attributes = Vec::new();
for (index, target) in targets.iter().enumerate() {
    for vertex in 0..vertex_count {
        attributes.push((
            vertex,
            MorphAttributes::new(
                index as u32,
                target.positions[vertex],
                target.normals[vertex],
                target.tangents[vertex],
            ),
        ));
    }
}
mesh.set_morph_targets(attributes.into_iter().collect());
```

`Mesh::morph_targets` returns `MorphTargets`. Use `MorphTargets::at_vertex` to get the attributes
that change a vertex. `Mesh::get_morph_targets` was removed, use `Mesh::morph_targets` instead.

A mesh can have any number of morph targets on platforms that support storage buffers. Therefore:

- `MorphWeights::new` doesn't return a `Result` anymore.
- `GltfError::MorphTarget` was removed.
- `MAX_MORPH_WEIGHTS` and `MorphBuildError` moved from `bevy::mesh::morph` to
  `bevy::render::mesh::morph`. They apply only to platforms without storage buffers.
- `MAX_TEXTURE_WIDTH` was removed. The size of the texture now depends on the limits of the device.
- `MorphAttributes::COMPONENT_COUNT` isn't public anymore.

In shaders, the functions `layer_count`, `weight_at`, `morph_position`, `morph_normal` and
`morph_tangent` of `bevy_pbr::render::morph` were replaced. `morph_attributes` returns the weighted
sum of all displacements of a vertex, and `morph_prev_position` that of its positions in the previous
frame:

```wgsl
// Before
let weight_count = morph::layer_count(morph_descriptor_index);
for (var i: u32 = 0u; i < weight_count; i ++) {
    let weight = morph::weight_at(i, morph_descriptor_index);
    if weight == 0.0 {
        continue;
    }
    vertex.position += weight * morph::morph_position(vertex_index, i, morph_descriptor_index);
    vertex.normal += weight * morph::morph_normal(vertex_index, i, morph_descriptor_index);
}

// After
let displacement = morph::morph_attributes(vertex_index, morph_descriptor_index);
vertex.position += displacement.position;
vertex.normal += displacement.normal;
```

The unused `PrimitiveMorphAttributesIter` was removed from `bevy_gltf`.
