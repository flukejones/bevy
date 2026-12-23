use super::Mesh;
use bevy_asset::Handle;
use bevy_ecs::prelude::*;
use bevy_math::Vec3;
use bevy_reflect::prelude::*;
use bytemuck::{Pod, Zeroable};

/// Controls the [morph targets] for all child [`Mesh3d`](crate::Mesh3d)
/// entities. In most cases, [`MorphWeights`] should be considered the "source
/// of truth" when writing [morph targets] for meshes. However you can choose to
/// write child [`MeshMorphWeights`] if your situation requires more
/// granularity. Just note that if you set [`MorphWeights`], it will overwrite
/// child [`MeshMorphWeights`] values.
///
/// `MorphWeights` works together with the [`MeshMorphWeights`] component. When
/// a `MeshMorphWeights` is set to `MeshMorphWeights::Reference`, it references
/// another entity that is expected to contain a `MorphWeights` component. This
/// allows multiple meshes to share a single `MorphWeights` component.
///
/// ```
/// # use bevy_asset::prelude::*;
/// # use bevy_ecs::prelude::*;
/// # use bevy_mesh::Mesh;
/// # use bevy_mesh::morph::*;
/// # #[derive(Component)]
/// # struct Mesh3d(Handle<Mesh>);
/// fn setup(mut commands: Commands, mesh_handle: Handle<Mesh>) {
///     // Create the `MorphWeights` component.
///     let weights_component = MorphWeights::new(vec![0.0, 0.5, 1.0], None);
///
///     // Spawn an entity that contains the `MorphWeights` component.
///     let weights_entity = commands.spawn(weights_component).id();
///
///     // Spawn another entity with a mesh and a `MeshMorphWeights` component
///     // that references `weights_entity`.
///     let mesh_entity = commands.spawn((
///         Mesh3d(mesh_handle.clone()),
///         MeshMorphWeights::Reference(weights_entity),
///     ));
/// }
/// ```
///
/// [morph targets]: https://en.wikipedia.org/wiki/Morph_target_animation
#[derive(Reflect, Default, Debug, Clone, Component)]
#[reflect(Debug, Component, Default, Clone)]
pub struct MorphWeights {
    weights: Vec<f32>,
    /// The first mesh primitive assigned to these weights
    first_mesh: Option<Handle<Mesh>>,
}

impl MorphWeights {
    pub fn new(weights: Vec<f32>, first_mesh: Option<Handle<Mesh>>) -> Self {
        MorphWeights {
            weights,
            first_mesh,
        }
    }
    /// The first child [`Mesh3d`](crate::Mesh3d) primitive controlled by these weights.
    /// This can be used to look up metadata information such as [`Mesh::morph_target_names`].
    pub fn first_mesh(&self) -> Option<&Handle<Mesh>> {
        self.first_mesh.as_ref()
    }
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
    pub fn weights_mut(&mut self) -> &mut [f32] {
        &mut self.weights
    }
}

/// A component that controls the [morph targets] of a mesh. Must be assigned
/// to an entity with a [`Mesh3d`](crate::Mesh3d) component.
///
/// [morph targets]: https://en.wikipedia.org/wiki/Morph_target_animation
#[derive(Reflect, Debug, Clone, Component)]
#[reflect(Debug, Component, Clone)]
pub enum MeshMorphWeights {
    Value {
        weights: Vec<f32>,
    },
    /// A reference to an entity containing a [`MorphWeights`] component. This
    /// allows a single `MorphWeights` component to control the morph targets
    /// of multiple meshes.
    ///
    /// See [`MorphWeights`] for an example.
    Reference(#[entities] Entity),
}

/// Attributes **differences** between the base mesh and one morph target, at one
/// vertex.
#[derive(Copy, Clone, PartialEq, Debug, Reflect, Pod, Zeroable, Default)]
#[reflect(Clone, Default)]
#[repr(C)]
pub struct MorphAttributes {
    /// The vertex position difference between base mesh and this target.
    pub position: Vec3,
    /// The index of the morph target, and so of its weight in [`MorphWeights`].
    pub target: u32,
    /// The vertex normal difference between base mesh and this target.
    pub normal: Vec3,
    /// Padding to ensure that vectors start on 16-byte boundaries.
    pub pad_a: f32,
    /// The vertex tangent difference between base mesh and this target.
    ///
    /// Note that tangents are a `Vec4`, but only the `xyz` components are
    /// animated, as the `w` component is the sign and cannot be animated.
    pub tangent: Vec3,
    /// Padding to ensure that vectors start on 16-byte boundaries.
    pub pad_b: f32,
}

impl MorphAttributes {
    pub fn new(target: u32, position: Vec3, normal: Vec3, tangent: Vec3) -> Self {
        MorphAttributes {
            position,
            target,
            normal,
            tangent,
            ..Default::default()
        }
    }
}

/// The [morph targets] of a mesh.
///
/// This stores [`MorphAttributes`] only for the vertices that each target
/// changes. A mesh can therefore have many targets that each change a small part
/// of it.
///
/// Collect this from pairs of a vertex index and its [`MorphAttributes`]. The
/// pairs can be in any order. If several have the same vertex and target, their
/// differences add up.
///
/// ```
/// # use bevy_math::Vec3;
/// # use bevy_mesh::morph::*;
/// let raise = |target| MorphAttributes::new(target, Vec3::Y, Vec3::ZERO, Vec3::ZERO);
/// let targets: MorphTargets = [(2, raise(1)), (0, raise(0)), (2, raise(0))]
///     .into_iter()
///     .collect();
///
/// assert_eq!(targets.at_vertex(1), []);
/// assert_eq!(targets.at_vertex(2), [raise(0), raise(1)]);
/// ```
///
/// [morph targets]: https://en.wikipedia.org/wiki/Morph_target_animation
#[derive(Clone, PartialEq, Debug, Reflect, Default)]
#[reflect(Clone, Default)]
pub struct MorphTargets {
    /// For each vertex up to the last that changes, the index of its first
    /// attributes.
    first_attributes: Vec<u32>,
    /// Sorted by vertex, and then by target.
    attributes: Vec<MorphAttributes>,
}

impl MorphTargets {
    /// The attributes that change the given vertex, in order of their targets.
    pub fn at_vertex(&self, vertex: usize) -> &[MorphAttributes] {
        let [start, end] = [vertex, vertex + 1].map(|vertex| self.first_attributes(vertex));
        &self.attributes[start as usize..end as usize]
    }

    /// The index in [`Self::attributes`] of the first attributes that change the
    /// given vertex, or any vertex after it.
    pub fn first_attributes(&self, vertex: usize) -> u32 {
        self.first_attributes
            .get(vertex)
            .copied()
            .unwrap_or(self.attributes.len() as u32)
    }

    /// The targets of a mesh whose vertices are copies of the given vertices.
    pub(crate) fn of_vertices(&self, vertices: impl IntoIterator<Item = usize>) -> Self {
        vertices
            .into_iter()
            .enumerate()
            .flat_map(|(copy, vertex)| {
                self.at_vertex(vertex)
                    .iter()
                    .map(move |attributes| (copy, *attributes))
            })
            .collect()
    }

    /// The attributes of all vertices, in order of the vertices.
    pub fn attributes(&self) -> &[MorphAttributes] {
        &self.attributes
    }
}

impl FromIterator<(usize, MorphAttributes)> for MorphTargets {
    fn from_iter<T: IntoIterator<Item = (usize, MorphAttributes)>>(attributes: T) -> Self {
        let mut attributes: Vec<_> = attributes
            .into_iter()
            .filter(|(_, attributes)| {
                [attributes.position, attributes.normal, attributes.tangent] != [Vec3::ZERO; 3]
            })
            .collect();
        attributes.sort_by_key(|(vertex, attributes)| (*vertex, attributes.target));

        let mut first_attributes = Vec::new();
        for (index, (vertex, _)) in attributes.iter().enumerate() {
            first_attributes.resize(vertex + 1, index as u32);
        }

        MorphTargets {
            first_attributes,
            attributes: attributes
                .into_iter()
                .map(|(_, attributes)| attributes)
                .collect(),
        }
    }
}
