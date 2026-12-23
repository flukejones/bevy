use bevy_asset::AssetId;
use bevy_ecs::{
    resource::Resource,
    world::{FromWorld, World},
};
use bevy_log::error;
use bevy_math::Vec3;
use bevy_mesh::{morph::MorphTargets, Mesh};
use bevy_platform::collections::HashMap;
use thiserror::Error;
use wgpu::{
    Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDescriptor, WriteOnly,
};
use wgpu_types::TextureDataOrder;

use crate::{
    render_resource::{Buffer, Texture, TextureView},
    renderer::{RenderDevice, RenderQueue},
};

/// The number of morph targets that a mesh can have if storage buffers aren't
/// supported on the current platform.
pub const MAX_MORPH_WEIGHTS: usize = 256;

/// The size of the elements that make up morph targets in a storage buffer.
pub(super) const STORAGE_ELEMENT_SIZE: usize = size_of::<[u32; 4]>();

/// The number of components in the position, normal and tangent of a vertex.
const COMPONENT_COUNT: usize = 9;

/// Why a [`MorphTargetImage`] can't store the morph targets of a mesh.
#[derive(Error, Clone, Debug)]
pub enum MorphBuildError {
    /// The components of a morph target don't fit in one layer of the texture.
    #[error(
        "{vertex_count} vertices have {component_count} components, which don't fit in a texture \
        layer of {max_edge}x{max_edge}"
    )]
    TooManyAttributes {
        /// The number of vertices in the mesh.
        vertex_count: usize,
        /// The number of components of all those vertices.
        component_count: u32,
        /// The maximum width and height of the texture on this device.
        max_edge: u32,
    },
    /// The mesh has more morph targets than there are weights.
    #[error(
        "there are {target_count} morph targets, but only {MAX_MORPH_WEIGHTS} can have weights"
    )]
    TooManyTargets {
        /// The number of morph targets in the mesh.
        target_count: usize,
    },
}

/// The number of elements at the start of a mesh's storage that hold the index
/// of the first [`MorphAttributes`] of each vertex. The attributes follow them.
///
/// Four indices fill an element. The index after that of the last vertex is
/// where the attributes of that vertex end.
///
/// [`MorphAttributes`]: bevy_mesh::morph::MorphAttributes
pub fn morph_index_element_count(vertex_count: u32) -> u32 {
    (vertex_count + 1).div_ceil(4)
}

/// The number of bytes that the morph targets of a mesh take up in a storage
/// buffer.
pub(super) fn storage_size(targets: &MorphTargets, vertex_count: usize) -> usize {
    morph_index_element_count(vertex_count as u32) as usize * STORAGE_ELEMENT_SIZE
        + size_of_val(targets.attributes())
}

/// Writes the morph targets of a mesh to a storage buffer.
pub(super) fn write_storage(
    targets: &MorphTargets,
    vertex_count: usize,
    mut storage: WriteOnly<[u8]>,
) {
    let index_count = morph_index_element_count(vertex_count as u32) as usize * 4;
    let indices: Vec<u32> = (0..index_count)
        .map(|vertex| targets.first_attributes(vertex))
        .collect();
    let indices: &[u8] = bytemuck::cast_slice(&indices);
    storage.slice(..indices.len()).copy_from_slice(indices);
    storage
        .slice(indices.len()..)
        .copy_from_slice(bytemuck::cast_slice(targets.attributes()));
}

/// An image formatted for use with [`bevy_mesh::morph::MorphWeights`] for
/// rendering the morph target, containing the vertex displacements.
///
/// We only use these if storage buffers aren't supported on the current
/// platform. Otherwise, we store the mesh displacements in a storage buffer,
/// managed by the mesh allocator.
#[derive(Clone, Debug)]
pub struct MorphTargetImage {
    /// The texture containing the vertex displacements.
    pub texture: Texture,
    /// A view into the texture, suitable for attaching to the vertex shader.
    pub texture_view: TextureView,
}

impl MorphTargetImage {
    /// Generate a texture with a layer for each morph target.
    ///
    /// Each pixel of the texture is a component of morph target animated
    /// attributes. So a set of 9 pixels is this morph's displacement for
    /// position, normal and tangents of a single vertex (each taking 3 pixels).
    pub fn new(
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
        targets: &MorphTargets,
        vertex_count: usize,
    ) -> Result<Self, MorphBuildError> {
        // A texture needs at least one layer.
        let target_count = targets
            .attributes()
            .iter()
            .map(|attributes| attributes.target as usize + 1)
            .fold(1, usize::max);
        if target_count > MAX_MORPH_WEIGHTS {
            return Err(MorphBuildError::TooManyTargets { target_count });
        }
        let component_count = (vertex_count * COMPONENT_COUNT) as u32;
        let max_edge = render_device.limits().max_texture_dimension_3d;
        let Some((Rect(width, height), padding)) = lowest_2d(component_count, max_edge) else {
            return Err(MorphBuildError::TooManyAttributes {
                vertex_count,
                component_count,
                max_edge,
            });
        };
        let layer_size = (component_count + padding) as usize;
        let mut components = vec![0.0; layer_size * target_count];
        for vertex in 0..vertex_count {
            for attributes in targets.at_vertex(vertex) {
                let start = attributes.target as usize * layer_size + vertex * COMPONENT_COUNT;
                let to_add = [attributes.position, attributes.normal, attributes.tangent];
                for (component, to_add) in components[start..]
                    .iter_mut()
                    .zip(to_add.iter().flat_map(Vec3::to_array))
                {
                    *component += to_add;
                }
            }
        }
        let extents = Extent3d {
            width,
            height,
            depth_or_array_layers: target_count as u32,
        };
        let texture = render_device.create_texture_with_data(
            render_queue,
            &TextureDescriptor {
                label: Some("morph target image"),
                size: extents,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D3,
                format: TextureFormat::R32Float,
                usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&components),
        );
        let texture_view = texture.create_view(&TextureViewDescriptor {
            label: Some("morph target texture view"),
            ..TextureViewDescriptor::default()
        });
        Ok(MorphTargetImage {
            texture,
            texture_view,
        })
    }
}

/// Stores the images for all morph target displacement data, if the current
/// platform doesn't support storage buffers.
///
/// If the current platform does support storage buffers, the mesh allocator
/// stores displacement data instead.
#[derive(Resource)]
pub enum RenderMorphTargetAllocator {
    /// The variant used when the current platform doesn't support storage
    /// buffers.
    Image {
        /// Maps the ID of each mesh to the image containing its morph target
        /// displacements.
        mesh_id_to_image: HashMap<AssetId<Mesh>, MorphTargetImage>,
    },
    /// The variant used when the current platform does support storage buffers.
    ///
    /// In this case, this resource is empty, because the mesh allocator stores
    /// displacements instead.
    Storage,
}

impl FromWorld for RenderMorphTargetAllocator {
    fn from_world(world: &mut World) -> RenderMorphTargetAllocator {
        let render_device = world.resource::<RenderDevice>();
        if bevy_render::storage_buffers_are_unsupported(&render_device.limits()) {
            RenderMorphTargetAllocator::Image {
                mesh_id_to_image: HashMap::default(),
            }
        } else {
            RenderMorphTargetAllocator::Storage
        }
    }
}

/// A reference to the resource in which morph displacements for a mesh are
/// stored.
#[derive(Clone, Copy)]
pub enum MorphTargetsResource<'a> {
    /// The [`MorphTargetImage`].
    ///
    /// This variant is used when storage buffers aren't supported on the
    /// current platform.
    Texture(&'a TextureView),

    /// The slab containing the morph target displacements.
    ///
    /// This variant is used when storage buffers are supported on the current
    /// platform.
    Storage(&'a Buffer),
}

impl RenderMorphTargetAllocator {
    /// Allocates morph target displacements for the given mesh.
    ///
    /// If storage buffers aren't supported on the current platform, this method
    /// creates a new [`MorphTargetImage`] and stores it inside the allocator.
    ///
    /// If storage buffers are supported on the current platform, this method
    /// does nothing, as morph target displacements are instead managed by the
    /// mesh allocator.
    pub fn allocate(
        &mut self,
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
        mesh_id: AssetId<Mesh>,
        targets: &MorphTargets,
        vertex_count: usize,
    ) {
        match *self {
            RenderMorphTargetAllocator::Image {
                ref mut mesh_id_to_image,
            } => match MorphTargetImage::new(render_device, render_queue, targets, vertex_count) {
                Ok(morph_target_image) => {
                    mesh_id_to_image.insert(mesh_id, morph_target_image);
                }
                Err(err) => error!("Can't draw mesh {mesh_id} with its morph targets: {err}"),
            },

            RenderMorphTargetAllocator::Storage => {
                // Do nothing. Morph target displacements are managed by the
                // mesh allocator in this case.
            }
        }
    }

    /// Frees the storage associated with morph target displacements for the
    /// mesh with the given ID.
    ///
    /// If the current platform doesn't support storage buffers, this drops the
    /// reference to the [`MorphTargetImage`] that stores the data for the
    /// mesh's morph target displacements. If the current platform does support
    /// storage buffers, this method does nothing, as morph target displacements
    /// are managed by the mesh allocator in this case.
    ///
    /// If passed a mesh without morph targets, this method does nothing.
    pub fn free(&mut self, mesh_id: AssetId<Mesh>) {
        match *self {
            RenderMorphTargetAllocator::Image {
                ref mut mesh_id_to_image,
            } => {
                mesh_id_to_image.remove(&mesh_id);
            }
            RenderMorphTargetAllocator::Storage => {
                // Do nothing. Morph target displacements are managed by the
                // mesh allocator in this case.
            }
        }
    }

    /// Returns the [`MorphTargetImage`] containing the packed morph target
    /// displacements for the mesh with the given ID, if that image is present.
    ///
    /// A [`MorphTargetImage`] is only available if storage buffers aren't
    /// supported on the given platform. If storage buffers are supported, this
    /// method returns `None`, as the mesh allocator stores the morph target
    /// displacements in that case.
    pub fn get_image(&self, mesh_id: AssetId<Mesh>) -> Option<MorphTargetImage> {
        match *self {
            RenderMorphTargetAllocator::Image {
                ref mesh_id_to_image,
            } => mesh_id_to_image.get(&mesh_id).cloned(),
            RenderMorphTargetAllocator::Storage => None,
        }
    }
}

struct Rect(u32, u32);

/// Find the smallest rectangle of maximum edge size `max_edge` that contains
/// at least `min_includes` cells. `u32` is how many extra cells the rectangle
/// has.
///
/// The following rectangle contains 27 cells, and its longest edge is 9:
/// ```text
/// ----------------------------
/// |1 |2 |3 |4 |5 |6 |7 |8 |9 |
/// ----------------------------
/// |2 |  |  |  |  |  |  |  |  |
/// ----------------------------
/// |3 |  |  |  |  |  |  |  |  |
/// ----------------------------
/// ```
///
/// Returns `None` if `max_edge` is too small to build a rectangle
/// containing `min_includes` cells.
fn lowest_2d(min_includes: u32, max_edge: u32) -> Option<(Rect, u32)> {
    (1..=max_edge)
        .filter_map(|a| {
            let b = min_includes.div_ceil(a);
            let diff = (a * b).checked_sub(min_includes)?;
            Some((Rect(a, b), diff))
        })
        .filter_map(|(rect, diff)| (rect.1 <= max_edge).then_some((rect, diff)))
        .min_by_key(|(_, diff)| *diff)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_mesh::morph::MorphAttributes;

    #[test]
    fn storage_has_the_attribute_range_of_each_vertex() {
        let raise = |target| MorphAttributes::new(target, Vec3::Y, Vec3::ZERO, Vec3::ZERO);
        let targets: MorphTargets = [(1, raise(0)), (3, raise(0)), (3, raise(300))]
            .into_iter()
            .collect();

        // The last vertices of the mesh don't change.
        let vertex_count = 6;
        let mut words = vec![u32::MAX; storage_size(&targets, vertex_count) / size_of::<u32>()];
        write_storage(
            &targets,
            vertex_count,
            WriteOnly::from_mut(bytemuck::cast_slice_mut(&mut words)),
        );

        let (indices, attributes) =
            words.split_at(morph_index_element_count(vertex_count as u32) as usize * 4);
        assert_eq!(indices[..7], [0, 0, 1, 1, 3, 3, 3]);
        let one = 1.0_f32.to_bits();
        let raise = |target| [0, one, 0, target, 0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(attributes, [raise(0), raise(0), raise(300)].concat());
    }
}
