//! A compute shader that allocates `MeshUniform`s and unpacks bins.
//!
//! This shader runs before mesh preprocessing. One dispatch call corresponds to
//! one batch set (i.e. one multidraw operation). It performs two independent
//! tasks:
//!
//! * *Unpacking*: Generate `PreprocessWorkItem`s from cached bins. One thread
//! corresponds to one binned entity. Each thread builds the work item for its
//! entity by copying over the mesh input uniform index and calculating the
//! position of the command in the indirect parameters buffer that will draw that
//! entity.
//!
//! * *Allocation*: Determine the positions of `MeshUniform`s. Unlike
//! `MeshInputUniform`s, which are scattered throughout the buffer,
//! `MeshUniform`s are indexed by instance ID, and so we must place instances of
//! the same mesh together in the buffer. One thread corresponds to one bin
//! (a.k.a. draw, a.k.a. batch).
//!
//! Essentially, the goal of allocation is to perform a prefix sum, using the
//! "scan-then-fan" approach. It has three phases:
//!
//! 1. *Local scan*: Perform a [Hillis-Steele scan] on each chunk of draws, where
//! the size of each chunk (i.e. the number of draws) is equal to the workgroup
//! size (256). Write the total size for this chunk to the fan buffer. Unpacking
//! happens in the same dispatch.
//!
//! 2. *Global scan*: Do a Hillis-Steele scan on the fan buffer. Now we know the
//! running total for each chunk.
//!
//! 3. *Fan*: Copy the running total for each chunk to every element of that
//! chunk.
//!
//! Note that, for batch sets (i.e. multidraw indirect calls) that have 256 or
//! fewer batches in them, we only need step (1). This is the common case.
//!
//! [Hillis-Steele scan]: https://en.wikipedia.org/wiki/Prefix_sum#Algorithm_1:_Shorter_span,_more_parallel

import bevy_render::occlusion_culling::mesh_preprocess_types::{BinMetadata, IndirectParametersMetadata, PreprocessWorkItem};

/// Information needed to allocate `MeshUniform`s and unpack the bins belonging
/// to a single batch set.
struct SceneUnpackingMetadata {
    /// The index of this batch set in the `IndirectBatchSet` array.
    ///
    /// We write this into the `indirect_parameters_metadata`.
    batch_set_index: u32,

    /// The number of bins (a.k.a. draws, a.k.a. batches) in this batch set.
    bin_count: u32,

    /// The index of the first set of indirect parameters for this batch set.
    ///
    /// This is also the index of the first `IndirectParametersMetadata`, as
    /// that's a parallel array with the indirect parameters.
    first_indirect_parameters_index: u32,

    /// The index of the first `MeshUniform` slot for this batch set.
    first_output_mesh_uniform_index: u32,

    /// The index of the first `PreprocessWorkItem` for this batch set.
    base_output_work_item_index: u32,

    /// The number of binned mesh instances in the `binned_mesh_instances`
    /// array.
    binned_mesh_instance_count: u32,

    /// Padding.
    pad_a: vec2<u32>,
    /// Padding.
    pad_b: array<vec4<u32>, 14u>,
};

/// One mesh instance in a bin.
///
/// This corresponds to the CPU-side `GpuRenderBinnedMeshInstance` structure.
///
/// Note that this structure isn't sorted within the
/// `binned_mesh_instances` buffer. Instances from the same bin aren't
/// guaranteed to be adjacent to one another.
struct BinnedMeshInstance {
    /// The index of the `MeshInputUniform` corresponding to this mesh instance
    /// in the `MeshInputUniform` buffer.
    input_uniform_index: u32,
    /// The index of the bin that this mesh instance belongs to.
    bin_index: u32,
};

/// The number of threads in a workgroup.
const WORKGROUP_SIZE: u32 = 256u;

/// Metadata for the entire batch set.
@group(0) @binding(0) var<uniform> scene_unpacking_metadata: SceneUnpackingMetadata;

/// Information for each bin, including the indirect parameters offset and the
/// instance count.
@group(0) @binding(1) var<storage> bin_metadata: array<BinMetadata>;

/// The array of indirect parameters metadata that we fill out, one for each
/// batch.
@group(0) @binding(2) var<storage, read_write> indirect_parameters_metadata:
    array<IndirectParametersMetadata>;

/// A temporary buffer that stores the mesh uniform index of the last instance
/// plus one for each workgroup (i.e. for each 256-bin chunk).
///
/// This is accumulated in the second stage and written out in the third.
@group(0) @binding(3) var<storage, read_write> fan_buffer: array<u32>;

/// The input array of `BinnedMeshInstance`s.
///
/// Note that this array isn't sorted.
@group(0) @binding(4) var<storage> binned_mesh_instances: array<BinnedMeshInstance>;

/// The output list of `PreprocessWorkItem`s.
@group(0) @binding(5) var<storage, read_write> preprocess_work_items: array<PreprocessWorkItem>;

/// A mapping from the bin index to the metadata index within the `bin_metadata`
/// buffer.
@group(0) @binding(6) var<storage> bin_index_to_bin_metadata_index: array<u32>;

/// Scratch memory that stores the prefix sum for every element in our chunk.
var<workgroup> output_offsets: array<u32, 256>;

/// Unpacks the mesh instances and performs the first step of the prefix sum,
/// which computes the prefix sum for each 256-element chunk.
///
/// Note that this will be the *only* step in the operation if the total number
/// of bins in this batch set is 256 or fewer. Thus we must fill in the indirect
/// parameters metadata for each batch here, as we can't guarantee that the
/// following two steps will be run at all.
@compute @workgroup_size(256, 1, 1)
fn unpack_scene(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(global_invocation_id) global_id: vec3<u32>
) {
    if (global_id.x < scene_unpacking_metadata.binned_mesh_instance_count) {
        unpack_instance(global_id.x);
    }

    // There can be more instances than bins, in which case the trailing
    // workgroups have no bins to allocate.
    let block_start = group_id.x * WORKGROUP_SIZE;
    if (block_start >= scene_unpacking_metadata.bin_count) {
        return;
    }
    let block_size = min(WORKGROUP_SIZE, scene_unpacking_metadata.bin_count - block_start);

    // We're doing an exclusive sum, so start from the instance count of the
    // *previous* bin.
    //
    // If this is the first workgroup, take the first output index from the
    // metadata into account. But if this is the second chunk or beyond, don't
    // do that, as the second and third phases will add it in and we don't want
    // to double-count it.
    if (local_id.x == 0u) {
        output_offsets[0] = select(
            0u,
            scene_unpacking_metadata.first_output_mesh_uniform_index,
            group_id.x == 0u
        );
    } else if (local_id.x < block_size) {
        output_offsets[local_id.x] = bin_metadata[global_id.x - 1u].instance_count;
    }
    workgroupBarrier();

    // Prefix sum within our workgroup.
    hillis_steele_scan(local_id.x, block_size);

    // Now write the indirect parameters metadata for this batch. We fill in the
    // `base_output_index` with the value of the prefix sum (which might be
    // incomplete if this isn't the first chunk). We also populate a few
    // bookkeeping fields for later rendering passes to use.
    if (local_id.x < block_size) {
        let indirect_parameters_offset =
            scene_unpacking_metadata.first_indirect_parameters_index +
            bin_metadata[global_id.x].indirect_parameters_offset;
        indirect_parameters_metadata[indirect_parameters_offset].base_output_index =
            output_offsets[local_id.x];
        indirect_parameters_metadata[indirect_parameters_offset].batch_set_index =
            scene_unpacking_metadata.batch_set_index;
        // These parameters get filled in later. Initialize them to zero for now.
        // This is required in the case of the early/late instance counts
        // because the mesh preprocessing shader will atomically increment them.
        indirect_parameters_metadata[indirect_parameters_offset].mesh_index = 0u;
        indirect_parameters_metadata[indirect_parameters_offset].early_instance_count = 0u;
        indirect_parameters_metadata[indirect_parameters_offset].late_instance_count = 0u;
    }

    // If this is the last bin in the chunk, put the total number of instances
    // (plus the first output mesh uniform index if we're the first workgroup) in
    // the fan buffer in preparation for the next phase.
    if (local_id.x == block_size - 1u) {
        fan_buffer[group_id.x] =
            output_offsets[local_id.x] + bin_metadata[global_id.x].instance_count;
    }
}

/// Builds the `PreprocessWorkItem` for a single binned mesh instance.
fn unpack_instance(instance_index: u32) {
    // Unpack the `BinnedMeshInstance`.
    let input_uniform_index = binned_mesh_instances[instance_index].input_uniform_index;
    let bin_index = binned_mesh_instances[instance_index].bin_index;

    // Look up the indirect parameters index for this bin, relative to the first
    // indirect parameters offset for this batch set.
    let bin_metadata_index = bin_index_to_bin_metadata_index[bin_index];
    let indirect_parameters_offset = bin_metadata[bin_metadata_index].indirect_parameters_offset;

    // Determine the location we should write the work item to.
    let output_index = scene_unpacking_metadata.base_output_work_item_index + instance_index;

    // Write out the resulting work item.
    preprocess_work_items[output_index].input_index = input_uniform_index;
    preprocess_work_items[output_index].output_or_indirect_parameters_index =
        scene_unpacking_metadata.first_indirect_parameters_index + indirect_parameters_offset;
}

/// The second step of the prefix sum.
///
/// This step takes the intermediate fan values computed in the previous step
/// (i.e. the sum going out of each chunk) and performs one or more Hillis-Steele
/// scans in order to compute the fan value going into each chunk.
///
/// This step is omitted if there are 256 or fewer total draws.
@compute @workgroup_size(256, 1, 1)
fn allocate_global_scan(@builtin(local_invocation_id) local_id: vec3<u32>) {
    var sum = 0u;
    let chunk_count = div_ceil(scene_unpacking_metadata.bin_count, WORKGROUP_SIZE);

    // Do a sequential loop over each block of 256 chunks. Because each
    // iteration of this loop covers 64K meshes, the fact that it's sequential
    // isn't going to be a problem in practice.
    for (var block_start = 0u; block_start < chunk_count; block_start += WORKGROUP_SIZE) {
        // Set up the Hillis-Steele scan.
        let block_end = min(block_start + WORKGROUP_SIZE, chunk_count);
        let global_id = block_start + local_id.x;
        if (global_id < block_end) {
            output_offsets[local_id.x] = fan_buffer[global_id];
        }
        workgroupBarrier();

        // Perform the scan.
        hillis_steele_scan(local_id.x, WORKGROUP_SIZE);

        // Write the value back.
        // Note that we don't need a workgroup barrier here because
        // `hillis_steele_scan` already did one.
        if (global_id < block_end) {
            fan_buffer[global_id] = sum + output_offsets[local_id.x];
        }

        // Save the sum coming out of this block for the next one.
        sum += output_offsets[WORKGROUP_SIZE - 1u];
        workgroupBarrier();
    }
}

/// The third step of the prefix sum.
///
/// We take the summed fan value computed in the previous step and add it in to
/// each value of each chunk beyond the first. We dispatch one fewer workgroup
/// here than there are chunks, because there's nothing to do for the first
/// chunk.
///
/// This step is omitted if there are 256 or fewer total draws.
@compute @workgroup_size(256, 1, 1)
fn allocate_fan(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(global_invocation_id) global_id: vec3<u32>
) {
    let id = global_id.x + WORKGROUP_SIZE;
    let bin_count = scene_unpacking_metadata.bin_count;
    if (id >= bin_count) {
        return;
    }

    let fan_value = fan_buffer[group_id.x];
    let indirect_parameters_offset =
        scene_unpacking_metadata.first_indirect_parameters_index +
        bin_metadata[id].indirect_parameters_offset;
    indirect_parameters_metadata[indirect_parameters_offset].base_output_index += fan_value;
}

/// Calculates a running sum over the first `count` elements of
/// `output_offsets`.
/// https://en.wikipedia.org/wiki/Prefix_sum#Algorithm_1:_Shorter_span,_more_parallel
fn hillis_steele_scan(local_id: u32, count: u32) {
    for (var offset = 1u; offset < count; offset *= 2u) {
        var term = 0u;
        if (local_id >= offset) {
            term = output_offsets[local_id - offset];
        }
        workgroupBarrier();
        output_offsets[local_id] += term;
        workgroupBarrier();
    }
}

/// Divides unsigned integer a by b, rounding up.
fn div_ceil(a: u32, b: u32) -> u32 {
    return (a + b - 1u) / b;
}
