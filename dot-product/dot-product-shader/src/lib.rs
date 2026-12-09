#![no_std]

use glam::UVec3;
use spirv_std::{arch::workgroup_memory_barrier_with_group_sync, spirv};

const WG_SIZE: usize = 64;

#[spirv(compute(threads(64)))]
pub fn partial_dot(
    #[spirv(global_invocation_id)] global_invocation_id: UVec3,
    #[spirv(local_invocation_id)] local_id: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input1: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] input2: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] partial: &mut [u32],
    #[spirv(workgroup_id)] workgroup_id: &spirv_std::glam::UVec3,
    #[spirv(workgroup)] shared_data: &mut [u32; WG_SIZE],
) {
    let index = global_invocation_id.x as usize;
    let local_index = local_id as usize;

    let val = input1[index] * input2[index];
    shared_data[local_index] = val;

    workgroup_memory_barrier_with_group_sync();

    let mut stride = WG_SIZE / 2;

    while stride > 0 {
        if local_index < stride {
            shared_data[local_index] += shared_data[local_index + stride];
        }
        workgroup_memory_barrier_with_group_sync();
        stride = stride / 2;
    }
    partial[workgroup_id.x as usize] = shared_data[0];
}

#[spirv(compute(threads(64)))]
pub fn reduce(
) {

}
