#![no_std]

use glam::UVec3;
use spirv_std::{arch::workgroup_memory_barrier_with_group_sync, spirv};

const WG_SIZE: usize = 64;

#[spirv(compute(threads(64)))]
pub fn partial_dot(
    #[spirv(global_invocation_id)] global_invocation_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input1: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] input2: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] partial: &mut [u32],
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(workgroup)] shared_data: &mut [u32; WG_SIZE],
) {
    let index = global_invocation_id.x as usize;
    let local_index = local_id.x as usize;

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
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(global_invocation_id)] global_invocation_id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] partial: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] result: &mut [u32],
    #[spirv(workgroup)] shared_data: &mut [u32; WG_SIZE],
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(push_constant)] input_len: &u32,
) {
    let local_index = local_id.x as usize;
    let global_index = global_invocation_id.x as usize;
    let workgroup_index = workgroup_id.x as usize;

    shared_data[local_index] = if global_index < *input_len as usize {
        partial[global_index]
    } else {
        0
    };

    workgroup_memory_barrier_with_group_sync();

    let mut stride = WG_SIZE / 2;

    while stride > 0 {
        if local_index < stride {
            shared_data[local_index] += shared_data[local_index + stride];
        }
        stride /= 2;
        workgroup_memory_barrier_with_group_sync();
    }

    if local_index == 0 {
        result[workgroup_index] = shared_data[0];
    }

}
