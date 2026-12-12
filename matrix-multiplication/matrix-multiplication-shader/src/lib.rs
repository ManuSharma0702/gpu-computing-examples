#![no_std]

use glam::UVec3;
use spirv_std::spirv;

const WG_SIZE: usize = 64;

#[spirv(compute(threads(64, 64, 1)))]
pub fn matrix_mult(
    #[spirv(global_invocation_id)] global_invocation_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(workgroup)] shared_data: &mut [u32; WG_SIZE],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input1: &[&[u32]],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] input2: &[&[u32]],
) {
}
