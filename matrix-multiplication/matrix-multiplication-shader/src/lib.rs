#![no_std]

use glam::UVec3;
use spirv_std::{arch::workgroup_memory_barrier_with_group_sync, spirv};


const WG_DIM: usize = 8;

#[repr(C)]
pub struct MatrixDimensions {
    common_size: u32,
    input1_rows: u32,
    input2_cols: u32,
}

const MAX_SIZE: usize = 256;

#[spirv(compute(threads(8, 8, 1)))]
pub fn matrix_mult(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(workgroup)] shared_data_input_1: &mut [[u32; MAX_SIZE]; WG_DIM],
    #[spirv(workgroup)] shared_data_input_2: &mut [[u32; MAX_SIZE]; WG_DIM],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input1: &[u32],
    //pass the second array as transposed
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] input2: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] result: &mut [u32],
    #[spirv(push_constant)] dimensions: &MatrixDimensions,
) {
    let tid_x = local_id.x as usize;
    let tid_y = local_id.y as usize;

    let n = dimensions.common_size as usize;
    let input1_rows = dimensions.input1_rows as usize;
    let input2_cols = dimensions.input2_cols as usize;
    let chunk_size = n.div_ceil(8);

    // A: 64 X threads cooperate to load one row.
    // Y identifies which row.
    let row_a = (workgroup_id.y * 8 + local_id.y) as usize;

    let start_a = tid_x * chunk_size;
    let end_a = (start_a + chunk_size).min(n);

    for k in start_a..end_a {
        shared_data_input_1[tid_y][k] = if row_a < input1_rows {
            input1[row_a * n + k]
        } else {
            0
        }
    }

    // B is transposed: each row represents an original column.
    // Y threads cooperate to load one column.
    // X identifies which column.
    let col_b = (workgroup_id.x * 8 + local_id.x) as usize;

    let start_b = tid_y * chunk_size;
    let end_b = (start_b + chunk_size).min(n);

    for k in start_b..end_b {
        shared_data_input_2[tid_x][k] = if col_b < input2_cols {
            input2[col_b * n + k]
        } else {
            0
        }
    }

    workgroup_memory_barrier_with_group_sync();
    // now each thread will access shared_data memory to get their row and col for dot_product

    let mut res = 0;
    for i in 0..n {
        res += shared_data_input_1[tid_y][i] * shared_data_input_2[tid_x][i]
    }

    result[row_a * input2_cols + col_b] = res;

}
