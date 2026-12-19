use bytemuck::{Pod, Zeroable};
use wgpu::{BindGroupEntry, BindGroupLayoutEntry, BufferDescriptor, BufferUsages, DeviceDescriptor, InstanceDescriptor, RequestAdapterOptions, ShaderStages, include_wgsl, util::DeviceExt};

#[repr(C)]
#[derive(Pod, Copy, Clone, Zeroable)]
pub struct MatrixDimensions {
    common_size: u32,
    input1_rows: u32,
    input2_cols: u32,
}

use pollster::FutureExt;
pub fn main() -> anyhow::Result<()> {
    env_logger::init();
    run().block_on();
    Ok(())
}
const INPUT1_ROW: usize = 128 as usize;
const INPUT1_COL: usize = 256 as usize;
const INPUT2_ROW: usize = 256 as usize;
const INPUT2_COL: usize = 128 as usize;



async fn run() {
    let dimensions = MatrixDimensions {
        common_size: INPUT1_COL as u32,
        input1_rows: INPUT1_ROW as u32,
        input2_cols: INPUT2_COL as u32
    };
    let instance = wgpu::Instance::new(
        InstanceDescriptor::new_without_display_handle_from_env()
    );

    let adapter = instance.request_adapter(
        &RequestAdapterOptions::default()
    ).await.expect("Failed to get adapter");


    let (device, queue) = adapter.request_device(
        &DeviceDescriptor{
            required_features: wgpu::Features::IMMEDIATES,
            required_limits: wgpu::Limits {
                max_immediate_size: 12,
                ..Default::default()
            },
            ..Default::default()
        }
    ).await.expect("Failed to get device");

    let shader = device.create_shader_module(include_wgsl!(env!("MATRIX_MULTIPLICATION_SHADER_WGSL_PATH")));
 
    //bind group layout
    let bind_group_layout = device.create_bind_group_layout(
        &wgpu::BindGroupLayoutDescriptor { 
            label: None, 
            entries: &[
                BindGroupLayoutEntry{
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None
                },
                BindGroupLayoutEntry{
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None
                },
                BindGroupLayoutEntry{
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None
                }
            ]
        }
    );

    //pipeline layout
    let pipeline_layout = device.create_pipeline_layout(
        &wgpu::PipelineLayoutDescriptor { 
            label: None , 
            bind_group_layouts: &[Some(&bind_group_layout)], 
            immediate_size: size_of::<MatrixDimensions>() as u32
        }
    );

    //pipeline
    let pipeline = device.create_compute_pipeline(
        &wgpu::ComputePipelineDescriptor { label: None, layout: Some(&pipeline_layout), module: &shader, entry_point: Some("matrix_mult"), compilation_options: Default::default(), cache: None }
    );

    //input data
    

    let input1: Vec<Vec<u32>> = vec![(0..INPUT1_COL as u32).collect(); INPUT1_ROW];
    let input2: Vec<Vec<u32>> = vec![(0..INPUT2_COL as u32).collect(); INPUT2_ROW];

    let input1_flat: Vec<u32> = input1.into_iter().flatten().collect();
    let input2_ref = &input2;
    let input2_transposed: Vec<u32> = (0..INPUT2_COL)
    .flat_map(|col| {
        (0..INPUT2_ROW).map(move |row| input2_ref[row][col])
    })
    .collect(); 

    //buffers
    let input1_buffer = device.create_buffer_init(
        &wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&input1_flat), usage: BufferUsages::STORAGE }
    );   

    let input2_buffer = device.create_buffer_init(
        &wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&input2_transposed), usage: BufferUsages::STORAGE }
    );

    let result_buffer_size = INPUT1_ROW * INPUT2_COL * std::mem::size_of::<u32>();

    let result_buffer = device.create_buffer(
        &BufferDescriptor {
            label: None,
            size: result_buffer_size as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false
        }
    );

    let readback_buffer = device.create_buffer(
        &BufferDescriptor {
            label: None,
            size: result_buffer_size as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false
        }
    );

    //bind group
    let bind_group = device.create_bind_group(
        &wgpu::BindGroupDescriptor { 
            label: None, 
            layout: &bind_group_layout, 
            entries: &[
                BindGroupEntry{
                    binding: 0,
                    resource: input1_buffer.as_entire_binding()
                },
                BindGroupEntry{
                    binding: 1,
                    resource: input2_buffer.as_entire_binding()
                },
                BindGroupEntry{
                    binding: 2,
                    resource: result_buffer.as_entire_binding()
                }
            ]
        }
    );


   let mut encoder = device.create_command_encoder(
       &Default::default()
   );

   {
       let num_dispatches_x = INPUT2_COL.div_ceil(8);
       let num_dispatches_y = INPUT1_ROW.div_ceil(8);

       let mut pass = encoder.begin_compute_pass(
           &Default::default()
       );

       pass.set_pipeline(&pipeline);
       pass.set_immediates(0, bytemuck::bytes_of(&dimensions));
       pass.set_bind_group(0, &bind_group, &[]);
       pass.dispatch_workgroups(num_dispatches_x as u32, num_dispatches_y as u32, 1);

   }

   encoder.copy_buffer_to_buffer(&result_buffer, 0, &readback_buffer, 0, result_buffer.size());
   queue.submit([encoder.finish()]);
   let buffer_slice = readback_buffer.slice(..);
   buffer_slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());

   device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
   let data = buffer_slice.get_mapped_range().unwrap();
   let result = data
   .as_chunks::<4>()
   .0
   .iter()
   .map(|b| u32::from_ne_bytes(*b))
   .collect::<Vec<_>>();
   drop(data);
   readback_buffer.unmap();

   assert_eq!(
       result,
       matrix_mult(input1_flat, input2_transposed)
   );

}


fn matrix_mult(input1: Vec<u32>, input2: Vec<u32>) -> Vec<u32> {

   let mut expected = vec![0u32; INPUT1_ROW * INPUT2_COL];
   for row in 0..INPUT1_ROW {
       for col in 0..INPUT2_COL {
           let mut sum = 0u32;

           for k in 0..INPUT1_COL {
               sum += input1[row * INPUT1_COL + k]
                   * input2[col * INPUT1_COL + k];
           }

           expected[row * INPUT2_COL + col] = sum;
       }
   }
   expected
}

