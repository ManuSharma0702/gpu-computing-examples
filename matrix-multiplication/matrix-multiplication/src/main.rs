use std::default;

use wgpu::{BindGroupEntry, BindGroupLayoutEntry, BufferDescriptor, BufferUsages, DeviceDescriptor, InstanceDescriptor, RequestAdapterOptions, ShaderStages, util::DeviceExt};

pub fn main() -> anyhow::Result<()> {
    env_logger::init();
    run().block_on();
    Ok(())
}

async fn run() {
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
                max_immediate_size: 4,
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
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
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
            immediate_size: 4 
        }
    );

    //pipeline
    let pipeline = device.create_compute_pipeline(
        &wgpu::ComputePipelineDescriptor { label: None, layout: Some(&pipeline_layout), module: &shader, entry_point: Some("matrix_mult"), compilation_options: Default::default(), cache: None }
    );

    //input data
    let input1 = vec![vec![..256];128];
    let input2 = vec![vec![..128];256];

    //buffers
    let input1_buffer = device.create_buffer_init(
        &wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&input1.iter().flatten().collect()), usage: BufferUsages::STORAGE }
    );   

    let input2_buffer = device.create_buffer_init(
        &wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&input2.iter().flatten().collect()), usage: BufferUsages::STORAGE }
    );

    let result_buffer = device.create_buffer(
        &BufferDescriptor {
            label: None,
            size: input1_buffer.size(),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false
        }
    );

    let readback_buffer = device.create_buffer(
        &BufferDescriptor {
            label: None,
            size: input1_buffer.size(),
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

}


