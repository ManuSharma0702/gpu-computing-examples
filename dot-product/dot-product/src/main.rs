use bytemuck::bytes_of;
use wgpu::{BindGroupEntry, BindGroupLayoutEntry, BufferUsages, PipelineCompilationOptions, RequestAdapterOptions, ShaderStages, include_wgsl, util::DeviceExt};

use pollster::FutureExt;

pub fn main() -> anyhow::Result<()> {
    env_logger::init();
    run().block_on();
    Ok(())
}

async fn run () {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance.request_adapter(&RequestAdapterOptions::default()).await.expect("Failed to get adapter");

    let (device, queue) = adapter.request_device(
    &wgpu::DeviceDescriptor {
        required_features: wgpu::Features::IMMEDIATES,
        required_limits: wgpu::Limits {
            max_immediate_size: 4,
            ..Default::default()
        },
        ..Default::default()
    }).await.unwrap();

    let shader = device.create_shader_module(include_wgsl!(env!("DOT_PRODUCT_SHADER_WGSL_PATH")));

    //bind group layout
    let partial_dot_bind_group_layout = device.create_bind_group_layout(
        &wgpu::BindGroupLayoutDescriptor { 
            label: None, 
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    count: None,
                    ty: wgpu::BindingType::Buffer { 
                        ty: wgpu::BufferBindingType::Storage { read_only: true }, 
                        has_dynamic_offset: false, 
                        min_binding_size: None 
                    }
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    count: None,
                    ty: wgpu::BindingType::Buffer { 
                        ty: wgpu::BufferBindingType::Storage { read_only: true }, 
                        has_dynamic_offset: false, 
                        min_binding_size: None 
                    }
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    count: None,
                    ty: wgpu::BindingType::Buffer { 
                        ty: wgpu::BufferBindingType::Storage { read_only: false }, 
                        has_dynamic_offset: false, 
                        min_binding_size: None 
                    }
                }
            ]
        }
    );

    let reduce_bind_group_layout = device.create_bind_group_layout(
        &wgpu::BindGroupLayoutDescriptor { 
            label: None, 
            entries: &[
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    count: None,
                    ty: wgpu::BindingType::Buffer { 
                        ty: wgpu::BufferBindingType::Storage { read_only: false }, 
                        has_dynamic_offset: false, 
                        min_binding_size: None 
                    }
                },                
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    count: None,
                    ty: wgpu::BindingType::Buffer { 
                        ty: wgpu::BufferBindingType::Storage { read_only: false }, 
                        has_dynamic_offset: false, 
                        min_binding_size: None 
                    }
                }
            ]
        }
    );


    //pipeline layout
    let partial_dot_pipeline_layout = device.create_pipeline_layout(
        &wgpu::PipelineLayoutDescriptor { 
            label: None, 
            bind_group_layouts: &[Some(&partial_dot_bind_group_layout)], 
            immediate_size: 4,
        }
    );

    let reduce_pipeline_layout = device.create_pipeline_layout(
        &wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&reduce_bind_group_layout)],
            immediate_size: 4
        }
    );

    //pipeline
    let partial_dot_pipeline = device.create_compute_pipeline(
        &wgpu::ComputePipelineDescriptor { 
            label: None, 
            layout: Some(&partial_dot_pipeline_layout), 
            module: &shader, 
            entry_point: Some("partial_dot"), 
            compilation_options: PipelineCompilationOptions::default(), 
            cache: None
        }
    );

    let reduce_pipeline = device.create_compute_pipeline(
        &wgpu::ComputePipelineDescriptor { 
            label: None, 
            layout: Some(&reduce_pipeline_layout), 
            module: &shader, 
            entry_point: Some("reduce"), 
            compilation_options: PipelineCompilationOptions::default(), 
            cache: None
        }
    );

    //input data

    let input_data1: Vec<u32> = (0..100).collect();
    let input_data2: Vec<u32> = (0..100).collect();

    //buffers
    let input_buffer1 = device.create_buffer_init(
        &wgpu::util::BufferInitDescriptor { 
            label: None, 
            contents: bytemuck::cast_slice(&input_data1), 
            usage: BufferUsages::STORAGE
        }
    );
    let input_buffer2 = device.create_buffer_init(
        &wgpu::util::BufferInitDescriptor { 
            label: None, 
            contents: bytemuck::cast_slice(&input_data2), 
            usage: BufferUsages::STORAGE
        }
    );

    let partial = device.create_buffer(
        &wgpu::wgt::BufferDescriptor { 
            label: None, 
            size: input_buffer1.size(), 
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC, 
            mapped_at_creation: false 
        }
    );

    let result = device.create_buffer(
        &wgpu::wgt::BufferDescriptor { 
            label: None, 
            size: input_buffer1.size(), 
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC, 
            mapped_at_creation: false
        }
    );

    let readback_buffer = device.create_buffer(
        &wgpu::BufferDescriptor {
            label: None,
            size: input_buffer1.size(),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false
        }
    );

    //bind group
    let partial_dot_bind_group = device.create_bind_group(
        &wgpu::BindGroupDescriptor { 
            label: None, 
            layout: &partial_dot_bind_group_layout, 
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: input_buffer1.as_entire_binding()
                },
                BindGroupEntry {
                    binding: 1,
                    resource: input_buffer2.as_entire_binding()
                },
                BindGroupEntry {
                    binding: 2,
                    resource: partial.as_entire_binding()
                }
            ]
        }
    );

    let partial_to_result_bind_group = device.create_bind_group(
        &wgpu::BindGroupDescriptor { 
            label: None, 
            layout: &reduce_bind_group_layout, 
            entries: &[
                BindGroupEntry {
                    binding: 2,
                    resource: partial.as_entire_binding()
                },
                BindGroupEntry {
                    binding: 3,
                    resource: result.as_entire_binding()
                }
            ]
        }
    );
    

    let result_to_partial_bind_group = device.create_bind_group(
        &wgpu::BindGroupDescriptor { 
            label: None, 
            layout: &reduce_bind_group_layout, 
            entries: &[
                BindGroupEntry {
                    binding: 2,
                    resource: result.as_entire_binding()
                },
                BindGroupEntry {
                    binding: 3,
                    resource: partial.as_entire_binding()
                }
            ]
        }
    );
    

    let mut encoder = device.create_command_encoder(
        &Default::default()
    );

    let base = input_data1.len().div_ceil(64) as u32;
    
    //partial dot
    {
        let num_dispatches = base;
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&partial_dot_pipeline);
        pass.set_bind_group(0, &partial_dot_bind_group, &[]);
        pass.dispatch_workgroups(num_dispatches, 1, 1);
    }
    //reduction loop
    let mut read_partial = true;
    let mut current_len = base;
    while current_len > 1 {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let num_dispatches = current_len.div_ceil(64) as u32;
        pass.set_pipeline(&reduce_pipeline);
        if read_partial {
            pass.set_bind_group(0, &partial_to_result_bind_group, &[]);
        } else {
            pass.set_bind_group(0, &result_to_partial_bind_group, &[]);
        }
        pass.set_immediates(0, bytes_of(&current_len));
        pass.dispatch_workgroups(num_dispatches, 1, 1);
        current_len = num_dispatches;
        read_partial = !read_partial
    }

    if !read_partial {
        encoder.copy_buffer_to_buffer(&result, 0, &readback_buffer, 0, 4);
    } else {
        encoder.copy_buffer_to_buffer(&partial, 0, &readback_buffer, 0, 4);
    }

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
    assert_eq!(result[0] as u64, dot_product(&input_data1, &input_data2));

}

fn dot_product(a: &[u32], b: &[u32]) -> u64 {
    assert_eq!(a.len(), b.len(), "Vectors must have equal lengths");

    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as u64) * (*y as u64))
        .sum()
}
