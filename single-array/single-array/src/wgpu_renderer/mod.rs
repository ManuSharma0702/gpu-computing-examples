
use anyhow::Ok;
use pollster::FutureExt;
use wgpu::{BindGroupLayoutEntry, BufferDescriptor, BufferUsages, DeviceDescriptor, PipelineLayoutDescriptor, RequestAdapterOptions, hal::CommandEncoder, util::DeviceExt};
pub fn main() -> anyhow::Result<()> {
    env_logger::init();
    run().block_on();
    Ok(())
}

async fn run() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance.request_adapter(&RequestAdapterOptions::default()).await
        .expect("Failed to get adapter");
    let (device, queue) = adapter.request_device(&DeviceDescriptor::default()).await
        .expect("Failed to get device");

    let shader = device.create_shader_module(wgpu::include_wgsl!(env!("SHADER_WGSL_PATH")));
    
    let bind_group_layout = device.create_bind_group_layout(
        &wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                count: None,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { 
                    ty: wgpu::BufferBindingType::Storage { read_only: true }, 
                    has_dynamic_offset: false, 
                    min_binding_size: None 
                }
            },
            BindGroupLayoutEntry {
                binding: 1,
                count: None,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: 
                    wgpu::BufferBindingType::Storage { read_only: false }, 
                    has_dynamic_offset: false, 
                    min_binding_size: None 
                }
            }]
        }
    );

    let pipeline_layout = device.create_pipeline_layout(
        &PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0
        }
    );

    let pipeline = device.create_compute_pipeline(
        &wgpu::ComputePipelineDescriptor { label: 
            Some("compute pipeline"), 
            layout: Some(&pipeline_layout), 
            module: &shader, 
            entry_point: Some("main_cs"),
            compilation_options: Default::default(), 
            cache: None 
        }
    );

    let input_data: Vec<u32> = (0..10000).collect();
    let input_buffer = device.create_buffer_init(
        &wgpu::util::BufferInitDescriptor { 
            label: None, 
            contents: bytemuck::cast_slice(&input_data), 
            usage: BufferUsages::COPY_DST | BufferUsages::STORAGE 
        }
    );

    let output_buffer =device.create_buffer(
        &wgpu::BufferDescriptor { 
            label: None, 
            size: input_buffer.size(),
            usage: BufferUsages::COPY_SRC | BufferUsages::STORAGE, 
            mapped_at_creation: false 
        }
    );


    let readback_buffer = device.create_buffer(
        &wgpu::BufferDescriptor {
            label: None,
            size: input_buffer.size(),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false
        }
    );

    let bind_group = device.create_bind_group(
        &wgpu::BindGroupDescriptor { 
            label: None, 
            layout: &pipeline.get_bind_group_layout(0), 
            entries: &[
                wgpu::BindGroupEntry{
                    binding: 0,
                    resource: input_buffer.as_entire_binding()
                },
                wgpu::BindGroupEntry{
                    binding: 1,
                    resource: output_buffer.as_entire_binding()
                },
            ]
        }
    );


    let mut encoder = device.create_command_encoder(
        &Default::default()
    );
    
    {
        let num_dispatches = input_data.len().div_ceil(64) as u32;
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(num_dispatches, 1, 1);
    }

    encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback_buffer, 0, output_buffer.size());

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
        input_data.iter().map(|x| 2 * x).collect::<Vec<u32>>()
    );
}



