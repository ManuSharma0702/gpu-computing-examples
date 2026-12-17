use wgpu::{BindGroupLayoutEntry, DeviceDescriptor, InstanceDescriptor, RequestAdapterOptions, ShaderStages};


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



    //input data



    //buffers




    //bind group





}


