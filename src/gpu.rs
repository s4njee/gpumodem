use crate::protocol::{check_chunk, groups};
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::borrow::Cow;
use std::sync::mpsc;
use wgpu::*;

#[cfg(not(target_endian = "little"))]
compile_error!("the GPU pixel byte layout currently requires a little-endian host");

pub struct Gpu {
    info: AdapterInfo,
    device: Device,
    queue: Queue,
    pack_pipeline: ComputePipeline,
    unpack_pipeline: ComputePipeline,
    bind_group: BindGroup,
    src: Buffer,
    dst: Buffer,
    cfg: Buffer,
    errors: Buffer,
    readback: Buffer,
    padding: Vec<u8>,
    max_raw: usize,
}

impl Gpu {
    pub fn new(max_raw: usize, gpu_match: Option<&str>) -> Result<Self> {
        check_chunk(max_raw)?;
        let backends = if cfg!(target_os = "macos") {
            Backends::METAL
        } else {
            Backends::VULKAN
        };
        let instance = Instance::new(&InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let name_filter = gpu_match.map(str::to_lowercase);
        let mut choices = instance.enumerate_adapters(backends);
        choices.sort_by_key(|a| match a.get_info().device_type {
            DeviceType::DiscreteGpu => 0,
            DeviceType::IntegratedGpu => 1,
            _ => 2,
        });
        let found = choices
            .iter()
            .map(|a| a.get_info().name)
            .collect::<Vec<_>>()
            .join(", ");
        let adapter = choices
            .into_iter()
            .find(|a| {
                let info = a.get_info();
                info.device_type != DeviceType::Cpu
                    && name_filter
                        .as_ref()
                        .is_none_or(|n| info.name.to_lowercase().contains(n))
            })
            .with_context(|| {
                format!(
                    "no non-CPU {:?} adapter matched {:?}; visible adapters: [{}]",
                    backends, gpu_match, found
                )
            })?;
        let info = adapter.get_info();
        let capacity = (groups(max_raw) * 16) as u64;
        let available = adapter.limits();
        ensure!(
            capacity <= u64::from(available.max_storage_buffer_binding_size)
                && capacity + 4 <= available.max_buffer_size,
            "chunk won't fit the GPU's buffer limits; lower --chunk-mib"
        );
        let mut required = Limits::downlevel_defaults();
        required.max_storage_buffer_binding_size = required
            .max_storage_buffer_binding_size
            .max(capacity as u32);
        required.max_buffer_size = required.max_buffer_size.max(capacity + 4);
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("gpumodem GPU"),
            required_limits: required,
            ..Default::default()
        }))
        .context("request GPU device")?;

        device.push_error_scope(ErrorFilter::Validation);
        let storage = |binding, read_only| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("modem buffers"),
            entries: &[
                storage(0, true),
                storage(1, false),
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(3, false),
            ],
        });
        let pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("modem layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("modem WGSL"),
            source: ShaderSource::Wgsl(Cow::Borrowed(include_str!("modem.wgsl"))),
        });
        let make_pipeline = |entry| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pack_pipeline = make_pipeline("pack");
        let unpack_pipeline = make_pipeline("unpack");
        let buf = |name, size, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some(name),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let src = buf(
            "chunk input",
            capacity,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let dst = buf(
            "chunk output",
            capacity,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let cfg = buf(
            "parameters",
            16,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let errors = buf(
            "bad pixels",
            4,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        let readback = buf(
            "readback",
            capacity + 4,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        );
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("modem binding"),
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: src.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: dst.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: cfg.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: errors.as_entire_binding(),
                },
            ],
        });
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(anyhow!("GPU setup validation: {e}"));
        }
        Ok(Self {
            info,
            device,
            queue,
            pack_pipeline,
            unpack_pipeline,
            bind_group,
            src,
            dst,
            cfg,
            errors,
            readback,
            padding: Vec::new(),
            max_raw,
        })
    }

    pub fn adapter(&self) -> &AdapterInfo {
        &self.info
    }

    pub fn pack(&mut self, data: &[u8], output: &mut Vec<u8>) -> Result<()> {
        self.transform(false, data, data.len(), output)
    }

    pub fn unpack(&mut self, pixels: &[u8], raw_len: usize, output: &mut Vec<u8>) -> Result<()> {
        self.transform(true, pixels, raw_len, output)
    }

    fn transform(
        &mut self,
        unpack: bool,
        input: &[u8],
        raw: usize,
        output: &mut Vec<u8>,
    ) -> Result<()> {
        output.clear();
        ensure!(raw <= self.max_raw, "GPU chunk exceeds initialized limit");
        let blocks = groups(raw);
        let padded = blocks * 12;
        let pixels = blocks * 16;
        ensure!(
            input.len() == if unpack { pixels } else { raw },
            "unexpected GPU input length"
        );
        if raw == 0 {
            return Ok(());
        }
        if unpack || padded == raw {
            self.queue.write_buffer(&self.src, 0, input);
        } else {
            self.padding.clear();
            self.padding.extend_from_slice(input);
            self.padding.resize(padded, 0);
            self.queue.write_buffer(&self.src, 0, &self.padding);
        }
        let mut settings = [0u8; 16];
        settings[..4].copy_from_slice(&(blocks as u32).to_le_bytes());
        self.queue.write_buffer(&self.cfg, 0, &settings);

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("transform chunk"),
            });
        if unpack {
            encoder.clear_buffer(&self.errors, 0, None);
        }
        {
            let mut cmd = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            cmd.set_pipeline(if unpack {
                &self.unpack_pipeline
            } else {
                &self.pack_pipeline
            });
            cmd.set_bind_group(0, &self.bind_group, &[]);
            cmd.dispatch_workgroups((blocks as u32).div_ceil(128), 1, 1);
        }
        let gpu_out = if unpack { padded } else { pixels } as u64;
        encoder.copy_buffer_to_buffer(&self.dst, 0, &self.readback, 0, gpu_out);
        if unpack {
            encoder.copy_buffer_to_buffer(&self.errors, 0, &self.readback, gpu_out, 4);
        }
        let submission = self.queue.submit([encoder.finish()]);
        let slice = self.readback.slice(..gpu_out + if unpack { 4 } else { 0 });
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .context("wait for GPU readback")?;
        rx.recv()
            .context("GPU readback callback did not run")?
            .context("map readback buffer")?;
        let mapped = slice.get_mapped_range();
        let invalid = if unpack {
            u32::from_le_bytes(
                mapped[gpu_out as usize..gpu_out as usize + 4]
                    .try_into()
                    .unwrap(),
            )
        } else {
            0
        };
        if invalid == 0 {
            output.extend_from_slice(&mapped[..if unpack { raw } else { pixels }]);
        }
        drop(mapped);
        self.readback.unmap();
        if invalid != 0 {
            bail!("GPU pixel parity failed for {invalid} pixel(s)");
        }
        Ok(())
    }
}

pub fn cpu_pack(data: &[u8]) -> Vec<u8> {
    let mut reference = vec![0; groups(data.len()) * 16];
    for (s, rgb) in data.chunks(3).enumerate() {
        let mut parity = 0;
        for (i, byte) in rgb.iter().copied().enumerate() {
            reference[s * 4 + i] = byte;
            parity ^= byte;
        }
        reference[s * 4 + 3] = parity;
    }
    reference
}

pub fn self_test(gpu_match: Option<&str>) -> Result<()> {
    let mut gpu = Gpu::new(1024 * 1024 + 17, gpu_match)?;
    eprintln!(
        "GPU: {} ({:?}, {:?})",
        gpu.adapter().name,
        gpu.adapter().backend,
        gpu.adapter().device_type
    );
    let mut encoded = Vec::new();
    let mut decoded = Vec::new();
    let lengths = [
        0,
        1,
        2,
        3,
        4,
        11,
        12,
        13,
        15,
        16,
        17,
        255,
        1535,
        1536,
        1537,
        1024 * 1024 + 17,
    ];
    for n in lengths {
        let input = (0..n)
            .map(|i| (((i * 173) ^ (i >> 7)) & 255) as u8)
            .collect::<Vec<_>>();
        gpu.pack(&input, &mut encoded)?;
        ensure!(
            encoded == cpu_pack(&input),
            "GPU pack disagrees with CPU oracle at {n} bytes"
        );
        gpu.unpack(&encoded, input.len(), &mut decoded)?;
        ensure!(input == decoded, "GPU unpack mismatch at {n} bytes");
    }
    encoded[41] ^= 1;
    ensure!(
        gpu.unpack(&encoded, lengths[lengths.len() - 1], &mut decoded)
            .is_err_and(|e| e.to_string().contains("parity failed")),
        "GPU unpack did not detect single-bit corruption"
    );
    println!(
        "GPU self-test passed: {} sizes, CPU oracle, partial groups, and parity fault",
        lengths.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::cpu_pack;

    #[test]
    fn pixel_oracle() {
        assert_eq!(
            cpu_pack(&[1, 2, 4, 8, 16, 32, 64, 128, 255, 0, 15, 240]),
            [1, 2, 4, 7, 8, 16, 32, 56, 64, 128, 255, 63, 0, 15, 240, 255]
        );
        assert_eq!(
            cpu_pack(&[7]),
            [7, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }
}
