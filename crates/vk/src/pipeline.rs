//! Compute pipelines. Every pipeline has the same layout: no descriptor sets, 256 bytes of push constants
//! (buffer addresses and sizes).

use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use ash::vk;

use crate::Context;

pub const PUSH_BYTES: u32 = 256;

pub struct Pipeline {
    ctx: Arc<Context>,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub name: String,
}

#[derive(Default, Clone)]
pub struct PipelineOptions {
    /// Specialization constants, by constant_id 0, 1, 2, ...
    pub spec: Vec<u32>,
    /// Force wave32 or wave64 (RDNA runs both).
    pub subgroup_size: Option<u32>,
}

impl Pipeline {
    pub fn new(ctx: &Arc<Context>, name: &str, spirv: &[u8], opts: &PipelineOptions) -> Result<Self> {
        ensure!(spirv.len() % 4 == 0, "{name}: SPIR-V length is not a multiple of 4");
        let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let d = &ctx.device;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? };
        let ranges =
            [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(PUSH_BYTES)];
        let layout =
            unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)? };

        let entries: Vec<vk::SpecializationMapEntry> = (0..opts.spec.len() as u32)
            .map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(i * 4).size(4))
            .collect();
        let data: Vec<u8> = opts.spec.iter().flat_map(|v| v.to_le_bytes()).collect();
        let spec = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(opts.subgroup_size.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&spec);
        if opts.subgroup_size.is_some() {
            stage = stage.push_next(&mut sg).flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let pipeline = unsafe { d.create_compute_pipelines(ctx.pipeline_cache, &info, None) }
            .map_err(|(_, e)| e)
            .with_context(|| format!("creating pipeline {name}"))?[0];
        unsafe { d.destroy_shader_module(module, None) };
        Ok(Self { ctx: ctx.clone(), pipeline, layout, name: name.to_string() })
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            self.ctx.device.destroy_pipeline(self.pipeline, None);
            self.ctx.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Push-constant builder: appends little-endian fields with std430-like alignment.
#[derive(Default, Clone)]
pub struct Push(pub Vec<u8>);

impl Push {
    pub fn new() -> Self {
        Self(Vec::with_capacity(PUSH_BYTES as usize))
    }
    fn align(&mut self, a: usize) {
        while self.0.len() % a != 0 {
            self.0.push(0);
        }
    }
    pub fn u64(mut self, v: u64) -> Self {
        self.align(8);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u32(mut self, v: u32) -> Self {
        self.align(4);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f32(mut self, v: f32) -> Self {
        self.align(4);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}
