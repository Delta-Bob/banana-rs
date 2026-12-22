//! Command recording, submission, timeline semaphores and GPU timestamps.

use std::sync::Arc;

use anyhow::Result;
use ash::vk;

use crate::{Buffer, Context, Pipeline, SparseBuffer};

/// Anything backed by a `VkBuffer`, for copy and fill commands.
pub trait Handle {
    fn handle(&self) -> vk::Buffer;
}
impl Handle for Buffer {
    fn handle(&self) -> vk::Buffer {
        self.buffer
    }
}
impl Handle for SparseBuffer {
    fn handle(&self) -> vk::Buffer {
        self.buffer
    }
}

pub struct Cmd {
    ctx: Arc<Context>,
    pool: vk::CommandPool,
    pub cb: vk::CommandBuffer,
    fence: vk::Fence,
    queue: vk::Queue,
}

impl Cmd {
    pub fn new(ctx: &Arc<Context>) -> Result<Self> {
        Self::on(ctx, ctx.queue)
    }

    /// A command buffer for the second queue (`Context::queue2`).
    pub fn new2(ctx: &Arc<Context>) -> Result<Self> {
        Self::on(ctx, ctx.queue2)
    }

    fn on(ctx: &Arc<Context>, queue: vk::Queue) -> Result<Self> {
        let d = &ctx.device;
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let cb = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0]
        };
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let fence = unsafe { d.create_fence(&fence_info, None)? };
        Ok(Self { ctx: ctx.clone(), pool, cb, fence, queue })
    }

    /// Starts recording. `reusable` allows submitting the same recording many times.
    pub fn begin(&self, reusable: bool) -> Result<&Self> {
        let flags = if reusable {
            vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
        } else {
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
        };
        unsafe {
            self.ctx.device.reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty())?;
            self.ctx.device.begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default().flags(flags))?;
        }
        Ok(self)
    }

    pub fn end(&self) -> Result<()> {
        unsafe { self.ctx.device.end_command_buffer(self.cb)? };
        Ok(())
    }

    pub fn dispatch(&self, p: &Pipeline, groups: [u32; 3], push: &[u8]) -> &Self {
        let d = &self.ctx.device;
        unsafe {
            d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            if !push.is_empty() {
                d.cmd_push_constants(self.cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            d.cmd_dispatch(self.cb, groups[0], groups[1], groups[2]);
        }
        self
    }

    /// Makes all earlier shader writes visible to later shaders (compute only: a wider barrier costs a few
    /// microseconds more on RADV, and decode records hundreds).
    pub fn barrier(&self) -> &Self {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        unsafe { self.ctx.device.cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
        self
    }

    /// Makes all earlier shader and transfer writes visible to later shaders and transfers.
    pub fn transfer_barrier(&self) -> &Self {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_READ
                    | vk::AccessFlags2::SHADER_WRITE
                    | vk::AccessFlags2::TRANSFER_READ
                    | vk::AccessFlags2::TRANSFER_WRITE,
            )];
        unsafe { self.ctx.device.cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
        self
    }

    /// Makes host writes made during the submission (after a `wait_host_event`) visible to later shaders.
    pub fn host_write_barrier(&self) -> &Self {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::HOST)
            .src_access_mask(vk::AccessFlags2::HOST_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_STORAGE_READ)];
        unsafe { self.ctx.device.cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
        self
    }

    /// Makes shader writes visible to the host after the submission completes.
    pub fn host_barrier(&self) -> &Self {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe { self.ctx.device.cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
        self
    }

    pub fn copy(&self, src: &impl Handle, src_off: u64, dst: &impl Handle, dst_off: u64, size: u64) -> &Self {
        let r = [vk::BufferCopy::default().src_offset(src_off).dst_offset(dst_off).size(size)];
        unsafe { self.ctx.device.cmd_copy_buffer(self.cb, src.handle(), dst.handle(), &r) };
        self
    }

    pub fn fill(&self, dst: &impl Handle, off: u64, size: u64, value: u32) -> &Self {
        unsafe { self.ctx.device.cmd_fill_buffer(self.cb, dst.handle(), off, size, value) };
        self
    }

    pub fn timestamp(&self, q: &Timestamps, index: u32) -> &Self {
        unsafe {
            self.ctx.device.cmd_write_timestamp2(self.cb, vk::PipelineStageFlags2::ALL_COMMANDS, q.pool, index)
        };
        self
    }

    /// Signals `e` once all earlier commands have finished (the CPU can poll it without a syscall).
    pub fn set_event(&self, e: vk::Event) -> &Self {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe { self.ctx.device.cmd_set_event2(self.cb, e, &vk::DependencyInfo::default().memory_barriers(&mb)) };
        self
    }

    /// Stalls later commands until the CPU sets `e` (vkSetEvent); makes host writes visible to them.
    pub fn wait_host_event(&self, e: vk::Event) -> &Self {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::HOST)
            .src_access_mask(vk::AccessFlags2::HOST_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ)];
        let deps = [vk::DependencyInfo::default().memory_barriers(&mb)];
        unsafe { self.ctx.device.cmd_wait_events2(self.cb, &[e], &deps) };
        self
    }

    /// Until `end_skip`, every dispatch runs only if the u32 at `offset` in `b` is non-zero when the GPU reaches it
    /// (on a compute queue RADV checks it before each dispatch: COND_EXEC). Barriers, events and timestamps
    /// always run.
    pub fn skip_if_zero(&self, b: &crate::Buffer, offset: u64) -> &Self {
        let info = vk::ConditionalRenderingBeginInfoEXT::default().buffer(b.buffer).offset(offset);
        unsafe { (self.ctx.ext_cond.fp().cmd_begin_conditional_rendering_ext)(self.cb, &info) };
        self
    }

    pub fn end_skip(&self) -> &Self {
        unsafe { (self.ctx.ext_cond.fp().cmd_end_conditional_rendering_ext)(self.cb) };
        self
    }

    /// `set_event` on a `HostEvent` (the CPU polls it with `HostEvent::is_set`).
    pub fn set_host(&self, e: &HostEvent) -> &Self {
        self.set_event(e.ev)
    }

    /// `wait_host_event` on a `HostEvent`.
    pub fn wait_host(&self, e: &HostEvent) -> &Self {
        self.wait_host_event(e.ev)
    }

    pub fn reset_timestamps(&self, q: &Timestamps) -> &Self {
        unsafe { self.ctx.device.cmd_reset_query_pool(self.cb, q.pool, 0, q.n) };
        self
    }

    /// Submits and blocks until done.
    pub fn submit_wait(&self) -> Result<()> {
        self.submit(&[], &[])?;
        self.wait()
    }

    /// Submits, waiting on and signalling timeline semaphore values. Signals the internal fence.
    pub fn submit(&self, waits: &[(&Timeline, u64)], signals: &[(&Timeline, u64)]) -> Result<()> {
        unsafe { self.ctx.device.reset_fences(&[self.fence])? };
        self.submit_inner(waits, signals, self.fence)
    }

    /// Submits without the fence, so the same (reusable) recording can be in flight many times.
    pub fn submit_unfenced(&self, waits: &[(&Timeline, u64)], signals: &[(&Timeline, u64)]) -> Result<()> {
        self.submit_inner(waits, signals, vk::Fence::null())
    }

    fn submit_inner(&self, waits: &[(&Timeline, u64)], signals: &[(&Timeline, u64)], fence: vk::Fence) -> Result<()> {
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cb)];
        let w: Vec<_> = waits
            .iter()
            .map(|(t, v)| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(t.sem)
                    .value(*v)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .collect();
        let s: Vec<_> = signals
            .iter()
            .map(|(t, v)| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(t.sem)
                    .value(*v)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .collect();
        let info = [vk::SubmitInfo2::default().command_buffer_infos(&cbs).wait_semaphore_infos(&w).signal_semaphore_infos(&s)];
        unsafe { self.ctx.device.queue_submit2(self.queue, &info, fence)? };
        Ok(())
    }

    /// Non-blocking completion check (for busy-waiting).
    pub fn done(&self) -> bool {
        unsafe { self.ctx.device.get_fence_status(self.fence).unwrap_or(true) }
    }

    pub fn wait(&self) -> Result<()> {
        unsafe { self.ctx.device.wait_for_fences(&[self.fence], true, u64::MAX)? };
        Ok(())
    }
}

impl Drop for Cmd {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.wait_for_fences(&[self.fence], true, 5_000_000_000);
            self.ctx.device.destroy_fence(self.fence, None);
            self.ctx.device.destroy_command_pool(self.pool, None);
        }
    }
}

pub struct Timeline {
    ctx: Arc<Context>,
    pub sem: vk::Semaphore,
}

impl Timeline {
    pub fn new(ctx: &Arc<Context>, initial: u64) -> Result<Self> {
        let mut t = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(initial);
        let sem = unsafe { ctx.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut t), None)? };
        Ok(Self { ctx: ctx.clone(), sem })
    }

    pub fn signal(&self, v: u64) -> Result<()> {
        unsafe { self.ctx.device.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(self.sem).value(v))? };
        Ok(())
    }

    pub fn wait(&self, v: u64) -> Result<()> {
        let s = [self.sem];
        let vals = [v];
        unsafe {
            self.ctx.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&vals), u64::MAX)?
        };
        Ok(())
    }

    pub fn value(&self) -> Result<u64> {
        Ok(unsafe { self.ctx.device.get_semaphore_counter_value(self.sem)? })
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        unsafe { self.ctx.device.destroy_semaphore(self.sem, None) };
    }
}

pub struct Timestamps {
    ctx: Arc<Context>,
    pub pool: vk::QueryPool,
    pub n: u32,
}

impl Timestamps {
    pub fn new(ctx: &Arc<Context>, n: u32) -> Result<Self> {
        let pool = unsafe {
            ctx.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(n),
                None,
            )?
        };
        unsafe { ctx.device.reset_query_pool(pool, 0, n) };
        Ok(Self { ctx: ctx.clone(), pool, n })
    }

    /// Reads `count` timestamps (waiting for them), in nanoseconds.
    pub fn read_ns(&self, count: u32) -> Result<Vec<f64>> {
        let mut v = vec![0u64; count as usize];
        unsafe {
            self.ctx.device.get_query_pool_results(
                self.pool,
                0,
                &mut v,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?
        };
        Ok(v.into_iter().map(|t| t as f64 * self.ctx.timestamp_period).collect())
    }
}

impl Drop for Timestamps {
    fn drop(&mut self) {
        unsafe { self.ctx.device.destroy_query_pool(self.pool, None) };
    }
}

/// An event the host sets for a command buffer that waits on it (`Cmd::wait_host_event`): lets a submission start
/// before all of its inputs are written.
pub struct HostEvent {
    ctx: Arc<Context>,
    pub ev: vk::Event,
}

impl HostEvent {
    pub fn new(ctx: &Arc<Context>) -> Result<Self> {
        let ev = unsafe { ctx.device.create_event(&vk::EventCreateInfo::default(), None)? };
        Ok(Self { ctx: ctx.clone(), ev })
    }

    pub fn set(&self) -> Result<()> {
        unsafe { self.ctx.device.set_event(self.ev)? };
        Ok(())
    }

    /// Whether the event is set (by the host, or by a command buffer's `set_event`). No syscall on RADV: the CPU
    /// can spin on it.
    pub fn is_set(&self) -> Result<bool> {
        Ok(unsafe { self.ctx.device.get_event_status(self.ev)? })
    }

    /// Only once no submitted command still waits on it.
    pub fn reset(&self) -> Result<()> {
        unsafe { self.ctx.device.reset_event(self.ev)? };
        Ok(())
    }
}

impl Drop for HostEvent {
    fn drop(&mut self) {
        unsafe { self.ctx.device.destroy_event(self.ev, None) };
    }
}
