//! Buffers. Shaders reach every buffer through its device address (buffer_reference), so there are no
//! descriptor sets anywhere in the engine.

use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use ash::vk;

use crate::Context;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mem {
    /// VRAM, GPU only.
    Device,
    /// VRAM the CPU can map through the resizable BAR (CPU writes are write-combined; reads are slow).
    Rebar,
    /// System RAM, write-combined for the CPU: good for CPU -> GPU uploads and GPU reads over PCIe.
    Upload,
    /// System RAM, cached for the CPU: good for GPU -> CPU results and doorbells the CPU polls.
    Readback,
}

impl Mem {
    fn flags(self) -> vk::MemoryPropertyFlags {
        use vk::MemoryPropertyFlags as F;
        match self {
            Mem::Device => F::DEVICE_LOCAL,
            Mem::Rebar => F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
            Mem::Upload => F::HOST_VISIBLE | F::HOST_COHERENT,
            Mem::Readback => F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
        }
    }
}

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT.as_raw(),
);

pub struct Buffer {
    ctx: Arc<Context>,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    /// GPU virtual address, for push constants.
    pub addr: u64,
    ptr: *mut u8,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn new(ctx: &Arc<Context>, size: u64, mem: Mem) -> Result<Self> {
        Self::with_priority(ctx, size, mem, 0.5)
    }

    /// `priority` in [0, 1]: under VRAM pressure the kernel evicts low-priority allocations first.
    pub fn with_priority(ctx: &Arc<Context>, size: u64, mem: Mem, priority: f32) -> Result<Self> {
        let d = &ctx.device;
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size.max(4)).usage(USAGE), None)? };
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let ty = ctx.memory_type(mem.flags(), req.memory_type_bits)?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(priority);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags)
            .push_next(&mut prio);
        let memory = unsafe { d.allocate_memory(&info, None) }
            .with_context(|| format!("allocating {} MiB of {mem:?} memory", size >> 20))?;
        unsafe { d.bind_buffer_memory(buffer, memory, 0)? };
        let ptr = if mem == Mem::Device {
            std::ptr::null_mut()
        } else {
            unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8 }
        };
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(Self { ctx: ctx.clone(), buffer, memory, size, addr, ptr })
    }

    pub fn is_mapped(&self) -> bool {
        !self.ptr.is_null()
    }

    pub fn ptr(&self) -> *mut u8 {
        assert!(self.is_mapped(), "buffer is not host-visible");
        self.ptr
    }

    /// The mapped bytes. The caller must not race with GPU writes.
    #[allow(clippy::mut_from_ref)]
    pub fn bytes_mut(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.size as usize) }
    }

    pub fn write<T: Copy>(&self, offset: usize, data: &[T]) {
        let n = std::mem::size_of_val(data);
        assert!(offset + n <= self.size as usize);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, self.ptr().add(offset), n) };
    }

    pub fn read<T: Copy + Default>(&self, offset: usize, count: usize) -> Vec<T> {
        let n = count * std::mem::size_of::<T>();
        assert!(offset + n <= self.size as usize);
        let mut v = vec![T::default(); count];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr().add(offset), v.as_mut_ptr() as *mut u8, n) };
        v
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let d = &self.ctx.device;
        unsafe {
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

/// A buffer with a fixed virtual range whose VRAM is bound in pages as it is needed (the KV cache grows
/// with the context, and short contexts leave the rest of VRAM to the expert cache).
pub struct SparseBuffer {
    ctx: Arc<Context>,
    pub buffer: vk::Buffer,
    pub size: u64,
    pub addr: u64,
    pub page: u64,
    /// Memory types of VRAM and of system RAM (write-combined).
    types: [u32; 2],
    pages: Vec<Option<Arc<Page>>>,
}

/// Memory of one or more sparse buffers.
pub struct Page {
    ctx: Arc<Context>,
    mem: vk::DeviceMemory,
    /// in system RAM
    host: bool,
}

impl Drop for Page {
    fn drop(&mut self) {
        unsafe { self.ctx.device.free_memory(self.mem, None) }
    }
}

impl SparseBuffer {
    /// `page` is the binding granularity (a multiple of the device's sparse block size, e.g. 64 MiB).
    pub fn new(ctx: &Arc<Context>, size: u64, page: u64) -> Result<Self> {
        let d = &ctx.device;
        let size = size.next_multiple_of(page);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(USAGE)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        let buffer = unsafe { d.create_buffer(&info, None)? };
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        ensure!(page % req.alignment == 0, "page {page} is not a multiple of the sparse block {}", req.alignment);
        let types = [ctx.memory_type(Mem::Device.flags(), req.memory_type_bits)?, ctx.memory_type(Mem::Upload.flags(), req.memory_type_bits)?];
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let n = size.div_ceil(page) as usize;
        Ok(Self { ctx: ctx.clone(), buffer, size, addr, page, types, pages: vec![None; n] })
    }

    /// Makes `[0, bytes)` resident, allocating and binding pages that are missing. Blocks until bound.
    pub fn ensure_resident(&mut self, bytes: u64) -> Result<()> {
        self.ensure_in(bytes, false)
    }

    /// `ensure_resident`, the missing pages in system RAM if `host`.
    pub fn ensure_in(&mut self, bytes: u64, host: bool) -> Result<()> {
        let d = &self.ctx.device;
        let want = bytes.div_ceil(self.page) as usize;
        let mut binds = Vec::new();
        for i in 0..want.min(self.pages.len()) {
            if self.pages[i].is_some() {
                continue;
            }
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(self.page)
                .memory_type_index(self.types[host as usize])
                .push_next(&mut flags)
                .push_next(&mut prio);
            let mem = unsafe { d.allocate_memory(&info, None) }.context("allocating a sparse page")?;
            self.pages[i] = Some(Arc::new(Page { ctx: self.ctx.clone(), mem, host }));
            binds.push(self.slot(i).memory(mem));
        }
        self.bind(&binds)
    }

    /// The bytes that are bound, and how many of them, from the start, are in VRAM.
    pub fn bound(&self) -> (u64, u64) {
        let n = |vram: bool| self.pages.iter().take_while(|p| p.as_ref().is_some_and(|p| !(vram && p.host))).count() as u64 * self.page;
        (n(false), n(true))
    }

    fn slot(&self, i: usize) -> vk::SparseMemoryBind {
        vk::SparseMemoryBind::default().resource_offset(i as u64 * self.page).size(self.page)
    }

    /// Takes the whole pages of `[0, bytes)` from `of`: the same memory. This buffer has none yet.
    pub fn share(&mut self, of: &Self, bytes: u64) -> Result<()> {
        let n = (bytes / self.page) as usize;
        self.pages[..n].clone_from_slice(&of.pages[..n]);
        self.bind(&(0..n).map(|i| self.slot(i).memory(self.pages[i].as_ref().unwrap().mem)).collect::<Vec<_>>())
    }

    /// The bytes, from the start, whose memory is also `of`'s.
    pub fn common(&self, of: &Self) -> u64 {
        self.pages.iter().zip(&of.pages).take_while(|p| matches!(p, (Some(a), Some(b)) if Arc::ptr_eq(a, b))).count() as u64 * self.page
    }

    /// Whether the page of byte `at` is another buffer's too.
    pub fn shared(&self, at: u64) -> bool {
        self.pages.get((at / self.page) as usize).is_some_and(|p| p.as_ref().is_some_and(|p| Arc::strong_count(p) > 1))
    }

    /// The bytes in VRAM, a shared page's divided among its buffers.
    pub fn vram(&self) -> u64 {
        self.pages.iter().flatten().filter(|p| !p.host).map(|p| self.page / Arc::strong_count(p) as u64).sum()
    }

    /// The last `n` pages in VRAM, never the buffer's first.
    pub fn tail(&self, n: usize) -> Vec<usize> {
        (1..self.pages.len()).rev().filter(|&i| self.pages[i].as_ref().is_some_and(|p| !p.host)).take(n).collect()
    }

    pub fn page_at(&self, i: usize) -> Arc<Page> {
        self.pages[i].clone().expect("a bound page")
    }

    /// Puts pages in the place of others, which must hold the same by now. Nothing submitted may still use them.
    pub fn replace(&mut self, pairs: &[(Arc<Page>, Arc<Page>)]) -> Result<()> {
        let mut binds = Vec::new();
        for i in 0..self.pages.len() {
            let new = self.pages[i].as_ref().and_then(|p| pairs.iter().find(|(old, _)| Arc::ptr_eq(old, p))).map(|p| p.1.clone());
            if let Some(new) = new {
                binds.push(self.slot(i).memory(new.mem));
                self.pages[i] = Some(new);
            }
        }
        self.bind(&binds)
    }

    /// Frees the pages past `[0, bytes)`. Nothing submitted may still use them.
    pub fn trim(&mut self, bytes: u64) -> Result<()> {
        let from = (bytes.div_ceil(self.page) as usize).min(self.pages.len());
        let gone: Vec<(usize, Arc<Page>)> = (from..self.pages.len()).filter_map(|i| Some((i, self.pages[i].take()?))).collect();
        self.bind(&gone.iter().map(|(i, _)| self.slot(*i)).collect::<Vec<_>>())
    }

    fn bind(&self, binds: &[vk::SparseMemoryBind]) -> Result<()> {
        if binds.is_empty() {
            return Ok(());
        }
        let d = &self.ctx.device;
        let bb = [vk::SparseBufferMemoryBindInfo::default().buffer(self.buffer).binds(binds)];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let info = [vk::BindSparseInfo::default().buffer_binds(&bb)];
        unsafe {
            d.queue_bind_sparse(self.ctx.queue, &info, fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.destroy_fence(fence, None);
        }
        Ok(())
    }
}

impl Drop for SparseBuffer {
    fn drop(&mut self) {
        let d = &self.ctx.device;
        unsafe {
            let _ = d.queue_wait_idle(self.ctx.queue);
            d.destroy_buffer(self.buffer, None);
        }
    }
}
