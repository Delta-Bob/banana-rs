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
    owns_memory: bool,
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
        Ok(Self { ctx: ctx.clone(), buffer, memory, size, addr, ptr, owns_memory: true })
    }

    /// Makes existing host memory (page-aligned, e.g. from `HostAlloc`) GPU-visible without copying.
    /// The GPU reads it over PCIe; the caller keeps it alive and in place for the buffer's lifetime.
    ///
    /// # Safety
    /// `ptr..ptr+size` must stay valid and allocated until the buffer is dropped.
    pub unsafe fn import_host(ctx: &Arc<Context>, ptr: *mut u8, size: u64) -> Result<Self> {
        let d = &ctx.device;
        let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        unsafe {
            (ctx.ext_host.fp().get_memory_host_pointer_properties_ext)(d.handle(), ht, ptr as *const _, &mut props)
                .result()
                .context("vkGetMemoryHostPointerPropertiesEXT")?
        };
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let buffer =
            unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(USAGE).push_next(&mut ext), None)? };
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let ty = ctx.memory_type(vk::MemoryPropertyFlags::HOST_VISIBLE, req.memory_type_bits & props.memory_type_bits)?;
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(ptr as *mut _);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty)
            .push_next(&mut import)
            .push_next(&mut flags);
        let memory = unsafe { d.allocate_memory(&info, None) }.context("importing host memory")?;
        unsafe { d.bind_buffer_memory(buffer, memory, 0)? };
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(Self { ctx: ctx.clone(), buffer, memory, size, addr, ptr, owns_memory: true })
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
            if self.owns_memory {
                d.free_memory(self.memory, None);
            }
        }
    }
}

/// Page-aligned host allocation (for importing into Vulkan and for CPU expert kernels).
pub struct HostAlloc {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

unsafe impl Send for HostAlloc {}
unsafe impl Sync for HostAlloc {}

impl HostAlloc {
    pub fn new(size: usize) -> Result<Self> {
        let layout = std::alloc::Layout::from_size_align(size.next_multiple_of(1 << 21), 1 << 21)?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        ensure!(!ptr.is_null(), "out of memory allocating {} MiB", size >> 20);
        Ok(Self { ptr, layout })
    }
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.layout.size()
    }
    pub fn is_empty(&self) -> bool {
        self.layout.size() == 0
    }
    #[allow(clippy::mut_from_ref)]
    pub fn bytes_mut(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for HostAlloc {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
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
    memory_type: u32,
    pages: Vec<Option<vk::DeviceMemory>>,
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
        let memory_type = ctx.memory_type(vk::MemoryPropertyFlags::DEVICE_LOCAL, req.memory_type_bits)?;
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let n = size.div_ceil(page) as usize;
        Ok(Self { ctx: ctx.clone(), buffer, size, addr, page, memory_type, pages: vec![None; n] })
    }

    pub fn resident_bytes(&self) -> u64 {
        self.pages.iter().filter(|p| p.is_some()).count() as u64 * self.page
    }

    /// Makes `[0, bytes)` resident, allocating and binding pages that are missing. Blocks until bound.
    pub fn ensure_resident(&mut self, bytes: u64) -> Result<()> {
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
                .memory_type_index(self.memory_type)
                .push_next(&mut flags)
                .push_next(&mut prio);
            let mem = unsafe { d.allocate_memory(&info, None) }.context("allocating a sparse page")?;
            self.pages[i] = Some(mem);
            let off = i as u64 * self.page;
            binds.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(off)
                    .size(self.page)
                    .memory(mem),
            );
        }
        if binds.is_empty() {
            return Ok(());
        }
        let bb = [vk::SparseBufferMemoryBindInfo::default().buffer(self.buffer).binds(&binds)];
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
            for m in self.pages.iter().flatten() {
                d.free_memory(*m, None);
            }
        }
    }
}
