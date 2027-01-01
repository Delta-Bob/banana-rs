//! Instance, the RX 9070 device, its compute queue and the features the engine relies on.

use std::ffi::{CStr, c_void};
use std::path::PathBuf;

use anyhow::{Context as _, Result, bail};
use ash::vk;

/// `VkPhysicalDeviceShaderFloat8FeaturesEXT` (VK_EXT_shader_float8 is newer than ash's headers).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Float8Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_float8: vk::Bool32,
    pub shader_float8_cooperative_matrix: vk::Bool32,
}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Float8Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for Float8Features {}
impl Default for Float8Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_567_000),
            p_next: std::ptr::null_mut(),
            shader_float8: 0,
            shader_float8_cooperative_matrix: 0,
        }
    }
}

/// `VkPhysicalDeviceShaderBfloat16FeaturesKHR`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bfloat16Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_bfloat16_type: vk::Bool32,
    pub shader_bfloat16_dot_product: vk::Bool32,
    pub shader_bfloat16_cooperative_matrix: vk::Bool32,
}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Bfloat16Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for Bfloat16Features {}
impl Default for Bfloat16Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_141_000),
            p_next: std::ptr::null_mut(),
            shader_bfloat16_type: 0,
            shader_bfloat16_dot_product: 0,
            shader_bfloat16_cooperative_matrix: 0,
        }
    }
}

const DEVICE_EXTENSIONS: &[&CStr] = &[
    c"VK_KHR_cooperative_matrix",
    c"VK_EXT_shader_float8",
    c"VK_KHR_shader_bfloat16",
    c"VK_EXT_memory_budget",
    c"VK_EXT_memory_priority",
    c"VK_KHR_shader_clock",
    c"VK_KHR_shader_integer_dot_product",
    c"VK_EXT_shader_atomic_float",
    c"VK_KHR_pipeline_executable_properties",
    c"VK_EXT_conditional_rendering",
];

pub struct Context {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    /// a second queue of the family (or `queue` again if it has one): its work runs alongside `queue`'s
    pub queue2: vk::Queue,
    /// The DMA engine's queue and its family (else `queue2`): copies at full PCIe speed beside the shaders
    pub dma: (vk::Queue, u32),
    /// A second one, for the other DMA engine (the same if there is only one).
    pub dma2: vk::Queue,
    pub queue_family: u32,
    pub props: vk::PhysicalDeviceProperties,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    /// conditional rendering: on a compute queue, a predicate checked before each dispatch (`Cmd::skip_if_zero`)
    pub ext_cond: ash::ext::conditional_rendering::Device,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period: f64,
    pub pipeline_cache: vk::PipelineCache,
    cache_path: Option<PathBuf>,
}

impl Context {
    /// Opens the first AMD RDNA4 GPU. Uses the async-compute queue family so the desktop's graphics queue
    /// does not sit in front of the engine's work. `validation` enables the Khronos validation layer.
    pub fn new(validation: bool) -> Result<Self> {
        // RADV hides the DMA engine's queue by default. Its note on conformance is not for users
        let mut flags = std::env::var("RADV_EXPERIMENTAL").unwrap_or_default();
        if !flags.contains("transfer_queue") {
            flags += if flags.is_empty() { "transfer_queue" } else { ",transfer_queue" };
        }
        // SAFETY: nothing else in the process changes the environment, and other threads read it through std
        unsafe {
            std::env::set_var("RADV_EXPERIMENTAL", flags);
            std::env::set_var("MESA_VK_IGNORE_CONFORMANCE_WARNING", "true");
        }
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default()
            .application_name(c"banana")
            .api_version(vk::make_api_version(0, 1, 4, 0));
        let layers: Vec<*const i8> =
            if validation { vec![c"VK_LAYER_KHRONOS_validation".as_ptr()] } else { Vec::new() };
        let instance = unsafe {
            entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layers), None)
        }
        .context("vkCreateInstance (is the validation layer installed?)")?;

        let pdevs = unsafe { instance.enumerate_physical_devices()? };
        let pdev = *pdevs
            .iter()
            .find(|&&p| {
                let pr = unsafe { instance.get_physical_device_properties(p) };
                pr.vendor_id == 0x1002 && pr.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
            })
            .context("no discrete AMD GPU found")?;
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };

        // compute + sparse binding, without graphics: the async compute family
        let families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let queue_family = families
            .iter()
            .position(|f| {
                f.queue_flags.contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::SPARSE_BINDING)
                    && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            })
            .or_else(|| families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .context("no compute queue")? as u32;

        // query, then enable, the features we need
        let mut f8 = Float8Features::default();
        let mut bf16 = Bfloat16Features::default();
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut clock = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut prio = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
        let mut atomf = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        let mut pexec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f8)
            .push_next(&mut bf16)
            .push_next(&mut coop)
            .push_next(&mut clock)
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13)
            .push_next(&mut prio)
            .push_next(&mut atomf)
            .push_next(&mut pexec);
        unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
        let base = f2.features;
        let need = [
            ("shaderFloat8", f8.shader_float8),
            ("shaderFloat8CooperativeMatrix", f8.shader_float8_cooperative_matrix),
            ("shaderBFloat16Type", bf16.shader_bfloat16_type),
            ("shaderBFloat16CooperativeMatrix", bf16.shader_bfloat16_cooperative_matrix),
            ("cooperativeMatrix", coop.cooperative_matrix),
            ("shaderDeviceClock", clock.shader_device_clock),
            ("bufferDeviceAddress", v12.buffer_device_address),
            ("shaderFloat16", v12.shader_float16),
            ("shaderInt8", v12.shader_int8),
            ("storageBuffer8BitAccess", v12.storage_buffer8_bit_access),
            ("storageBuffer16BitAccess", v11.storage_buffer16_bit_access),
            ("vulkanMemoryModel", v12.vulkan_memory_model),
            ("vulkanMemoryModelDeviceScope", v12.vulkan_memory_model_device_scope),
            ("synchronization2", v13.synchronization2),
            ("subgroupSizeControl", v13.subgroup_size_control),
            ("computeFullSubgroups", v13.compute_full_subgroups),
            ("maintenance4", v13.maintenance4),
            ("shaderIntegerDotProduct", v13.shader_integer_dot_product),
            ("sparseBinding", base.sparse_binding),
            ("sparseResidencyBuffer", base.sparse_residency_buffer),
            ("shaderInt64", base.shader_int64),
            ("shaderFloat64", base.shader_float64),
            ("shaderInt16", base.shader_int16),
        ];
        let missing: Vec<&str> = need.iter().filter(|(_, v)| *v == 0).map(|(n, _)| *n).collect();
        if !missing.is_empty() {
            bail!("device lacks required features: {missing:?}");
        }

        // enable exactly what was reported (all of it is wanted)
        let mut f8e = f8;
        f8e.p_next = std::ptr::null_mut();
        let mut bf16e = bf16;
        bf16e.p_next = std::ptr::null_mut();
        let mut coope = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut clocke = vk::PhysicalDeviceShaderClockFeaturesKHR::default()
            .shader_device_clock(true)
            .shader_subgroup_clock(true);
        let mut v11e = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(true)
            .uniform_and_storage_buffer16_bit_access(true);
        let mut v12e = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .shader_float16(true)
            .shader_int8(true)
            .storage_buffer8_bit_access(true)
            .uniform_and_storage_buffer8_bit_access(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true)
            .scalar_block_layout(v12.scalar_block_layout != 0)
            .shader_buffer_int64_atomics(v12.shader_buffer_int64_atomics != 0);
        let mut v13e = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .maintenance4(true)
            .shader_integer_dot_product(true);
        let mut prioe = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(prio.memory_priority != 0);
        let mut atomfe = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
            .shader_buffer_float32_atomics(atomf.shader_buffer_float32_atomics != 0)
            .shader_buffer_float32_atomic_add(atomf.shader_buffer_float32_atomic_add != 0);
        let mut pexece = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
            .pipeline_executable_info(pexec.pipeline_executable_info != 0);
        let mut conde = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
        let base_e = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(true)
            .sparse_residency_buffer(true)
            .shader_int64(true)
            .shader_float64(true)
            .shader_int16(true);

        let n_queues = families[queue_family as usize].queue_count.min(2) as usize;
        let prios = [1.0f32, 0.5];
        // copies only: the DMA engine
        let dma_family = families
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::TRANSFER) && !f.queue_flags.intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
            .map(|i| i as u32);
        let mut qinfo = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&prios[..n_queues])];
        qinfo.extend(dma_family.map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prios[..families[f as usize].queue_count.min(2) as usize])));
        let exts: Vec<*const i8> = DEVICE_EXTENSIONS.iter().map(|e| e.as_ptr()).collect();
        let dinfo = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qinfo)
            .enabled_extension_names(&exts)
            .enabled_features(&base_e)
            .push_next(&mut f8e)
            .push_next(&mut bf16e)
            .push_next(&mut coope)
            .push_next(&mut clocke)
            .push_next(&mut v11e)
            .push_next(&mut v12e)
            .push_next(&mut v13e)
            .push_next(&mut prioe)
            .push_next(&mut atomfe)
            .push_next(&mut pexece)
            .push_next(&mut conde);
        let device = unsafe { instance.create_device(pdev, &dinfo, None) }.context("vkCreateDevice")?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let queue2 = unsafe { device.get_device_queue(queue_family, n_queues as u32 - 1) };
        let dma = dma_family.map_or((queue2, queue_family), |f| (unsafe { device.get_device_queue(f, 0) }, f));
        let dma2 = dma_family.filter(|&f| families[f as usize].queue_count > 1).map_or(dma.0, |f| unsafe { device.get_device_queue(f, 1) });
        let ext_cond = ash::ext::conditional_rendering::Device::new(&instance, &device);

        let cache_path = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".cache/banana").join(format!("pipelines-{:08x}.bin", props.driver_version)));
        let initial = cache_path.as_ref().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
        let pipeline_cache = unsafe {
            device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&initial), None)
        }
        .or_else(|_| unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) })?;

        Ok(Self {
            timestamp_period: props.limits.timestamp_period as f64,
            entry,
            instance,
            pdev,
            device,
            queue,
            queue2,
            dma,
            dma2,
            queue_family,
            props,
            mem_props,
            ext_cond,
            pipeline_cache,
            cache_path,
        })
    }

    /// Memory heap budgets and current usage (VK_EXT_memory_budget), per heap: (budget, usage, device_local).
    pub fn memory_budget(&self) -> Vec<(u64, u64, bool)> {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p) };
        let n = p.memory_properties.memory_heap_count as usize;
        let heaps = p.memory_properties.memory_heaps;
        (0..n)
            .map(|i| (b.heap_budget[i], b.heap_usage[i], heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)))
            .collect()
    }

    /// First memory type with all of `want` (and, if given, within `allowed_bits`).
    pub fn memory_type(&self, want: vk::MemoryPropertyFlags, allowed_bits: u32) -> Result<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| {
                allowed_bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(want)
            })
            .with_context(|| format!("no memory type with {want:?}"))
    }

    /// Saves the pipeline cache so later runs skip shader compilation.
    pub fn save_pipeline_cache(&self) -> Result<()> {
        let Some(p) = &self.cache_path else { return Ok(()) };
        let data = unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache)? };
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(p, data)?;
        Ok(())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let _ = self.save_pipeline_cache();
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
