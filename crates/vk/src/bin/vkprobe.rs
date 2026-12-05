//! M3 measurements: device, memory bandwidths (VRAM, PCIe), dispatch overhead, sparse binding, and the two
//! GPU <-> CPU doorbell designs (shader polling host memory vs timeline semaphores).
//!
//! usage: vkprobe [--validation]

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use vk::{Buffer, Cmd, Context, HostAlloc, Mem, Pipeline, PipelineOptions, Push, SparseBuffer, Timeline, Timestamps};

const GIB: u64 = 1 << 30;

fn main() -> Result<()> {
    let validation = std::env::args().any(|a| a == "--validation");
    let ctx = Arc::new(Context::new(validation)?);
    println!("device: {} (queue family {})", ctx.device_name(), ctx.queue_family);
    for (i, (budget, usage, local)) in ctx.memory_budget().iter().enumerate() {
        println!(
            "  heap {i} ({}): budget {:.2} GiB, in use {:.2} GiB",
            if *local { "VRAM" } else { "system" },
            *budget as f64 / GIB as f64,
            *usage as f64 / GIB as f64
        );
    }

    // cooperative matrix shapes (M x N x K, A/B -> C types)
    let coop = ash::khr::cooperative_matrix::Instance::new(&ctx.entry, &ctx.instance);
    for c in unsafe { coop.get_physical_device_cooperative_matrix_properties(ctx.pdev)? } {
        println!(
            "coopmat {}x{}x{} {:?}x{:?} -> {:?}/{:?} sat {} scope {:?}",
            c.m_size, c.n_size, c.k_size, c.a_type, c.b_type, c.c_type, c.result_type, c.saturating_accumulation, c.scope
        );
    }
    if std::env::args().any(|a| a == "--coop") {
        return Ok(());
    }

    let read = Pipeline::new(&ctx, "read_bw", shaders::READ_BW, &PipelineOptions::default())?;
    let nop = Pipeline::new(&ctx, "nop", shaders::NOP, &PipelineOptions::default())?;
    let sink = Buffer::new(&ctx, 4096, Mem::Device)?;
    let cmd = Cmd::new(&ctx)?;
    let ts = Timestamps::new(&ctx, 2048)?;

    // --- bandwidth -------------------------------------------------------------------------------------
    let read_gbs = |src_addr: u64, bytes: u64, groups: u32| -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..4 {
            cmd.begin(false)?;
            cmd.reset_timestamps(&ts).timestamp(&ts, 0);
            let push = Push::new().u64(src_addr).u64(sink.addr).u32((bytes / 16) as u32);
            cmd.dispatch(&read, [groups, 1, 1], &push.0).timestamp(&ts, 1);
            cmd.end()?;
            cmd.submit_wait()?;
            let t = ts.read_ns(2)?;
            best = best.min(t[1] - t[0]);
        }
        Ok(bytes as f64 / best)
    };

    let vram = Buffer::new(&ctx, 2 * GIB, Mem::Device)?;
    cmd.begin(false)?;
    cmd.fill(&vram, 0, vram.size, 0x01020304);
    cmd.end()?;
    cmd.submit_wait()?;
    for groups in [1024u32, 4096] {
        println!("VRAM read, {groups} groups: {:.0} GB/s", read_gbs(vram.addr, vram.size, groups)?);
    }

    let host = HostAlloc::new(GIB as usize)?;
    host.bytes_mut().iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
    let imported = unsafe { Buffer::import_host(&ctx, host.ptr(), host.len() as u64)? };
    for groups in [256u32, 1024, 4096] {
        println!(
            "PCIe read of imported host memory, {groups} groups: {:.1} GB/s",
            read_gbs(imported.addr, imported.size, groups)?
        );
    }
    let upload = Buffer::new(&ctx, 512 << 20, Mem::Upload)?;
    println!("PCIe read of Vulkan host memory (WC): {:.1} GB/s", read_gbs(upload.addr, upload.size, 1024)?);
    let readback = Buffer::new(&ctx, 512 << 20, Mem::Readback)?;
    println!("PCIe read of Vulkan host memory (cached): {:.1} GB/s", read_gbs(readback.addr, readback.size, 1024)?);

    // copy engine host -> VRAM
    let mut best = f64::MAX;
    for _ in 0..3 {
        cmd.begin(false)?;
        cmd.reset_timestamps(&ts).timestamp(&ts, 0);
        cmd.copy(&imported, 0, &vram, 0, imported.size).timestamp(&ts, 1);
        cmd.end()?;
        cmd.submit_wait()?;
        let t = ts.read_ns(2)?;
        best = best.min(t[1] - t[0]);
    }
    println!("copy host -> VRAM (queue copy): {:.1} GB/s", imported.size as f64 / best);

    // --- dispatch overhead -----------------------------------------------------------------------------
    for barriers in [false, true] {
        let n = 1000;
        cmd.begin(false)?;
        cmd.reset_timestamps(&ts).timestamp(&ts, 0);
        for i in 0..n {
            cmd.dispatch(&nop, [1, 1, 1], &Push::new().u64(sink.addr).u32(i).0);
            if barriers {
                cmd.barrier();
            }
        }
        cmd.timestamp(&ts, 1);
        cmd.end()?;
        cmd.submit_wait()?;
        let t = ts.read_ns(2)?;
        println!(
            "dependent tiny dispatches{}: {:.2} µs each",
            if barriers { " with barriers" } else { "" },
            (t[1] - t[0]) / n as f64 / 1000.0
        );
    }

    // --- sparse buffer ---------------------------------------------------------------------------------
    let mut sparse = SparseBuffer::new(&ctx, 8 * GIB, 64 << 20)?;
    let t0 = Instant::now();
    sparse.ensure_resident(GIB)?;
    let bind_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t0 = Instant::now();
    sparse.ensure_resident(GIB + (64 << 20))?;
    let one_page_ms = t0.elapsed().as_secs_f64() * 1e3;
    // write through the sparse address with a shader, read back with a copy
    let rb = Buffer::new(&ctx, 4096, Mem::Readback)?;
    cmd.begin(false)?;
    cmd.dispatch(&nop, [1, 1, 1], &Push::new().u64(sparse.addr + GIB - 64).u32(0xC0FFEE).0);
    cmd.transfer_barrier();
    cmd.copy(&sparse, GIB - 64, &rb, 0, 4).host_barrier();
    cmd.end()?;
    cmd.submit_wait()?;
    ensure!(rb.read::<u32>(0, 1)[0] == 0xC0FFEE, "sparse write did not land");
    println!(
        "sparse KV buffer: 8 GiB reserved, first 1 GiB bound in {bind_ms:.1} ms, +64 MiB page in {one_page_ms:.2} ms, \
         read/write ok, resident {:.2} GiB",
        sparse.resident_bytes() as f64 / GIB as f64
    );

    // --- doorbell 1: events (the command processor polls event memory; the CPU polls with no syscall) ---
    {
        let n = 200usize;
        let d = &ctx.device;
        let mk = || unsafe { d.create_event(&ash::vk::EventCreateInfo::default(), None) };
        let gpu_done: Vec<_> = (0..n).map(|_| mk()).collect::<Result<_, _>>()?;
        let cpu_done: Vec<_> = (0..n).map(|_| mk()).collect::<Result<_, _>>()?;
        cmd.begin(false)?;
        for i in 0..n {
            cmd.dispatch(&nop, [1, 1, 1], &Push::new().u64(sink.addr).u32(i as u32).0);
            cmd.set_event(gpu_done[i]).wait_host_event(cpu_done[i]);
        }
        cmd.end()?;
        let t0 = Instant::now();
        cmd.submit(&[], &[])?;
        let deadline = t0 + Duration::from_secs(1);
        let mut lat = Vec::with_capacity(n);
        let mut ok = true;
        for i in 0..n {
            let t = Instant::now();
            while unsafe { d.get_event_status(gpu_done[i]) } != Ok(true) {
                if Instant::now() > deadline {
                    ok = false;
                    break;
                }
                std::hint::spin_loop();
            }
            if !ok {
                break;
            }
            unsafe { d.set_event(cpu_done[i])? };
            if i > 0 {
                lat.push(t.elapsed().as_secs_f64() * 1e6);
            }
        }
        // never leave the GPU waiting
        for &e in &cpu_done {
            unsafe { d.set_event(e)? };
        }
        cmd.wait()?;
        let wall = t0.elapsed();
        for e in gpu_done.into_iter().chain(cpu_done) {
            unsafe { d.destroy_event(e, None) };
        }
        if ok {
            lat.sort_by(f64::total_cmp);
            println!(
                "doorbell, events: median {:.1} µs, p99 {:.1} µs per round trip ({n} trips in {:.1} ms)",
                lat[lat.len() / 2],
                lat[lat.len() * 99 / 100],
                wall.as_secs_f64() * 1e3
            );
        } else {
            println!("doorbell, events: FAILED (GPU never signalled)");
        }
    }

    // --- doorbell 2: timeline semaphores ------------------------------------------------------------
    {
        let n = 2000u64;
        let a = Timeline::new(&ctx, 0)?;
        let b = Timeline::new(&ctx, 0)?;
        let c2 = Cmd::new(&ctx)?;
        c2.begin(true)?;
        c2.dispatch(&nop, [1, 1, 1], &Push::new().u64(sink.addr).u32(1).0);
        c2.end()?;
        for k in 1..=n {
            c2.submit_unfenced(&[(&a, k)], &[(&b, k)])?;
        }
        let mut lat = Vec::with_capacity(n as usize);
        for k in 1..=n {
            let t0 = Instant::now();
            a.signal(k)?;
            b.wait(k)?;
            lat.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        ctx.wait_idle()?;
        lat.sort_by(f64::total_cmp);
        println!(
            "doorbell, timeline semaphores (pre-submitted): median {:.1} µs, p99 {:.1} µs per round trip",
            lat[lat.len() / 2],
            lat[lat.len() * 99 / 100]
        );

        let mut lat = Vec::new();
        for _ in 0..500 {
            let t0 = Instant::now();
            c2.submit(&[], &[])?;
            while !c2.done() {
                std::hint::spin_loop();
            }
            lat.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        lat.sort_by(f64::total_cmp);
        println!(
            "submit + spin on fence, one tiny dispatch: median {:.1} µs, p99 {:.1} µs",
            lat[lat.len() / 2],
            lat[lat.len() * 99 / 100]
        );
    }

    ctx.wait_idle()?;
    Ok(())
}

