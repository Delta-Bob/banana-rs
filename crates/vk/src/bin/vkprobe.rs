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

    if std::env::args().any(|a| a == "--poll") {
        return poll(&ctx);
    }
    if std::env::args().any(|a| a == "--job-timeout") {
        return job_timeout(&ctx);
    }
    if std::env::args().any(|a| a == "--skip") {
        return skip(&ctx);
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

/// The shader-polling doorbell (cold_poll.comp): per trip, the GPU writes a request to host memory and spins on an
/// ack there; the CPU answers with a payload and the ack; a later dispatch (after an ordinary barrier) reads the
/// payload back. Checks that every request, ack and payload is seen (the GPU's caches never hide a host write
/// made mid-pass), and times the round trip. Also times a pass of the same trips where the GPU finds its answer
/// already there (the no-miss path).
fn poll(ctx: &Arc<Context>) -> Result<()> {
    let pl = Pipeline::new(ctx, "cold_poll", shaders::COLD_POLL, &PipelineOptions { subgroup_size: Some(32), ..Default::default() })?;
    // few trips and a short spin bound (about a second over PCIe): a GPU that never sees the ack must give up long
    // before the kernel's job timeout resets the queue
    let n = 20u32;
    let spin_max = 200_000u32;
    let req = Buffer::new(ctx, 4096, Mem::Readback)?; // GPU writes, CPU polls
    let ack = Buffer::new(ctx, 4096, Mem::Upload)?; // CPU writes, GPU polls
    let data = Buffer::new(ctx, 4096, Mem::Upload)?;
    let out = Buffer::new(ctx, 4 * n as u64, Mem::Readback)?;
    let ts = Timestamps::new(ctx, 2 * n + 2)?;
    for (atomics, answered) in [(0u32, false), (1, false), (1, true)] {
        let kind = if atomics == 1 { "atomics" } else { "volatile" };
        req.write(0, &[u32::MAX, 0, u32::MAX]);
        ack.write(0, &[if answered { 0 } else { u32::MAX }]);
        let cmd = Cmd::new(ctx)?;
        cmd.begin(false)?.reset_timestamps(&ts);
        for i in 0..n {
            // answered: every ack is already 0, so trip 0 never waits; the others spin until the host acks
            let value = if answered { 0 } else { i };
            cmd.timestamp(&ts, 2 * i);
            let push = Push::new().u64(req.addr).u64(ack.addr).u64(data.addr).u64(out.addr + 4 * i as u64).u32(value).u32(spin_max).u32(0).u32(atomics);
            cmd.dispatch(&pl, [1, 1, 1], &push.0).barrier();
            let push = Push::new().u64(req.addr).u64(ack.addr).u64(data.addr).u64(out.addr + 4 * i as u64).u32(value).u32(spin_max).u32(1).u32(atomics);
            cmd.dispatch(&pl, [1, 1, 1], &push.0).barrier();
            cmd.timestamp(&ts, 2 * i + 1);
        }
        cmd.host_barrier().end()?;
        let t0 = Instant::now();
        cmd.submit(&[], &[])?;
        let mut lat = Vec::new();
        let mut lost = None;
        if !answered {
            let rd = |b: &Buffer, i: usize| unsafe { std::ptr::read_volatile((b.ptr() as *const u32).add(i)) };
            let wr = |b: &Buffer, i: usize, v: u32| unsafe { std::ptr::write_volatile((b.ptr() as *mut u32).add(i), v) };
            for i in 0..n {
                let t = Instant::now();
                while rd(&req, 0) != i {
                    if t.elapsed() > Duration::from_secs(3) {
                        lost = Some(i);
                        break;
                    }
                    std::hint::spin_loop();
                }
                if lost.is_some() {
                    break;
                }
                wr(&data, 0, i.wrapping_mul(2654435761));
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                wr(&ack, 0, i);
                lat.push(t.elapsed().as_secs_f64() * 1e6);
            }
            // never leave the GPU spinning
            wr(&ack, 0, u32::MAX - 1);
        }
        cmd.wait()?;
        let wall = t0.elapsed().as_secs_f64() * 1e3;
        let t = ts.read_ns(2 * n)?;
        let mut gpu: Vec<f64> = (0..n as usize).map(|i| (t[2 * i + 1] - t[2 * i]) / 1e3).collect();
        gpu.sort_by(f64::total_cmp);
        let last: Vec<u32> = req.read(0, 3);
        if answered {
            println!(
                "poll ({kind}), answer already there: median {:.1} µs, p99 {:.1} µs per check + read (GPU time); spins on the last {}",
                gpu[gpu.len() / 2],
                gpu[gpu.len() * 99 / 100],
                last[1]
            );
            continue;
        }
        if let Some(i) = lost {
            // after the submission the GPU's writes are visible whatever happened mid-pass
            println!(
                "poll ({kind}): FAILED at trip {i}: mid-pass the CPU saw request {:?}; after the pass req = {last:?} \
                 (last request, spins, last ack the GPU read) in {wall:.0} ms",
                if i == 0 { "none".to_string() } else { format!("{}", i - 1) }
            );
            continue;
        }
        let got: Vec<u32> = out.read(0, n as usize);
        let bad = (0..n).filter(|&i| got[i as usize] != i.wrapping_mul(2654435761)).count();
        let timeouts = req.read::<u32>(4, 1)[0] >= spin_max;
        lat.sort_by(f64::total_cmp);
        println!(
            "poll ({kind}), CPU answers: median {:.1} µs, p99 {:.1} µs per round trip (GPU time median {:.1} µs; {n} trips in {wall:.1} ms); \
             stale payloads {bad}/{n}{}",
            lat[lat.len() / 2],
            lat[lat.len() * 99 / 100],
            gpu[gpu.len() / 2],
            if timeouts { ", LAST TRIP TIMED OUT (ack never seen)" } else { "" }
        );
    }
    poll_events(ctx, &pl)
}

/// Conditional rendering as a mid-pass abort (the cold tier's slow path): the cost of the per-dispatch predicate
/// check (600 dispatches, predicate in VRAM or host memory, against none), and whether a predicate the host
/// clears while the GPU waits on an event skips every later dispatch of the pass (and only those).
fn skip(ctx: &Arc<Context>) -> Result<()> {
    let nop = Pipeline::new(ctx, "nop", shaders::NOP, &PipelineOptions::default())?;
    let n = 600u32;
    let sink = Buffer::new(ctx, 4 * n as u64, Mem::Device)?;
    let ts = Timestamps::new(ctx, 4)?;
    let pred_v = Buffer::new(ctx, 256, Mem::Rebar)?;
    let pred_h = Buffer::new(ctx, 256, Mem::Upload)?;
    pred_v.write(0, &[1u32, 0]);
    pred_h.write(0, &[1u32, 0]);
    for (name, pred) in [("none", None), ("VRAM predicate", Some(&pred_v)), ("host predicate", Some(&pred_h))] {
        let mut t = Vec::new();
        for _ in 0..5 {
            let cmd = Cmd::new(ctx)?;
            cmd.begin(false)?.reset_timestamps(&ts).timestamp(&ts, 0);
            if let Some(p) = pred {
                cmd.skip_if_zero(p, 0);
            }
            for i in 0..n {
                cmd.dispatch(&nop, [1, 1, 1], &Push::new().u64(sink.addr + 4 * i as u64).u32(i).0).barrier();
            }
            if pred.is_some() {
                cmd.end_skip();
            }
            cmd.timestamp(&ts, 1).end()?;
            cmd.submit_wait()?;
            let r = ts.read_ns(2)?;
            t.push((r[1] - r[0]) / 1e3);
        }
        t.sort_by(f64::total_cmp);
        println!("skip: {n} dispatches + barriers, {name}: {:.1} µs ({:.2} µs per dispatch)", t[2], t[2] / n as f64);
    }

    // mid-pass abort: before the event, A writes out[0]; after it, B writes out[1] and C out[2]
    let out = Buffer::new(ctx, 256, Mem::Readback)?;
    let (mut ok_run, mut ok_skip, trips) = (0, 0, 50);
    for trip in 0..2 * trips {
        let abort = trip % 2 == 1;
        out.write(0, &[0u32, 0, 0]);
        pred_v.write(0, &[1u32, 0]);
        let (gpu, cpu) = (vk::HostEvent::new(ctx)?, vk::HostEvent::new(ctx)?);
        let cmd = Cmd::new(ctx)?;
        cmd.begin(false)?.skip_if_zero(&pred_v, 0);
        cmd.dispatch(&nop, [1, 1, 1], &Push::new().u64(out.addr).u32(1).0).barrier();
        cmd.set_host(&gpu).wait_host(&cpu);
        cmd.dispatch(&nop, [1, 1, 1], &Push::new().u64(out.addr + 4).u32(2).0).barrier();
        cmd.dispatch(&nop, [1, 1, 1], &Push::new().u64(out.addr + 8).u32(3).0);
        cmd.end_skip().host_barrier().end()?;
        cmd.submit(&[], &[])?;
        let t = Instant::now();
        while !gpu.is_set()? {
            ensure!(t.elapsed() < Duration::from_secs(1), "the GPU never reached the event");
            std::hint::spin_loop();
        }
        if abort {
            // a write into VRAM through the BAR, then a read of it: the read returns only once the write landed
            unsafe { std::ptr::write_volatile(pred_v.ptr() as *mut u32, 0) };
            let _ = unsafe { std::ptr::read_volatile(pred_v.ptr() as *const u32) };
        }
        cpu.set()?;
        cmd.wait()?;
        let got: Vec<u32> = out.read(0, 3);
        match (abort, got.as_slice()) {
            (false, [1, 2, 3]) => ok_run += 1,
            (true, [1, 0, 0]) => ok_skip += 1,
            _ => println!("skip: trip {trip} (abort {abort}) wrote {got:?}"),
        }
    }
    println!("skip: mid-pass abort: {ok_run}/{trips} passes ran whole, {ok_skip}/{trips} aborted passes skipped every later dispatch");
    Ok(())
}

/// How long a submission may wait on a host event before the kernel's job timeout resets the queue: a dispatch,
/// a wait on an event the CPU sets after `hold`, a dispatch; reports whether the submission completed and the
/// second dispatch ran (a reset loses the job; the kernel log says "ring ... timeout").
fn job_timeout(ctx: &Arc<Context>) -> Result<()> {
    let nop = Pipeline::new(ctx, "nop", shaders::NOP, &PipelineOptions::default())?;
    let out = Buffer::new(ctx, 4096, Mem::Readback)?;
    for hold in [1u64, 3, 6, 12] {
        out.write(0, &[0u32, 0]);
        let ev = vk::HostEvent::new(ctx)?;
        let cmd = Cmd::new(ctx)?;
        cmd.begin(false)?;
        cmd.dispatch(&nop, [1, 1, 1], &Push::new().u64(out.addr).u32(1).0).barrier();
        cmd.wait_host(&ev);
        cmd.dispatch(&nop, [1, 1, 1], &Push::new().u64(out.addr + 4).u32(2).0);
        cmd.host_barrier().end()?;
        let t0 = Instant::now();
        cmd.submit(&[], &[])?;
        std::thread::sleep(Duration::from_secs(hold));
        ev.set()?;
        let r = cmd.wait();
        let got: Vec<u32> = out.read(0, 2);
        println!(
            "job-timeout: held {hold} s: submission {} after {:.1} s, after-wait dispatch {}",
            if r.is_ok() { "completed" } else { "FAILED" },
            t0.elapsed().as_secs_f64(),
            if got[1] == 2 { "ran" } else { "LOST (the queue was reset)" }
        );
        if r.is_err() || got[1] != 2 {
            break;
        }
    }
    Ok(())
}

/// The cold tier's own doorbell (events): per trip the GPU reads `data` (so its line is cached), sets `gpu[i]`
/// and waits for `cpu[i]`; the CPU waits for `gpu[i]`, writes a new `data` and sets `cpu[i]`; the GPU reads
/// `data` again, with and without the extra host-write barrier the cold tier records. Counts stale reads.
fn poll_events(ctx: &Arc<Context>, pl: &Pipeline) -> Result<()> {
    let n = 100u32;
    let data = Buffer::new(ctx, 4096, Mem::Upload)?;
    let out = Buffer::new(ctx, 8 * n as u64, Mem::Readback)?;
    for barrier in [false, true] {
        data.write(0, &[u32::MAX]);
        let gpu: Vec<vk::HostEvent> = (0..n).map(|_| vk::HostEvent::new(ctx)).collect::<Result<_>>()?;
        let cpu: Vec<vk::HostEvent> = (0..n).map(|_| vk::HostEvent::new(ctx)).collect::<Result<_>>()?;
        let cmd = Cmd::new(ctx)?;
        cmd.begin(false)?;
        let read = |slot: u32| Push::new().u64(0).u64(0).u64(data.addr).u64(out.addr + 4 * slot as u64).u32(0).u32(0).u32(1).u32(0).0;
        for i in 0..n {
            cmd.dispatch(pl, [1, 1, 1], &read(2 * i)).barrier();
            cmd.set_host(&gpu[i as usize]).wait_host(&cpu[i as usize]);
            if barrier {
                cmd.host_write_barrier();
            }
            cmd.dispatch(pl, [1, 1, 1], &read(2 * i + 1)).barrier();
        }
        cmd.host_barrier().end()?;
        cmd.submit(&[], &[])?;
        let mut lost = false;
        for i in 0..n as usize {
            let t = Instant::now();
            while !gpu[i].is_set()? {
                if t.elapsed() > Duration::from_secs(3) {
                    lost = true;
                    break;
                }
                std::hint::spin_loop();
            }
            if lost {
                break;
            }
            unsafe { std::ptr::write_volatile(data.ptr() as *mut u32, (i as u32).wrapping_mul(2654435761)) };
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            cpu[i].set()?;
        }
        for e in &cpu {
            e.set()?;
        }
        cmd.wait()?;
        let got: Vec<u32> = out.read(0, 2 * n as usize);
        let stale = (0..n as usize).filter(|&i| got[2 * i + 1] != (i as u32).wrapping_mul(2654435761)).count();
        println!(
            "event doorbell{}: stale reads after the wait {stale}/{n}{}",
            if barrier { " + host-write barrier" } else { "" },
            if lost { " (GPU never rang, FAILED)" } else { "" }
        );
    }
    Ok(())
}

