// Render hook (HEAD of `Renderer::draw_frame`): once per frame the optimizer frees old arena ranges, creates the arena
// pages (big wgpu buffers) and writes the new meshes with `queue.write_buffer`, then publishes the frame's draw lists
// (`pipeline::latest()`: per material, grouped by page pair, as indirect draw commands + camera-relative origins).
fn horizon_rust_optimizer_draw(renderer: &crate::gfx::Renderer, frame: &crate::gfx::Frame<'_>) {
    // Bindings can only name parameters (no field access), so the pieces are taken here.
    let (device, queue, camera, distance) = (&renderer.device, &renderer.queue, frame.camera, frame.distance);
    use crate::horizon_rust_optimizer as m;
    use m::gpu_arena::{BufferKind, GpuBackend};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    // The arena pages: (is index buffer, page number) -> buffer. They live as long as the process.
    static PAGES: OnceLock<Mutex<HashMap<(bool, u32), wgpu::Buffer>>> = OnceLock::new();
    static FRAME: AtomicU64 = AtomicU64::new(0);

    struct Backend<'a> {
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        pages: &'a mut HashMap<(bool, u32), wgpu::Buffer>,
    }

    impl GpuBackend for Backend<'_> {
        fn create_page(&mut self, kind: BufferKind, page: u32, size: u64) {
            let usage = match kind {
                BufferKind::Vertex => wgpu::BufferUsages::VERTEX,
                BufferKind::Index => wgpu::BufferUsages::INDEX,
            } | wgpu::BufferUsages::COPY_DST;
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("horizon_rust_optimizer arena"),
                size,
                usage,
                mapped_at_creation: false,
            });
            self.pages.insert((kind == BufferKind::Index, page), buffer);
        }

        fn write(&mut self, kind: BufferKind, page: u32, offset: u64, data: &[u8]) {
            if let Some(buffer) = self.pages.get(&(kind == BufferKind::Index, page)) {
                self.queue.write_buffer(buffer, offset, data);
            }
        }
    }

    // v6.0: idle (the normal case): no lock, no allocation. Anything left over from a previous state is released
    // once; after that this is two atomic loads per frame.
    if !m::pipeline::engaged() || !m::config::enabled(m::config::DRAW_BATCHING) {
        if m::pipeline::resident_hint() > 0 {
            m::pipeline::release_all();
        }
        if let Some(pages) = PAGES.get() {
            let mut pages = pages.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if !pages.is_empty() {
                pages.clear();
            }
        }
        return;
    }
    // The mesher threads pick the LOD of every section from this.
    m::pipeline::set_camera([camera.x, camera.y, camera.z]);
    let pages = PAGES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut pages = pages.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut backend = Backend { device, queue, pages: &mut pages };
    let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
    // The render distance is in blocks; the optimizer counts sections. Frustum culling is Horizon's own at draw time.
    // A panic in here trips the circuit breaker (safe mode) instead of crashing the renderer.
    m::guard::run(|| {
        m::pipeline::begin_frame(frame, [camera.x, camera.y, camera.z], (distance / 16.0 + 2.0) as f64, |_| true, &mut backend);
    });
}
