use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;

struct CountingAllocator;

// Per-thread tracking: a process-global counter would also count allocations
// made by other libtest threads (result formatting, timers) that race into the
// counted window, producing false positives under CI load. Thread-locals keep
// the count to the test thread alone.
thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[allow(dead_code)]
pub(super) static TEST_LOCK: Mutex<()> = Mutex::new(());

fn record_alloc(size: usize) {
    TRACKING.with(|t| {
        if t.get() {
            ALLOCATIONS.with(|c| c.set(c.get() + 1));
            ALLOC_BYTES.with(|b| b.set(b.get() + size));
        }
    });
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: forwarding the allocator contract unchanged to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: forwarding the allocator contract unchanged to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarding the allocator contract unchanged to `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        // SAFETY: forwarding the allocator contract unchanged to `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[allow(dead_code)]
pub(super) fn measure_allocs<R>(body: impl FnOnce() -> R) -> (R, usize, usize) {
    // Resolve the process backend once before counting so first-use env lookup
    // does not skew zero-allocation checks on steady-state calls.
    let _ = fgf::backend();
    ALLOCATIONS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let out = body();
    TRACKING.with(|t| t.set(false));
    (
        out,
        ALLOCATIONS.with(|c| c.get()),
        ALLOC_BYTES.with(|b| b.get()),
    )
}

#[allow(dead_code)]
pub(super) fn count_allocations(body: impl FnOnce()) -> usize {
    measure_allocs(body).1
}

#[allow(dead_code)]
pub(super) fn assert_zero_alloc<R>(label: &str, body: impl FnOnce() -> R) -> R {
    let (out, calls, bytes) = measure_allocs(body);
    assert_eq!(
        calls, 0,
        "{label} performed {calls} heap allocations ({bytes} bytes)"
    );
    out
}
