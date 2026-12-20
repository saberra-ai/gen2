#[cfg(target_os = "macos")]
pub fn allocation_probe() -> impl Fn() -> Option<usize> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions};

    let device = MTLCreateSystemDefaultDevice().expect("requires Metal on macOS");
    let before = device.currentAllocatedSize();
    let size = 4 * 1024 * 1024;
    let buffer = device
        .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let delta = device.currentAllocatedSize().checked_sub(before).unwrap();
    assert!(delta >= size);
    drop(buffer);
    println!("device {} probe_bytes={delta}", device.name());
    move || Some(device.currentAllocatedSize())
}

#[cfg(not(target_os = "macos"))]
pub fn allocation_probe() -> impl Fn() -> Option<usize> {
    || None
}
