use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Reading {
    pub elapsed_us: u64,
    pub energy_nj: Option<u64>,
    pub cycles: u64,
    pub footprint_bytes: u64,
    pub lifetime_peak_bytes: u64,
}

impl Reading {
    pub fn microjoules(&self) -> Option<u64> {
        self.energy_nj?
            .checked_add(500)
            .map(|n| n / 1000)
            .filter(|&v| v > 0)
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use mac::Meter;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod mac {
    use super::Reading;
    use std::{
        io::Write,
        mem::{align_of, offset_of, size_of},
        process::{Command, Stdio},
        time::Instant,
    };

    #[repr(C)]
    struct Usage {
        v4: libc::rusage_info_v4,
        flags_and_performance_counters: [u64; 5],
        energy_nj: u64,
        trailing: [u64; 15],
    }

    pub struct Meter(());
    pub struct Window {
        before: Usage,
        start: Instant,
    }

    impl Meter {
        pub fn open() -> Self {
            // libc ends at v4. Refuse to sample until the active SDK agrees with the extension.
            let mut cc = Command::new("cc")
                .args(["-fsyntax-only", "-x", "c", "-"])
                .stdin(Stdio::piped())
                .spawn()
                .unwrap();
            write!(
                cc.stdin.take().unwrap(),
                r#"
#include <sys/resource.h>
#include <stddef.h>
typedef struct rusage_info_v6 Usage;
_Static_assert(RUSAGE_INFO_V6 == 6, "flavor");
_Static_assert(sizeof(Usage) == {}, "size");
_Static_assert(_Alignof(Usage) == {}, "alignment");
_Static_assert(offsetof(Usage, ri_energy_nj) == {}, "energy");
_Static_assert(offsetof(Usage, ri_cycles) == {}, "cycles");
_Static_assert(offsetof(Usage, ri_phys_footprint) == {}, "footprint");
_Static_assert(offsetof(Usage, ri_lifetime_max_phys_footprint) == {}, "peak");
"#,
                size_of::<Usage>(),
                align_of::<Usage>(),
                offset_of!(Usage, energy_nj),
                offset_of!(Usage, v4.ri_cycles),
                offset_of!(Usage, v4.ri_phys_footprint),
                offset_of!(Usage, v4.ri_lifetime_max_phys_footprint),
            )
            .unwrap();
            assert!(
                cc.wait().unwrap().success(),
                "unsupported rusage_info_v6 layout"
            );
            Self(())
        }

        pub fn start(&self) -> Window {
            Window {
                before: sample(),
                start: Instant::now(),
            }
        }
    }

    fn sample() -> Usage {
        // SAFETY: Usage has only integer fields. Meter::open checks the v6 buffer
        // size, alignment and field offsets before the first synchronous write.
        unsafe {
            let mut usage: Usage = std::mem::zeroed();
            let rc = libc::proc_pid_rusage(libc::getpid(), 6, (&raw mut usage).cast());
            assert_eq!(
                rc,
                0,
                "proc_pid_rusage: {}",
                std::io::Error::last_os_error()
            );
            usage
        }
    }

    impl Window {
        pub fn finish(self) -> Reading {
            let elapsed_us = self.start.elapsed().as_micros() as u64;
            let after = sample();
            Reading {
                elapsed_us,
                energy_nj: after
                    .energy_nj
                    .checked_sub(self.before.energy_nj)
                    .filter(|&n| n > 0),
                cycles: after
                    .v4
                    .ri_cycles
                    .checked_sub(self.before.v4.ri_cycles)
                    .unwrap(),
                footprint_bytes: after.v4.ri_phys_footprint,
                lifetime_peak_bytes: after.v4.ri_lifetime_max_phys_footprint,
            }
        }
    }
}
