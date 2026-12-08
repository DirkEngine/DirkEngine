//! Shared setup for the native tests of `dirk_rhi` and the crates built on
//! it.

use std::{convert::Infallible, str::FromStr};

use dirk_rhi::{Error, Result, Rhi, RhiCreateInfo};
use dirk_utils::ErrorChain;

/// Runs `test` on an RHI with validation enabled.
///
/// # Panics
///
/// Panics if validation reported an error.
///
/// # Errors
///
/// Returns the RHI's errors and `test`'s. Returns `Ok` without running
/// `test`, after printing why, on machines without a
/// graphics driver or a suitable device, unless [`rhi`] must create one.
pub fn with_rhi<E: From<Error>>(test: impl FnOnce(&mut Rhi) -> Result<(), E>) -> Result<(), E> {
    let Some(mut rhi) = rhi(&RhiCreateInfo {
        application_name: "dirk_rhi tests",
        validation: true,
        ..RhiCreateInfo::default()
    })?
    else {
        return Ok(());
    };
    test(&mut rhi)?;
    rhi.wait_idle()?;
    assert_eq!(
        rhi.validation_error_count().unwrap_or(0),
        0,
        "validation reported errors; they are logged to the `vulkan` or `metal` tracing target"
    );
    Ok(())
}

/// Creates an RHI, or returns `None` after printing why when the machine
/// cannot run native tests. Machines that must run them, such as CI machines
/// with a software driver, set the `DIRK_REQUIRE_GPU` environment variable
/// to `1` to fail instead, and to fail if validation is requested but its
/// layer is not installed.
///
/// # Panics
///
/// Panics if `DIRK_REQUIRE_GPU` is `1` and validation is requested but does
/// not run.
///
/// # Errors
///
/// Returns the errors of [`Rhi::new`] other than missing drivers or
/// devices.
pub fn rhi(info: &RhiCreateInfo<'_>) -> Result<Option<Rhi>> {
    let required = Gpu::from_env() == Gpu::Required;
    match Rhi::new(info) {
        Ok(rhi) => {
            assert!(
                !(required && info.validation && rhi.validation_error_count().is_none()),
                "DIRK_REQUIRE_GPU=1 requires validation, but its layer is not installed"
            );
            Ok(Some(rhi))
        }
        Err(error) if error.is_no_device() && !required => {
            eprintln!("skipping native test: {}", ErrorChain(&error));
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Whether a machine must run the native tests, as `DIRK_REQUIRE_GPU` says.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Gpu {
    /// Native tests are skipped where no device can be created.
    Optional,
    /// Native tests fail where no device can be created.
    Required,
}

impl Gpu {
    /// The requirement this machine's `DIRK_REQUIRE_GPU` sets, optional when
    /// it is unset.
    #[must_use]
    pub fn from_env() -> Self {
        std::env::var("DIRK_REQUIRE_GPU").map_or(Self::Optional, |value| {
            let Ok(gpu) = value.parse();
            gpu
        })
    }
}

impl FromStr for Gpu {
    type Err = Infallible;

    /// The requirement a `DIRK_REQUIRE_GPU` of `value` sets: `1` requires a
    /// device.
    fn from_str(value: &str) -> Result<Self, Infallible> {
        Ok(if value == "1" {
            Self::Required
        } else {
            Self::Optional
        })
    }
}
