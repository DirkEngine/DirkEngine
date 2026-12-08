use super::*;

// -- Construction & accessors --

/// The last row is the largest version: major/minor: 10 bits → max 1023 ;
/// patch: 12 bits → max 4095
#[test]
fn fields_roundtrip() {
    for (version, fields) in [
        (Version::new(1, 2, 3), (1, 2, 3)),
        (Version::ZERO, (0, 0, 0)),
        (Version::new(1023, 1023, 4095), (1023, 1023, 4095)),
    ] {
        assert_eq!(
            (version.major(), version.minor(), version.patch()),
            fields,
            "{version}"
        );
    }
}

#[test]
#[should_panic(expected = "major version must fit in 10 bits")]
fn major_overflow_panics() {
    let _ = Version::new(1024, 0, 0);
}

#[test]
#[should_panic(expected = "patch version must fit in 12 bits")]
fn patch_overflow_panics() {
    let _ = Version::new(0, 0, 4096);
}

// -- Bumping --

#[test]
fn bump_increments_one_field_or_returns_none_at_its_limit() {
    for (row, (bumped, expected)) in [
        (
            Version::new(1, 5, 3).bump_major(),
            Some(Version::new(2, 0, 0)),
        ),
        (
            Version::new(1, 5, 3).bump_minor(),
            Some(Version::new(1, 6, 0)),
        ),
        (
            Version::new(1, 5, 3).bump_patch(),
            Some(Version::new(1, 5, 4)),
        ),
        (Version::new(1023, 5, 3).bump_major(), None),
        (Version::new(1, 1023, 3).bump_minor(), None),
        (Version::new(1, 5, 4095).bump_patch(), None),
        (
            Version::new(1, 1023, 4095).bump_major(),
            Some(Version::new(2, 0, 0)),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(bumped, expected, "row {row}");
    }
}

// -- Ordering --

#[test]
fn ordering() {
    assert!(Version::new(2, 0, 0) > Version::new(1, 9, 9));
    assert!(Version::new(1, 1, 0) > Version::new(1, 0, 99));
    assert!(Version::new(1, 0, 1) > Version::new(1, 0, 0));
    assert_eq!(Version::new(1, 2, 3), Version::new(1, 2, 3));
}

// -- Compatibility --

#[test]
fn compatible_needs_same_major_and_no_older_version() {
    for (version, required, compatible) in [
        (Version::new(1, 3, 0), Version::new(1, 2, 0), true),
        (Version::new(2, 0, 0), Version::new(1, 0, 0), false),
        (Version::new(1, 1, 0), Version::new(1, 2, 0), false),
    ] {
        assert_eq!(
            version.is_compatible_with(required),
            compatible,
            "{version} with {required}"
        );
    }
}

#[test]
fn prerelease() {
    assert!(Version::new(0, 9, 0).is_prerelease());
    assert!(!Version::new(1, 0, 0).is_prerelease());
}

// -- Formatting & parsing --

#[test]
fn parse_display_roundtrip() {
    let original = Version::new(3, 14, 42);
    assert_eq!(original.to_string(), "3.14.42");
    let roundtripped: Version = original
        .to_string()
        .parse()
        .expect("displayed version should parse");
    assert_eq!(original, roundtripped);
}

#[test]
fn parse_accepts_a_v_prefix() {
    assert_eq!("v2.0.0".parse(), Ok(Version::new(2, 0, 0)));
}

#[test]
fn parse_invalid() {
    for input in [
        "1024.0.0",
        "0.1024.0",
        "0.0.4096",
        "4294967295.0.0",
        "1.2",
        "abc",
        "1.x.3",
    ] {
        assert_eq!(
            input.parse::<Version>(),
            Err(ParseVersionError(input.to_owned())),
            "{input}"
        );
    }
}

// -- Raw conversion --

#[test]
fn from_into_u32() {
    let v = Version::new(1, 2, 3);
    let raw: u32 = v.into();
    let back = Version::from(raw);
    assert_eq!(v, back);
}
