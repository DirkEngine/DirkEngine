use super::*;

#[derive(Debug, thiserror::Error)]
#[error("parsing failed")]
struct Parse;

#[derive(Debug, thiserror::Error)]
#[error("loading the model")]
struct Load(#[source] Parse);

#[derive(Debug, thiserror::Error)]
#[error("asset load error: {0}")]
struct AssetLoad(#[source] Load);

#[derive(Debug, thiserror::Error)]
#[error("Permission denied")]
struct Denied;

#[derive(Debug, thiserror::Error)]
#[error("opening credentials file named Permission denied")]
struct Open(#[source] Denied);

#[test]
fn error_chain_writes_each_cause_once() {
    assert_eq!(
        ErrorChain(&AssetLoad(Load(Parse))).to_string(),
        "asset load error: loading the model: parsing failed"
    );
}

#[test]
fn error_chain_keeps_a_cause_the_context_only_ends_with() {
    assert_eq!(
        ErrorChain(&Open(Denied)).to_string(),
        "opening credentials file named Permission denied: Permission denied"
    );
}

#[test]
fn format_path_checks_its_base() -> std::io::Result<()> {
    let root = std::env::temp_dir().join(format!("dirk-format-path-{}", std::process::id()));
    let base = root.join("base");
    let outside = root.join("outside");
    std::fs::create_dir_all(&base)?;
    std::fs::create_dir_all(&outside)?;
    let result = (|| {
        assert_eq!(format_path(&base, &base)?, PathBuf::new());
        assert!(format_path(&base, &outside).is_err());
        Ok(())
    })();
    std::fs::remove_dir_all(root)?;
    result
}
