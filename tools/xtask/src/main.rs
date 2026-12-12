#![doc = include_str!("../README.md")]

mod ci;
mod conventions;

use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sourceorigin_standard::check_changed::DEFAULT_BASE;
use sourceorigin_standard::{rules, workspace};

use crate::conventions::Rule;

/// `cargo xtask <task>`.
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    task: Task,
}

/// A development task.
#[derive(Subcommand)]
enum Task {
    /// Check the repository against the engineering standard's rules
    /// (`sourceorigin-standard`) and `DirkEngine`'s own, or run one of the
    /// standard's commands.
    #[command(disable_help_flag = true)]
    Standard {
        /// `--fix`, `report`, `rules`, `skills`, `msrv`, `docs`,
        /// `lint-crates` or `--help`, as `sourceorigin-standard`'s README
        /// lists them.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Run CI's checks for only what changed since the merge base with
    /// `base`, counting uncommitted and untracked files.
    CheckChanged {
        /// The branch to compare with.
        #[arg(default_value = DEFAULT_BASE)]
        base: String,
    },
}

fn main() -> Result<ExitCode> {
    let root = workspace!().root();
    match Cli::parse().task {
        Task::Standard { args } => {
            let standard = rules::run(root, &args).context("run cargo xtask standard")?;
            let own = match args.first().map(String::as_str) {
                None | Some("--fix") => conventions::Workspace::load(root)
                    .context("read the workspace for DirkEngine's rules")?
                    .report(),
                Some("rules") => {
                    for rule in Rule::ALL {
                        println!("{rule}");
                    }
                    ExitCode::SUCCESS
                }
                Some(_) => ExitCode::SUCCESS,
            };
            Ok(if standard == ExitCode::SUCCESS {
                own
            } else {
                standard
            })
        }
        Task::CheckChanged { base } => ci::CI
            .run(root, &base)
            .with_context(|| format!("check what changed since the merge base with {base}")),
    }
}
