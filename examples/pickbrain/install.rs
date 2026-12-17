//! install.rs — `pickbrain --install`
//!
//! Replaces the Makefile `pickbrain-install` target: installs the editor
//! skills and the pi extension from files embedded at build time and registers
//! the background watcher. When the running binary is not already on PATH it
//! also self-installs into ~/.local/bin (with a PATH hint). Requires no repo
//! checkout and no Makefile, so it also works on a downloaded release binary.
//!
//! The self-install decision is generic: if a PATH lookup for `pickbrain`
//! resolves (through symlinks) to the running binary, the binary is managed —
//! by a package manager like Homebrew (prefix symlink on PATH) or by the user
//! — and no copy is made: package managers own upgrades, and a copied shadow
//! binary would drift and defeat `brew uninstall`. In that case only skills
//! and watcher registration happen, against the PATH entry (a stable symlink
//! path), never the canonicalized versioned target.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

const SKILL_CLAUDE: &str = include_str!("../../skills/pickbrain/SKILL.md");
const SKILL_CODEX: &str = include_str!("../../skills/pickbrain-codex/SKILL.md");
const SKILL_FREEHAND: &str = include_str!("../../skills/pickbrain-freehand/SKILL.md");
const SKILL_PI: &str = include_str!("../../skills/pickbrain-pi/SKILL.md");
const SKILL_GEMINI: &str = include_str!("../../skills/pickbrain/GEMINI_SKILL.md");
const PI_EXTENSION: &str = include_str!("../../extensions/pickbrain-pi/index.ts");

const SKILL_DIRS: &[(&str, &str)] = &[
    ("~/.claude/skills/pickbrain", SKILL_CLAUDE),
    ("~/.codex/skills/pickbrain", SKILL_CODEX),
    ("~/.freehand/skills/pickbrain", SKILL_FREEHAND),
    ("~/.pi/agent/skills/pickbrain", SKILL_PI),
    ("~/.gemini/antigravity/skills/pickbrain", SKILL_GEMINI),
];

/// Where the watcher registration should point.
struct Installed {
    /// Executable used for `--register` (and the copy target in the
    /// standalone case).
    bin: PathBuf,
}

/// What layout are we installing from / to?
enum Source {
    /// The running binary is already reachable on PATH as `pickbrain`, so it
    /// is managed (package manager, or a symlink the user maintains): serve
    /// as-is, never self-copy.
    OnPath { bin: PathBuf },
    /// Standalone binary: self-install into ~/.local/bin.
    Standalone { exe: PathBuf },
}

fn home_dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").expect("pickbrain install requires HOME to be set"))
}

fn expand_home(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        home_dir().join(rest)
    } else {
        PathBuf::from(path)
    }
}

/// Resolve the invoked executable through symlinks to its real location.
fn resolved_exe() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("locate current executable")?;
    std::fs::canonicalize(&exe).with_context(|| format!("resolve {}", exe.display()))
}

/// The PATH entry that resolves, through symlinks, to `exe`, if any. The
/// returned path (not the canonicalized one) is the stable reference to
/// register: e.g. a Homebrew prefix symlink that survives upgrades, whereas
/// the canonicalized target points into a versioned package dir.
fn path_installed(exe: &Path) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join("pickbrain");
        // Follow symlinks first (Homebrew installs links; symlink_metadata
        // would describe the link itself, not the target).
        let real = std::fs::canonicalize(&candidate);
        if real.as_ref().map_or(false, |target| target == exe) {
            return Some(candidate);
        }
    }
    None
}

fn install_source() -> Source {
    let exe = resolved_exe().unwrap_or_else(|_| PathBuf::from("pickbrain"));
    if let Some(bin) = path_installed(&exe) {
        return Source::OnPath { bin };
    }
    Source::Standalone { exe }
}

fn run_self_register(bin: &Path) {
    let status = Command::new(bin)
        .arg("--register")
        .status()
        .with_context(|| format!("run {}", bin.display()));
    match status {
        Ok(status) if status.success() => {}
        Ok(status) => {
            eprintln!("pickbrain: --register exited with {status}");
        }
        Err(e) => {
            eprintln!("pickbrain: could not run --register: {e:#}");
        }
    }
}

fn register_background(installed: &Installed) {
    // --register restarts the managed watcher via systemd or launchd.
    // Killing by name would also terminate this installer and active searches.
    if cfg!(target_os = "linux") {
        let systemd_ok = Command::new("systemctl")
            .args(["--user", "show-environment"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false);
        if systemd_ok {
            run_self_register(&installed.bin);
        } else {
            eprintln!(
                "Skipping Pickbrain background registration: systemd user manager unavailable. Run {} --watch manually if needed.",
                installed.bin.display()
            );
        }
    } else {
        run_self_register(&installed.bin);
    }
}

fn local_bin() -> PathBuf {
    // XDG-conventional user bin; preferred over ~/bin for new installs.
    let dir = PathBuf::from(std::env::var("XDG_BIN_HOME").unwrap_or_default());
    if !dir.as_os_str().is_empty() && dir.is_absolute() {
        return dir.join("pickbrain");
    }
    home_dir().join(".local/bin/pickbrain")
}

fn install_standalone() -> Result<Installed> {
    let Source::Standalone { exe } = install_source() else {
        unreachable!("install_standalone called on a managed install");
    };
    let target = local_bin();
    let bin_dir = target.parent().unwrap().to_path_buf();

    if exe != target.as_path() {
        std::fs::create_dir_all(&bin_dir)
            .with_context(|| format!("create {}", bin_dir.display()))?;
        // Copy over a temp name and rename so a running binary stays intact.
        let tmp = target.with_extension("tmp");
        std::fs::copy(&exe, &tmp)
            .with_context(|| format!("copy {} to {}", exe.display(), tmp.display()))?;
        std::fs::rename(&tmp, &target)
            .with_context(|| format!("move {} to {}", tmp.display(), target.display()))?;
        eprintln!("installed binary to {}", target.display());
    } else {
        eprintln!("{} is this binary; nothing to copy", target.display());
    }

    if !std::env::var_os("PATH")
        .map(|path| std::env::split_paths(&path).any(|dir| dir == bin_dir))
        .unwrap_or(false)
    {
        eprintln!(
            "warning: {} is not on your PATH; add it with \
             'export PATH={}:$PATH' in ~/.zshrc (or ~/.profile)",
            bin_dir.display(),
            bin_dir.display()
        );
    }
    Ok(Installed { bin: target })
}

fn install_skill(dir: &Path, contents: &str) -> Result<()> {
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    // Remove legacy lowercase-named files *before* writing SKILL.md:
    // macOS filesystems are case-insensitive, so `skill.md` and
    // `SKILL.md` are the same file and cleanup must not clobber it.
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if entry.file_name().to_str().map(|n| n == "skill.md") == Some(true) {
                std::fs::remove_file(entry.path())
                    .with_context(|| format!("remove legacy {}", entry.path().display()))?;
            }
        }
    }
    let path = dir.join("SKILL.md");
    std::fs::write(&path, contents).with_context(|| format!("write {}", path.display()))?;
    eprintln!("installed {}", path.display());
    Ok(())
}

pub fn install() -> Result<()> {
    // Determine what to do about the binary before touching skills, so a
    // failure here leaves no partial skill state.
    let installed = match install_source() {
        Source::OnPath { bin } => {
            eprintln!(
                "{} is already on PATH; not copying (the package manager or PATH owns it)",
                bin.display()
            );
            Installed { bin }
        }
        Source::Standalone { .. } => install_standalone()?,
    };

    for (dir, contents) in SKILL_DIRS {
        install_skill(&expand_home(dir), contents)?;
    }

    let extension_dir = expand_home("~/.pi/agent/extensions/pickbrain");
    std::fs::create_dir_all(&extension_dir)
        .with_context(|| format!("create {}", extension_dir.display()))?;
    let extension_path = extension_dir.join("index.ts");
    std::fs::write(&extension_path, PI_EXTENSION)
        .with_context(|| format!("write {}", extension_path.display()))?;
    eprintln!("installed {}", extension_path.display());

    register_background(&installed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freehand_skill_is_embedded_and_installed_at_discovery_path() {
        let home = tempfile::tempdir().unwrap();
        let (target, contents) = SKILL_DIRS.iter()
            .find(|(dir, _)| *dir == "~/.freehand/skills/pickbrain").unwrap();
        assert_eq!(*contents, SKILL_FREEHAND);
        assert!(contents.starts_with("---\nname: pickbrain\ndescription:"));
        assert!(contents.contains("--type freehand"));
        let dir = home.path().join(target.strip_prefix("~/").unwrap());
        install_skill(&dir, contents).unwrap();
        let path = home.path().join(".freehand/skills/pickbrain/SKILL.md");
        assert_eq!(std::fs::read_to_string(path).unwrap(), SKILL_FREEHAND);
    }

    #[test]
    fn all_agent_skills_document_freehand_support() {
        for (dir, contents) in SKILL_DIRS {
            assert!(contents.contains("Freehand"), "{dir} must mention Freehand");
            assert!(
                contents.contains("--type freehand") || contents.contains(r#""source": "freehand""#),
                "{dir} must show how to search Freehand history",
            );
            assert!(contents.contains("EXTRA_FREEHAND_DIRS"), "{dir} must document extra Freehand directories");
            assert!(contents.contains("freehand --resume"), "{dir} must document resuming Freehand sessions");
        }
        assert!(PI_EXTENSION.contains("codex, freehand, gemini"));
    }

    #[test]
    fn skill_reinstall_replaces_legacy_lowercase_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("skill.md"), "outdated skill").unwrap();
        install_skill(dir.path(), SKILL_FREEHAND).unwrap();
        install_skill(dir.path(), SKILL_FREEHAND).unwrap();
        assert_eq!(std::fs::read_to_string(dir.path().join("SKILL.md")).unwrap(), SKILL_FREEHAND);
        let names: Vec<_> = std::fs::read_dir(dir.path()).unwrap()
            .map(|entry| entry.unwrap().file_name()).collect();
        assert_eq!(names, vec![std::ffi::OsString::from("SKILL.md")]);
    }
}
