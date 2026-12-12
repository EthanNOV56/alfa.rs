//! Closed Windows filesystem predicate for the reconstructible worker cache.

#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WindowsPathKind {
    FixedLocalDrive,
    #[cfg(test)]
    NetworkOrUnc,
    #[cfg(test)]
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowsNodeKind {
    File,
    Directory,
}

#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WindowsAccessContract {
    FileAllAccess,
    FileReadSynchronize,
}

#[cfg(windows)]
impl WindowsAccessContract {
    pub(super) fn sddl_right(self) -> &'static str {
        match self {
            Self::FileAllAccess => "FA",
            Self::FileReadSynchronize => "FR",
        }
    }
}

#[cfg(any(windows, test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WindowsLexicalPath {
    pub(super) drive: u8,
    pub(super) members: Vec<String>,
}

#[cfg(any(windows, test))]
fn reserved_dos_basename(member: &str) -> bool {
    let stem = member
        .split('.')
        .next()
        .unwrap_or(member)
        .trim_end_matches([' ', '.'])
        .to_ascii_uppercase();
    matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CLOCK$" | "CONIN$" | "CONOUT$"
    ) || stem
        .strip_prefix("COM")
        .or_else(|| stem.strip_prefix("LPT"))
        .is_some_and(|suffix| {
            matches!(
                suffix,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        })
}

#[cfg(any(windows, test))]
pub(crate) fn parse_windows_fixed_path_text(value: &str) -> Result<WindowsLexicalPath, String> {
    let bytes = value.as_bytes();
    if bytes.len() < 4 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' || bytes[2] != b'\\' {
        return Err("Windows worker path must use ordinary X:\\name drive syntax".into());
    }
    if value.contains('/') {
        return Err("Windows worker path must not contain forward slashes".into());
    }
    if value.ends_with('\\') {
        return Err("Windows worker path must not have a trailing separator".into());
    }
    let mut members = Vec::new();
    for member in value[3..].split('\\') {
        if member.is_empty() {
            return Err("Windows worker path must not contain duplicate separators".into());
        }
        if matches!(member, "." | "..") {
            return Err("Windows worker path must not contain dot members".into());
        }
        if member.ends_with(['.', ' ']) {
            return Err("Windows worker path member must not end in dot or space".into());
        }
        if member.chars().any(char::is_control)
            || member
                .chars()
                .any(|value| matches!(value, ':' | '<' | '>' | '"' | '|' | '?' | '*'))
        {
            return Err("Windows worker path member contains an unsupported character".into());
        }
        if reserved_dos_basename(member) {
            return Err("Windows worker path contains a reserved DOS device basename".into());
        }
        members.push(member.to_string());
    }
    Ok(WindowsLexicalPath {
        drive: bytes[0].to_ascii_uppercase(),
        members,
    })
}

#[cfg(any(windows, test))]
pub(super) fn strict_descendant(root: &WindowsLexicalPath, member: &WindowsLexicalPath) -> bool {
    root.drive == member.drive
        && member.members.len() > root.members.len()
        && root
            .members
            .iter()
            .zip(&member.members)
            .all(|(root, member)| root == member)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowsFileIdentity {
    pub volume_serial: u64,
    pub file_index: u64,
}

#[cfg(any(windows, test))]
pub(super) fn require_same_windows_identity(
    expected: WindowsFileIdentity,
    observed: WindowsFileIdentity,
    stage: &str,
) -> Result<(), String> {
    if expected != observed {
        return Err(format!("{stage}: Windows volume/file identity changed"));
    }
    Ok(())
}

#[cfg(any(windows, test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct WindowsObjectFacts {
    pub(super) path_kind: WindowsPathKind,
    pub(super) node_kind: WindowsNodeKind,
    pub(super) reparse_point: bool,
    pub(super) link_count: Option<u64>,
    pub(super) volume_serial: Option<u64>,
    pub(super) file_index: Option<u64>,
}

#[cfg(any(windows, test))]
pub(super) fn validate_windows_physical_facts(
    facts: &WindowsObjectFacts,
    expected_kind: WindowsNodeKind,
    expected_volume: Option<u64>,
) -> Result<WindowsFileIdentity, String> {
    if facts.path_kind != WindowsPathKind::FixedLocalDrive {
        return Err("path is not on a fixed local drive".into());
    }
    if facts.node_kind != expected_kind {
        return Err("object kind does not match the Windows worker contract".into());
    }
    if facts.reparse_point {
        return Err("reparse points are unsupported".into());
    }
    if facts.link_count != Some(1) {
        return Err("object must have exactly one link".into());
    }
    let volume_serial = facts
        .volume_serial
        .ok_or_else(|| "filesystem did not report a volume identity".to_string())?;
    if expected_volume.is_some_and(|expected| expected != volume_serial) {
        return Err("object crosses the admitted cache volume".into());
    }
    let file_index = facts
        .file_index
        .ok_or_else(|| "filesystem did not report a file identity".to_string())?;
    Ok(WindowsFileIdentity {
        volume_serial,
        file_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact_facts() -> WindowsObjectFacts {
        WindowsObjectFacts {
            path_kind: WindowsPathKind::FixedLocalDrive,
            node_kind: WindowsNodeKind::File,
            reparse_point: false,
            link_count: Some(1),
            volume_serial: Some(17),
            file_index: Some(23),
        }
    }

    #[test]
    fn distributed_mining_windows_filesystem_facts_exact_contract() {
        let child = exact_facts();
        assert_eq!(
            validate_windows_physical_facts(&child, WindowsNodeKind::File, Some(17)).unwrap(),
            WindowsFileIdentity {
                volume_serial: 17,
                file_index: 23,
            }
        );
        let mut dir = child;
        dir.node_kind = WindowsNodeKind::Directory;
        assert_eq!(
            validate_windows_physical_facts(&dir, WindowsNodeKind::Directory, Some(17)).unwrap(),
            WindowsFileIdentity {
                volume_serial: 17,
                file_index: 23,
            }
        );
    }

    #[test]
    fn distributed_mining_windows_filesystem_facts_reject_every_relaxation() {
        let mutations: &[fn(&mut WindowsObjectFacts)] = &[
            |facts| facts.path_kind = WindowsPathKind::NetworkOrUnc,
            |facts| facts.path_kind = WindowsPathKind::Unsupported,
            |facts| facts.node_kind = WindowsNodeKind::Directory,
            |facts| facts.reparse_point = true,
            |facts| facts.link_count = Some(2),
            |facts| facts.link_count = None,
            |facts| facts.volume_serial = Some(18),
            |facts| facts.volume_serial = None,
            |facts| facts.file_index = None,
        ];
        for mutate in mutations {
            let mut facts = exact_facts();
            mutate(&mut facts);
            assert!(
                validate_windows_physical_facts(&facts, WindowsNodeKind::File, Some(17)).is_err()
            );
        }
    }

    #[test]
    fn distributed_mining_windows_path_lexical_grammar_is_closed() {
        for accepted in [r"C:\alfars-cache", r"z:\private.dir\worker-1_credential"] {
            assert!(
                parse_windows_fixed_path_text(accepted).is_ok(),
                "{accepted}"
            );
        }
        for rejected in [
            r"\\?\C:\cache",
            r"\\.\C:\cache",
            r"\\server\share\cache",
            r"C:cache",
            r"cache",
            r"C:/cache",
            r"C:\\cache",
            r"C:\cache\.",
            r"C:\cache\..",
            "C:\\cache\\",
            r"C:\cache\member:stream",
            r"C:\cache\member.",
            r"C:\cache\member ",
            "C:\\cache\\line\nfeed",
            r"C:\cache\CON",
            r"C:\cache\con.txt",
            r"C:\cache\PRN.log",
            r"C:\cache\AuX",
            r"C:\cache\NUL.bin",
            r"C:\cache\COM1.json",
            r"C:\cache\COM¹.json",
            r"C:\cache\lpt9.data",
            r"C:\cache\LPT².data",
            r"C:\cache\CON .txt",
            r"C:\cache\name*alias",
        ] {
            assert!(
                parse_windows_fixed_path_text(rejected).is_err(),
                "unexpectedly admitted {rejected:?}"
            );
        }
    }

    #[test]
    fn distributed_mining_windows_path_members_are_strict_descendants() {
        let root = parse_windows_fixed_path_text(r"C:\Alfars\cache").unwrap();
        assert!(strict_descendant(
            &root,
            &parse_windows_fixed_path_text(r"c:\Alfars\cache\blobs").unwrap()
        ));
        assert!(!strict_descendant(&root, &root));
        assert!(!strict_descendant(
            &root,
            &parse_windows_fixed_path_text(r"D:\Alfars\cache\blobs").unwrap()
        ));
        assert!(!strict_descendant(
            &root,
            &parse_windows_fixed_path_text(r"C:\alfars\cache\blobs").unwrap()
        ));
        assert!(!strict_descendant(
            &root,
            &parse_windows_fixed_path_text(r"C:\Alfars\cache-other\blobs").unwrap()
        ));
    }

    #[test]
    fn distributed_mining_windows_rebind_requires_exact_physical_identity() {
        let expected = WindowsFileIdentity {
            volume_serial: 17,
            file_index: 23,
        };
        require_same_windows_identity(expected, expected, "test rebind").unwrap();
        assert!(
            require_same_windows_identity(
                expected,
                WindowsFileIdentity {
                    volume_serial: 18,
                    file_index: 23,
                },
                "test rebind",
            )
            .is_err()
        );
        assert!(
            require_same_windows_identity(
                expected,
                WindowsFileIdentity {
                    volume_serial: 17,
                    file_index: 24,
                },
                "test rebind",
            )
            .is_err()
        );
    }
}
