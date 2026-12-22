use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

#[derive(Debug, Default)]
pub struct ModelConfig {
    pub default_model: Option<PathBuf>,
    pub aliases: BTreeMap<String, PathBuf>,
}

pub fn config_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local).join("axion").join("models.conf");
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        return PathBuf::from(xdg).join("axion").join("models.conf");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".config")
            .join("axion")
            .join("models.conf");
    }
    PathBuf::from("axion-models.conf")
}

impl ModelConfig {
    pub fn load() -> Self {
        let path = config_path();
        let Ok(content) = fs::read_to_string(path) else {
            return Self::default();
        };
        let mut cfg = Self::default();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some((key, val)) = trimmed.split_once('=') {
                let k = key.trim().to_ascii_lowercase();
                let v = PathBuf::from(val.trim());
                if k == "default" {
                    cfg.default_model = Some(v);
                } else {
                    cfg.aliases.insert(k, v);
                }
            }
        }
        cfg
    }

    pub fn save(&self) -> Result<()> {
        let path = config_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        let mut lines = Vec::new();
        if let Some(def) = &self.default_model {
            lines.push(format!("default={}", def.display()));
        }
        for (alias, target) in &self.aliases {
            lines.push(format!("{alias}={}", target.display()));
        }
        let mut body = lines.join("\n");
        if !body.is_empty() {
            body.push('\n');
        }
        fs::write(&path, body).with_context(|| format!("failed to write {}", path.display()))
    }

    pub fn set_model(&mut self, path: &Path, alias: Option<&str>) {
        let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Some(name) = alias {
            self.aliases
                .insert(name.trim().to_ascii_lowercase(), abs.clone());
        }
        self.default_model = Some(abs);
    }

    #[must_use]
    pub fn resolve(&self, target: Option<&str>) -> Option<PathBuf> {
        let Some(raw) = target else {
            return self.default_model.clone();
        };
        let key = raw.trim().to_ascii_lowercase();
        if let Some(mapped) = self.aliases.get(&key) {
            return Some(mapped.clone());
        }
        Some(PathBuf::from(raw))
    }
}
