use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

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
        let Ok(content) = fs::read_to_string(config_path()) else {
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

    pub fn resolve(&self, target: Option<&str>) -> Option<(String, PathBuf)> {
        let Some(raw) = target else {
            let def = self.default_model.clone()?;
            let alias = self
                .aliases
                .iter()
                .find(|(_, p)| **p == def)
                .map_or_else(|| "default".to_string(), |(k, _)| k.clone());
            return Some((alias, def));
        };
        let key = raw.trim().to_ascii_lowercase();
        self.aliases
            .get(&key)
            .map(|p| (key, p.clone()))
            .or_else(|| Some(("custom".to_string(), PathBuf::from(raw))))
    }
}
