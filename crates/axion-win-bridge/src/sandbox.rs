//! Pre-execution World Simulator and 3-Tier Sandbox policy.

/// Execution privilege tier for a requested OS action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiskTier {
    /// Read-only inspection (auto-execute).
    Tier1ReadOnly,
    /// Reversible UI or workspace mutation (auto-snapshot).
    Tier2Reversible,
    /// Destructive or system-wide action (explicit approval token required).
    Tier3ApprovalRequired,
}

impl RiskTier {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Tier1ReadOnly => 1,
            Self::Tier2Reversible => 2,
            Self::Tier3ApprovalRequired => 3,
        }
    }
}

/// Preview produced by the World Simulator prior to executing an action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulationPreview {
    pub method: String,
    pub target_window: String,
    pub tier: RiskTier,
    pub expected_delta: String,
    pub requires_approval: bool,
    pub allowed: bool,
}

/// Classifies an RPC method into its 3-Tier Sandbox level.
pub fn classify_method(method: &str) -> RiskTier {
    match method {
        "ping" | "active_window" | "frame_diff" | "focused_element" | "element_at" | "ui_children" | "som_tree" | "audio_probe" | "audio_capture" | "overlay_highlight" | "overlay_caption" | "overlay_clear" | "kill_status" | "kill_reset" | "takeover_status" | "takeover_reset" | "simulate" => RiskTier::Tier1ReadOnly,
        "move_click" | "right_click" | "double_click" | "drag" | "scroll" | "click_element" | "invoke_element" | "set_element_value" | "type_text" | "press_combo" => RiskTier::Tier2Reversible,
        _ => RiskTier::Tier3ApprovalRequired,
    }
}

/// Simulates the action impact and checks whether execution is allowed.
pub fn simulate_action(
    method: &str,
    target_window: &str,
    approval_token: Option<&str>,
) -> SimulationPreview {
    let tier = classify_method(method);
    let requires_approval = tier == RiskTier::Tier3ApprovalRequired;
    let allowed = if requires_approval {
        approval_token.is_some_and(|t| !t.trim().is_empty())
    } else {
        true
    };
    let expected_delta = match method {
        "ping" => "verify daemon liveness (no OS mutation)".to_string(),
        "active_window" => "read foreground window title (no OS mutation)".to_string(),
        "focused_element" => "inspect focused semantic UI element via IUIAutomation COM".to_string(),
        "frame_diff" => "capture region and compute pixel delta (no OS mutation)".to_string(),
        "move_click" => "cubic Bezier move + left click on target window".to_string(),
        "click_element" => "semantic UIA lookup -> cubic Bezier move + left click".to_string(),
        "type_text" => "Unicode KEYEVENTF_UNICODE keystrokes with 25-65ms cadence".to_string(),
        _ => "system-wide/unknown action blocked without explicit approval token".to_string(),
    };
    SimulationPreview {
        method: method.to_string(),
        target_window: target_window.to_string(),
        tier,
        expected_delta,
        requires_approval,
        allowed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_three_tier_sandbox_rules() {
        let read = simulate_action("active_window", "Chrome", None);
        assert_eq!(read.tier, RiskTier::Tier1ReadOnly);
        assert!(read.allowed);

        let ui = simulate_action("type_text", "Chrome", None);
        assert_eq!(ui.tier, RiskTier::Tier2Reversible);
        assert!(ui.allowed);

        let blocked = simulate_action("delete_system_file", "Explorer", None);
        assert_eq!(blocked.tier, RiskTier::Tier3ApprovalRequired);
        assert!(!blocked.allowed);

        let approved = simulate_action("delete_system_file", "Explorer", Some("ok-123"));
        assert!(approved.allowed);
    }
}
