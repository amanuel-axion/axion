//! Pure-Rust multi-step Windows Skydive operator loop (Step 3).
//! Zero external crates, zero subprocess wrappers.
//! Checks kill-switch + user-wins mouse takeover before every step and updates the glass pill live.

use std::time::Instant;

pub const DEFAULT_MAX_STEPS: usize = 50;

#[derive(Clone, Debug)]
pub struct StepRecord {
    pub step: usize,
    pub action: String,
    pub ok: bool,
    pub latency_ms: u128,
    pub summary: String,
}

#[derive(Clone, Debug)]
pub struct OperatorState {
    pub goal: String,
    pub max_steps: usize,
    pub steps: Vec<StepRecord>,
    pub backtracks: usize,
    pub halted_by_kill_switch: bool,
    pub halted_by_takeover: bool,
}

impl OperatorState {
    #[must_use]
    pub fn new(goal: String, max_steps: usize) -> Self {
        Self {
            goal,
            max_steps: max_steps.clamp(1, 100),
            steps: Vec::new(),
            backtracks: 0,
            halted_by_kill_switch: false,
            halted_by_takeover: false,
        }
    }

    pub fn record(&mut self, action: String, ok: bool, latency_ms: u128, summary: String) {
        let step = self.steps.len() + 1;
        self.steps.push(StepRecord {
            step,
            action,
            ok,
            latency_ms,
            summary,
        });
    }

    #[must_use]
    pub fn can_continue(&self) -> bool {
        !self.halted_by_kill_switch
            && !self.halted_by_takeover
            && self.steps.len() < self.max_steps
    }

    #[must_use]
    pub fn plain_summary(&self) -> String {
        let total = self.steps.len();
        let ok_count = self.steps.iter().filter(|s| s.ok).count();
        if self.halted_by_kill_switch {
            return format!(
                "Stopped immediately after {total} step(s) ({ok_count} succeeded)."
            );
        }
        if self.halted_by_takeover {
            return format!(
                "Paused — you took control after {total} step(s) ({ok_count} succeeded)."
            );
        }
        format!(
            "Completed {ok_count}/{total} step(s) toward \"{}\" ({} backtracks).",
            self.goal, self.backtracks
        )
    }

    #[must_use]
    pub fn to_json(&self, escape: impl Fn(&str) -> String) -> String {
        let steps_json: Vec<String> = self
            .steps
            .iter()
            .map(|s| {
                format!(
                    r#"{{"step":{},"action":"{}","ok":{},"latency_ms":{},"summary":"{}"}}"#,
                    s.step,
                    escape(&s.action),
                    s.ok,
                    s.latency_ms,
                    escape(&s.summary),
                )
            })
            .collect();
        let halted = self.halted_by_kill_switch || self.halted_by_takeover;
        format!(
            r#"{{"goal":"{}","max_steps":{},"completed":{},"backtracks":{},"halted":{},"takeover":{},"summary":"{}","steps":[{}]}}"#,
            escape(&self.goal),
            self.max_steps,
            self.steps.len(),
            self.backtracks,
            halted,
            self.halted_by_takeover,
            escape(&self.plain_summary()),
            steps_json.join(","),
        )
    }
}

#[must_use]
pub fn human_caption(raw_action: &str) -> String {
    if raw_action.contains(r#""ping""#) {
        "Checking desktop…".to_string()
    } else if raw_action.contains(r#""active_window""#) {
        "Reading active window…".to_string()
    } else if raw_action.contains(r#""som_tree""#) || raw_action.contains(r#""ui_children""#) {
        "Mapping controls…".to_string()
    } else if raw_action.contains(r#""invoke_element""#) {
        "Clicking control…".to_string()
    } else if raw_action.contains(r#""set_element_value""#) {
        "Filling field…".to_string()
    } else if raw_action.contains(r#""type_text""#) {
        "Typing…".to_string()
    } else if raw_action.contains(r#""press_combo""#) {
        "Pressing shortcut…".to_string()
    } else if raw_action.contains(r#""scroll""#) {
        "Scrolling…".to_string()
    } else {
        "Working…".to_string()
    }
}

/// Runs a sequence of JSON RPC payloads against `call_bridge`, checking both the
/// hardware kill-switch and user-wins mouse takeover before every step, updating the
/// frosted bottom-center glass pill live, and retrying once on transient failure.
pub fn run_plan<F>(
    goal: String,
    actions: &[String],
    max_steps: usize,
    mut call_bridge: F,
    escape: impl Fn(&str) -> String,
) -> String
where
    F: FnMut(&str) -> Result<String, String>,
{
    let mut state = OperatorState::new(goal, max_steps);

    for raw_action in actions {
        if !state.can_continue() {
            break;
        }
        // Check kill-switch + user-wins mouse takeover before every action (0ms native check).
        if let Ok(ts) = call_bridge(r#"{"method":"takeover_status"}"#) {
            if ts.contains(r#""killed":true"#) {
                state.halted_by_kill_switch = true;
                break;
            }
            if ts.contains(r#""takeover":true"#) {
                state.halted_by_takeover = true;
                break;
            }
        }

        // Update the floating Skydive glass pill live.
        let cap = human_caption(raw_action);
        let cap_rpc = format!(
            r#"{{"method":"overlay_caption","text":"{}","duration_ms":2500}}"#,
            escape(&cap)
        );
        let _ = call_bridge(&cap_rpc);

        let t0 = Instant::now();
        let first = call_bridge(raw_action);
        match first {
            Ok(resp) if !resp.contains(r#""ok":false"#) => {
                state.record(
                    raw_action.clone(),
                    true,
                    t0.elapsed().as_millis(),
                    "ok".to_string(),
                );
            }
            first_res => {
                state.backtracks += 1;
                let t1 = Instant::now();
                match call_bridge(raw_action) {
                    Ok(resp) if !resp.contains(r#""ok":false"#) => {
                        state.record(
                            raw_action.clone(),
                            true,
                            t1.elapsed().as_millis(),
                            "recovered on retry".to_string(),
                        );
                    }
                    Err(e) => {
                        state.record(raw_action.clone(), false, t1.elapsed().as_millis(), e);
                    }
                    Ok(resp) => {
                        let msg = if let Err(e) = first_res { e } else { resp };
                        state.record(raw_action.clone(), false, t1.elapsed().as_millis(), msg);
                    }
                }
            }
        }
    }

    let final_cap = if state.halted_by_takeover {
        "Paused — you have control".to_string()
    } else if state.halted_by_kill_switch {
        "Stopped".to_string()
    } else {
        format!(
            "Done — {}/{} steps",
            state.steps.iter().filter(|s| s.ok).count(),
            state.steps.len()
        )
    };
    let final_rpc = format!(
        r#"{{"method":"overlay_caption","text":"{}","duration_ms":2200}}"#,
        escape(&final_cap)
    );
    let _ = call_bridge(&final_rpc);

    state.to_json(escape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stops_immediately_when_kill_switch_latches() {
        let actions = vec![
            r#"{"method":"ping"}"#.to_string(),
            r#"{"method":"ping"}"#.to_string(),
        ];
        let mut checks = 0usize;
        let json = run_plan(
            "test".to_string(),
            &actions,
            DEFAULT_MAX_STEPS,
            |req| {
                if req.contains("takeover_status") {
                    checks += 1;
                    if checks == 2 {
                        return Ok(
                            r#"{"ok":true,"result":{"takeover":false,"killed":true}}"#.to_string(),
                        );
                    }
                    return Ok(
                        r#"{"ok":true,"result":{"takeover":false,"killed":false}}"#.to_string(),
                    );
                }
                Ok(r#"{"ok":true}"#.to_string())
            },
            |s| s.to_string(),
        );
        assert!(json.contains(r#""halted":true"#));
        assert!(json.contains(r#""completed":1"#));
    }

    #[test]
    fn pauses_immediately_when_user_takes_over_mouse() {
        let actions = vec![
            r#"{"method":"active_window"}"#.to_string(),
            r#"{"method":"som_tree"}"#.to_string(),
        ];
        let mut checks = 0usize;
        let json = run_plan(
            "takeover".to_string(),
            &actions,
            DEFAULT_MAX_STEPS,
            |req| {
                if req.contains("takeover_status") {
                    checks += 1;
                    if checks == 2 {
                        return Ok(
                            r#"{"ok":true,"result":{"takeover":true,"killed":false}}"#.to_string(),
                        );
                    }
                    return Ok(
                        r#"{"ok":true,"result":{"takeover":false,"killed":false}}"#.to_string(),
                    );
                }
                Ok(r#"{"ok":true}"#.to_string())
            },
            |s| s.to_string(),
        );
        assert!(json.contains(r#""takeover":true"#));
        assert!(json.contains(r#""completed":1"#));
    }

    #[test]
    fn retries_once_and_recovers() {
        let actions = vec![r#"{"method":"ping"}"#.to_string()];
        let mut calls = 0usize;
        let json = run_plan(
            "retry".to_string(),
            &actions,
            50,
            |req| {
                if req.contains("takeover_status") {
                    return Ok(
                        r#"{"ok":true,"result":{"takeover":false,"killed":false}}"#.to_string(),
                    );
                }
                if req.contains("overlay_caption") {
                    return Ok(r#"{"ok":true}"#.to_string());
                }
                calls += 1;
                if calls == 1 {
                    Err("transient".to_string())
                } else {
                    Ok(r#"{"ok":true}"#.to_string())
                }
            },
            |s| s.to_string(),
        );
        assert!(json.contains(r#""backtracks":1"#));
        assert!(json.contains(r#""recovered on retry""#));
    }
}
