//! Pure-Rust multi-step Windows operator loop (Sky-Dive Pro Step 3).
//! Zero external crates, zero subprocess wrappers, checks hardware kill-switch before every step.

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
        !self.halted_by_kill_switch && self.steps.len() < self.max_steps
    }

    #[must_use]
    pub fn plain_summary(&self) -> String {
        let total = self.steps.len();
        let ok_count = self.steps.iter().filter(|s| s.ok).count();
        if self.halted_by_kill_switch {
            return format!(
                "Stopped immediately by the Ctrl+Alt+Backspace kill-switch after {total} step(s) ({ok_count} succeeded)."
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
        format!(
            r#"{{"goal":"{}","max_steps":{},"completed":{},"backtracks":{},"halted":{},"summary":"{}","steps":[{}]}}"#,
            escape(&self.goal),
            self.max_steps,
            self.steps.len(),
            self.backtracks,
            self.halted_by_kill_switch,
            escape(&self.plain_summary()),
            steps_json.join(","),
        )
    }
}

/// Runs a sequence of JSON RPC payloads against `call_bridge`, checking the hardware
/// kill-switch before every step and retrying once on transient failure.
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
        // Check hardware kill-switch before every action (0ms native check).
        if let Ok(ks) = call_bridge(r#"{"method":"kill_status"}"#) {
            if ks.contains(r#""killed":true"#) {
                state.halted_by_kill_switch = true;
                break;
            }
        }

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
                // Single backtrack/retry on transient failure.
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
                if req.contains("kill_status") {
                    checks += 1;
                    if checks == 2 {
                        return Ok(r#"{"ok":true,"result":{"killed":true}}"#.to_string());
                    }
                    return Ok(r#"{"ok":true,"result":{"killed":false}}"#.to_string());
                }
                Ok(r#"{"ok":true}"#.to_string())
            },
            |s| s.to_string(),
        );
        assert!(json.contains(r#""halted":true"#));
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
                if req.contains("kill_status") {
                    return Ok(r#"{"ok":true,"result":{"killed":false}}"#.to_string());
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
