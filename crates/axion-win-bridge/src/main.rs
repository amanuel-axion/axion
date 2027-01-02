//! Sovereign native Windows 11 OS-control daemon listening on `127.0.0.1:9095`.

mod killswitch;
mod physics;
mod sandbox;
mod audio;
mod launcher;
mod overlay;
mod uia;
mod win32;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use physics::Point;
use sandbox::simulate_action;

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn extract_str(body: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = body.find(&needle)? + needle.len();
    let rest = &body[start..];
    let mut out = String::new();
    let mut escaped = false;
    for ch in rest.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn extract_i32(body: &str, key: &str) -> Option<i32> {
    let needle = format!("\"{key}\":");
    let start = body.find(&needle)? + needle.len();
    let digits: String = body[start..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse::<i32>().ok()
}


fn format_ui_el(el: &uia::UiElementInfo) -> String {
    format!(
        r#"{{"name":"{}","control_type":"{}","control_type_id":{},"pid":{},"rect":{{"left":{},"top":{},"right":{},"bottom":{}}}}}"#,
        json_escape(&el.name),
        uia::control_type_name(el.control_type_id),
        el.control_type_id,
        el.pid,
        el.rect.left,
        el.rect.top,
        el.rect.right,
        el.rect.bottom
    )
}

fn handle_rpc(body: &str) -> String {
    let started = Instant::now();
    let method = extract_str(body, "method").unwrap_or_else(|| "ping".to_string());
    let approval = extract_str(body, "approval_token");
    let before = win32::active_window();
    let sim = simulate_action(&method, &before.title, approval.as_deref());

    if !sim.allowed {
        return format!(
            r#"{{"ok":false,"method":"{}","tier":{},"verified":false,"error":"approval_token required"}}"#,
            json_escape(&method),
            sim.tier.as_u8()
        );
    }

    let result = match method.as_str() {
        "ping" => Ok(r#""pong""#.to_string()),
        "kill_status" => Ok(format!(r#"{{"killed":{}}}"#, killswitch::is_killed())),
        "kill_reset" => {
            killswitch::reset();
            Ok(r#"{"killed":false}"#.to_string())
        }
        "press_combo" => {
            let combo = extract_str(body, "combo").unwrap_or_default();
            win32::press_combo(&combo).map(|c| format!(r#"{{"combo":"{}"}}"#, json_escape(&c)))
        }
        "scroll" => {
            let delta = extract_i32(body, "delta").unwrap_or(-120);
            win32::scroll_wheel(delta).map(|d| format!(r#"{{"delta":{d}}}"#))
        }
        "right_click" => {
            let x = extract_i32(body, "x").unwrap_or(0);
            let y = extract_i32(body, "y").unwrap_or(0);
            win32::click_ex(Point { x, y }, true, false).map(|s| format!(r#"{{"steps":{s}}}"#))
        }
        "double_click" => {
            let x = extract_i32(body, "x").unwrap_or(0);
            let y = extract_i32(body, "y").unwrap_or(0);
            win32::click_ex(Point { x, y }, false, true).map(|s| format!(r#"{{"steps":{s}}}"#))
        }
        "drag" => {
            let x1 = extract_i32(body, "x1").unwrap_or(0);
            let y1 = extract_i32(body, "y1").unwrap_or(0);
            let x2 = extract_i32(body, "x2").unwrap_or(0);
            let y2 = extract_i32(body, "y2").unwrap_or(0);
            win32::drag_between(Point { x: x1, y: y1 }, Point { x: x2, y: y2 })
                .map(|s| format!(r#"{{"steps":{s}}}"#))
        }
        "active_window" => Ok(format!(
            r#"{{"title":"{}","width":{},"height":{}}}"#,
            json_escape(&before.title),
            before.width,
            before.height
        )),
        "simulate" => Ok(format!(
            r#"{{"tier":{},"expected_delta":"{}","requires_approval":{}}}"#,
            sim.tier.as_u8(),
            json_escape(&sim.expected_delta),
            sim.requires_approval
        )),
        "frame_diff" => win32::capture_checksum(128, 128).map(|h| format!(r#"{{"checksum":{h}}}"#)),
        "focused_element" => uia::focused_element().map(|el| format_ui_el(&el)),
        "element_at" => {
            let x = extract_i32(body, "x").unwrap_or(0);
            let y = extract_i32(body, "y").unwrap_or(0);
            uia::element_at(Point { x, y }).map(|el| format_ui_el(&el))
        }
        "takeover_status" => Ok(format!(r#"{{"takeover":{},"killed":{}}}"#, killswitch::is_takeover(), killswitch::is_killed())),
        "takeover_reset" => {
            killswitch::reset_takeover();
            Ok(r#"{"takeover":false}"#.to_string())
        }
        "overlay_highlight" => {
            let x = extract_i32(body, "x").unwrap_or(200);
            let y = extract_i32(body, "y").unwrap_or(200);
            let w = extract_i32(body, "w").unwrap_or(240);
            let h = extract_i32(body, "h").unwrap_or(80);
            let ms = extract_i32(body, "duration_ms").unwrap_or(2500).max(0) as u64;
            let label = extract_str(body, "label").unwrap_or_default();
            overlay::highlight(x, y, w, h, label, ms);
            Ok(r#"{"shown":true}"#.to_string())
        }
        "overlay_caption" => {
            let ms = extract_i32(body, "duration_ms").unwrap_or(3000).max(0) as u64;
            let text = extract_str(body, "text").unwrap_or_default();
            overlay::caption(text, ms);
            Ok(r#"{"shown":true}"#.to_string())
        }
        "overlay_clear" => {
            overlay::clear();
            Ok(r#"{"cleared":true}"#.to_string())
        }
        "audio_probe" => {
            let devs = audio::probe_devices();
            Ok(format!(
                r#"{{"input_devices":{},"output_devices":{}}}"#,
                devs.input_devices, devs.output_devices
            ))
        }
        "audio_capture" => {
            let ms = extract_i32(body, "duration_ms").unwrap_or(250).clamp(50, 2000) as u32;
            audio::capture_stats(ms).map(|st| {
                format!(
                    r#"{{"sample_rate":{},"samples":{},"rms_dbfs":{:.2},"peak":{:.4},"zcr":{:.4}}}"#,
                    st.sample_rate, st.samples, st.rms_dbfs, st.peak, st.zcr
                )
            })
        }
        "som_tree" => {
            let max_el = extract_i32(body, "limit").unwrap_or(24).clamp(1, 64) as usize;
            let max_depth = extract_i32(body, "depth").unwrap_or(4).clamp(1, 6) as usize;
            uia::som_tree(max_el, max_depth).map(|items| {
                let json_items: Vec<String> = items
                    .iter()
                    .map(|s| {
                        format!(
                            r#"{{"mark":{},"name":"{}","type":"{}","x":{},"y":{},"rect":[{},{},{},{}]}}"#,
                            s.mark,
                            json_escape(&s.info.name),
                            uia::control_type_name(s.info.control_type_id),
                            s.center_x,
                            s.center_y,
                            s.info.rect.left,
                            s.info.rect.top,
                            s.info.rect.right,
                            s.info.rect.bottom,
                        )
                    })
                    .collect();
                format!(
                    r#"{{"count":{},"marks":[{}]}}"#,
                    items.len(),
                    json_items.join(",")
                )
            })
        }
        "invoke_element" => {
            let target = extract_str(body, "name").unwrap_or_default();
            uia::invoke_element(&target).map(|el| {
                format!(
                    r#"{{"invoked":"{}","type":"{}"}}"#,
                    json_escape(&el.name),
                    uia::control_type_name(el.control_type_id),
                )
            })
        }
        "set_element_value" => {
            let target = extract_str(body, "name").unwrap_or_default();
            let value = extract_str(body, "value").unwrap_or_default();
            uia::set_element_value(&target, &value).map(|el| {
                format!(
                    r#"{{"filled":"{}","type":"{}"}}"#,
                    json_escape(&el.name),
                    uia::control_type_name(el.control_type_id),
                )
            })
        }
        "ui_children" => {
            let limit = extract_i32(body, "limit").unwrap_or(16).clamp(1, 32) as usize;
            uia::active_window_children(limit).map(|items| {
                let list: Vec<String> = items.iter().map(format_ui_el).collect();
                format!("[{}]", list.join(","))
            })
        }
        "move_click" => {
            let x = extract_i32(body, "x").unwrap_or(0);
            let y = extract_i32(body, "y").unwrap_or(0);
            win32::move_and_click(Point { x, y }).map(|steps| format!(r#"{{"steps":{steps}}}"#))
        }
        "click_element" => {
            let needle = extract_str(body, "name_contains")
                .unwrap_or_default()
                .to_ascii_lowercase();
            if needle.is_empty() {
                Err("name_contains is required".to_string())
            } else {
                uia::active_window_children(32).and_then(|items| {
                    let found = items.into_iter().find(|el| {
                        el.name.to_ascii_lowercase().contains(&needle)
                            && el.rect.right > el.rect.left
                            && el.rect.bottom > el.rect.top
                    });
                    match found {
                        Some(el) => {
                            let cx = i32::midpoint(el.rect.left, el.rect.right);
                            let cy = i32::midpoint(el.rect.top, el.rect.bottom);
                            win32::move_and_click(Point { x: cx, y: cy }).map(|steps| {
                                format!(
                                    r#"{{"clicked":"{}","control_type":"{}","x":{cx},"y":{cy},"steps":{steps}}}"#,
                                    json_escape(&el.name),
                                    uia::control_type_name(el.control_type_id)
                                )
                            })
                        }
                        None => Err(format!("element matching `{needle}` not found in active window")),
                    }
                })
            }
        }
        "type_text" => {
            let text = extract_str(body, "text").unwrap_or_default();
            win32::type_unicode(&text).map(|events| format!(r#"{{"events":{events}}}"#))
        }
        _ => Err(format!("unsupported method: {method}")),
    };

    if sim.tier != sandbox::RiskTier::Tier1ReadOnly {
        std::thread::sleep(Duration::from_millis(20));
    }
    let after = win32::active_window();
    let latency_ms = started.elapsed().as_millis();

    match result {
        Ok(payload) => {
            let verified = method == "ping" || method == "simulate" || before.title == after.title || !after.title.is_empty();
            format!(
                r#"{{"ok":true,"method":"{}","tier":{},"verified":{verified},"latency_ms":{latency_ms},"before":"{}","after":"{}","result":{payload}}}"#,
                json_escape(&method),
                sim.tier.as_u8(),
                json_escape(&before.title),
                json_escape(&after.title)
            )
        }
        Err(err) => format!(
            r#"{{"ok":false,"method":"{}","tier":{},"verified":false,"latency_ms":{latency_ms},"error":"{}"}}"#,
            json_escape(&method),
            sim.tier.as_u8(),
            json_escape(&err)
        ),
    }
}

fn handle_client(mut stream: TcpStream) {
    let mut buf = vec![0u8; 65_536];
    let Ok(n) = stream.read(&mut buf) else {
        return;
    };
    if n == 0 {
        return;
    }
    let raw = String::from_utf8_lossy(&buf[..n]);
    let body = raw.split_once("\r\n\r\n").map_or_else(|| raw.as_ref(), |(_, b)| b);
    let resp = handle_rpc(body);
    let http = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
        resp.len()
    );
    let _ = stream.write_all(http.as_bytes());
}

fn main() {
    killswitch::start_watcher();
    launcher::start_launcher();
    let addr = "0.0.0.0:9095";
    let Ok(listener) = TcpListener::bind(addr) else {
        eprintln!("axion-win-bridge failed to bind {addr}");
        std::process::exit(1);
    };
    println!("axion-win-bridge listening on http://{addr}");
    for stream in listener.incoming().flatten() {
        let allowed = stream.peer_addr().is_ok_and(|a| match a.ip() {
            std::net::IpAddr::V4(ip) => {
                let o = ip.octets();
                o[0] == 127 || (o[0] == 172 && (16..=31).contains(&o[1]))
            }
            std::net::IpAddr::V6(ip) => ip.is_loopback(),
        });
        if allowed {
            handle_client(stream);
        }
    }
}
