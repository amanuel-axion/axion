//! Raw COM vtable bindings for Windows `IUIAutomation` (`ole32.dll`, `oleaut32.dll`).
//!
//! Keeps a persistent `thread_local!` `IUIAutomation` instance to eliminate repeated
//! `CoCreateInstance` overhead. Zero external crates, zero subprocesses.

/// Semantic bounding rectangle of a UI Automation element.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UiRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Snapshot of a semantic Windows UI Automation element.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UiElementInfo {
    pub name: String,
    pub control_type_id: i32,
    pub pid: i32,
    pub rect: UiRect,
}

/// Maps common UI Automation control type IDs to human-readable names.
pub const fn control_type_name(id: i32) -> &'static str {
    match id {
        50000 => "Button",
        50001 => "Calendar",
        50002 => "CheckBox",
        50003 => "ComboBox",
        50004 => "Edit",
        50005 => "Hyperlink",
        50006 => "Image",
        50007 => "ListItem",
        50008 => "List",
        50009 => "Menu",
        50010 => "MenuBar",
        50011 => "MenuItem",
        50012 => "ProgressBar",
        50013 => "RadioButton",
        50014 => "ScrollBar",
        50015 => "Slider",
        50016 => "Spinner",
        50017 => "StatusBar",
        50018 => "Tab",
        50019 => "TabItem",
        50020 => "Text",
        50021 => "ToolBar",
        50022 => "ToolTip",
        50023 => "Tree",
        50024 => "TreeItem",
        50025 => "Custom",
        50026 => "Group",
        50027 => "Thumb",
        50028 => "DataGrid",
        50029 => "DataItem",
        50030 => "Document",
        50031 => "SplitButton",
        50032 => "Window",
        50033 => "Pane",
        _ => "Unknown",
    }
}

#[cfg(windows)]
mod native {
    use super::{is_meaningful_som, SomElement};
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::ptr;

    use super::{UiElementInfo, UiRect};
    use crate::physics::Point;

    const COINIT_MULTITHREADED: u32 = 0x0;
    const CLSCTX_INPROC_SERVER: u32 = 0x1;
    const S_OK: i32 = 0;
    const S_FALSE: i32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const CLSID_CUIAUTOMATION: Guid = Guid {
        data1: 0xff48_dba4,
        data2: 0x60ef,
        data3: 0x4201,
        data4: [0xaa, 0x87, 0x54, 0x10, 0x3e, 0xef, 0x59, 0x4e],
    };

    const IID_IUIAUTOMATION: Guid = Guid {
        data1: 0x30cb_e57d,
        data2: 0xd9d0,
        data3: 0x452a,
        data4: [0xab, 0x13, 0x7a, 0xc5, 0xac, 0x48, 0x25, 0xee],
    };

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, co_init: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(
            rclsid: *const Guid,
            p_unk_outer: *mut c_void,
            dw_cls_context: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> i32;
    }

    #[link(name = "oleaut32")]
    extern "system" {
        fn SysFreeString(bstr: *mut u16);
        fn SysStringLen(bstr: *const u16) -> u32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetForegroundWindow() -> *mut c_void;
    }

    struct ComGuard(*mut c_void);

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is a valid COM interface pointer whose vtable slot 2 is `IUnknown::Release`.
                unsafe {
                    let vtbl = *(self.0 as *const *const *const c_void);
                    let release: extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(*vtbl.add(2));
                    let _ = release(self.0);
                }
            }
        }
    }

    struct UiaSession {
        uia: ComGuard,
        uninit_on_drop: bool,
    }

    impl Drop for UiaSession {
        fn drop(&mut self) {
            if self.uninit_on_drop {
                // SAFETY: Matches a successful `CoInitializeEx` on this thread.
                unsafe {
                    CoUninitialize();
                }
            }
        }
    }

    thread_local! {
        static UIA_SESSION: RefCell<Option<UiaSession>> = const { RefCell::new(None) };
    }

    fn with_uia<T>(f: impl FnOnce(*mut c_void) -> Result<T, String>) -> Result<T, String> {
        UIA_SESSION.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                // SAFETY: `CoInitializeEx` accepts null reserved pointer and returns an HRESULT.
                let hr_init = unsafe { CoInitializeEx(ptr::null_mut(), COINIT_MULTITHREADED) };
                let uninit_on_drop = hr_init == S_OK || hr_init == S_FALSE;

                let mut raw_uia: *mut c_void = ptr::null_mut();
                // SAFETY: `CLSID_CUIAUTOMATION` and `IID_IUIAUTOMATION` are valid static GUIDs.
                let hr_create = unsafe {
                    CoCreateInstance(
                        &CLSID_CUIAUTOMATION,
                        ptr::null_mut(),
                        CLSCTX_INPROC_SERVER,
                        &IID_IUIAUTOMATION,
                        &mut raw_uia,
                    )
                };
                if hr_create < 0 || raw_uia.is_null() {
                    if uninit_on_drop {
                        // SAFETY: Balances the successful `CoInitializeEx` call above.
                        unsafe {
                            CoUninitialize();
                        }
                    }
                    return Err(format!("CoCreateInstance failed: 0x{hr_create:08x}"));
                }
                *slot = Some(UiaSession {
                    uia: ComGuard(raw_uia),
                    uninit_on_drop,
                });
            }
            match slot.as_ref() {
                Some(session) => f(session.uia.0),
                None => Err("UIA session unavailable".to_string()),
            }
        })
    }

    fn read_and_free_bstr(bstr: *mut u16) -> String {
        if bstr.is_null() {
            return String::new();
        }
        // SAFETY: `bstr` is a valid COM BSTR returned by `get_CurrentName`.
        let len = unsafe { SysStringLen(bstr) } as usize;
        // SAFETY: `bstr` points to `len` readable UTF-16 code units.
        let slice = unsafe { std::slice::from_raw_parts(bstr, len) };
        let text = String::from_utf16_lossy(slice);
        // SAFETY: Caller owns `bstr`; free exactly once.
        unsafe {
            SysFreeString(bstr);
        }
        text
    }

    fn read_element_info(elem_ptr: *mut c_void) -> UiElementInfo {
        let mut pid = 0i32;
        let mut control_type_id = 0i32;
        let mut bstr_name: *mut u16 = ptr::null_mut();
        let mut rect = UiRect::default();

        // SAFETY: `IUIAutomationElement` vtable slots 20 (`CurrentProcessId`), 21 (`CurrentControlType`),
        // 23 (`CurrentName`), and 43 (`CurrentBoundingRectangle`) match Windows SDK `UIAutomationClient.h`.
        unsafe {
            let vtbl = *(elem_ptr as *const *const *const c_void);
            let get_pid: extern "system" fn(*mut c_void, *mut i32) -> i32 =
                std::mem::transmute(*vtbl.add(20));
            let get_ctype: extern "system" fn(*mut c_void, *mut i32) -> i32 =
                std::mem::transmute(*vtbl.add(21));
            let get_name: extern "system" fn(*mut c_void, *mut *mut u16) -> i32 =
                std::mem::transmute(*vtbl.add(23));
            let get_rect: extern "system" fn(*mut c_void, *mut UiRect) -> i32 =
                std::mem::transmute(*vtbl.add(43));

            let _ = get_pid(elem_ptr, &mut pid);
            let _ = get_ctype(elem_ptr, &mut control_type_id);
            let _ = get_name(elem_ptr, &mut bstr_name);
            let _ = get_rect(elem_ptr, &mut rect);
        }

        UiElementInfo {
            name: read_and_free_bstr(bstr_name),
            control_type_id,
            pid,
            rect,
        }
    }

    pub fn focused_element() -> Result<UiElementInfo, String> {
        with_uia(|uia| {
            let mut raw_elem: *mut c_void = ptr::null_mut();
            // SAFETY: `IUIAutomation` vtable slot 8 is `GetFocusedElement`.
            let hr = unsafe {
                let vtbl = *(uia as *const *const *const c_void);
                let get_focused: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                    std::mem::transmute(*vtbl.add(8));
                get_focused(uia, &mut raw_elem)
            };
            if hr < 0 || raw_elem.is_null() {
                return Err(format!("GetFocusedElement failed: 0x{hr:08x}"));
            }
            let elem = ComGuard(raw_elem);
            Ok(read_element_info(elem.0))
        })
    }

    pub fn element_at(pt: Point) -> Result<UiElementInfo, String> {
        with_uia(|uia| {
            let mut raw_elem: *mut c_void = ptr::null_mut();
            // SAFETY: `IUIAutomation` vtable slot 7 is `ElementFromPoint(POINT, IUIAutomationElement**)`.
            let hr = unsafe {
                let vtbl = *(uia as *const *const *const c_void);
                let from_pt: extern "system" fn(*mut c_void, Point, *mut *mut c_void) -> i32 =
                    std::mem::transmute(*vtbl.add(7));
                from_pt(uia, pt, &mut raw_elem)
            };
            if hr < 0 || raw_elem.is_null() {
                return Err(format!("ElementFromPoint failed: 0x{hr:08x}"));
            }
            let elem = ComGuard(raw_elem);
            Ok(read_element_info(elem.0))
        })
    }

    pub fn active_window_children(limit: usize) -> Result<Vec<UiElementInfo>, String> {
        with_uia(|uia| {
            // SAFETY: `GetForegroundWindow` takes no pointers.
            let hwnd = unsafe { GetForegroundWindow() };
            if hwnd.is_null() {
                return Ok(Vec::new());
            }
            let mut raw_root: *mut c_void = ptr::null_mut();
            let mut raw_walker: *mut c_void = ptr::null_mut();
            // SAFETY: `IUIAutomation` slot 6 is `ElementFromHandle`, slot 14 is `get_ControlViewWalker`.
            let hr_root = unsafe {
                let vtbl = *(uia as *const *const *const c_void);
                let from_hwnd: extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute(*vtbl.add(6));
                from_hwnd(uia, hwnd, &mut raw_root)
            };
            if hr_root < 0 || raw_root.is_null() {
                return Err(format!("ElementFromHandle failed: 0x{hr_root:08x}"));
            }
            let root = ComGuard(raw_root);

            // SAFETY: `IUIAutomation` slot 14 is `get_ControlViewWalker`.
            let hr_walk = unsafe {
                let vtbl = *(uia as *const *const *const c_void);
                let get_walker: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                    std::mem::transmute(*vtbl.add(14));
                get_walker(uia, &mut raw_walker)
            };
            if hr_walk < 0 || raw_walker.is_null() {
                return Err(format!("get_ControlViewWalker failed: 0x{hr_walk:08x}"));
            }
            let walker = ComGuard(raw_walker);

            let mut raw_child: *mut c_void = ptr::null_mut();
            // SAFETY: `IUIAutomationTreeWalker` slot 4 is `GetFirstChildElement`.
            let hr_first = unsafe {
                let vtbl = *(walker.0 as *const *const *const c_void);
                let first_child: extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute(*vtbl.add(4));
                first_child(walker.0, root.0, &mut raw_child)
            };
            if hr_first < 0 || raw_child.is_null() {
                return Ok(Vec::new());
            }

            let mut out = Vec::new();
            let mut current = ComGuard(raw_child);
            for _ in 0..limit.min(32) {
                out.push(read_element_info(current.0));
                let mut raw_next: *mut c_void = ptr::null_mut();
                // SAFETY: `IUIAutomationTreeWalker` slot 6 is `GetNextSiblingElement`.
                let hr_next = unsafe {
                    let vtbl = *(walker.0 as *const *const *const c_void);
                    let next_sib: extern "system" fn(
                        *mut c_void,
                        *mut c_void,
                        *mut *mut c_void,
                    ) -> i32 = std::mem::transmute(*vtbl.add(6));
                    next_sib(walker.0, current.0, &mut raw_next)
                };
                if hr_next < 0 || raw_next.is_null() {
                    break;
                }
                current = ComGuard(raw_next);
            }
            Ok(out)
        })
    }

    const UIA_INVOKE_PATTERN_ID: i32 = 10000;
    const UIA_VALUE_PATTERN_ID: i32 = 10002;

    #[link(name = "oleaut32")]
    extern "system" {
        fn SysAllocString(psz: *const u16) -> *mut u16;
    }

    fn walk_foreground_dfs(
        uia: *mut c_void,
        max_nodes: usize,
        max_depth: usize,
        mut visit: impl FnMut(*mut c_void, &UiElementInfo) -> bool,
    ) -> Result<(), String> {
        // SAFETY: `GetForegroundWindow` takes no pointers.
        let hwnd = unsafe { GetForegroundWindow() };
        if hwnd.is_null() {
            return Ok(());
        }
        let mut raw_root: *mut c_void = ptr::null_mut();
        // SAFETY: `IUIAutomation` slot 6 is `ElementFromHandle`.
        let hr_root = unsafe {
            let vtbl = *(uia as *const *const *const c_void);
            let from_hwnd: extern "system" fn(
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(*vtbl.add(6));
            from_hwnd(uia, hwnd, &mut raw_root)
        };
        if hr_root < 0 || raw_root.is_null() {
            return Err(format!("ElementFromHandle failed: 0x{hr_root:08x}"));
        }
        let root = ComGuard(raw_root);

        let mut raw_walker: *mut c_void = ptr::null_mut();
        // SAFETY: `IUIAutomation` slot 14 is `get_ControlViewWalker`.
        let hr_walk = unsafe {
            let vtbl = *(uia as *const *const *const c_void);
            let get_walker: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                std::mem::transmute(*vtbl.add(14));
            get_walker(uia, &mut raw_walker)
        };
        if hr_walk < 0 || raw_walker.is_null() {
            return Err(format!("get_ControlViewWalker failed: 0x{hr_walk:08x}"));
        }
        let walker = ComGuard(raw_walker);

        fn recurse(
            walker: *mut c_void,
            parent: *mut c_void,
            depth: usize,
            max_depth: usize,
            visited: &mut usize,
            max_nodes: usize,
            visit: &mut impl FnMut(*mut c_void, &UiElementInfo) -> bool,
        ) -> bool {
            if depth >= max_depth || *visited >= max_nodes {
                return false;
            }
            let mut raw_child: *mut c_void = ptr::null_mut();
            // SAFETY: `IUIAutomationTreeWalker` slot 4 is `GetFirstChildElement`.
            let hr_first = unsafe {
                let vtbl = *(walker as *const *const *const c_void);
                let first_child: extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute(*vtbl.add(4));
                first_child(walker, parent, &mut raw_child)
            };
            if hr_first < 0 || raw_child.is_null() {
                return false;
            }
            let mut current = ComGuard(raw_child);
            loop {
                if *visited >= max_nodes {
                    return true;
                }
                *visited += 1;
                let info = read_element_info(current.0);
                if visit(current.0, &info) {
                    return true;
                }
                if recurse(walker, current.0, depth + 1, max_depth, visited, max_nodes, visit) {
                    return true;
                }
                let mut raw_next: *mut c_void = ptr::null_mut();
                // SAFETY: `IUIAutomationTreeWalker` slot 6 is `GetNextSiblingElement`.
                let hr_next = unsafe {
                    let vtbl = *(walker as *const *const *const c_void);
                    let next_sib: extern "system" fn(
                        *mut c_void,
                        *mut c_void,
                        *mut *mut c_void,
                    ) -> i32 = std::mem::transmute(*vtbl.add(6));
                    next_sib(walker, current.0, &mut raw_next)
                };
                if hr_next < 0 || raw_next.is_null() {
                    break;
                }
                current = ComGuard(raw_next);
            }
            false
        }

        let mut visited = 0usize;
        let _ = recurse(walker.0, root.0, 0, max_depth, &mut visited, max_nodes, &mut visit);
        Ok(())
    }

    pub fn som_tree(max_elements: usize, max_depth: usize) -> Result<Vec<SomElement>, String> {
        let cap = max_elements.clamp(1, 64);
        let depth = max_depth.clamp(1, 6);
        let mut out = Vec::new();
        with_uia(|uia| {
            walk_foreground_dfs(uia, 256, depth, |_ptr, info| {
                if is_meaningful_som(info) {
                    let mark = out.len() + 1;
                    out.push(SomElement {
                        mark,
                        center_x: i32::midpoint(info.rect.left, info.rect.right),
                        center_y: i32::midpoint(info.rect.top, info.rect.bottom),
                        info: info.clone(),
                    });
                    if out.len() >= cap {
                        return true;
                    }
                }
                false
            })
        })?;
        Ok(out)
    }

    pub fn invoke_element(target_name: &str) -> Result<UiElementInfo, String> {
        let needle = target_name.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return Err("empty element name".to_string());
        }
        let mut matched: Option<UiElementInfo> = None;
        let mut pattern_err: Option<String> = None;
        with_uia(|uia| {
            walk_foreground_dfs(uia, 256, 6, |elem_ptr, info| {
                let hay = info.name.to_ascii_lowercase();
                if !hay.contains(&needle) {
                    return false;
                }
                let mut raw_pat: *mut c_void = ptr::null_mut();
                // SAFETY: `IUIAutomationElement` slot 16 is `GetCurrentPattern`.
                let hr_pat = unsafe {
                    let vtbl = *(elem_ptr as *const *const *const c_void);
                    let get_pat: extern "system" fn(
                        *mut c_void,
                        i32,
                        *mut *mut c_void,
                    ) -> i32 = std::mem::transmute(*vtbl.add(16));
                    get_pat(elem_ptr, UIA_INVOKE_PATTERN_ID, &mut raw_pat)
                };
                if hr_pat < 0 || raw_pat.is_null() {
                    pattern_err = Some(format!(
                        "element '{}' does not expose InvokePattern (0x{hr_pat:08x})",
                        info.name
                    ));
                    return false;
                }
                let pat = ComGuard(raw_pat);
                // SAFETY: `IUIAutomationInvokePattern` slot 3 is `Invoke()`.
                let hr_inv = unsafe {
                    let vtbl = *(pat.0 as *const *const *const c_void);
                    let invoke: extern "system" fn(*mut c_void) -> i32 =
                        std::mem::transmute(*vtbl.add(3));
                    invoke(pat.0)
                };
                if hr_inv < 0 {
                    pattern_err = Some(format!("Invoke failed: 0x{hr_inv:08x}"));
                    return false;
                }
                matched = Some(info.clone());
                true
            })
        })?;
        matched.ok_or_else(|| {
            pattern_err.unwrap_or_else(|| format!("no element matching '{target_name}'"))
        })
    }

    pub fn set_element_value(target_name: &str, value: &str) -> Result<UiElementInfo, String> {
        let needle = target_name.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return Err("empty element name".to_string());
        }
        let mut matched: Option<UiElementInfo> = None;
        let mut pattern_err: Option<String> = None;
        with_uia(|uia| {
            walk_foreground_dfs(uia, 256, 6, |elem_ptr, info| {
                let hay = info.name.to_ascii_lowercase();
                if !hay.contains(&needle) {
                    return false;
                }
                let mut raw_pat: *mut c_void = ptr::null_mut();
                // SAFETY: `IUIAutomationElement` slot 16 is `GetCurrentPattern`.
                let hr_pat = unsafe {
                    let vtbl = *(elem_ptr as *const *const *const c_void);
                    let get_pat: extern "system" fn(
                        *mut c_void,
                        i32,
                        *mut *mut c_void,
                    ) -> i32 = std::mem::transmute(*vtbl.add(16));
                    get_pat(elem_ptr, UIA_VALUE_PATTERN_ID, &mut raw_pat)
                };
                if hr_pat < 0 || raw_pat.is_null() {
                    pattern_err = Some(format!(
                        "element '{}' does not expose ValuePattern (0x{hr_pat:08x})",
                        info.name
                    ));
                    return false;
                }
                let pat = ComGuard(raw_pat);
                let wide: Vec<u16> = value.encode_utf16().chain(std::iter::once(0)).collect();
                // SAFETY: `wide` is NUL-terminated UTF-16 valid for the call duration; freed immediately after.
                let bstr = unsafe { SysAllocString(wide.as_ptr()) };
                if bstr.is_null() {
                    pattern_err = Some("SysAllocString failed".to_string());
                    return false;
                }
                // SAFETY: `IUIAutomationValuePattern` slot 3 is `SetValue(BSTR)`.
                let hr_set = unsafe {
                    let vtbl = *(pat.0 as *const *const *const c_void);
                    let set_val: extern "system" fn(*mut c_void, *mut u16) -> i32 =
                        std::mem::transmute(*vtbl.add(3));
                    set_val(pat.0, bstr)
                };
                // SAFETY: `bstr` was allocated by `SysAllocString`.
                unsafe { SysFreeString(bstr) };
                if hr_set < 0 {
                    pattern_err = Some(format!("SetValue failed: 0x{hr_set:08x}"));
                    return false;
                }
                matched = Some(info.clone());
                true
            })
        })?;
        matched.ok_or_else(|| {
            pattern_err.unwrap_or_else(|| format!("no element matching '{target_name}'"))
        })
    }
}


#[derive(Clone, Debug)]
pub struct SomElement {
    pub mark: usize,
    pub info: UiElementInfo,
    pub center_x: i32,
    pub center_y: i32,
}

#[must_use]
pub const fn is_interactive_control_type(id: i32) -> bool {
    matches!(
        id,
        50000 // Button
            | 50002 // CheckBox
            | 50003 // ComboBox
            | 50004 // Edit
            | 50005 // Hyperlink
            | 50007 // ListItem
            | 50011 // MenuItem
            | 50013 // RadioButton
            | 50015 // Slider
            | 50019 // TabItem
            | 50024 // TreeItem
            | 50030 // Document
            | 50031 // SplitButton
    )
}

#[must_use]
pub fn is_meaningful_som(info: &UiElementInfo) -> bool {
    let valid_rect = info.rect.right > info.rect.left && info.rect.bottom > info.rect.top;
    if !valid_rect {
        return false;
    }
    is_interactive_control_type(info.control_type_id) || !info.name.trim().is_empty()
}

#[cfg(windows)]
pub use native::{active_window_children, element_at, focused_element, invoke_element, set_element_value, som_tree};

#[cfg(not(windows))]
pub fn focused_element() -> Result<UiElementInfo, String> {
    Err("UIAutomation requires Windows (x86_64-pc-windows-gnu/msvc)".to_string())
}

#[cfg(not(windows))]
pub fn element_at(_pt: crate::physics::Point) -> Result<UiElementInfo, String> {
    Err("UIAutomation requires Windows (x86_64-pc-windows-gnu/msvc)".to_string())
}

#[cfg(not(windows))]
pub fn active_window_children(_limit: usize) -> Result<Vec<UiElementInfo>, String> {
    Err("UIAutomation requires Windows (x86_64-pc-windows-gnu/msvc)".to_string())
}


#[cfg(not(windows))]
pub fn som_tree(_max_elements: usize, _max_depth: usize) -> Result<Vec<SomElement>, String> {
    Err("UIAutomation requires Windows (x86_64-pc-windows-gnu/msvc)".to_string())
}

#[cfg(not(windows))]
pub fn invoke_element(_target_name: &str) -> Result<UiElementInfo, String> {
    Err("UIAutomation requires Windows (x86_64-pc-windows-gnu/msvc)".to_string())
}

#[cfg(not(windows))]
pub fn set_element_value(_target_name: &str, _value: &str) -> Result<UiElementInfo, String> {
    Err("UIAutomation requires Windows (x86_64-pc-windows-gnu/msvc)".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_uia_control_type_ids() {
        assert_eq!(control_type_name(50000), "Button");
        assert_eq!(control_type_name(50004), "Edit");
        assert_eq!(control_type_name(50030), "Document");
        assert_eq!(control_type_name(99999), "Unknown");
    }

    #[test]
    fn filters_som_meaningful_elements() {
        let empty_pane = UiElementInfo {
            name: String::new(),
            control_type_id: 50033,
            pid: 1,
            rect: UiRect { left: 0, top: 0, right: 100, bottom: 100 },
        };
        assert!(!is_meaningful_som(&empty_pane));

        let button = UiElementInfo {
            name: "Submit".to_string(),
            control_type_id: 50000,
            pid: 1,
            rect: UiRect { left: 10, top: 10, right: 80, bottom: 40 },
        };
        assert!(is_meaningful_som(&button));
    }
}
