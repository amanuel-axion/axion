import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  MousePointerClick,
  Play,
  RotateCcw,
  ScanEye,
  ShieldAlert,
  X,
  XCircle,
} from "lucide-react";

interface SomMark {
  mark: number;
  name: string;
  type: string;
  x: number;
  y: number;
}

interface PlanStep {
  step: number;
  action: string;
  ok: boolean;
  latency_ms: number;
  summary: string;
}

interface PlanResult {
  goal: string;
  max_steps: number;
  completed: number;
  backtracks: number;
  halted: boolean;
  summary: string;
  steps: PlanStep[];
}

interface PendingTier3 {
  label: string;
  payload: Record<string, unknown>;
}

interface WinOperatorPanelProps {
  open: boolean;
  onClose: () => void;
}

function humanizeAction(raw: string): string {
  try {
    const parsed = JSON.parse(raw) as { method?: string; name?: string; name_contains?: string };
    const m = parsed.method ?? "action";
    if (m === "ping") return "Check desktop connection";
    if (m === "active_window") return "Read active window";
    if (m === "som_tree") return "Map clickable controls";
    if (m === "invoke_element") return `Invoke "${parsed.name ?? "control"}"`;
    if (m === "click_element") return `Click "${parsed.name_contains ?? "control"}"`;
    if (m === "kill_reset") return "Reset kill-switch";
    return m.replace(/_/g, " ");
  } catch {
    return raw;
  }
}

export const WinOperatorPanel: React.FC<WinOperatorPanelProps> = ({ open, onClose }) => {
  const [online, setOnline] = useState<boolean | null>(null);
  const [killed, setKilled] = useState(false);
  const [busy, setBusy] = useState(false);
  const [marks, setMarks] = useState<SomMark[]>([]);
  const [plan, setPlan] = useState<PlanResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastLatency, setLastLatency] = useState<number | null>(null);
  const [pendingTier3, setPendingTier3] = useState<PendingTier3 | null>(null);

  const callWin = useCallback(async (body: Record<string, unknown>) => {
    const res = await fetch("/api/win/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    return JSON.parse(text) as {
      ok?: boolean;
      latency_ms?: number;
      tier?: number;
      error?: string;
      result?: unknown;
    };
  }, []);

  const refreshStatus = useCallback(async () => {
    setError(null);
    try {
      const ks = await callWin({ method: "kill_status" });
      if (ks.ok) {
        setOnline(true);
        const r = ks.result as { killed?: boolean } | undefined;
        setKilled(Boolean(r?.killed));
        setLastLatency(typeof ks.latency_ms === "number" ? ks.latency_ms : null);
      } else {
        setOnline(false);
        setError(ks.error ?? "Bridge returned an error");
      }
    } catch {
      setOnline(false);
      setError("Windows desktop bridge is offline.");
    }
  }, [callWin]);

  useEffect(() => {
    if (open) {
      void refreshStatus();
    }
  }, [open, refreshStatus]);

  const scanScreen = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await callWin({ method: "som_tree", limit: 20, depth: 4 });
      if (res.ok) {
        const r = res.result as { marks?: SomMark[] } | undefined;
        setMarks(Array.isArray(r?.marks) ? r.marks : []);
        setLastLatency(typeof res.latency_ms === "number" ? res.latency_ms : null);
      } else {
        setError(res.error ?? "Could not scan active window.");
      }
    } catch {
      setError("Windows desktop bridge is unreachable.");
    } finally {
      setBusy(false);
    }
  };

  const invokeMark = async (m: SomMark) => {
    setBusy(true);
    setError(null);
    try {
      const res = await callWin({ method: "invoke_element", name: m.name });
      if (!res.ok) {
        if (res.tier === 3) {
          setPendingTier3({
            label: `Run protected action on "${m.name}"`,
            payload: { method: "invoke_element", name: m.name },
          });
        } else {
          setError(res.error ?? `Could not invoke "${m.name}".`);
        }
      } else {
        setLastLatency(typeof res.latency_ms === "number" ? res.latency_ms : null);
      }
    } catch {
      setError("Failed to reach Windows desktop bridge.");
    } finally {
      setBusy(false);
    }
  };

  const resetKillSwitch = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await callWin({ method: "kill_reset" });
      if (res.ok) {
        setKilled(false);
      }
    } finally {
      setBusy(false);
    }
  };

  const runInspectPlan = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await fetch("/api/win/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          goal: "Inspect active desktop",
          max_steps: 50,
          actions: [
            { method: "ping" },
            { method: "active_window" },
            { method: "som_tree", limit: 12, depth: 4 },
          ],
        }),
      });
      const data = (await res.json()) as PlanResult;
      setPlan(data);
    } catch {
      setError("Could not run operator plan.");
    } finally {
      setBusy(false);
    }
  };

  const approveTier3 = async () => {
    if (!pendingTier3) return;
    setBusy(true);
    setError(null);
    try {
      const res = await callWin({
        ...pendingTier3.payload,
        approval_token: "approved-by-user",
      });
      if (!res.ok) {
        setError(res.error ?? "Protected action failed.");
      }
    } finally {
      setPendingTier3(null);
      setBusy(false);
    }
  };

  if (!open) return null;

  return (
    <aside className="fixed right-0 top-0 z-40 flex h-full w-full max-w-sm flex-col border-l border-zinc-800 bg-zinc-950/95 text-zinc-100 shadow-2xl backdrop-blur">
      <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-emerald-400" />
          <h2 className="text-sm font-semibold tracking-tight">Sky-Dive Pro Operator</h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-md p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          aria-label="Close operator panel"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        <div className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-900/70 px-3 py-2 text-xs">
          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                online ? (killed ? "bg-amber-400" : "bg-emerald-400") : "bg-rose-500"
              }`}
            />
            <span>
              {online === null
                ? "Checking bridge…"
                : online
                  ? killed
                    ? "Paused (Kill-Switch)"
                    : "Desktop Live"
                  : "Bridge Offline"}
            </span>
          </div>
          <div className="flex items-center gap-2">
            {lastLatency !== null && (
              <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[11px] text-zinc-300">
                {lastLatency}ms
              </span>
            )}
            {killed && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void resetKillSwitch()}
                className="flex items-center gap-1 rounded bg-amber-500/20 px-2 py-0.5 text-amber-300 hover:bg-amber-500/30"
              >
                <RotateCcw className="h-3 w-3" />
                Resume
              </button>
            )}
          </div>
        </div>

        <p className="text-[11px] text-zinc-400">
          Emergency stop: press <kbd className="rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-200">Ctrl+Alt+Backspace</kbd> anywhere on Windows.
        </p>

        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={() => void scanScreen()}
            className="flex items-center justify-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-2 text-xs font-medium hover:bg-zinc-700 disabled:opacity-50"
          >
            <ScanEye className="h-3.5 w-3.5 text-sky-400" />
            Scan Controls
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void runInspectPlan()}
            className="flex items-center justify-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            Run 3-Step Plan
          </button>
        </div>

        {pendingTier3 && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-xs">
            <div className="flex items-center gap-1.5 font-medium text-amber-300">
              <ShieldAlert className="h-4 w-4" />
              Tier-3 Approval Required
            </div>
            <p className="mt-1 text-zinc-200">{pendingTier3.label}</p>
            <div className="mt-2.5 flex gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={() => void approveTier3()}
                className="rounded bg-amber-500 px-2.5 py-1 font-medium text-zinc-950 hover:bg-amber-400"
              >
                Approve Once
              </button>
              <button
                type="button"
                onClick={() => setPendingTier3(null)}
                className="rounded bg-zinc-800 px-2.5 py-1 text-zinc-200 hover:bg-zinc-700"
              >
                Deny
              </button>
            </div>
          </div>
        )}

        {error && (
          <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            {error}
          </div>
        )}

        {plan && (
          <div className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-900/60 p-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-zinc-200">Action Stream</span>
              <span className="text-[11px] text-zinc-400">
                {plan.completed}/{plan.max_steps} max
              </span>
            </div>
            <p className="text-xs text-zinc-300">{plan.summary}</p>
            <ul className="space-y-1.5 pt-1">
              {plan.steps.map((s) => (
                <li
                  key={s.step}
                  className="flex items-center justify-between rounded bg-zinc-950/70 px-2 py-1.5 text-[11px]"
                >
                  <span className="flex items-center gap-1.5 truncate pr-2">
                    {s.ok ? (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                    ) : (
                      <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                    )}
                    <span className="truncate">{humanizeAction(s.action)}</span>
                  </span>
                  <span className="shrink-0 font-mono text-zinc-400">{s.latency_ms}ms</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {marks.length > 0 && (
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-zinc-200">Clickable Controls</span>
              <span className="text-[11px] text-zinc-400">{marks.length} found</span>
            </div>
            <div className="space-y-1.5">
              {marks.map((m) => (
                <div
                  key={m.mark}
                  className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-900/60 px-2.5 py-2 text-xs"
                >
                  <div className="flex min-w-0 items-center gap-2 pr-2">
                    <span className="rounded bg-sky-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-300">
                      #{m.mark}
                    </span>
                    <div className="min-w-0">
                      <div className="truncate font-medium text-zinc-100">
                        {m.name || m.type}
                      </div>
                      <div className="text-[10px] text-zinc-400">{m.type}</div>
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void invokeMark(m)}
                    className="flex shrink-0 items-center gap-1 rounded bg-zinc-800 px-2 py-1 text-[11px] hover:bg-zinc-700"
                  >
                    <MousePointerClick className="h-3 w-3" />
                    Invoke
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
