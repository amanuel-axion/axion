import { useEffect, useState } from "react";
import { Check, MessageSquare, Moon, Pencil, Pin, SquarePen, Sun, Trash2 } from "lucide-react";
import type { ChatSession, LocalModel, ServerStatus } from "../types";
import { Plus } from "lucide-react";
import { formatModelName, ModelAvatar } from "./ModelAvatar";
import { ModelManagerModal } from "./ModelManagerModal";

interface SidebarProps {
  status: ServerStatus | null;
  models: LocalModel[];
  switching: string | null;
  sessions: ChatSession[];
  activeSessionId: string;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  onNewChat: () => void;
  onSelectSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
  onTogglePin: (id: string) => void;
  onRenameSession: (id: string, title: string) => void;
  onSwitchModel: (alias: string) => void;
}

export function Sidebar({
  status,
  models,
  switching,
  sessions,
  activeSessionId,
  theme,
  onToggleTheme,
  onNewChat,
  onSelectSession,
  onDeleteSession,
  onTogglePin,
  onRenameSession,
  onSwitchModel,
}: SidebarProps) {
  const [liveStatus, setLiveStatus] = useState<ServerStatus | null>(status);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [confirmDelete, setConfirmDelete] = useState<ChatSession | null>(null);

  const [dlOpen, setDlOpen] = useState(false);
  useEffect(() => {
    if (status) setLiveStatus(status);
  }, [status]);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await fetch("/api/status", { cache: "no-store" });
        if (!res.ok) return;
        const data = (await res.json()) as ServerStatus;
        if (!cancelled) setLiveStatus(data);
      } catch {
        // keep last valid reading
      }
    };
    const timer = window.setInterval(poll, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!confirmDelete) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setConfirmDelete(null);
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [confirmDelete]);

  const current = liveStatus ?? status;
  const totalRam = current?.total_ram_gb ?? 0;
  const availRam = current?.available_ram_gb ?? 0;
  const usedRam = Math.max(0, totalRam - availRam);
  const ramPct = totalRam > 0 ? Math.min(100, Math.round((usedRam / totalRam) * 100)) : 0;
  const barClass =
    ramPct >= 90 ? "bg-[#ef4444]" : ramPct >= 75 ? "bg-[#f59e0b]" : "ram-fill";

  const pinnedSessions = sessions.filter((s) => s.pinned);
  const recentSessions = sessions.filter((s) => !s.pinned);

  const commitRename = (id: string) => {
    const trimmed = renameDraft.trim();
    if (trimmed) onRenameSession(id, trimmed);
    setRenamingId(null);
  };

  const renderSessionRow = (s: ChatSession) => {
    const isRenaming = renamingId === s.id;
    return (
      <div
        key={s.id}
        onClick={() => {
          if (!isRenaming) onSelectSession(s.id);
        }}
        onDoubleClick={() => {
          setRenamingId(s.id);
          setRenameDraft(s.title);
        }}
        className={`group flex cursor-pointer items-center justify-between gap-1.5 rounded-lg px-2.5 py-2 text-left text-[13px] transition ${
          s.id === activeSessionId
            ? "bg-[var(--surface-hover)] font-medium text-[var(--fg)]"
            : "text-[var(--fg-soft)] hover:bg-[var(--surface)] hover:text-[var(--fg)]"
        }`}
      >
        <div className="flex min-w-0 flex-1 items-center gap-2.5">
          {s.pinned ? (
            <Pin className="h-3.5 w-3.5 shrink-0 fill-[var(--accent)]/30 text-[var(--accent)]" />
          ) : (
            <MessageSquare className="h-3.5 w-3.5 shrink-0 text-[var(--muted)]" />
          )}
          {isRenaming ? (
            <input
              autoFocus
              value={renameDraft}
              onClick={(e) => e.stopPropagation()}
              onChange={(e) => setRenameDraft(e.target.value)}
              onBlur={() => commitRename(s.id)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  commitRename(s.id);
                } else if (e.key === "Escape") {
                  setRenamingId(null);
                }
              }}
              className="w-full min-w-0 rounded border border-[var(--border-strong)] bg-[var(--bg)] px-1.5 py-0.5 text-xs text-[var(--fg)] outline-none"
            />
          ) : (
            <span className="truncate">{s.title}</span>
          )}
        </div>

        {!isRenaming && (
          <div className="flex shrink-0 items-center gap-0.5 opacity-0 transition group-hover:opacity-100">
            <button
              type="button"
              title={s.pinned ? "Unpin" : "Pin"}
              onClick={(e) => {
                e.stopPropagation();
                onTogglePin(s.id);
              }}
              className={`rounded p-1 transition hover:bg-[var(--bg)] ${
                s.pinned ? "text-[var(--accent)]" : "text-[var(--muted)] hover:text-[var(--fg)]"
              }`}
            >
              <Pin className="h-3 w-3" />
            </button>
            <button
              type="button"
              title="Rename"
              onClick={(e) => {
                e.stopPropagation();
                setRenamingId(s.id);
                setRenameDraft(s.title);
              }}
              className="rounded p-1 text-[var(--muted)] transition hover:bg-[var(--bg)] hover:text-[var(--fg)]"
            >
              <Pencil className="h-3 w-3" />
            </button>
            <button
              type="button"
              title="Delete"
              onClick={(e) => {
                e.stopPropagation();
                setConfirmDelete(s);
              }}
              className="rounded p-1 text-[var(--muted)] transition hover:bg-[var(--bg)] hover:text-[#ef4444]"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      <aside className="flex h-full w-[268px] shrink-0 flex-col border-r border-[var(--border)] bg-[var(--sidebar)] px-3 py-3.5 transition-colors">
        <div className="mb-5 flex items-center justify-between px-1">
          <div className="flex items-center gap-2.5">
            <img
              src="/logo.jpg"
              alt="Axion"
              className="logo-press h-7 w-7 rounded-md border border-[var(--border)] object-cover"
              onError={(e) => {
                (e.currentTarget as HTMLImageElement).style.display = "none";
              }}
            />
            <span className="text-[15px] font-semibold tracking-[0.04em] text-[var(--fg)]">
              AXION
            </span>
          </div>

          <div className="flex items-center gap-0.5">
            <button
              type="button"
              onClick={onToggleTheme}
              title={theme === "dark" ? "Light mode" : "Dark mode"}
              className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--muted)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
            <button
              type="button"
              onClick={onNewChat}
              title="New chat"
              className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--muted)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
            >
              <SquarePen className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="mb-2 px-1.5 text-[10.5px] font-semibold uppercase tracking-[0.08em] text-[var(--muted)]">
          Models
        </div>
        <div className="mb-5 space-y-1.5">
          {models.map((m) => (
            <button
              key={m.alias}
              disabled={switching !== null}
              onClick={() => onSwitchModel(m.alias)}
              style={
                m.active
                  ? { borderColor: "var(--active-border)" }
                  : undefined
              }
              className={`flex w-full items-center justify-between gap-2.5 rounded-xl border px-2.5 py-2.5 text-left transition ${
                m.active
                  ? "bg-[var(--surface-hover)] text-[var(--fg)]"
                  : "border-[var(--border)] bg-[var(--surface)]/50 text-[var(--fg-soft)] hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
              }`}
            >
              <div className="flex min-w-0 items-center gap-2.5">
                <ModelAvatar name={formatModelName(m.name, m.alias)} size="md" />
                <div className="min-w-0">
                  <div className="truncate text-[13px] font-medium leading-tight">{formatModelName(m.name, m.alias)}</div>
                  <div className="mt-0.5 truncate font-mono text-[10.5px] leading-tight text-[var(--muted)]">
                    {switching === m.alias
                      ? "Loading..."
                      : `${m.quant} · ${m.size_gb.toFixed(1)} GB`}
                  </div>
                </div>
              </div>
              {m.active && <Check className="h-4 w-4 shrink-0 text-[var(--fg)]" />}
            </button>
          ))}
        </div>

        <div className="flex-1 overflow-y-auto pr-0.5">
          {pinnedSessions.length > 0 && (
            <div className="mb-4">
              <div className="mb-1.5 px-1.5 text-[10.5px] font-semibold uppercase tracking-[0.08em] text-[var(--muted)]">
                Pinned
              </div>
              <div className="space-y-0.5">{pinnedSessions.map(renderSessionRow)}</div>
            </div>
          )}

          <div className="mb-1.5 px-1.5 text-[10.5px] font-semibold uppercase tracking-[0.08em] text-[var(--muted)]">
            Chats
          </div>
          <div className="space-y-0.5">{recentSessions.map(renderSessionRow)}</div>
        </div>

        {current && (
          <div className="mt-3 rounded-xl border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1.5">
            <div className="flex items-center justify-between text-[12px]">
              <span className="font-medium text-[var(--fg)]">Memory</span>
              <span className="font-mono text-[11.5px] tabular-nums text-[var(--muted)]">
                {usedRam.toFixed(1)} / {totalRam.toFixed(1)} GB
              </span>
            </div>
            <div
              className="mt-2 h-[5px] w-full overflow-hidden rounded-full"
              style={{ background: "var(--track)" }}
            >
              <div
                className={`h-full rounded-full transition-all duration-500 ${barClass}`}
                style={{ width: `${ramPct}%` }}
              />
            </div>
          </div>
        )}
        <ModelManagerModal
        open={dlOpen}
        onClose={() => setDlOpen(false)}
        existingAliases={models.map((m) => m.alias)}
        onDownloaded={() => window.location.reload()}
      />
    </aside>

      {confirmDelete && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-[2px]"
          onClick={() => setConfirmDelete(null)}
        >
          <div
            className="w-full max-w-sm rounded-2xl border border-[var(--border-strong)] bg-[var(--popover)] p-5"
            style={{ boxShadow: "var(--shadow)" }}
            onClick={(e) => e.stopPropagation()}
          >
            <h2 className="text-[15px] font-semibold text-[var(--fg)]">Delete chat?</h2>
            <p className="mt-1.5 text-[13px] text-[var(--muted)]">
              This removes{" "}
              <span className="font-medium text-[var(--fg)]">&ldquo;{confirmDelete.title}&rdquo;</span>{" "}
              from this device.
            </p>
            <div className="mt-5 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setConfirmDelete(null)}
                className="rounded-lg border border-[var(--border)] px-3.5 py-1.5 text-xs font-medium text-[var(--fg-soft)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => {
                  const id = confirmDelete.id;
                  setConfirmDelete(null);
                  onDeleteSession(id);
                }}
                className="rounded-lg bg-[#dc2626] px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-[#ef4444]"
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
