import { useEffect, useRef, useState } from "react";
import { Monitor, PanelLeftClose, PanelLeftOpen } from "lucide-react";
import { fetchModels, fetchStatus, streamChat, switchModel } from "./api";
import type { ApiMessage } from "./api";
import { Composer, type AttachedFile } from "./components/Composer";
import { MessageItem } from "./components/MessageItem";
import { ModelAvatar } from "./components/ModelAvatar";
import { Sidebar } from "./components/Sidebar";
import { WinOperatorPanel } from "./components/WinOperatorPanel";
import type { ChatMessage, ChatSession, LocalModel, ServerStatus } from "./types";

const STORAGE_KEY = "axion_chat_sessions_v1";
const THEME_KEY = "axion_theme_v1";

const GREETINGS = new Set(["hi", "hello", "hey", "yo", "sup", "hola"]);

function deriveTitle(messages: ChatMessage[]): string {
  const users = messages.filter((m) => m.role === "user");
  const topic = users.find((m) => {
    const clean = m.content.trim().toLowerCase().replace(/[!.,?]+$/g, "");
    return clean.length > 4 && !GREETINGS.has(clean);
  });
  const chosen = (topic ?? users[0])?.content.trim();
  return chosen ? chosen.slice(0, 36) : "New Chat";
}

function createSession(): ChatSession {
  return {
    id: crypto.randomUUID(),
    title: "New Chat",
    updatedAt: Date.now(),
    messages: [],
  };
}

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [createSession()];
    const parsed = JSON.parse(raw) as ChatSession[];
    return parsed.length > 0 ? parsed : [createSession()];
  } catch {
    return [createSession()];
  }
}

function loadTheme(): "dark" | "light" {
  try {
    const raw = localStorage.getItem(THEME_KEY);
    return raw === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

export function App() {
  const [operatorOpen, setOperatorOpen] = useState(false);
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [models, setModels] = useState<LocalModel[]>([]);
  const [switching, setSwitching] = useState<string | null>(null);
  const [sessions, setSessions] = useState<ChatSession[]>(loadSessions);
  const [activeId, setActiveId] = useState<string>(() => loadSessions()[0].id);
  const [input, setInput] = useState("");
  const [generating, setGenerating] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [theme, setTheme] = useState<"dark" | "light">(loadTheme);
  const [temperature, setTemperature] = useState(0.0);
  const [topP, setTopP] = useState(0.9);
  const [maxTokens, setMaxTokens] = useState(4096);
  const [attachments, setAttachments] = useState<AttachedFile[]>([]);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const activeSession = sessions.find((s) => s.id === activeId) ?? sessions[0];
  const activeModel = models.find((m) => m.alias === status?.active_alias);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
  }, [sessions]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeSession?.messages]);

  const refresh = async () => {
    try {
      const [st, md] = await Promise.all([fetchStatus(), fetchModels()]);
      setStatus(st);
      setModels(md.models);
    } catch {
      // server not yet running
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

  const handleNewChat = () => {
    if (activeSession.messages.length === 0) return;
    const existingEmpty = sessions.find((s) => s.messages.length === 0);
    if (existingEmpty) {
      setActiveId(existingEmpty.id);
      return;
    }
    const next = createSession();
    setSessions((prev) => [next, ...prev]);
    setActiveId(next.id);
  };

  const handleDeleteSession = (id: string) => {
    if (id === activeSession.id) abortRef.current?.abort();
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== id);
      if (remaining.length === 0) {
        const fresh = createSession();
        setActiveId(fresh.id);
        return [fresh];
      }
      if (id === activeId) setActiveId(remaining[0].id);
      return remaining;
    });
  };

  const handleTogglePin = (id: string) => {
    setSessions((prev) => prev.map((s) => (s.id === id ? { ...s, pinned: !s.pinned } : s)));
  };

  const handleRenameSession = (id: string, title: string) => {
    setSessions((prev) =>
      prev.map((s) => (s.id === id ? { ...s, title, customTitle: true } : s)),
    );
  };

  const handleSwitchModel = async (alias: string) => {
    if (!alias || switching) return;
    setSwitching(alias);
    try {
      const st = await switchModel(alias);
      setStatus(st);
      const md = await fetchModels();
      setModels(md.models);
    } finally {
      setSwitching(null);
    }
  };

  const updateAssistant = (sessionId: string, msgId: string, patch: Partial<ChatMessage>) => {
    setSessions((prev) =>
      prev.map((s) =>
        s.id !== sessionId
          ? s
          : {
              ...s,
              updatedAt: Date.now(),
              messages: s.messages.map((m) => (m.id === msgId ? { ...m, ...patch } : m)),
            },
      ),
    );
  };

  const runCompletion = async (sessionId: string, history: ChatMessage[]) => {
    const assistantId = crypto.randomUUID();
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      statusNote: "Thinking...",
    };

    setSessions((prev) =>
      prev.map((s) =>
        s.id !== sessionId
          ? s
          : {
              ...s,
              title: s.customTitle ? s.title : deriveTitle(history),
              updatedAt: Date.now(),
              messages: [...history, assistantMsg],
            },
      ),
    );

    const selectRelevantExcerpt = (content: string, query: string, maxChars: number): string => {
      if (content.length <= maxChars) return content;
      const chunks: string[] = [];
      const step = 500;
      for (let i = 0; i < content.length; i += step) {
        chunks.push(content.slice(i, i + 620));
      }
      const STOP = new Set([
        "the", "and", "for", "this", "that", "with", "from", "what", "about",
        "tell", "give", "show", "explain", "summarize", "summary", "overview",
        "read", "file", "pdf", "doc", "document", "page", "pages", "all", "can",
        "you", "please", "help", "first", "main", "key", "points", "into",
      ]);
      const qTerms = query
        .toLowerCase()
        .split(/[^a-z0-9_]+/)
        .filter((t) => t.length >= 3 && !STOP.has(t));
      if (qTerms.length === 0) {
        // Universal whole-document digest: evenly-spaced slices across 0%, 25%, 50%, 75%, end.
        const sliceCount = 5;
        const perSlice = Math.max(120, Math.floor(maxChars / sliceCount));
        const anchors = [0, 0.25, 0.5, 0.75, 1.0];
        return anchors
          .map((frac, idx) => {
            const start =
              idx === sliceCount - 1
                ? Math.max(0, content.length - perSlice)
                : Math.min(Math.max(0, content.length - perSlice), Math.floor(content.length * frac));
            const label = Math.round(frac * 100);
            return `[Section ~${label}%]\n${content.slice(start, start + perSlice)}`;
          })
          .join("\n\n");
      }
      const scored = chunks
        .map((text, idx) => {
          const lower = text.toLowerCase();
          let score = 0;
          for (const t of qTerms) {
            if (lower.includes(t)) score += 1;
          }
          return { idx, score, text };
        })
        .sort((a, b) => b.score - a.score || a.idx - b.idx);
      const picked: { idx: number; text: string }[] = [];
      let total = 0;
      for (const item of scored) {
        if (total + item.text.length > maxChars && picked.length > 0) break;
        picked.push({ idx: item.idx, text: item.text });
        total += item.text.length;
        if (picked.length >= 4) break;
      }
      picked.sort((a, b) => a.idx - b.idx);
      return picked.map((p) => p.text).join("\n[...]\n");
    };

    const MAX_CTX_PER_MSG = 2000;
    const filteredHistory = history.filter(
      (m) => m.content.trim().length > 0 || (m.attachments?.length ?? 0) > 0,
    );
    let lastAttIdx = -1;
    for (let i = filteredHistory.length - 1; i >= 0; i -= 1) {
      if ((filteredHistory[i].attachments?.length ?? 0) > 0) {
        lastAttIdx = i;
        break;
      }
    }
    const apiMessages: ApiMessage[] = filteredHistory.map((m, idx) => {
      if (!m.attachments || m.attachments.length === 0) {
        return { role: m.role, content: m.content };
      }
      if (idx !== lastAttIdx) {
        const names = m.attachments.map((f) => f.name).join(", ");
        const question = m.content.trim() || "Summarized previously attached file(s).";
        return { role: m.role, content: `[Previously attached: ${names}]\n${question}` };
      }
      const perFile = Math.max(500, Math.floor(MAX_CTX_PER_MSG / m.attachments.length));
      const attParts = m.attachments.map((f) => {
        const excerpt = selectRelevantExcerpt(f.content, m.content, perFile);
        const note = excerpt.length < f.content.length ? ` (relevant excerpt of ${f.content.length.toLocaleString()} chars)` : "";
        return `[Attached file: ${f.name}${note}]\n${excerpt}`;
      });
      const question = m.content.trim() || "Summarize the key points of the attached file(s).";
      return { role: m.role, content: `${attParts.join("\n\n")}\n\n${question}` };
    });

    const controller = new AbortController();
    abortRef.current = controller;
    setGenerating(true);

    let acc = "";
    try {
      await streamChat(
        apiMessages,
        { signal: controller.signal, maxTokens, temperature, topP },
        {
          onStatus: (note) => updateAssistant(sessionId, assistantId, { statusNote: note }),
          onToken: (tok) => {
            acc += tok;
            updateAssistant(sessionId, assistantId, { content: acc, statusNote: undefined });
          },
          onStats: (stats) => {
            updateAssistant(sessionId, assistantId, {
              tokens: stats.tokens,
              tokPerSec: stats.tok_per_sec,
            });
          },
          onDone: (stats) => {
            updateAssistant(sessionId, assistantId, {
              tokens: stats.tokens,
              tokPerSec: stats.tok_per_sec,
              statusNote: undefined,
            });
          },
          onError: (msg) => {
            updateAssistant(sessionId, assistantId, {
              content: acc || `Error: ${msg}`,
              statusNote: undefined,
            });
          },
        },
      );
    } catch {
      // stopped by user
    } finally {
      abortRef.current = null;
      setGenerating(false);
    }
  };

  const handleSend = async () => {
    const prompt = input.trim();
    if ((!prompt && attachments.length === 0) || generating) return;
    const filesToSend = attachments.map(({ name, size, content }) => ({ name, size, content }));
    setInput("");
    setAttachments([]);
    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: prompt,
      attachments: filesToSend.length > 0 ? filesToSend : undefined,
    };
    await runCompletion(activeSession.id, [...activeSession.messages, userMsg]);
  };

  const handleEditMessage = async (msgId: string, newContent: string) => {
    if (generating) return;
    const idx = activeSession.messages.findIndex((m) => m.id === msgId);
    if (idx === -1) return;

    const currentMsg = activeSession.messages[idx];
    const currentTail = activeSession.messages.slice(idx + 1);
    const existingVersions = currentMsg.versions
      ? [...currentMsg.versions]
      : [{ content: currentMsg.content, tail: currentTail }];
    const activeVerIdx = currentMsg.versionIndex ?? existingVersions.length - 1;
    existingVersions[activeVerIdx] = { content: currentMsg.content, tail: currentTail };
    existingVersions.push({ content: newContent, tail: [] });

    const edited: ChatMessage = {
      ...currentMsg,
      content: newContent,
      versions: existingVersions,
      versionIndex: existingVersions.length - 1,
    };
    await runCompletion(activeSession.id, [...activeSession.messages.slice(0, idx), edited]);
  };

  const handleSwitchVersion = (msgId: string, targetIndex: number) => {
    if (generating) return;
    const sessionId = activeSession.id;
    setSessions((prev) =>
      prev.map((s) => {
        if (s.id !== sessionId) return s;
        const idx = s.messages.findIndex((m) => m.id === msgId);
        if (idx === -1) return s;

        const msg = s.messages[idx];
        if (!msg.versions || targetIndex < 0 || targetIndex >= msg.versions.length) return s;

        const currentTail = s.messages.slice(idx + 1);
        const currentVerIdx = msg.versionIndex ?? msg.versions.length - 1;
        const updatedVersions = [...msg.versions];
        updatedVersions[currentVerIdx] = { content: msg.content, tail: currentTail };

        const target = updatedVersions[targetIndex];
        const nextMsg: ChatMessage = {
          ...msg,
          content: target.content,
          versions: updatedVersions,
          versionIndex: targetIndex,
        };
        const nextMessages = [...s.messages.slice(0, idx), nextMsg, ...target.tail];
        return {
          ...s,
          title: s.customTitle ? s.title : deriveTitle(nextMessages),
          messages: nextMessages,
        };
      }),
    );
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[var(--bg)] text-[var(--fg)] transition-colors">
      {sidebarOpen && (
      <Sidebar
        status={status}
        models={models}
        switching={switching}
        sessions={sessions}
        activeSessionId={activeSession.id}
        theme={theme}
        onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
        onNewChat={handleNewChat}
        onSelectSession={setActiveId}
        onDeleteSession={handleDeleteSession}
        onTogglePin={handleTogglePin}
        onRenameSession={handleRenameSession}
        onSwitchModel={handleSwitchModel}
      />
      )}

      <main className="flex min-w-0 flex-1 flex-col">
        <button type="button" onClick={() => setSidebarOpen((v) => !v)} title={sidebarOpen ? "Hide sidebar" : "Show sidebar"} className="fixed left-3 top-3 z-30 flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[var(--fg-soft)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]">{sidebarOpen ? <PanelLeftClose className="h-4 w-4" /> : <PanelLeftOpen className="h-4 w-4" />}</button>
        <header className="flex h-12 shrink-0 items-center justify-center border-b border-[var(--border)] px-4">
          <div className="flex items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5">
            <ModelAvatar name={activeModel?.name ?? status?.active_model ?? "Axion"} size="sm" />
            <span className="text-[13.5px] font-medium text-[var(--fg)]">
              {activeModel?.name || status?.active_model || "Axion"}
            </span>
          </div>
        </header>

        <div className="flex-1 overflow-y-auto px-4 py-8">
          <div className="mx-auto max-w-[740px] space-y-7">
            {activeSession.messages.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-32 text-center">
                <img
                  src="/logo.jpg"
                  alt="Axion"
                  className="logo-press mb-4 h-12 w-12 rounded-xl border border-[var(--border)] object-cover"
                  onError={(e) => {
                    (e.currentTarget as HTMLImageElement).style.display = "none";
                  }}
                />
                <h1 className="text-xl font-medium tracking-tight text-[var(--fg)]">
                  What can I help with?
                </h1>
              </div>
            ) : (
              activeSession.messages.map((m) => (
                <MessageItem
                  key={m.id}
                  message={m}
                  disabled={generating}
                  onEdit={handleEditMessage}
                  onSwitchVersion={handleSwitchVersion}
                      onRegenerate={m.role === 'assistant' && m.id === activeSession.messages[activeSession.messages.length - 1]?.id ? () => { const prevUser = [...activeSession.messages].reverse().find((x) => x.role === 'user'); if (prevUser) handleEditMessage(prevUser.id, prevUser.content); } : undefined}
                />
              ))
            )}
            <div ref={bottomRef} />
          </div>
        </div>

        <Composer
          value={input}
          onChange={setInput}
          onSend={handleSend}
          onStop={() => abortRef.current?.abort()}
          generating={generating}
          activeAlias={status?.active_alias ?? ""}
          models={models}
          onSwitchModel={handleSwitchModel}
          temperature={temperature}
          topP={topP}
          maxTokens={maxTokens}
          onTemperatureChange={setTemperature}
          onTopPChange={setTopP}
          onMaxTokensChange={setMaxTokens}
          attachments={attachments}
          onAddAttachments={(files) => setAttachments((prev) => [...prev, ...files])}
          onRemoveAttachment={(id) => setAttachments((prev) => prev.filter((f) => f.id !== id))}
        />
      </main>
      <button
        type="button"
        onClick={() => setOperatorOpen(true)}
        className="fixed right-4 top-3 z-30 flex items-center gap-1.5 rounded-lg border border-zinc-700/70 bg-zinc-900/90 px-2.5 py-1.5 text-xs font-medium text-zinc-100 shadow hover:bg-zinc-800"
        title="Open Sky-Dive Pro Operator"
      >
        <Monitor className="h-3.5 w-3.5 text-emerald-400" />
        Operator
      </button>
      <WinOperatorPanel open={operatorOpen} onClose={() => setOperatorOpen(false)} />
    </div>
  );
}
