import { useEffect, useRef, useState } from "react";
import { Database, PanelLeftClose, PanelLeftOpen } from "lucide-react";
import { fetchModels, fetchStatus, streamChat, switchModel } from "./api";
import type { ApiMessage } from "./api";
import { Composer, type AttachedFile } from "./components/Composer";
import { MessageItem } from "./components/MessageItem";
import { ModelAvatar } from "./components/ModelAvatar";
import { RagModal } from "./components/RagModal";
import { Sidebar } from "./components/Sidebar";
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
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [models, setModels] = useState<LocalModel[]>([]);
  const [switching, setSwitching] = useState<string | null>(null);
  const [sessions, setSessions] = useState<ChatSession[]>(loadSessions);
  const [activeId, setActiveId] = useState<string>(() => loadSessions()[0].id);
  const [input, setInput] = useState("");
  const [generating, setGenerating] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [ragOpen, setRagOpen] = useState(false);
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

    const apiMessages: ApiMessage[] = history
      .filter((m) => m.content.trim().length > 0)
      .map((m) => ({ role: m.role, content: m.content }));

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
    if (!prompt || generating) return;
    setInput("");
    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: "user", content: prompt };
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

      <button
        type="button"
        onClick={() => setRagOpen(true)}
        title="Search & index local files (RAG)"
        className="fixed right-4 top-3 z-20 flex items-center gap-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface)]/90 px-3 py-1.5 text-xs font-medium text-[var(--fg-soft)] shadow-sm backdrop-blur transition hover:border-[#10b981] hover:text-[var(--fg)]"
      >
        <Database className="h-3.5 w-3.5 text-[#10b981]" />
        <span>RAG</span>
      </button>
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
      <RagModal
        open={ragOpen}
        onClose={() => setRagOpen(false)}
        onAttach={(file) => setAttachments((prev) => [...prev, file])}
      />
    </div>
  );
}
