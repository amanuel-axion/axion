export interface MessageAttachment {
  name: string;
  size: number;
  content: string;
  attachments?: MessageAttachment[];
}

export interface ServerStatus {
  cpu_cores: number;
  total_ram_gb: number;
  available_ram_gb: number;
  recommended_tier: string;
  active_alias: string;
  active_model: string;
  template: string;
  layers: number;
  max_seq: number;
  max_concurrency?: number;
  active_requests?: number;
}

export interface LocalModel {
  alias: string;
  name: string;
  quant: string;
  size_gb: number;
  path: string;
  active: boolean;
}

export interface MessageVersion {
  content: string;
  tail: ChatMessage[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  tokens?: number;
  tokPerSec?: number;
  statusNote?: string;
  versions?: MessageVersion[];
  versionIndex?: number;
}

export interface ChatSession {
  id: string;
  title: string;
  customTitle?: boolean;
  pinned?: boolean;
  updatedAt: number;
  messages: ChatMessage[];
}
