export function formatModelName(raw: string, alias?: string): string {
  const lower = (raw + " " + (alias ?? "")).toLowerCase();
  if (/^[0-9a-f]{20,}$/i.test(raw.trim()) || lower.includes("bitnet")) {
    return "BitNet b1.58 2B4T";
  }
  if (lower.includes("mamba2") || lower.includes("mamba-2")) {
    return "Mamba-2 130M";
  }
  if (raw.toLowerCase() === "qwen2.5-3b-instruct") {
    return "Qwen 2.5 3B Instruct";
  }
  return raw;
}

import { useState } from "react";

interface ModelAvatarProps {
  name: string;
  size?: "sm" | "md";
}

function resolveLogoPath(name: string): string | null {
  const lower = name.toLowerCase();
  if (lower.includes("qwen")) return "/models/qwen.svg";
  if (lower.includes("llama") || lower.includes("meta")) return "/models/meta.svg";
  if (lower.includes("smol") || lower.includes("hugging")) return "/models/huggingface.svg";
  if (lower.includes("deepseek")) return "/models/deepseek.svg";
  if (lower.includes("mistral") || lower.includes("mixtral")) return "/models/mistral.svg";
  if (lower.includes("gemma")) return "/models/gemma.svg";
  return null;
}

export function ModelAvatar({ name, size = "md" }: ModelAvatarProps) {
  const [failed, setFailed] = useState(false);
  const src = resolveLogoPath(name);
  const box = size === "sm" ? "h-5 w-5 rounded-md p-[3px]" : "h-7 w-7 rounded-lg p-[5px]";
  const letter = (name.trim()[0] || "A").toUpperCase();

  if (!src || failed) {
    return (
      <div
        className={`flex shrink-0 items-center justify-center border border-[var(--border-strong)] bg-[var(--surface)] font-mono text-[10px] font-semibold text-[var(--fg-soft)] ${
          size === "sm" ? "h-5 w-5 rounded-md" : "h-7 w-7 rounded-lg"
        }`}
      >
        {letter}
      </div>
    );
  }

  return (
    <div
      className={`flex shrink-0 items-center justify-center border border-[var(--border)] bg-[var(--surface)] ${box}`}
    >
      <img
        src={src}
        alt={name}
        className="h-full w-full object-contain"
        onError={() => setFailed(true)}
      />
    </div>
  );
}
