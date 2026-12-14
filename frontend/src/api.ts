import type { ChatResponse, CounsellorId, Health } from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "";
const DEMO = import.meta.env.VITE_DEMO === "1";
const demo = () => import("./demo/engine");

async function errorText(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
  } catch {
    /* not JSON */
  }
  return `Request failed (${res.status})`;
}

export async function sendMessage(
  message: string,
  sessionId: string | null,
  counsellorId: CounsellorId,
): Promise<ChatResponse> {
  if (DEMO) return (await demo()).demoChat(message, sessionId, counsellorId);
  const res = await fetch(`${BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId, counsellor_id: counsellorId }),
  });
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

export async function resetSession(sessionId: string): Promise<void> {
  if (DEMO) return (await demo()).demoReset(sessionId);
  await fetch(`${BASE}/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
}

export async function getHealth(): Promise<Health> {
  if (DEMO) return (await demo()).demoHealth;
  const res = await fetch(`${BASE}/api/health`);
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

export async function synthesizeSpeech(text: string, counsellorId: CounsellorId): Promise<Blob> {
  if (DEMO) throw new Error("Static demo: using the browser voice");
  const res = await fetch(`${BASE}/api/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, counsellor_id: counsellorId }),
  });
  if (!res.ok) throw new Error(await errorText(res));
  return res.blob();
}
