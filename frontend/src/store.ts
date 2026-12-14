import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { counsellorById } from "./data/counsellors";
import type { ChatResponse, Conversation, CounsellorId, Message } from "./types";

const uid = () => (crypto?.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`);

interface State {
  conversations: Conversation[];
  activeId: string | null;
  voiceOn: boolean;
  startConversation: (counsellorId: CounsellorId) => Conversation;
  openPicker: () => void;
  select: (id: string) => void;
  remove: (id: string) => void;
  addUserMessage: (conversationId: string, text: string) => Message;
  applyResponse: (conversationId: string, userMessageId: string, res: ChatResponse) => Message;
  setVoiceOn: (on: boolean) => void;
}

const safeStorage = createJSONStorage(() => {
  try {
    localStorage.setItem("__mh", "1");
    localStorage.removeItem("__mh");
    return localStorage;
  } catch {
    const mem = new Map<string, string>();
    return { getItem: (k) => mem.get(k) ?? null, setItem: (k, v) => void mem.set(k, v), removeItem: (k) => void mem.delete(k) };
  }
});

export const useStore = create<State>()(
  persist(
    (set, get) => ({
      conversations: [],
      activeId: null,
      voiceOn: true,

      startConversation: (counsellorId) => {
        const c = counsellorById(counsellorId);
        const now = Date.now();
        const conv: Conversation = {
          id: uid(),
          counsellorId,
          title: `New chat with ${c.firstName}`,
          createdAt: now,
          updatedAt: now,
          sessionId: null,
          messages: [{ id: uid(), role: "assistant", text: c.greeting, createdAt: now }],
          insight: null,
        };
        set((s) => ({ conversations: [conv, ...s.conversations], activeId: conv.id }));
        return conv;
      },

      openPicker: () => set({ activeId: null }),
      select: (id) => set({ activeId: id }),
      remove: (id) =>
        set((s) => ({
          conversations: s.conversations.filter((c) => c.id !== id),
          activeId: s.activeId === id ? null : s.activeId,
        })),

      addUserMessage: (conversationId, text) => {
        const msg: Message = { id: uid(), role: "user", text, createdAt: Date.now() };
        set((s) => ({
          conversations: s.conversations.map((c) =>
            c.id !== conversationId
              ? c
              : {
                  ...c,
                  title: c.messages.some((m) => m.role === "user") ? c.title : text.length > 48 ? `${text.slice(0, 46)}…` : text,
                  updatedAt: Date.now(),
                  messages: [...c.messages, msg],
                },
          ),
        }));
        return msg;
      },

      applyResponse: (conversationId, userMessageId, res) => {
        const reply: Message = {
          id: uid(),
          role: "assistant",
          text: res.reply,
          createdAt: Date.now(),
          crisis: res.crisis,
          resources: res.resources,
        };
        set((s) => ({
          conversations: s.conversations.map((c) =>
            c.id !== conversationId
              ? c
              : {
                  ...c,
                  sessionId: res.session_id,
                  insight: res,
                  updatedAt: Date.now(),
                  messages: [
                    ...c.messages.map((m) => (m.id === userMessageId ? { ...m, emotion: res.emotion } : m)),
                    reply,
                  ],
                },
          ),
        }));
        return reply;
      },

      setVoiceOn: (voiceOn) => set({ voiceOn }),
    }),
    { name: "mindheaven-conversations", storage: safeStorage, version: 1 },
  ),
);

export const useActiveConversation = () =>
  useStore((s) => s.conversations.find((c) => c.id === s.activeId) ?? null);
