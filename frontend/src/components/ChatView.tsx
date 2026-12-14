import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { sendMessage } from "../api";
import { counsellorById } from "../data/counsellors";
import { useSpeakerContext } from "../hooks/SpeakerContext";
import { useStore } from "../store";
import type { Conversation } from "../types";
import { Avatar } from "./Avatar";
import { Composer } from "./Composer";
import { CounsellorStage } from "./CounsellorStage";
import { MessageBubble } from "./MessageBubble";

export function ChatView({ conversation, header }: { conversation: Conversation; header: React.ReactNode }) {
  const counsellor = counsellorById(conversation.counsellorId);
  const { addUserMessage, applyResponse, voiceOn } = useStore();
  const { speak, speakingId, level, stop } = useSpeakerContext();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const convIdRef = useRef(conversation.id);

  useEffect(() => {
    if (convIdRef.current !== conversation.id) {
      stop();
      setError(null);
      convIdRef.current = conversation.id;
    }
  }, [conversation.id, stop]);

  useEffect(() => {
    endRef.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [conversation.messages.length, pending]);

  const send = async (text: string) => {
    const convId = conversation.id;
    const userMsg = addUserMessage(convId, text);
    setPending(true);
    setError(null);
    try {
      const res = await sendMessage(text, conversation.sessionId, conversation.counsellorId);
      const reply = applyResponse(convId, userMsg.id, res);
      if (voiceOn && useStore.getState().activeId === convId) speak(reply.id, reply.text, counsellor.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong. Please try again.");
    } finally {
      setPending(false);
    }
  };

  const assistantSpeaking = conversation.messages.some((m) => m.id === speakingId && m.role === "assistant");

  return (
    <div className="grid h-full min-h-0 grid-cols-1 xl:grid-cols-[minmax(0,1fr)_360px]">
      <section className="flex min-h-0 flex-col">
        <header className="flex items-center gap-3 border-b border-line bg-white/80 px-4 py-3 backdrop-blur md:px-6">
          {header}
          <Avatar counsellor={counsellor} size={42} speaking={assistantSpeaking} level={level} />
          <div className="min-w-0 flex-1">
            <div className="truncate font-semibold text-ink">{counsellor.name}</div>
            <div className="truncate text-xs text-soft">
              {pending ? `${counsellor.firstName} is thinking…` : assistantSpeaking ? "Speaking…" : counsellor.title}
            </div>
          </div>
        </header>

        <div className="scroll-soft flex-1 overflow-y-auto px-4 py-6 md:px-8" aria-live="polite">
          <div className="mx-auto flex max-w-3xl flex-col gap-5">
            {conversation.messages.map((m) => (
              <MessageBubble key={m.id} message={m} counsellor={counsellor} />
            ))}
            <AnimatePresence>
              {pending && (
                <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="flex items-end gap-3">
                  <Avatar counsellor={counsellor} size={36} />
                  <div className="flex gap-1.5 rounded-3xl rounded-bl-lg border border-line bg-white px-4 py-4" aria-label={`${counsellor.firstName} is typing`}>
                    {[0, 1, 2].map((i) => (
                      <motion.span
                        key={i}
                        className="h-2 w-2 rounded-full"
                        style={{ background: counsellor.tint }}
                        animate={{ opacity: [0.25, 1, 0.25] }}
                        transition={{ duration: 1.2, repeat: Infinity, delay: i * 0.18 }}
                      />
                    ))}
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
            {error && <div className="rounded-2xl bg-rose-50 px-4 py-3 text-sm text-rose-700">{error}</div>}
            <div ref={endRef} />
          </div>
        </div>

        <div className="px-3 pb-4 pt-1 md:px-6">
          <Composer disabled={pending} onSend={send} counsellor={counsellor} />
          <p className="mt-2 text-center text-[11.5px] text-soft">
            MindHeaven AI is a support tool, not a substitute for professional care.
          </p>
        </div>
      </section>

      <div className="hidden min-h-0 xl:block">
        <CounsellorStage conversation={conversation} counsellor={counsellor} thinking={pending} />
      </div>
    </div>
  );
}
