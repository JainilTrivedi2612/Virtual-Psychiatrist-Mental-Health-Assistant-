import { AnimatePresence, motion } from "framer-motion";
import { RotateCcw } from "lucide-react";
import type { Counsellor } from "../data/counsellors";
import { useSpeakerContext } from "../hooks/SpeakerContext";
import { useStore } from "../store";
import type { Conversation } from "../types";
import { Avatar } from "./Avatar";
import { EmotionJourney } from "./EmotionJourney";

export function VoiceToggle({ counsellor }: { counsellor: Counsellor }) {
  const { voiceOn, setVoiceOn } = useStore();
  const { stop } = useSpeakerContext();
  return (
    <label className="flex cursor-pointer items-center gap-2.5 text-sm text-soft">
      <span>Voice replies</span>
      <button
        role="switch"
        aria-checked={voiceOn}
        onClick={() => {
          if (voiceOn) stop();
          setVoiceOn(!voiceOn);
        }}
        className="relative h-6 w-11 rounded-full transition"
        style={{ background: voiceOn ? counsellor.tint : "#dfe2ea" }}
      >
        <span className="absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-all" style={{ left: voiceOn ? 22 : 2 }} />
      </button>
    </label>
  );
}

export function CounsellorStage({ conversation, counsellor, thinking }: { conversation: Conversation; counsellor: Counsellor; thinking: boolean }) {
  const { speakingId, level, speak, loading } = useSpeakerContext();
  const assistantIds = new Set(conversation.messages.filter((m) => m.role === "assistant").map((m) => m.id));
  const speaking = speakingId !== null && assistantIds.has(speakingId);
  const last = [...conversation.messages].reverse().find((m) => m.role === "assistant");
  const status = thinking ? "Thinking…" : loading && assistantIds.has(loading) ? "Getting ready to speak…" : speaking ? "Speaking…" : "Listening";

  return (
    <aside className="scroll-soft flex h-full flex-col gap-5 overflow-y-auto border-l border-line bg-white p-6" aria-label="Counsellor">
      <div className="flex flex-col items-center rounded-3xl px-4 pb-5 pt-7 text-center" style={{ background: counsellor.wash }}>
        <Avatar counsellor={counsellor} size={168} speaking={speaking} level={level} rings />
        <h2 className="mt-4 font-display text-xl font-semibold text-ink">{counsellor.name}</h2>
        <p className="text-sm font-semibold" style={{ color: counsellor.tint }}>
          {counsellor.title}
        </p>
        <div className="mt-3 flex h-6 items-center gap-2 text-sm text-soft" aria-live="polite">
          <AnimatePresence mode="wait">
            <motion.span key={status} initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }}>
              {status}
            </motion.span>
          </AnimatePresence>
          {speaking && (
            <span className="flex h-4 items-end gap-0.5" aria-hidden>
              {[0.6, 1, 0.75, 0.9].map((m, i) => (
                <span key={i} className="w-1 rounded-full" style={{ height: `${20 + level * 80 * m}%`, background: counsellor.tint }} />
              ))}
            </span>
          )}
        </div>
        <div className="mt-4 flex w-full items-center justify-between gap-3">
          <VoiceToggle counsellor={counsellor} />
          {last && (
            <button
              onClick={() => speak(last.id, last.text, counsellor.id)}
              className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm font-medium text-ink transition hover:bg-white"
            >
              <RotateCcw size={14} /> Replay
            </button>
          )}
        </div>
      </div>

      <section>
        <h3 className="mb-3 text-sm font-semibold text-ink">Your emotional journey</h3>
        <EmotionJourney insight={conversation.insight} counsellor={counsellor} />
      </section>

      <section className="rounded-2xl border border-line p-4 text-[13px] leading-relaxed text-soft">
        <div className="mb-1 font-semibold text-ink">{counsellor.approach}</div>
        {counsellor.style}
      </section>
    </aside>
  );
}
