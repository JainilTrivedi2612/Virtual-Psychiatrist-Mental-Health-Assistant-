import { motion } from "framer-motion";
import { Square, Volume2 } from "lucide-react";
import type { Counsellor } from "../data/counsellors";
import { useSpeakerContext } from "../hooks/SpeakerContext";
import type { Message } from "../types";
import { Avatar } from "./Avatar";
import { CrisisCard } from "./CrisisCard";

export function MessageBubble({ message, counsellor }: { message: Message; counsellor: Counsellor }) {
  const { speak, stop, speakingId, loading, level } = useSpeakerContext();
  const isUser = message.role === "user";
  const speaking = speakingId === message.id;

  if (isUser) {
    return (
      <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="flex justify-end">
        <div className="max-w-[80%] rounded-3xl rounded-br-lg bg-ink px-4 py-3 text-[15px] leading-relaxed text-white">
          <p className="whitespace-pre-wrap">{message.text}</p>
          {message.emotion && (
            <span
              className="mt-1.5 inline-block rounded-full bg-white/15 px-2 py-0.5 text-[11px]"
              title="Emotion detected in this message"
            >
              {message.emotion.emotion} · {Math.round(message.emotion.confidence * 100)}%
            </span>
          )}
        </div>
      </motion.div>
    );
  }

  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="flex items-end gap-3">
      <Avatar counsellor={counsellor} size={36} speaking={speaking} level={level} />
      <div className="max-w-[80%]">
        <div
          className="rounded-3xl rounded-bl-lg border px-4 py-3 text-[15px] leading-relaxed text-ink"
          style={{ background: speaking ? counsellor.wash : "#ffffff", borderColor: speaking ? counsellor.tint + "55" : "#e9ebf2" }}
        >
          <p className="whitespace-pre-wrap">{message.text}</p>
          {message.crisis && message.resources && <CrisisCard resources={message.resources} />}
        </div>
        <button
          onClick={() => (speaking ? stop() : speak(message.id, message.text, counsellor.id))}
          className="mt-1 flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs font-medium text-soft transition hover:bg-mist hover:text-ink"
          aria-label={speaking ? "Stop speaking" : `Hear ${counsellor.firstName} say this`}
        >
          {speaking ? <Square size={12} /> : <Volume2 size={13} />}
          {loading === message.id ? "Preparing voice…" : speaking ? `${counsellor.firstName} is speaking` : "Listen"}
        </button>
      </div>
    </motion.div>
  );
}
