import { motion } from "framer-motion";
import { ArrowRight, Volume2, Square } from "lucide-react";
import { COUNSELLORS, type Counsellor } from "../data/counsellors";
import { useSpeakerContext } from "../hooks/SpeakerContext";
import { useStore } from "../store";
import { Avatar } from "./Avatar";

function Card({ c, index }: { c: Counsellor; index: number }) {
  const { speak, stop, speakingId, loading, level } = useSpeakerContext();
  const { startConversation, voiceOn } = useStore();
  const previewId = `preview-${c.id}`;
  const speaking = speakingId === previewId;

  const start = () => {
    stop();
    const conv = startConversation(c.id);
    if (voiceOn) speak(conv.messages[0].id, c.greeting, c.id);
  };

  return (
    <motion.article
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.07 }}
      className="group flex flex-col rounded-3xl border border-line bg-white p-5 shadow-[0_1px_2px_rgba(39,48,74,0.04)] transition hover:-translate-y-0.5 hover:shadow-[0_14px_40px_-18px_rgba(39,48,74,0.25)]"
    >
      <div className="flex items-start gap-4">
        <Avatar counsellor={c} size={84} speaking={speaking} level={level} rings />
        <div className="min-w-0 pt-1">
          <h3 className="font-display text-xl font-semibold text-ink">{c.name}</h3>
          <p className="text-sm font-semibold" style={{ color: c.tint }}>
            {c.title}
          </p>
          <p className="mt-1 text-sm text-soft">{c.specialty}</p>
        </div>
      </div>
      <div className="mt-4 rounded-2xl px-4 py-3 text-[14px] leading-relaxed text-ink" style={{ background: c.wash }}>
        <span className="font-semibold">{c.approach}.</span> {c.style}
      </div>
      <ul className="mt-3 flex flex-wrap gap-1.5" aria-label="Good for">
        {c.bestFor.map((b) => (
          <li key={b} className="rounded-full border border-line px-2.5 py-1 text-xs text-soft">
            {b}
          </li>
        ))}
      </ul>
      <div className="mt-5 flex gap-2 pt-1">
        <button
          onClick={() => (speaking ? stop() : speak(previewId, c.greeting, c.id))}
          className="flex h-11 items-center gap-2 rounded-xl border border-line px-4 text-sm font-semibold text-ink transition hover:bg-mist"
          aria-label={speaking ? `Stop ${c.firstName}'s voice` : `Hear ${c.firstName}'s voice`}
        >
          {speaking ? <Square size={14} /> : <Volume2 size={16} />}
          {loading === previewId ? "Loading…" : speaking ? "Stop" : `Hear ${c.firstName}`}
        </button>
        <button
          onClick={start}
          className="flex h-11 flex-1 items-center justify-center gap-2 rounded-xl text-sm font-semibold text-white shadow-sm transition hover:brightness-105"
          style={{ background: c.tint }}
        >
          Talk to {c.firstName} <ArrowRight size={16} />
        </button>
      </div>
    </motion.article>
  );
}

export function CounsellorPicker() {
  return (
    <div className="scroll-soft h-full overflow-y-auto">
      <div className="relative mx-auto max-w-5xl px-5 pb-12 pt-10 md:px-10">
        <div aria-hidden className="pointer-events-none absolute inset-x-0 -top-10 -z-0 h-64 bg-[radial-gradient(60%_60%_at_50%_0%,#eef0fd_0%,rgba(251,251,253,0)_70%)]" />
        <div className="relative text-center">
          <h1 className="font-display text-[34px] font-semibold leading-tight tracking-tight text-ink md:text-[44px]">
            Who would you like to talk to today?
          </h1>
          <p className="mx-auto mt-3 max-w-xl text-[16px] leading-relaxed text-soft">
            Each counsellor has their own specialty, approach and voice. Pick whoever feels right. You can start a new
            conversation with someone else at any time.
          </p>
        </div>
        <div className="relative mt-9 grid gap-5 md:grid-cols-2">
          {COUNSELLORS.map((c, i) => (
            <Card key={c.id} c={c} index={i} />
          ))}
        </div>
      </div>
    </div>
  );
}
