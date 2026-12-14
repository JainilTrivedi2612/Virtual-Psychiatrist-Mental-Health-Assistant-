import clsx from "clsx";
import type { Counsellor } from "../data/counsellors";
import type { ChatResponse } from "../types";

const PHASES: { key: ChatResponse["phase"]; label: string }[] = [
  { key: "explore", label: "Understand" },
  { key: "guide", label: "Guide" },
  { key: "encourage", label: "Encourage" },
];

export function EmotionJourney({ insight, counsellor }: { insight: ChatResponse | null; counsellor: Counsellor }) {
  if (!insight) {
    return (
      <p className="text-sm leading-relaxed text-soft">
        As you talk, {counsellor.firstName} notices how you're feeling in each message and gently guides the conversation
        toward a calmer place. Your journey will show up here.
      </p>
    );
  }
  const phaseIndex = PHASES.findIndex((p) => p.key === insight.phase);
  return (
    <div className="space-y-5">
      <div className="flex items-center gap-2 text-sm">
        <div className="flex-1 rounded-2xl bg-mist px-3 py-2">
          <div className="text-[11px] text-soft">Started with</div>
          <div className="font-semibold text-ink">{insight.baseline_emotion}</div>
        </div>
        <span className="text-soft" aria-hidden>
          →
        </span>
        <div className="flex-1 rounded-2xl px-3 py-2" style={{ background: counsellor.wash }}>
          <div className="text-[11px] text-soft">Working toward</div>
          <div className="font-semibold" style={{ color: counsellor.tint }}>
            {insight.target_emotion}
          </div>
        </div>
      </div>

      <div>
        <div className="mb-2 text-xs font-semibold text-soft">Right now</div>
        <ul className="space-y-2">
          {insight.top_emotions.map((e) => (
            <li key={e.emotion} className="grid grid-cols-[96px_1fr_38px] items-center gap-2 text-[13px]">
              <span className="truncate text-ink">{e.emotion}</span>
              <span className="h-2 overflow-hidden rounded-full bg-mist">
                <span
                  className="block h-full rounded-full transition-all duration-500"
                  style={{ width: `${Math.max(4, Math.round(e.confidence * 100))}%`, background: counsellor.tint }}
                />
              </span>
              <span className="text-right text-soft">{Math.round(e.confidence * 100)}%</span>
            </li>
          ))}
        </ul>
      </div>

      <div>
        <div className="mb-2 text-xs font-semibold text-soft">Across this conversation</div>
        <ol className="relative space-y-2 border-l border-line pl-4" aria-label="Emotion per message">
          {insight.timeline.map((t) => (
            <li key={t.turn} className="relative text-[13px] text-ink">
              <span className="absolute -left-[21px] top-1.5 h-2.5 w-2.5 rounded-full border-2 border-white" style={{ background: counsellor.tint }} />
              Message {t.turn}: <b>{t.emotion}</b>
            </li>
          ))}
        </ol>
      </div>

      <div>
        <div className="mb-2 text-xs font-semibold text-soft">Conversation stage</div>
        <ol className="flex gap-1.5">
          {PHASES.map((p, i) => (
            <li
              key={p.key}
              className={clsx("flex-1 rounded-xl py-1.5 text-center text-xs", i > phaseIndex && "bg-mist text-soft")}
              style={
                i === phaseIndex
                  ? { background: counsellor.tint, color: "#fff", fontWeight: 600 }
                  : i < phaseIndex
                    ? { background: counsellor.wash, color: counsellor.tint }
                    : undefined
              }
            >
              {p.label}
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}
