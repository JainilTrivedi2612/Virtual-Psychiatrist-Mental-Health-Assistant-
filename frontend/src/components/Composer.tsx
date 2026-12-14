import { Mic, SendHorizontal } from "lucide-react";
import clsx from "clsx";
import { useCallback, useState, type FormEvent, type KeyboardEvent } from "react";
import type { Counsellor } from "../data/counsellors";
import { useDictation } from "../speech";

export function Composer({ disabled, onSend, counsellor }: { disabled: boolean; onSend: (t: string) => void; counsellor: Counsellor }) {
  const [text, setText] = useState("");
  const onDictated = useCallback((t: string) => setText((cur) => (cur ? `${cur} ${t}` : t)), []);
  const dictation = useDictation(onDictated);

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    const value = text.trim();
    if (!value || disabled) return;
    onSend(value);
    setText("");
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <form onSubmit={submit} className="mx-auto flex w-full max-w-3xl items-end gap-2 rounded-3xl border border-line bg-white p-2 shadow-[0_8px_30px_-16px_rgba(39,48,74,0.25)]">
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={onKeyDown}
        placeholder={dictation.listening ? "Listening…" : `Talk to ${counsellor.firstName}…`}
        rows={1}
        maxLength={4000}
        aria-label="Your message"
        className="max-h-40 min-h-11 flex-1 resize-none bg-transparent px-3 py-2.5 text-[16px] text-ink placeholder:text-soft/70 focus:outline-none"
      />
      {dictation.supported && (
        <button
          type="button"
          onClick={dictation.listening ? dictation.stop : dictation.start}
          className={clsx(
            "grid h-11 w-11 place-items-center rounded-2xl transition",
            dictation.listening ? "animate-pulse bg-rose-50 text-rose-500" : "text-soft hover:bg-mist hover:text-ink",
          )}
          aria-label={dictation.listening ? "Stop voice input" : "Speak your message"}
        >
          <Mic size={19} />
        </button>
      )}
      <button
        type="submit"
        disabled={disabled || !text.trim()}
        className="grid h-11 w-11 place-items-center rounded-2xl text-white transition disabled:opacity-40"
        style={{ background: counsellor.tint }}
        aria-label="Send"
      >
        <SendHorizontal size={18} />
      </button>
    </form>
  );
}
