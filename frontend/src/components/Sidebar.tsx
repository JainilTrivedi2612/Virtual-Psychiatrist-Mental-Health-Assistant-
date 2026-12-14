import { MessageSquarePlus, Trash2 } from "lucide-react";
import clsx from "clsx";
import { counsellorById } from "../data/counsellors";
import { useStore } from "../store";
import { Avatar } from "./Avatar";
import { Logo } from "./Logo";

function when(ts: number) {
  const d = new Date(ts);
  const today = new Date();
  if (d.toDateString() === today.toDateString()) return d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return d.toLocaleDateString([], { day: "numeric", month: "short" });
}

export function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const { conversations, activeId, select, remove, openPicker } = useStore();
  return (
    <nav className="flex h-full flex-col gap-4 border-r border-line bg-white px-4 py-5" aria-label="Conversations">
      <Logo />
      <button
        onClick={() => {
          openPicker();
          onNavigate?.();
        }}
        className="flex h-11 items-center justify-center gap-2 rounded-xl bg-brand font-semibold text-white shadow-sm shadow-brand/30 transition hover:brightness-105 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand"
      >
        <MessageSquarePlus size={18} /> New conversation
      </button>

      <div className="px-1 pt-1 text-xs font-semibold text-soft">Your conversations</div>
      <ul className="scroll-soft -mx-1 flex-1 space-y-1 overflow-y-auto px-1">
        {conversations.length === 0 && (
          <li className="rounded-xl bg-mist px-3 py-4 text-sm text-soft">
            Your chats will appear here. Each one remembers its counsellor and how you were feeling.
          </li>
        )}
        {conversations.map((c) => {
          const counsellor = counsellorById(c.counsellorId);
          const active = c.id === activeId;
          return (
            <li key={c.id} className="group relative">
              <button
                onClick={() => {
                  select(c.id);
                  onNavigate?.();
                }}
                className={clsx(
                  "flex w-full items-center gap-3 rounded-xl px-2.5 py-2.5 text-left transition",
                  active ? "bg-brand-soft" : "hover:bg-mist",
                )}
                aria-current={active ? "page" : undefined}
              >
                <Avatar counsellor={counsellor} size={36} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-semibold text-ink">{c.title}</span>
                  <span className="block truncate text-xs text-soft">
                    {counsellor.firstName} · {when(c.updatedAt)}
                  </span>
                </span>
              </button>
              <button
                onClick={() => remove(c.id)}
                className="absolute right-2 top-1/2 -translate-y-1/2 rounded-lg p-1.5 text-soft opacity-0 transition hover:bg-white hover:text-rose-500 focus:opacity-100 group-hover:opacity-100"
                aria-label={`Delete conversation ${c.title}`}
              >
                <Trash2 size={15} />
              </button>
            </li>
          );
        })}
      </ul>
      <p className="rounded-xl bg-mist px-3 py-2.5 text-[11.5px] leading-relaxed text-soft">
        MindHeaven AI offers support, not medical care. In an emergency call your local emergency number or Tele-MANAS
        at 14416.
      </p>
    </nav>
  );
}
