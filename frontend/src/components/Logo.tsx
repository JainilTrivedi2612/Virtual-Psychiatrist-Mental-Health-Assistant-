export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-2.5">
      <svg viewBox="0 0 40 40" className="h-9 w-9" aria-hidden>
        <circle cx="20" cy="20" r="19" fill="#eef0fd" />
        <path d="M9 25c4-7 18-7 22 0" stroke="#6c74d9" strokeWidth="3" fill="none" strokeLinecap="round" />
        <path d="M13 29c3-3.5 11-3.5 14 0" stroke="#a7adf0" strokeWidth="2.5" fill="none" strokeLinecap="round" />
        <circle cx="20" cy="14" r="4" fill="#6c74d9" />
      </svg>
      {!compact && (
        <div className="leading-tight">
          <div className="font-display text-[19px] font-semibold tracking-tight text-ink">MindHeaven AI</div>
          <div className="text-[12px] text-soft">A calm space to talk</div>
        </div>
      )}
    </div>
  );
}
