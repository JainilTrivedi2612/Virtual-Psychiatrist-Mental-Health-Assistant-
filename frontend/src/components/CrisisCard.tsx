import { LifeBuoy } from "lucide-react";
import type { Resource } from "../types";

export function CrisisCard({ resources }: { resources: Resource[] }) {
  return (
    <div className="mt-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900" role="alert">
      <div className="mb-2 flex items-center gap-2 font-semibold">
        <LifeBuoy size={16} /> You deserve support right now
      </div>
      <ul className="space-y-1.5">
        {resources.map((r) => (
          <li key={r.name} className="flex flex-wrap justify-between gap-x-4">
            <span>{r.name}</span>
            {r.contact.startsWith("http") ? (
              <a className="font-semibold underline" href={r.contact} target="_blank" rel="noreferrer">
                {r.contact.replace(/^https?:\/\//, "")}
              </a>
            ) : (
              <b>{r.contact}</b>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
