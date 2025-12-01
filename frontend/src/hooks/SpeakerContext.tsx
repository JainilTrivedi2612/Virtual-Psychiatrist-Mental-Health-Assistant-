import { createContext, useContext, type ReactNode } from "react";
import { useSpeaker } from "../speech";

type Speaker = ReturnType<typeof useSpeaker>;
const Ctx = createContext<Speaker | null>(null);

export function SpeakerProvider({ children }: { children: ReactNode }) {
  const speaker = useSpeaker();
  return <Ctx.Provider value={speaker}>{children}</Ctx.Provider>;
}

export function useSpeakerContext(): Speaker {
  const v = useContext(Ctx);
  if (!v) throw new Error("useSpeakerContext must be used inside SpeakerProvider");
  return v;
}
