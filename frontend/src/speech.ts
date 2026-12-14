import { useCallback, useEffect, useRef, useState } from "react";
import { synthesizeSpeech } from "./api";
import type { CounsellorId } from "./types";

/**
 * Speaks counsellor replies with their own ElevenLabs voice (via the backend, falling back to Google TTS),
 * or the browser voice if the backend can't. Exposes a live 0..1 loudness `level` so avatars can lip-sync.
 */
export function useSpeaker() {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const urlRef = useRef<string | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number>(0);
  const fakeRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [loading, setLoading] = useState<string | null>(null);
  const [level, setLevel] = useState(0);

  const clearMeters = () => {
    cancelAnimationFrame(rafRef.current);
    if (fakeRef.current) clearInterval(fakeRef.current);
    fakeRef.current = null;
    setLevel(0);
  };

  const stop = useCallback(() => {
    audioRef.current?.pause();
    audioRef.current = null;
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    urlRef.current = null;
    if (typeof window !== "undefined" && "speechSynthesis" in window) window.speechSynthesis.cancel();
    clearMeters();
    setSpeakingId(null);
    setLoading(null);
  }, []);

  const simulate = () => {
    // Browser voices can't be metered, so animate a natural-looking talking rhythm.
    let t = 0;
    fakeRef.current = setInterval(() => {
      t += 1;
      setLevel(Math.max(0, 0.35 + 0.3 * Math.sin(t * 1.7) + 0.25 * Math.sin(t * 0.63) + (Math.random() - 0.5) * 0.3));
    }, 90);
  };

  const speak = useCallback(
    async (id: string, text: string, counsellorId: CounsellorId) => {
      stop();
      setLoading(id);
      const finish = () => {
        clearMeters();
        setSpeakingId((cur) => (cur === id ? null : cur));
      };
      try {
        const blob = await synthesizeSpeech(text, counsellorId);
        const url = URL.createObjectURL(blob);
        urlRef.current = url;
        const audio = new Audio(url);
        audioRef.current = audio;
        audio.onended = finish;
        try {
          const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
          ctxRef.current ??= new Ctx();
          const ctx = ctxRef.current;
          await ctx.resume();
          const src = ctx.createMediaElementSource(audio);
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 512;
          src.connect(analyser);
          analyser.connect(ctx.destination);
          const data = new Uint8Array(analyser.fftSize);
          const tick = () => {
            analyser.getByteTimeDomainData(data);
            let sum = 0;
            for (const v of data) sum += ((v - 128) / 128) ** 2;
            setLevel(Math.min(1, Math.sqrt(sum / data.length) * 4));
            rafRef.current = requestAnimationFrame(tick);
          };
          tick();
        } catch {
          simulate();
        }
        setLoading(null);
        setSpeakingId(id);
        await audio.play();
      } catch {
        setLoading(null);
        if (!("speechSynthesis" in window)) return finish();
        const u = new SpeechSynthesisUtterance(text);
        u.rate = counsellorId === "arjun" ? 0.85 : counsellorId === "sam" ? 1.05 : 0.95;
        u.pitch = counsellorId === "arjun" || counsellorId === "sam" ? 0.9 : 1.1;
        const voices = window.speechSynthesis.getVoices().filter((v) => v.lang.startsWith("en"));
        const female = voices.filter((v) => /female|samantha|zira|susan|karen|moira|veena|google uk english female/i.test(v.name));
        const male = voices.filter((v) => /male|daniel|david|alex|rishi|google uk english male/i.test(v.name) && !/female/i.test(v.name));
        const pool = counsellorId === "arjun" || counsellorId === "sam" ? male : female;
        if (pool.length) u.voice = pool[["maya", "arjun", "elena", "sam"].indexOf(counsellorId) % pool.length];
        u.onstart = () => {
          setSpeakingId(id);
          simulate();
        };
        u.onend = finish;
        u.onerror = finish;
        window.speechSynthesis.speak(u);
      }
    },
    [stop],
  );

  useEffect(() => stop, [stop]);
  return { speak, stop, speakingId, loading, level };
}

type RecognitionCtor = new () => {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
  start(): void;
  stop(): void;
};

function getRecognition(): RecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as { SpeechRecognition?: RecognitionCtor; webkitSpeechRecognition?: RecognitionCtor };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

/** Voice input via the browser's Web Speech API (Chrome, Edge, Safari). */
export function useDictation(onText: (text: string) => void) {
  const Ctor = getRecognition();
  const recRef = useRef<InstanceType<RecognitionCtor> | null>(null);
  const [listening, setListening] = useState(false);

  const start = useCallback(() => {
    if (!Ctor) return;
    try {
      const rec = new Ctor();
      rec.lang = "en-IN";
      rec.interimResults = false;
      rec.continuous = false;
      rec.onresult = (e) => onText(Array.from(e.results).map((r) => r[0].transcript).join(" ").trim());
      rec.onend = () => setListening(false);
      rec.onerror = () => setListening(false);
      recRef.current = rec;
      setListening(true);
      rec.start();
    } catch {
      setListening(false);
    }
  }, [Ctor, onText]);

  const stop = useCallback(() => {
    recRef.current?.stop();
    setListening(false);
  }, []);

  return { supported: Boolean(Ctor), listening, start, stop };
}
