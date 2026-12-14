/**
 * In-browser stand-in for the backend, used only for the static demo build (VITE_DEMO=1).
 * It mirrors the backend's demo mode: similar-case emotion voting over data/sessions.csv,
 * per-turn emotion timeline, the 3 conversation phases, crisis detection and templated replies.
 */
import csvText from "../../../data/sessions.csv?raw";
import type { ChatResponse, CounsellorId, Health } from "../types";

const TARGETS: Record<string, string> = {
  Guilt: "Self-Forgiveness", Exhaustion: "Restoration", Overthinking: "Clarity", Apathy: "Motivation",
  Shame: "Self-Acceptance", Isolation: "Reconnection", "Self-Doubt": "Confidence", Regret: "Hope",
  Stress: "Resilience", Resentment: "Understanding", Anxiety: "Calmness", Heartbreak: "Healing",
  Frustration: "Patience", Loneliness: "Connection", Nervousness: "Preparedness", Pressure: "Confidence",
  Hopelessness: "Purpose", Overwhelm: "Clarity", Worry: "Reassurance", Hesitation: "Clarity",
  Uncertainty: "Trust", Sadness: "Hope", Insecurity: "Self-Worth", Disappointment: "Resilience",
  Resistance: "Openness", Confusion: "Understanding", Comparison: "Self-Appreciation",
  Discouragement: "Determination", Doubt: "Conviction", Burnout: "Clarity", Hurt: "Forgiveness",
};

const STOP = new Set(
  "i me my myself we our you your he she it its they them a an the and but or if of at by for with about to from in on is am are was were be been being have has had do does did so than too very just can cant can't don't dont not no this that these those there here what which who when where why how all any some more most other such only own same really feel feeling like im i'm ive i've it's lately been get got keep know".split(" "),
);

const CRISIS = /\bkill(ing)? myself\b|\bend(ing)? (my|it all|my life)\b|\bsuicid(e|al)\b|\bwant(ed)? to die\b|\bdon'?t want to (live|be alive|exist)\b|\bself[- ]?harm\b|\bhurt(ing)? myself\b|\bcut(ting)? myself\b|\bno reason to live\b|\bbetter off (dead|without me)\b|\boverdose\b/i;

const RESOURCES = [
  { name: "Tele-MANAS (India, 24x7)", contact: "14416 or 1-800-891-4416" },
  { name: "KIRAN Mental Health Helpline (India)", contact: "1800-599-0019" },
  { name: "988 Suicide & Crisis Lifeline (US)", contact: "Call or text 988" },
  { name: "Find a helpline in your country", contact: "https://findahelpline.com" },
];

const CRISIS_MESSAGE =
  "I'm really glad you told me, and I'm concerned about your safety. You don't have to go through this alone. Please reach out right now to someone who can help: a crisis line below, a trusted person near you, or your local emergency number. If you're in immediate danger, please call emergency services. I'm still here to listen if you'd like to keep talking.";

function parseCsv(text: string): { emotion: string; text: string }[] {
  const rows: string[][] = [];
  let row: string[] = [], cell = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(cell); rows.push(row); row = []; cell = "";
    } else cell += ch;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  const [header, ...body] = rows;
  const e = header.indexOf("student_emotion_before"), t = header.indexOf("student_first_dialogue");
  return body.filter((r) => r[e] && r[t]).map((r) => ({ emotion: r[e].trim(), text: r[t].trim() }));
}

const tokens = (s: string) =>
  s.toLowerCase().replace(/[^a-z' ]/g, " ").split(/\s+/).filter((w) => w.length > 2 && !STOP.has(w)).map((w) => w.replace(/(ing|ed|s)$/, ""));

const records = parseCsv(csvText);
const df = new Map<string, number>();
const docs = records.map((r) => {
  const set = new Set(tokens(r.text));
  set.forEach((w) => df.set(w, (df.get(w) ?? 0) + 1));
  return set;
});
const idf = (w: string) => Math.log((records.length + 1) / ((df.get(w) ?? 0) + 1)) + 1;
const emotionWords = new Map(Object.keys(TARGETS).map((e) => [e.toLowerCase().replace(/-/g, " ").replace(/(ing|ed|s)$/, ""), e]));

function classify(text: string) {
  const q = new Set(tokens(text));
  const scored = docs
    .map((d, i) => {
      let s = 0;
      q.forEach((w) => { if (d.has(w)) s += idf(w); });
      return { i, s: s / Math.sqrt(d.size + 1) };
    })
    .sort((a, b) => b.s - a.s)
    .slice(0, 7);
  const votes = new Map<string, number>();
  scored.forEach(({ i, s }) => votes.set(records[i].emotion, (votes.get(records[i].emotion) ?? 0) + s + 1e-6));
  // A directly named emotion ("I feel lonely") gets a strong vote, like a fine-tuned classifier would give it.
  q.forEach((w) => { const e = emotionWords.get(w) ?? emotionWords.get(w.replace(/ly$/, "")) ?? (w.startsWith("lonel") ? "Loneliness" : w.startsWith("anxi") || w.startsWith("exam") || w.startsWith("panic") ? "Anxiety" : w.startsWith("pressur") || w.startsWith("expect") ? "Pressure" : w.startsWith("guilt") ? "Guilt" : w.startsWith("exhaust") ? "Exhaustion" : w.startsWith("stress") ? "Stress" : w.startsWith("overwhelm") ? "Overwhelm" : w.startsWith("sad") ? "Sadness" : w.startsWith("nervou") ? "Nervousness" : w.startsWith("hopeless") ? "Hopelessness" : w.startsWith("frustrat") ? "Frustration" : undefined); if (e) votes.set(e, (votes.get(e) ?? 0) + 3); });
  const total = [...votes.values()].reduce((a, b) => a + b, 0) || 1;
  const top = [...votes.entries()].map(([emotion, v]) => ({ emotion, confidence: v / total })).sort((a, b) => b.confidence - a.confidence).slice(0, 3);
  return top.length ? top : [{ emotion: "Stress", confidence: 0.4 }];
}

const phaseFor = (turn: number): ChatResponse["phase"] => (turn <= 2 ? "explore" : turn <= 4 ? "guide" : "encourage");

// Same per-counsellor templates as the backend's demo responder (backend/app/llm.py).
const TEMPLATES: Record<CounsellorId, Record<ChatResponse["phase"], string[]>> = {
  maya: {
    explore: [
      "It sounds like {f} has been taking up a lot of space in your mind. When that feeling shows up, what's the thought that usually comes with it?",
      "Thank you for putting that into words. If you imagine the worst-case outcome here, what does your mind tell you will happen?",
    ],
    guide: [
      "Let's test that thought for a moment. What evidence do you have for it, and what evidence goes against it? Often our mind picks the most frightening version of the story.",
      "That sounds like all-or-nothing thinking, where one setback feels like total failure. What would you say to a close friend who told you the same thing?",
    ],
    encourage: ["You've done good work today noticing your thoughts instead of just believing them. This week, try writing down one worrying thought a day and a more balanced alternative next to it. That's how we move toward {t}."],
  },
  arjun: {
    explore: [
      "Thank you for sharing that. Let's pause for a second. Where do you feel this {f} in your body right now, maybe your chest, your shoulders, or your stomach?",
      "I hear you. Let your shoulders drop a little as you breathe out. What's the loudest thought in your head at this moment?",
    ],
    guide: [
      "Let's try something small together. Breathe in for four counts, hold for four, and breathe out for six. Do that three times, slowly. Notice what shifts, even a little.",
      "Try this with me. Name five things you can see, four you can touch, three you can hear. It gently brings your mind back to right here, right now.",
    ],
    encourage: ["You've been really present with yourself today. Whenever things feel heavy, come back to the breath and to this moment. Step by step, you'll find your way to {t}."],
  },
  elena: {
    explore: [
      "I'm really glad you told me. Feeling {f} can be exhausting. How have your sleep and energy been over the last couple of weeks?",
      "That sounds like a lot to carry. Have you noticed any changes in your appetite, or in the things you usually enjoy?",
    ],
    guide: [
      "Our mood and our body are closely linked. A steady sleep and wake time, some daylight in the morning and regular meals can make a real difference. Which of these feels most manageable to start with?",
      "Let's keep it gentle. Could you aim for the same wake-up time every day this week, even after a bad night? Consistency helps the body reset.",
    ],
    encourage: ["You're taking your wellbeing seriously, and that matters. Be patient with yourself while you build these routines, and if this low feeling stays for weeks, please see a doctor or your campus counsellor in person. Healing toward {t} takes time."],
  },
  sam: {
    explore: [
      "Ugh, that sounds really tough, honestly. Feeling {f} is way more common in college than people admit. What's been the hardest part for you?",
      "Yeah, I totally get that. I went through something similar in my second year. When did it start feeling like this?",
    ],
    guide: [
      "Okay, here's something that helped a lot of people I know. Pick one tiny thing this week, like texting one person or showing up to one club meeting. Small wins add up. Which one feels doable?",
      "Honestly, you don't have to fix everything at once. What if you told one person you trust how you've been feeling? Who comes to mind?",
    ],
    encourage: ["Seriously, you've been really open today and that takes guts. Keep taking those small steps, and don't hesitate to come back and talk. You're closer to {t} than you think."],
  },
};

function reply(counsellor: CounsellorId, phase: ChatResponse["phase"], emotion: string, target: string, turn: number) {
  const options = (TEMPLATES[counsellor] ?? TEMPLATES.maya)[phase];
  return options[(turn - 1) % options.length].replace("{f}", emotion.toLowerCase()).replace("{t}", target.toLowerCase());
}

interface S { counsellor: CounsellorId; turn: number; baseline: string; target: string; timeline: ChatResponse["timeline"] }
const sessions = new Map<string, S>();

export async function demoChat(message: string, sessionId: string | null, counsellorId: CounsellorId): Promise<ChatResponse> {
  await new Promise((r) => setTimeout(r, 700 + Math.random() * 600));
  const id = sessionId && sessions.has(sessionId) ? sessionId : Math.random().toString(36).slice(2);
  const s = sessions.get(id) ?? { counsellor: counsellorId, turn: 0, baseline: "", target: "", timeline: [] };
  sessions.set(id, s);
  s.turn += 1;
  const top = classify(message);
  const emotion = top[0];
  s.timeline.push({ turn: s.turn, emotion: emotion.emotion, confidence: Number(emotion.confidence.toFixed(4)) });
  if (s.turn === 1) { s.baseline = emotion.emotion; s.target = TARGETS[emotion.emotion] ?? "Relief"; }
  const phase = phaseFor(s.turn);
  const crisis = CRISIS.test(message);
  return {
    session_id: id, reply: crisis ? CRISIS_MESSAGE : reply(s.counsellor, phase, emotion.emotion, s.target, s.turn), turn: s.turn, phase,
    emotion, top_emotions: top, emotion_source: "roberta", baseline_emotion: s.baseline, target_emotion: s.target,
    timeline: [...s.timeline], crisis, resources: crisis ? RESOURCES : [], mode: "demo", counsellor_id: s.counsellor,
  };
}

export function demoReset(sessionId: string) { sessions.delete(sessionId); }

export const demoHealth: Health = {
  status: "ok", llm_mode: "static-demo", llm_model: null, emotion_classifier: "roberta", retriever: "tfidf",
  tts_provider: "browser", sessions_in_dataset: records.length,
};
