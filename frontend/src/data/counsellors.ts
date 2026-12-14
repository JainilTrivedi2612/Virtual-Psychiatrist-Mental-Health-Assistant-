import type { CounsellorId } from "../types";

export interface AvatarLook {
  skin: string;
  hair: string;
  hairStyle: "bun" | "short" | "long" | "curly";
  outfit: string;
  glasses?: boolean;
  beard?: boolean;
}

export interface Counsellor {
  id: CounsellorId;
  name: string;
  firstName: string;
  title: string;
  specialty: string;
  approach: string;
  style: string;
  bestFor: string[];
  greeting: string;
  tint: string; // accent colour for this counsellor
  wash: string; // very light background tint
  look: AvatarLook;
}

// Mirrors backend/app/counsellors.py (the backend owns the prompts and voices).
export const COUNSELLORS: Counsellor[] = [
  {
    id: "maya",
    name: "Dr. Maya Rao",
    firstName: "Maya",
    title: "Clinical Psychologist",
    specialty: "Anxiety, overthinking and exam stress",
    approach: "Cognitive Behavioural Therapy",
    style: "Calm, clear and structured. Helps you spot unhelpful thought patterns and test them.",
    bestFor: ["Anxiety", "Overthinking", "Self-doubt", "Exam pressure"],
    greeting:
      "Hello, I'm Dr. Maya. Let's slow things down and look at what's on your mind together, one thought at a time. What's been worrying you most?",
    tint: "#7b6fd6",
    wash: "#f3f1fd",
    look: { skin: "#c68863", hair: "#2b1d1a", hairStyle: "bun", outfit: "#7b6fd6", glasses: true },
  },
  {
    id: "arjun",
    name: "Arjun Mehta",
    firstName: "Arjun",
    title: "Mindfulness & Stress Coach",
    specialty: "Stress, burnout and racing thoughts",
    approach: "Mindfulness and grounding",
    style: "Slow, soft and soothing. Brings you back to the present with breathing and grounding.",
    bestFor: ["Stress", "Burnout", "Overwhelm", "Restlessness"],
    greeting:
      "Hi, I'm Arjun. Before anything else, let's take one slow breath together. In, and out. Now, tell me, what's been weighing on you?",
    tint: "#4b9ad8",
    wash: "#eef6fd",
    look: { skin: "#b97a55", hair: "#1d1a19", hairStyle: "short", outfit: "#4b9ad8", beard: true },
  },
  {
    id: "elena",
    name: "Dr. Elena Brooks",
    firstName: "Elena",
    title: "Psychiatrist",
    specialty: "Low mood, sleep and emotional exhaustion",
    approach: "Holistic, medically informed care",
    style: "Warm and attentive. Looks at sleep, routine and wellbeing as a whole.",
    bestFor: ["Sadness", "Exhaustion", "Hopelessness", "Sleep"],
    greeting:
      "Hello, I'm Dr. Elena. I'm glad you're here. I'd like to understand how you've really been, including your sleep and energy. How have the last couple of weeks felt?",
    tint: "#d9789a",
    wash: "#fdf1f5",
    look: { skin: "#f1c9a5", hair: "#b0703e", hairStyle: "long", outfit: "#d9789a" },
  },
  {
    id: "sam",
    name: "Sam Okafor",
    firstName: "Sam",
    title: "Student Peer Counsellor",
    specialty: "Loneliness, friendships, family and college life",
    approach: "Person-centred peer support",
    style: "Friendly and down to earth. Talks like a supportive senior who's been there.",
    bestFor: ["Loneliness", "Relationships", "Homesickness", "Family"],
    greeting: "Hey, I'm Sam! No pressure and no judgement here. College life can get a lot. What's going on with you?",
    tint: "#d99a4b",
    wash: "#fdf6ec",
    look: { skin: "#7a4b30", hair: "#141010", hairStyle: "curly", outfit: "#d99a4b" },
  },
];

export const counsellorById = (id: CounsellorId) => COUNSELLORS.find((c) => c.id === id) ?? COUNSELLORS[0];
