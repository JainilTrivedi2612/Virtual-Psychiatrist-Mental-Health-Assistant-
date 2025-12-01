export type CounsellorId = "maya" | "arjun" | "elena" | "sam";

export interface EmotionScore {
  emotion: string;
  confidence: number;
}

export interface TimelinePoint {
  turn: number;
  emotion: string;
  confidence: number;
}

export interface Resource {
  name: string;
  contact: string;
}

export interface ChatResponse {
  session_id: string;
  reply: string;
  turn: number;
  phase: "explore" | "guide" | "encourage";
  emotion: EmotionScore;
  top_emotions: EmotionScore[];
  emotion_source: string;
  baseline_emotion: string;
  target_emotion: string;
  timeline: TimelinePoint[];
  crisis: boolean;
  resources: Resource[];
  mode: string;
  counsellor_id: CounsellorId;
}

export interface Health {
  status: string;
  llm_mode: string;
  llm_model: string | null;
  emotion_classifier: string;
  retriever: string;
  tts_provider: string;
  sessions_in_dataset: number;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  text: string;
  createdAt: number;
  emotion?: EmotionScore;
  crisis?: boolean;
  resources?: Resource[];
}

export interface Conversation {
  id: string;
  counsellorId: CounsellorId;
  title: string;
  createdAt: number;
  updatedAt: number;
  sessionId: string | null;
  messages: Message[];
  insight: ChatResponse | null;
}
