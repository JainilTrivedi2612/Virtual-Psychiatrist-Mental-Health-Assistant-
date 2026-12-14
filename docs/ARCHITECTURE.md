# MindHeaven AI: system design

MindHeaven AI turns the original Virtual Psychiatrist scripts (a Colab-style RoBERTa training script and a
terminal chatbot) into a full web application. This document explains how the pieces fit, how one chat turn
flows through the system, and why each design decision was made.

## 1. Goals and constraints

| Goal | How it is met |
|---|---|
| Support students under stress with a conversation that adapts to how they feel | Emotion is classified on **every** message and fed into the prompt with the emotion trajectory |
| Let students choose who they talk to | Four counsellor personas with their own prompt, approach and voice |
| Natural spoken interaction | Per-counsellor ElevenLabs voices, Google TTS fallback, browser voice as last resort, mic dictation, lip-synced avatars |
| Safe by default | Crisis language bypasses the LLM and returns helplines; prompts forbid diagnosis and prescribing |
| Runs anywhere, degrades gracefully | Every external dependency (Gemini, ElevenLabs, RoBERTa weights, torch) is optional with a working fallback |
| Provably works end to end | Unit, integration, train-to-serve ML, browser E2E and container smoke tests in CI |

## 2. Architecture

```mermaid
flowchart LR
  subgraph Browser["Browser: React + TypeScript (Vite, Tailwind, Zustand, Framer Motion)"]
    Picker[Counsellor picker] --> Chat[Chat view]
    Chat --> Stage[Avatar + emotion journey]
    Store[(Zustand store<br/>conversations in localStorage)]
    Chat <--> Store
    Speech[useSpeaker<br/>audio + Web Audio analyser] --> Stage
    Mic[useDictation<br/>Web Speech API] --> Chat
  end

  subgraph API["FastAPI backend"]
    Routes[api/routes.py] --> Engine[services/conversation.py<br/>ConversationEngine]
    Engine --> Classifier[services/classifier.py<br/>RoBERTa or retrieval vote]
    Engine --> Retriever[services/retriever.py<br/>MiniLM or TF-IDF]
    Engine --> Safety[domain/safety.py]
    Engine --> Prompts[domain/prompts.py +<br/>domain/counsellors.py]
    Engine --> LLM[services/llm.py<br/>LangChain ChatGoogleGenerativeAI]
    Routes --> TTS[services/tts.py]
  end

  Chat -- POST /api/chat --> Routes
  Speech -- POST /api/tts --> Routes
  LLM -- HTTPS --> Gemini[(Gemini 2.5 Pro)]
  TTS -- HTTPS --> Eleven[(ElevenLabs)]
  TTS -. fallback .-> GTTS[(Google TTS)]
  Classifier -. loads .-> Weights[(models/emotion_classifier<br/>model.pth, labels.json,<br/>config.json, tokenizer)]
  Retriever -. indexes .-> Data[(data/sessions.csv<br/>500 labelled sessions)]
  Training[training/train_emotion_classifier.py] -- writes --> Weights
```

In production the Docker image serves the built frontend and the API from one origin (port 8000), so there is
no CORS setup and one container to deploy.

## 3. One chat turn

```mermaid
sequenceDiagram
  participant U as Student (browser)
  participant R as /api/chat
  participant E as ConversationEngine
  participant C as Emotion classifier
  participant S as Safety
  participant G as Gemini via LangChain
  participant T as /api/tts

  U->>R: {message, session_id, counsellor_id}
  R->>E: respond() in a worker thread
  E->>C: predict(message)
  C-->>E: label, confidence, top-3
  Note over E: append to emotion timeline<br/>turn 1: set baseline + target emotion,<br/>retrieve 5 similar past sessions
  E->>S: is_crisis(message)?
  alt crisis
    S-->>E: helpline message + resources (LLM skipped)
  else normal
    E->>G: [System: persona + emotions + trajectory + cases + phase] + last N turns + message
    G-->>E: 3-4 sentence reply
  end
  E-->>R: reply, emotion, timeline, phase, crisis
  R-->>U: ChatResponse
  U->>T: {reply, counsellor_id} (if voice is on)
  T-->>U: audio/mpeg in that counsellor's voice
  Note over U: avatar mouth follows the audio loudness
```

## 4. Repository layout

```
backend/
  app/
    main.py              application factory: builds services once, mounts routes and the built frontend
    api/                 HTTP layer only
      routes.py          /api/chat, /api/tts, /api/emotion, /api/counsellors, /api/sessions, /api/health
      schemas.py         Pydantic request/response models (the API contract)
    core/config.py       all settings from environment variables
    domain/              pure logic, no I/O, easy to test
      counsellors.py     the four personas: prompt, approach, ElevenLabs voice, TTS accent
      emotions.py        31 emotions and their target states (Guilt -> Self-Forgiveness, ...)
      prompts.py         conversation phases and system-prompt construction
      safety.py          crisis detection and helplines
    services/            components that load models or call external APIs
      emotion_model.py   RoBERTa network shared by training and inference
      classifier.py      fine-tuned RoBERTa inference, retrieval-vote fallback
      retriever.py       semantic search over past sessions (MiniLM or TF-IDF)
      llm.py             LangChain + Gemini responder, offline demo responder
      tts.py             ElevenLabs -> Google TTS
      conversation.py    per-session memory, emotion timeline, phase logic
      dataset.py         CSV loading
  tests/                 unit, integration and train-to-serve tests
frontend/
  src/
    components/          Avatar, CounsellorPicker, ChatView, CounsellorStage, EmotionJourney, Sidebar, ...
    data/counsellors.ts  persona display data and avatar looks
    store.ts             Zustand store (conversations persisted in localStorage)
    speech.ts            speaker (TTS + lip-sync level) and dictation hooks
    api.ts               typed API client
    demo/engine.ts       in-browser API stand-in for the static preview build
training/
  train_emotion_classifier.py   augmentation, stratified CV, final training, artifact export
e2e/                     Playwright tests against the real backend + built frontend
data/sessions.csv        labelled student counselling openers
models/                  trained weights (not committed)
docs/                    this document and screenshots
```

The layering rule: `api` depends on `services` and `domain`; `services` depend on `domain`; `domain` depends on
nothing. Models are loaded once at startup (`build_engine`) and injected, which is also how tests swap them.

## 5. Key design decisions

**Emotion on every turn, baseline from the first.** The original script set the emotion once from the nearest
dataset case. Classifying every message lets the prompt describe the trajectory ("Anxiety -> Exhaustion"),
which is what "tracked emotion across turns" requires, while the baseline and target stay fixed so the
conversation keeps one direction.

**Training and serving share one network definition.** `services/emotion_model.py` is imported by both the
training script and the API, so a saved `state_dict` always matches the architecture that loads it. The
training script also saves `config.json` and the tokenizer, so serving never downloads the 500 MB
`roberta-base` checkpoint: the fine-tuned weights already contain every parameter.

**No test-set leakage.** The original script used the test set for early stopping of the final model, which
inflates the reported accuracy. The final model now early-stops on a validation slice of the training data and
is evaluated on the held-out test set once. Results are written to `models/emotion_classifier/metrics.json`.

**Graceful degradation instead of hard failures.** Without RoBERTa weights or torch, emotions come from a
similarity-weighted vote over the 7 most similar labelled sessions. Without a Gemini key, a templated responder
keeps each counsellor's voice. Without ElevenLabs, Google TTS is used; without the backend's TTS, the browser
voice. This keeps the whole UI demonstrable and lets CI test the full flow without secrets.

**Safety runs before the LLM.** Crisis detection is a deterministic check that short-circuits generation, so a
student in danger always gets helplines, regardless of model behaviour or prompt injection.

**Personas live on the server.** Prompts and voice ids stay in `domain/counsellors.py`; `/api/counsellors`
exposes only display fields. The frontend keeps its own display copy so the static preview works offline.

**LangChain message memory, bounded.** Each session keeps LangChain `HumanMessage`/`AIMessage` history; only the
last `MAX_TURNS_KEPT` turns are sent, which caps token cost and latency on long chats.

**Blocking work off the event loop.** Model inference and LLM calls run in a thread pool
(`run_in_threadpool`), so one slow Gemini call does not block other requests.

**Client-side conversation history.** Conversations are stored in the browser (Zustand `persist`), which keeps
sensitive conversations on the student's device and needs no database or accounts.

## 6. Data model

| Where | Entity | Fields |
|---|---|---|
| Server (memory) | `Session` | id, counsellor, LangChain message history, emotion timeline, baseline, target, retrieved cases, turn |
| Browser (localStorage) | `Conversation` | id, counsellorId, title, sessionId, messages (with detected emotion), latest insight |
| Disk | Model folder | `model.pth`, `labels.json`, `config.json`, tokenizer files, `metrics.json` |

Server sessions expire after 6 hours of inactivity. If the server restarts, the next message from an old
conversation simply starts a new server session; the student's transcript is still in the browser.

## 7. Testing strategy

| Layer | Where | What it proves |
|---|---|---|
| Domain and services | `backend/tests/test_engine.py`, `test_tts.py`, `test_llm.py` | Emotion targets, phases, crisis detection, retrieval ranking, exact LangChain messages sent to Gemini per persona and phase, bounded history, ElevenLabs request shape and Google TTS fallback |
| API | `backend/tests/test_api.py` | Every endpoint, multi-turn emotion tracking, persona per session, validation |
| ML pipeline | `backend/tests/test_roberta_pipeline.py` | Real training script -> saved artifacts -> `RobertaEmotionClassifier` loads offline -> `/api/chat` reports `emotion_source: roberta` and a per-turn timeline (tiny offline RoBERTa, CPU) |
| Frontend | `frontend/src/App.test.tsx` | Counsellor choice, multiple conversations, emotion display, crisis card |
| End to end | `e2e/tests/*.spec.ts` | Real browser against the real backend: picking counsellors, 3-turn conversation reaching the Guide stage, distinct counsellor styles, sidebar persistence across reload, deletion, crisis flow, TTS failure handling, mobile layout |
| Container | CI `docker` job | Image builds, serves the UI and answers `/api/chat` |

## 8. Limits and next steps

- Server sessions are in memory, so one instance only. To scale out, move `Session` into Redis (the engine
  already isolates session storage) and run several API containers behind a load balancer.
- Streaming replies (Gemini streaming + Server-Sent Events) would cut perceived latency, and ElevenLabs'
  streaming endpoint would start speech sooner.
- The RoBERTa accuracy figure comes from a full training run on a GPU and is recorded in `metrics.json`; the
  weights are not committed to git because of their size.
