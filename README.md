# MindHeaven AI: Virtual Psychiatrist for Students

MindHeaven AI (the Virtual Psychiatrist project) is a support chatbot for students under stress. It combines a fine-tuned **RoBERTa emotion classifier** with
**LLM-powered conversation** (LangChain + Google **Gemini 2.5 Pro**) and **text-to-speech** (ElevenLabs, with Google TTS
as a fallback) for natural spoken interaction. The student's emotion is tracked on every turn, and the conversation is
steered from where they started (for example *Guilt*) toward a healthier target state (*Self-Forgiveness*).

![Choose a counsellor](docs/counsellors.png)
![Chat with emotion tracking](docs/screenshot.png)

> ⚠️ This is a student support and research project, **not** a medical device or a substitute for professional care.
> Messages that suggest self-harm skip the LLM and return crisis helplines (Tele-MANAS 14416 in India, 988 in the US).

## Features

- **Four AI counsellors to choose from**, each with a different specialty, therapeutic approach, way of speaking
  (their own system prompt) and their own ElevenLabs voice:

  | Counsellor | Role | Approach | Speaks like |
  |---|---|---|---|
  | Dr. Maya Rao | Clinical Psychologist (anxiety, overthinking, exam stress) | CBT | Calm, clear, structured; tests unhelpful thoughts |
  | Arjun Mehta | Mindfulness & Stress Coach (stress, burnout) | Mindfulness and grounding | Slow and soothing; breathing and grounding exercises |
  | Dr. Elena Brooks | Psychiatrist (low mood, sleep, exhaustion) | Holistic, medically informed | Warm; asks about sleep, energy and routine, never prescribes |
  | Sam Okafor | Student Peer Counsellor (loneliness, friendships, family) | Person-centred peer support | Casual, friendly senior who's been there |

- **Talking avatars**: each counsellor is an illustrated character whose mouth moves with the loudness of the voice
  (Web Audio analyser), with blinking and "speaking" rings, so it feels like they are talking to you.
- **Multiple conversations**: a sidebar keeps every chat with its counsellor, messages and emotion journey
  (saved in the browser), so you can switch between them or start a new one with someone else.
- **Emotion tracking across turns**: every student message is classified (31 emotion labels). The UI shows the
  starting emotion, the target emotion, the current top emotions, and the emotion timeline of the whole conversation.
- **Fine-tuned RoBERTa classifier**: `training/train_emotion_classifier.py` fine-tunes `roberta-base` with data
  augmentation (synonyms, back-translation, contextual substitution), oversampling of rare classes, class-weighted loss,
  5-fold cross-validation and a held-out test set.
- **Retrieval-augmented replies**: the first message retrieves the most similar past counselling sessions
  (sentence-transformers `all-MiniLM-L6-v2`, or TF-IDF when torch isn't installed) as context for the LLM.
- **Staged counselling flow**: *Understand* (turns 1–2, reflective questions) → *Guide* (turns 3–4, gentle
  suggestions) → *Encourage* (summary and next steps).
- **Voice in and out**: replies can be read aloud automatically (ElevenLabs → Google TTS → browser voice), and students
  can dictate messages with the microphone button (Web Speech API).
- **Safety layer**: crisis-language detection with helpline resources, and a system prompt that forbids diagnosis or
  medication advice.
- **Runs anywhere**: without API keys or GPU it still works end to end (demo replies, similar-case emotion classifier),
  so anyone can try the UI.

## Architecture

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full system design: component and sequence
diagrams, repository layout, design decisions and the testing strategy.

```
frontend/  React 19 + TypeScript + Vite + Tailwind CSS + Zustand + Framer Motion
backend/   FastAPI: api/ (routes, schemas) · core/ (config) · domain/ (personas, emotions, prompts, safety)
           · services/ (RoBERTa classifier, retriever, LangChain + Gemini, TTS, conversation engine)
training/  RoBERTa fine-tuning pipeline (augmentation, stratified CV, held-out test, artifact export)
e2e/       Playwright browser tests against the real backend
data/      500 labelled student counselling openers (31 emotions)
```

## Quick start

### Docker (one command)

```bash
cp .env.example .env          # add GEMINI_API_KEY (and optionally ELEVENLABS_API_KEY)
docker compose up --build     # open http://localhost:8000
```

To use the fine-tuned RoBERTa model, place the weights in `models/emotion_classifier/` (see
[models/README.md](models/README.md)) and build with `INSTALL_ML=true docker compose up --build`.

### Local development

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # or requirements-ml.txt for RoBERTa + sentence-transformers
cp ../.env.example ../.env                   # add your keys
uvicorn app.main:app --reload --port 8000

# Frontend (new terminal)
cd frontend
npm install
npm run dev                                  # http://localhost:5173 (proxies /api to :8000)
```

### Train the emotion classifier

```bash
pip install -r training/requirements.txt
python training/train_emotion_classifier.py                       # full run (GPU recommended)
python training/train_emotion_classifier.py --no-augment --folds 0 --epochs 3   # quick run
```

It writes `model.pth`, `labels.json`, `config.json`, the tokenizer and `metrics.json` (cross-validation and
held-out test accuracy and macro-F1) to `models/emotion_classifier/`, which the backend loads automatically.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | empty | Google AI Studio key. Empty means demo mode. |
| `GEMINI_MODEL` | `gemini-2.5-pro` | Any Gemini chat model |
| `ELEVENLABS_API_KEY` | empty | Enables ElevenLabs voices |
| `VOICE_MAYA`, `VOICE_ARJUN`, `VOICE_ELENA`, `VOICE_SAM` | ElevenLabs premade voices | Voice for each counsellor |
| `TTS_ENABLED` | `true` | Turn the `/api/tts` endpoint on or off |
| `RETRIEVER` | `auto` | `auto`, `sentence-transformers` or `tfidf` |
| `EMOTION_MODEL_DIR` | `models/emotion_classifier` | Location of the RoBERTa weights |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated origins allowed to call the API |

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/counsellors` | The four counsellors and their specialties |
| `POST` | `/api/chat` | `{message, session_id?, counsellor_id?}` → reply, detected emotion, top emotions, baseline/target emotion, timeline, phase, crisis flag |
| `DELETE` | `/api/sessions/{id}` | Clear a conversation |
| `POST` | `/api/emotion` | `{text}` → emotion prediction only |
| `POST` | `/api/tts` | `{text, counsellor_id?}` → `audio/mpeg` in that counsellor's voice (header `X-TTS-Provider`) |
| `GET` | `/api/health` | Which LLM, classifier, retriever and TTS provider are active |

Interactive docs are at `http://localhost:8000/docs`.

## Tests

```bash
cd backend && pytest                    # 35 tests: API, emotion tracking, personas, LangChain/Gemini messages,
                                        # ElevenLabs -> Google TTS fallback, RoBERTa train -> serve (needs torch)
cd frontend && npm test                 # counsellor choice, multiple conversations, emotion display, crisis card
cd frontend && npm run build && cd ../e2e && npm ci && npx playwright install chromium && npx playwright test
                                        # real browser against the real backend, desktop and mobile
```

CI (GitHub Actions) runs the backend, ML pipeline, frontend, Playwright end-to-end and Docker smoke-test jobs on
every push and pull request.

## Tech stack

Python · FastAPI · Hugging Face Transformers (RoBERTa) · sentence-transformers · LangChain · Gemini 2.5 Pro ·
ElevenLabs · Google TTS · React · TypeScript · Vite · Tailwind CSS · Zustand · Framer Motion · Docker · GitHub Actions

### Static preview

`cd frontend && npm run build:demo` builds the UI with an in-browser stand-in for the API (sample replies, browser
voices) into `frontend/dist-demo/`, which can be hosted on any static host such as GitHub Pages.
