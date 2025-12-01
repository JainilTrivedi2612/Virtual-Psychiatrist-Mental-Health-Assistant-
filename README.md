# MindHeaven AI (Virtual Psychiatrist)

A chatbot for students dealing with stress. It uses a RoBERTa model to detect the student's emotion in each
message, Gemini 2.5 Pro (through LangChain) to reply, and ElevenLabs / Google TTS to speak the replies.

The student picks one of four counsellors before starting a chat. Each one has a different specialty, way of
talking and voice.

![Counsellors](docs/counsellors.png)
![Chat](docs/screenshot.png)

## Counsellors

| Name | Role | Approach |
|---|---|---|
| Dr. Maya Rao | Clinical psychologist (anxiety, overthinking, exams) | CBT |
| Arjun Mehta | Stress coach (stress, burnout) | Mindfulness, breathing |
| Dr. Elena Brooks | Psychiatrist (low mood, sleep) | Holistic |
| Sam Okafor | Peer counsellor (loneliness, college life) | Peer support |

## How it works

1. The student's message goes to `/api/chat`.
2. The RoBERTa classifier predicts the emotion (31 labels). The first message sets the starting emotion and a
   target emotion, e.g. Guilt -> Self-Forgiveness.
3. On the first message, the 5 most similar sessions from `data/sessions.csv` are retrieved and added to the prompt.
4. The prompt includes the counsellor's persona, the emotion history and the conversation stage
   (turns 1-2 understand, 3-4 guide, 5+ encourage). Gemini generates the reply.
5. The frontend plays the reply in the counsellor's voice and the avatar's mouth moves with the audio.

If there is no Gemini key, no trained model or no ElevenLabs key, the app still runs with simpler fallbacks
(template replies, a similarity-based emotion guess, Google TTS).

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Project structure

```
backend/    FastAPI app (api, core, domain, services) and tests
frontend/   React + TypeScript + Vite + Tailwind + Zustand + Framer Motion
training/   RoBERTa fine-tuning script
e2e/        Playwright tests
data/       sessions.csv (500 labelled student messages)
models/     trained model goes here (not in git)
```

## Running it

With Docker:

```bash
cp .env.example .env      # add GEMINI_API_KEY and ELEVENLABS_API_KEY
docker compose up --build # http://localhost:8000
```

Without Docker:

```bash
cd backend
pip install -r requirements-dev.txt     # requirements-ml.txt for RoBERTa
uvicorn app.main:app --reload --port 8000

cd frontend
npm install
npm run dev                             # http://localhost:5173
```

## Training the emotion model

```bash
pip install -r training/requirements.txt
python training/train_emotion_classifier.py
```

Steps: data augmentation (synonyms, back-translation, contextual), 5-fold cross-validation, then a final model
evaluated on a 10% held-out test set. The model, labels, tokenizer and `metrics.json` are saved to
`models/emotion_classifier/` and the backend loads them on startup.

## Environment variables

| Variable | Use |
|---|---|
| `GEMINI_API_KEY` | Gemini key |
| `GEMINI_MODEL` | default `gemini-2.5-pro` |
| `ELEVENLABS_API_KEY` | ElevenLabs key |
| `VOICE_MAYA`, `VOICE_ARJUN`, `VOICE_ELENA`, `VOICE_SAM` | ElevenLabs voice ids |
| `EMOTION_MODEL_DIR` | default `models/emotion_classifier` |
| `RETRIEVER` | `auto`, `sentence-transformers` or `tfidf` |

## API

| Method | Path | |
|---|---|---|
| GET | `/api/counsellors` | list of counsellors |
| POST | `/api/chat` | `{message, session_id, counsellor_id}` -> reply, emotion, timeline, stage |
| POST | `/api/tts` | `{text, counsellor_id}` -> mp3 |
| POST | `/api/emotion` | `{text}` -> emotion only |
| DELETE | `/api/sessions/{id}` | clear a chat |
| GET | `/api/health` | status |

## Tests

```bash
cd backend && pytest
cd frontend && npm test
cd e2e && npx playwright test   # build the frontend first
```

GitHub Actions runs all of these plus a Docker build.

## Tech stack

Python, FastAPI, Hugging Face Transformers (RoBERTa), LangChain, Gemini 2.5 Pro, ElevenLabs, Google TTS,
React, TypeScript, Tailwind CSS, Docker
