import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "./App";
import { useStore } from "./store";
import type { ChatResponse } from "./types";

const chatResponse: ChatResponse = {
  session_id: "abc",
  reply: "When that feeling shows up, what's the thought that comes with it?",
  turn: 1,
  phase: "explore",
  emotion: { emotion: "Anxiety", confidence: 0.82 },
  top_emotions: [
    { emotion: "Anxiety", confidence: 0.82 },
    { emotion: "Stress", confidence: 0.1 },
  ],
  emotion_source: "roberta",
  baseline_emotion: "Anxiety",
  target_emotion: "Calmness",
  timeline: [{ turn: 1, emotion: "Anxiety", confidence: 0.82 }],
  crisis: false,
  resources: [],
  mode: "gemini",
  counsellor_id: "maya",
};

function mockFetch(chat: ChatResponse = chatResponse) {
  return vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/api/health")) return new Response(JSON.stringify({ status: "ok", llm_mode: "gemini" }), { status: 200 });
    if (url.endsWith("/api/chat")) {
      const body = JSON.parse(String(init?.body));
      return new Response(JSON.stringify({ ...chat, counsellor_id: body.counsellor_id }), { status: 200 });
    }
    return new Response(null, { status: 503 });
  });
}

describe("MindHeaven AI", () => {
  beforeEach(() => {
    localStorage.clear();
    act(() => useStore.setState({ conversations: [], activeId: null, voiceOn: false }));
    vi.stubGlobal("fetch", mockFetch());
  });
  afterEach(() => vi.unstubAllGlobals());

  it("asks the student to choose one of four counsellors", () => {
    render(<App />);
    expect(screen.getByText(/Who would you like to talk to today/)).toBeInTheDocument();
    for (const name of ["Dr. Maya Rao", "Arjun Mehta", "Dr. Elena Brooks", "Sam Okafor"]) {
      expect(screen.getAllByText(name).length).toBeGreaterThan(0);
    }
  });

  it("starts a conversation with the chosen counsellor and tracks emotion", async () => {
    render(<App />);
    await userEvent.click(screen.getByRole("button", { name: /Talk to Maya/ }));
    expect(screen.getAllByText(/I'm Dr. Maya/).length).toBeGreaterThan(0);
    await userEvent.type(screen.getByLabelText("Your message"), "I'm anxious about exams{enter}");
    expect(await screen.findByText(/what's the thought that comes with it/)).toBeInTheDocument();
    expect(screen.getByText(/Anxiety · 82%/)).toBeInTheDocument();
    const fetchMock = vi.mocked(fetch);
    const chatCall = fetchMock.mock.calls.find(([u]) => String(u).endsWith("/api/chat"))!;
    expect(JSON.parse(String(chatCall[1]!.body)).counsellor_id).toBe("maya");
  });

  it("keeps multiple conversations in the sidebar", async () => {
    render(<App />);
    await userEvent.click(screen.getByRole("button", { name: /Talk to Maya/ }));
    await userEvent.type(screen.getByLabelText("Your message"), "Exams are stressing me out{enter}");
    await screen.findByText(/what's the thought/);
    await userEvent.click(screen.getAllByRole("button", { name: /New conversation/ })[0]);
    await userEvent.click(screen.getByRole("button", { name: /Talk to Sam/ }));
    const nav = screen.getAllByRole("navigation", { name: "Conversations" })[0];
    expect(within(nav).getByText("Exams are stressing me out")).toBeInTheDocument();
    expect(within(nav).getByText("New chat with Sam")).toBeInTheDocument();
    expect(useStore.getState().conversations).toHaveLength(2);
  });

  it("shows crisis resources when the backend flags a crisis", async () => {
    vi.stubGlobal(
      "fetch",
      mockFetch({ ...chatResponse, crisis: true, resources: [{ name: "Tele-MANAS (India, 24x7)", contact: "14416 or 1-800-891-4416" }] }),
    );
    render(<App />);
    await userEvent.click(screen.getByRole("button", { name: /Talk to Elena/ }));
    await userEvent.type(screen.getByLabelText("Your message"), "help{enter}");
    expect(await screen.findByRole("alert")).toHaveTextContent("14416");
  });
});
