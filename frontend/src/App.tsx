import { AnimatePresence, motion } from "framer-motion";
import { Menu, X } from "lucide-react";
import { useEffect, useState } from "react";
import { getHealth } from "./api";
import { ChatView } from "./components/ChatView";
import { CounsellorPicker } from "./components/CounsellorPicker";
import { Logo } from "./components/Logo";
import { Sidebar } from "./components/Sidebar";
import { SpeakerProvider } from "./hooks/SpeakerContext";
import { useActiveConversation } from "./store";
import type { Health } from "./types";

function Shell() {
  const conversation = useActiveConversation();
  const [drawer, setDrawer] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  const menuButton = (
    <button
      className="grid h-10 w-10 place-items-center rounded-xl text-ink hover:bg-mist lg:hidden"
      onClick={() => setDrawer(true)}
      aria-label="Open conversations"
    >
      <Menu size={20} />
    </button>
  );

  return (
    <div className="grid h-full grid-cols-1 lg:grid-cols-[290px_minmax(0,1fr)]">
      <div className="hidden min-h-0 lg:block">
        <Sidebar />
      </div>

      <AnimatePresence>
        {drawer && (
          <>
            <motion.div
              className="fixed inset-0 z-30 bg-ink/20 backdrop-blur-[2px] lg:hidden"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setDrawer(false)}
            />
            <motion.div
              className="fixed inset-y-0 left-0 z-40 w-[85%] max-w-[300px] lg:hidden"
              initial={{ x: "-100%" }}
              animate={{ x: 0 }}
              exit={{ x: "-100%" }}
              transition={{ type: "spring", damping: 30, stiffness: 300 }}
            >
              <Sidebar onNavigate={() => setDrawer(false)} />
              <button className="absolute right-3 top-5 rounded-lg p-1.5 text-soft hover:bg-mist" onClick={() => setDrawer(false)} aria-label="Close">
                <X size={18} />
              </button>
            </motion.div>
          </>
        )}
      </AnimatePresence>

      <main className="flex min-h-0 flex-col">
        {health && health.llm_mode !== "gemini" && (
          <div className="border-b border-line bg-brand-soft px-4 py-2 text-center text-[12.5px] text-ink">
            {health.llm_mode === "static-demo"
              ? "Preview: this page runs without the backend, so replies are sample text and voices use your browser. The full app uses RoBERTa, Gemini 2.5 Pro and ElevenLabs."
              : "Demo mode: add a GEMINI_API_KEY on the server for real AI replies."}
          </div>
        )}
        {conversation ? (
          <div className="min-h-0 flex-1">
            <ChatView conversation={conversation} header={menuButton} />
          </div>
        ) : (
          <>
            <div className="flex items-center gap-2 border-b border-line bg-white px-4 py-3 lg:hidden">
              {menuButton}
              <Logo />
            </div>
            <div className="min-h-0 flex-1">
              <CounsellorPicker />
            </div>
          </>
        )}
      </main>
    </div>
  );
}

export default function App() {
  return (
    <SpeakerProvider>
      <Shell />
    </SpeakerProvider>
  );
}
