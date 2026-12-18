import type { Metadata } from "next";
import { Suspense } from "react";
import { RequireAuth } from "@/components/RequireAuth";
import { ChatApp } from "./ChatApp";

export const metadata: Metadata = { title: "Research chat" };

export default function ChatPage() {
  // /ask and /agentic_ask both 401 anonymously, so ask for a session up front
  // rather than letting the first question fail.
  return (
    <RequireAuth>
      <Suspense fallback={<div className="flex-1" />}>
        <ChatApp />
      </Suspense>
    </RequireAuth>
  );
}
