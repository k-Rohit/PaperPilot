import type { Metadata } from "next";
import { Suspense } from "react";
import { ChatApp } from "./ChatApp";

export const metadata: Metadata = { title: "Research chat" };

export default function ChatPage() {
  return (
    <Suspense fallback={<div className="flex-1" />}>
      <ChatApp />
    </Suspense>
  );
}
