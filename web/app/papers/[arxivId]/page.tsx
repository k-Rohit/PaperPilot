import type { Metadata } from "next";
import { Footer } from "@/components/Footer";
import { PaperView } from "./PaperView";

export const metadata: Metadata = { title: "Paper" };

export default function PaperPage() {
  return (
    <main className="flex flex-1 flex-col">
      <PaperView />
      <Footer />
    </main>
  );
}
