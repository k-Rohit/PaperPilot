import type { Metadata } from "next";
import { Footer } from "@/components/Footer";
import { Library } from "./Library";

export const metadata: Metadata = { title: "Library" };

export default function PapersPage() {
  return (
    <main className="flex flex-1 flex-col">
      <Library />
      <Footer />
    </main>
  );
}
