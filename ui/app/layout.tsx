import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Wearable Arrhythmia ECG (Research Demo)",
  description:
    "Research demonstration on synthetic data, not for diagnostic or clinical use.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="w-full bg-amber-100 text-amber-900 text-center text-xs py-2 px-4 border-b border-amber-300">
          <strong>Non-clinical disclaimer:</strong> Research demonstration on
          synthetic data, NOT for diagnostic or clinical use.
        </div>
        {children}
      </body>
    </html>
  );
}
