import type { Metadata } from "next";
import { Geist } from "next/font/google";
import "./globals.css";

const geist = Geist({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Proviso: contract review with the clause behind every finding",
  description:
    "Proviso reviews commercial contracts for small businesses. It shows the exact clause behind each finding, or says it could not find one.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={geist.className}>
      <body className="bg-bg text-text antialiased">{children}</body>
    </html>
  );
}
