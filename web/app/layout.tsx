import type { Metadata } from "next";
import "./globals.css";
import { Nav } from "@/components/Nav";
import { Footer } from "@/components/Footer";

export const metadata: Metadata = {
  title: "Adapt or Fade — NBA Longevity Model",
  description:
    "A machine-learning model that predicts whether NBA players will THRIVE, SURVIVE, or FADE after age 35 — and an economic reading of why.",
  metadataBase: new URL("https://adapt-or-fade.vercel.app"),
  openGraph: {
    title: "Adapt or Fade — NBA Longevity Model",
    description:
      "THRIVE, SURVIVE, or FADE: a 78.8% accurate ML model for NBA career longevity, with an economics lens.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap"
        />
      </head>
      <body className="min-h-screen font-sans">
        <Nav />
        <main className="relative z-10">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
