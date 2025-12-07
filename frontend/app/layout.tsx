import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Andx Xore | Intelligence Layer",
  description: "Advanced Crypto Market Intelligence",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head>
        <link href="https://api.fontshare.com/v2/css?f[]=satoshi@400,500,700&f[]=rajdhani@400,500,600,700&display=swap" rel="stylesheet" />
      </head>
      <body>{children}</body>
    </html>
  );
}
