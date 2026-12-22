---
title: Atlas RAG Demo
emoji: 📚
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Ask the bundled guides; every answer cites its quotes
---

# Atlas — public demo

Atlas answers questions from documents and shows the exact quote and file behind every answer.
This demo runs Atlas's offline pipeline: BGE-M3 search, a cross-encoder reranker, a prompt-injection
guard and verbatim quote checking. It reads only a small set of bundled guides (Atlas's own help,
FAQ and glossary, and three short game guides).

What visitors can do: ask questions in **My files** (English or Vietnamese), open citations, ask
follow-ups, use `/help`, and do quick calculations in **Chat**.

What is off in this demo: uploads, the LangChain web mode, PC search, feedback, notes and every
command except `/help`. Chats live in your browser tab only and disappear after two idle hours or
a restart; nothing you type is saved to disk. Each visitor can ask about 10 questions a minute.

Chat with Gemini works only if the Space owner adds a `GEMINI_API_KEY` secret. If you do that, set a
spending cap on the key in Google AI Studio first, because anyone on the internet can use this page.
