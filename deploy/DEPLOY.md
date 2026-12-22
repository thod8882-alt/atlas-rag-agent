# Put Atlas online as a free Hugging Face Space

The Space runs Atlas in public demo mode (`ATLAS_DEMO=1`). Anyone with the link can ask questions
about the bundled guides. Nothing from your own library, uploads, chats, feedback, tests or `.env`
is included. `deploy/build_bundle.py` copies only an allow-listed set of files and refuses to build
if it finds a key, a database or a private folder.

## What you need

- A free Hugging Face account: <https://huggingface.co/join>.
- About 10 minutes. The first build then takes roughly 10 to 20 minutes, because the Space
  downloads BGE-M3 and the reranker (about 1.1 GB, pinned and checked against their SHA-256).

## Steps

1. **Create the Space.** Open <https://huggingface.co/new-space>. Name it (for example `atlas-demo`),
   pick **Docker** as the SDK with the **Blank** template, choose the free **CPU basic** hardware
   and **Public** visibility, then click **Create Space**.
2. **Create a token.** Open <https://huggingface.co/settings/tokens> and click **Create new token**.
   A fine-grained token with write access to that one Space is safest. Copy it, but never paste
   it into Atlas, `.env` or any file in this repository.
3. **Build the bundle** in the Atlas folder:

   ```powershell
   .venv\Scripts\python.exe deploy\build_bundle.py
   ```

   It prints every file it will publish (about 90 files, under 1 MB) into `output\space-bundle\`.
4. **Install the Hugging Face tool** in its own small environment, outside Atlas's `.venv`:

   ```powershell
   py -m venv output\hf-cli
   output\hf-cli\Scripts\python.exe -m pip install -U huggingface_hub
   output\hf-cli\Scripts\hf.exe auth login
   ```

   Paste the token when it asks. Answer **n** to "add token as git credential".
5. **Upload** (replace `YOUR-NAME`):

   ```powershell
   output\hf-cli\Scripts\hf.exe upload YOUR-NAME/atlas-demo output\space-bundle . --repo-type space --exclude ".atlas-space-bundle"
   ```

   Using `hf upload` rather than `git push` matters: Hugging Face refuses binary files (the icons and
   the guard model) unless they are stored with Xet/LFS, and `hf upload` does that for you.
6. **Wait for the build.** The Space page shows *Building*, then *Running*. Your public link is
   `https://huggingface.co/spaces/YOUR-NAME/atlas-demo`. The app itself is served at
   `https://YOUR-NAME-atlas-demo.hf.space`.
7. **Check it.** Choose **My files** and ask "How do I craft a bed in Minecraft?". The answer should
   quote `Game guides/minecraft.md`.

## Optional settings

Set these on the Space under **Settings → Variables and secrets**. They take effect after a restart.

| Name | Kind | When to use it |
| --- | --- | --- |
| `GEMINI_API_KEY` | Secret | Turns on Chat with Gemini. Anyone on the internet can then spend your quota, so set a spending cap on the key in Google AI Studio first. Without it, Chat explains that only My files works. |
| `ATLAS_PROXY_HOPS` | Variable | Default `1`. If every visitor seems to share one rate limit ("Too many questions" for everyone), set it to `2`. |
| `ATLAS_ALLOWED_HOSTS` | Variable | Default: the Space's own host name (`SPACE_HOST`). Add a custom domain here, comma-separated. If the page only shows "Forbidden host", set it to `*` to diagnose, then put the real host back. |
| `ATLAS_DEMO_ASKS_PER_MINUTE` | Variable | Questions per visitor per minute. Default `10`. |
| `ATLAS_DEMO_CONCURRENT` | Variable | Answers worked on at once (1 to 8). Default `2`, which suits the free 2-CPU hardware. |

## Updating the Space

Rebuild the bundle and upload again (steps 3 and 5). Add `--delete "*"` to the upload command to
remove files you have deleted locally. The Space rebuilds by itself.

## Good to know

- **Free Spaces sleep** after about 48 hours without visitors. The next visitor wakes the Space, which
  takes a minute or two.
- **Chats are temporary.** Each browser tab gets its own chats, kept in memory for at most two idle
  hours. A restart or rebuild clears them all. Nothing visitors type is written to disk.
- **What visitors can't do:** upload or delete files, use Web mode, PC search, feedback, notes,
  metrics or any command except `/help`. Those routes return 404.
- **What is public:** the Space's files, including Atlas's source code and the eight bundled guides
  listed in `rag_agent/web/demo.py` (`PUBLIC_SOURCES`).
- **To take it down,** open the Space's **Settings** and either pause it or delete it.

## Try demo mode on your own PC first

```powershell
$env:ATLAS_DEMO = "1"; $env:ATLAS_DEMO_DIR = "output\demo-local"; $env:ATLAS_ALLOWED_HOSTS = "localhost"
.venv\Scripts\python.exe -m rag_agent.web.demo index
.venv\Scripts\python.exe -m rag_agent.web.demo serve --port 7860
```

Then open <http://localhost:7860>. This uses a separate folder, so your own library is untouched.
Close the terminal or press Ctrl+C to stop it.
