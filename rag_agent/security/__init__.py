"""Attack resistance for text that reaches Atlas: library passages, synced data and questions.

normalize: undo common obfuscation (invisible characters, look-alike letters, spacing, leetspeak,
base64, rot13) so rules and the learned model see what a reader or a language model would see.
rules: high-precision patterns for injected instructions, exfiltration and credentials.
model: a small hashed character n-gram logistic regression trained by train_guard.py.
guard: combines them behind the ATLAS_GUARD setting; evidence.safe_text calls it.
redteam: runs evals/security through the offline pipeline in a temporary library.
"""
