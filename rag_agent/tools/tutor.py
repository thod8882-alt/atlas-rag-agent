"""Opt-in bilingual practice with per-skill progress in a single-user library."""

from __future__ import annotations

import json
import random
import re
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_agent.knowledge.library import Library


_HELP = (
    "Start /tutor math or /tutor linear algebra. Tiếng Việt dùng /tutor toán hoặc /tutor đại số tuyến tính.\n"
    "Try /tutor hint, /tutor answer 12, /tutor answer 4,6 or /tutor status. "
    "Starting a topic saves progress in this library across chats. "
    "Use /tutor reset to clear the active topic's practice record. Chat history is separate."
)
_TOPICS = {
    "math": ("math", False),
    "toán": ("math", True),
    "linear algebra": ("linear algebra", False),
    "đại số tuyến tính": ("linear algebra", True),
}
_SKILLS = {
    "math": (("Addition", "Phép cộng"), ("Multiplication", "Phép nhân"), ("Equations", "Phương trình")),
    "linear algebra": (
        ("Vector addition", "Cộng vectơ"),
        ("Dot product", "Tích vô hướng"),
        ("Matrix × vector", "Ma trận × vectơ"),
    ),
}


@dataclass
class Skill:
    attempts: int = 0
    correct: int = 0
    mastery: int = 0


@dataclass
class Practice:
    topic: str
    vi: bool
    current: int
    skills: list[Skill]

    def label(self, index: int) -> str:
        return _SKILLS[self.topic][index][int(self.vi)]

    def status(self) -> str:
        name = next(label for label, pair in _TOPICS.items() if pair == (self.topic, self.vi))
        title = "Số câu đúng và mức thành thạo" if self.vi else "Correct answers and mastery"
        lines = [f"{title} • {name}"]
        for i, skill in enumerate(self.skills):
            lines.append(f"{self.label(i)}  {skill.correct}/{skill.attempts}  •  {skill.mastery}/3")
        return "\n".join(lines)

    def record(self, correct: bool) -> None:
        skill = self.skills[self.current]
        skill.attempts += 1
        skill.correct += int(correct)
        skill.mastery = min(3, max(0, skill.mastery + (1 if correct else -1)))
        # Retry missed skills immediately. After success, favor gaps and less-practiced skills.
        if correct:
            self.current = min(
                range(len(self.skills)),
                key=lambda i: (self.skills[i].mastery, self.skills[i].attempts),
            )


@dataclass(frozen=True)
class Exercise:
    question: str
    answer: tuple[int, ...]
    hint: str
    worked: str


def _exercise(practice: Practice) -> Exercise:
    """Regenerate the pending exercise from progress, without storing student answers."""
    index, vi = practice.current, practice.vi
    skill = practice.skills[index]
    level = min(skill.mastery, 2)
    rng = random.Random(f"{practice.topic}/{index}/{skill.attempts}/{level}")
    if practice.topic == "math":
        low, high = ((1, 9), (10, 25), (26, 99))[level]
        a, b = (7, 5) if skill.attempts == 0 else (rng.randint(low, high), rng.randint(low, high))
        if index == 0:
            hint = "Tách số thứ hai và cộng từng phần." if vi else "Split the second number and add in steps."
            part = 10 - a % 10 if 10 - a % 10 < b else b // 2
            worked = f"({a} + {part}) + {b-part} = {a+part} + {b-part} = {a+b}"
            return Exercise(f"{a} + {b} = ?", (a + b,), hint, worked)
        if index == 1:
            hint = "Tách một thừa số, nhân từng phần rồi cộng." if vi else "Split a factor, multiply the parts and add."
            part = b // 2
            return Exercise(
                f"{a} × {b} = ?", (a * b,), hint, f"{a} × {part} + {a} × {b-part} = {a*part} + {a*(b-part)} = {a*b}"
            )
        hint = "Trừ ở hai vế để tìm x." if vi else "Subtract the same amount from both sides to isolate x."
        return Exercise(f"x + {b} = {a+b}.  x = ?", (a,), hint, f"x = {a+b} − {b} = {a}")

    low, high = ((1, 5), (-6, 6), (-15, 15))[level]
    if skill.attempts:
        a, b, c, d, x, y = (rng.randint(low, high) for _ in range(6))
    else:
        a, b, c, d, x, y = 1, 2, 3, 4, 2, 1
    if index == 0:
        hint = "Cộng các tọa độ tương ứng." if vi else "Add first coordinates together, then second coordinates."
        return Exercise(
            f"({a}, {b}) + ({c}, {d}) = ?", (a+c, b+d), hint,
            f"({a} + {c}, {b} + {d}) = ({a+c}, {b+d})",
        )
    if index == 1:
        hint = "Nhân các cặp tọa độ rồi cộng lại." if vi else "Multiply matching coordinates and add both products."
        return Exercise(
            f"({a}, {b}) · ({c}, {d}) = ?", (a*c + b*d,), hint,
            f"{a} × {c} + {b} × {d} = {a*c} + {b*d} = {a*c + b*d}",
        )
    hint = "Tính tích vô hướng của từng hàng với vectơ." if vi else "Take the dot product of each row with the vector."
    first, second = a*x + b*y, c*x + d*y
    return Exercise(
        f"[[{a}, {b}], [{c}, {d}]] × [{x}, {y}]ᵀ = ?", (first, second), hint,
        f"[{a} × {x} + {b} × {y}, {c} × {x} + {d} × {y}]ᵀ = [{first}, {second}]ᵀ",
    )


def _prompt(practice: Practice) -> str:
    item = _exercise(practice)
    skill = practice.skills[practice.current]
    label = "Cấp" if practice.vi else "Level"
    example = "x,y" if len(item.answer) == 2 else "x"
    usage = f"/tutor trả lời {example}  •  /tutor gợi ý" if practice.vi else f"/tutor answer {example}  •  /tutor hint"
    return (
        f"{practice.label(practice.current)} • {label} {min(3, skill.mastery+1)}/3\n"
        f"{item.question}\n{usage}"
    )


def _grade(practice: Practice, raw: str) -> str:
    item = _exercise(practice)
    vi = practice.vi
    if (raw.startswith("(") and raw.endswith(")")) or (raw.startswith("[") and raw.endswith("]")):
        raw = raw[1:-1].strip()
    parts = re.split(r"\s*,\s*|\s+", raw.replace("−", "-"))
    if len(parts) != len(item.answer) or any(not re.fullmatch(r"[+-]?[0-9]{1,10}", n) for n in parts):
        if len(item.answer) == 2:
            return "Dùng /tutor trả lời x,y với hai số nguyên." if vi else "Use /tutor answer x,y with two integers."
        return "Dùng /tutor trả lời x với một số nguyên." if vi else "Use /tutor answer x with one integer."
    correct = tuple(map(int, parts)) == item.answer
    label = practice.label(practice.current)
    skill = practice.skills[practice.current]
    practice.record(correct)
    if correct:
        feedback = "Đúng!" if vi else "Correct!"
    else:
        correction = "Cách giải" if vi else "Worked solution"
        retry = "Hãy thử lại cùng kỹ năng này." if vi else "Let's practice that skill again."
        feedback = f"{correction} • {item.hint}\n{item.worked}\n{retry}"
    mastery = "Mức thành thạo" if vi else "Mastery"
    return f"{feedback}\n{label} • {mastery} {skill.mastery}/3\n\n{_prompt(practice)}"


def teach(question: str, library: Library | None = None) -> str | None:
    """Only an explicit topic starts tracking. State is shared across the library's chats."""
    parts = question.strip().split(maxsplit=1)
    if not parts or parts[0].casefold() != "/tutor":
        return None
    if len(parts) == 1 or library is None:
        return _HELP
    action = " ".join(unicodedata.normalize("NFC", parts[1]).casefold().split())
    choice = _TOPICS.get(action)
    answer = re.fullmatch(r"(?:answer|trả lời)(?: (.*))?", action)
    if not choice and not answer and action not in {"hint", "gợi ý", "status", "tiến độ", "reset", "đặt lại"}:
        return _HELP

    with closing(sqlite3.connect(library.db_path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        if choice:
            db.execute("""
                CREATE TABLE IF NOT EXISTS tutor_progress (
                    topic TEXT PRIMARY KEY, vi INTEGER NOT NULL, current_skill INTEGER NOT NULL,
                    scores TEXT NOT NULL, active INTEGER NOT NULL
                )
            """)
            topic, vi = choice
            row = db.execute("SELECT * FROM tutor_progress WHERE topic=?", (topic,)).fetchone()
            db.execute("UPDATE tutor_progress SET active=0 WHERE active=1")
        else:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tutor_progress'").fetchone():
                return _HELP
            row = db.execute("SELECT * FROM tutor_progress WHERE active=1").fetchone()
            if row is None:
                return _HELP
            topic, vi = row["topic"], bool(row["vi"])
        if action in {"reset", "đặt lại"}:
            db.execute("DELETE FROM tutor_progress WHERE topic=?", (topic,))
            return (
                "Đã xóa tiến độ chủ đề này. Lịch sử trò chuyện vẫn còn." if vi
                else "Practice progress cleared for this topic. Chat history is unchanged."
            )
        if row is None:
            practice = Practice(topic, vi, 0, [Skill() for _ in _SKILLS[topic]])
        else:
            scores = [Skill(**s) for s in json.loads(row["scores"])]
            practice = Practice(topic, vi, row["current_skill"], scores)
        if action in {"status", "tiến độ"}:
            return f"{practice.status()}\n\n{_prompt(practice)}"
        if action in {"hint", "gợi ý"}:
            return f"{_exercise(practice).hint}\n\n{_prompt(practice)}"
        reply = _grade(practice, answer[1] or "") if answer else _prompt(practice)
        db.execute("""
            INSERT INTO tutor_progress(topic, vi, current_skill, scores, active) VALUES (?, ?, ?, ?, 1)
            ON CONFLICT(topic) DO UPDATE SET vi=excluded.vi, current_skill=excluded.current_skill,
                scores=excluded.scores, active=1
        """, (topic, vi, practice.current, json.dumps([asdict(s) for s in practice.skills])))
        return reply
