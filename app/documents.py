"""Load the policy Markdown files and split them into sections and citable lines.

Splitting rule: one chunk per top-level section (`## 4. Accommodation`). Each
section is further broken into "units" (one bullet, or one sentence of a
paragraph). A unit is the smallest thing the assistant can cite, and its text is
copied verbatim from the source file, so quotes in API answers always match.
"""
import re
from dataclasses import dataclass
from pathlib import Path

SECTION_RE = re.compile(r"^##\s+(\d+)\.\s*(.+?)\s*$")
TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")
CODE_RE = re.compile(r"Policy\s+([A-Z]+-\d+)")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z*])")


@dataclass(frozen=True)
class Unit:
    doc_id: str
    section: str
    index: int  # 1-based position inside the section
    text: str  # verbatim from the file (bullet marker removed)


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    doc_title: str
    policy_code: str
    section: str
    heading: str
    units: tuple[Unit, ...]

    @property
    def key(self) -> str:
        return f"{self.doc_id}#{self.section}"

    @property
    def body(self) -> str:
        return " ".join(u.text for u in self.units)

    @property
    def search_text(self) -> str:
        """Text used for retrieval: titles and headings help match topics."""
        return f"{self.doc_title}. {self.heading}. {self.body}"


def _split_units(doc_id: str, section: str, lines: list[str]) -> tuple[Unit, ...]:
    units: list[Unit] = []
    for line in lines:
        text = line[2:] if line.startswith("- ") else line
        for sentence in SENTENCE_SPLIT.split(text):
            sentence = sentence.strip()
            if sentence:
                units.append(Unit(doc_id, section, len(units) + 1, sentence))
    return tuple(units)


def parse_document(path: Path) -> list[Chunk]:
    doc_id = path.stem
    title, code = doc_id, ""
    chunks: list[Chunk] = []
    current: tuple[str, str] | None = None
    body: list[str] = []

    def flush() -> None:
        if current and body:
            number, heading = current
            chunks.append(
                Chunk(doc_id, title, code, number, heading, _split_units(doc_id, number, body))
            )

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line.strip() or line.startswith(">"):
            continue  # blank lines and the "fictional document" banner
        section = SECTION_RE.match(line)
        if section:
            flush()
            current, body = (section.group(1), section.group(2)), []
            continue
        if current is None:
            if (m := TITLE_RE.match(line)) and not line.startswith("##"):
                title = m.group(1)
            elif (m := CODE_RE.search(line)):
                code = m.group(1)
            continue
        body.append(line.strip())
    flush()
    # Chunks are built after the header is read, so title/code are final here.
    return chunks


def load_chunks(policies_dir: Path) -> list[Chunk]:
    files = sorted(policies_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md policy files found in {policies_dir}")
    chunks: list[Chunk] = []
    for path in files:
        chunks.extend(parse_document(path))
    return chunks
