import re
from typing import List

from schemas import PolicyChunk


SECTION_PATTERN = re.compile(r"^(#{1,6}\s+.+|Section\s+\d+.*)", re.IGNORECASE)
CLAUSE_PATTERN = re.compile(r"^(\d+(\.\d+)*(\([a-zA-Z]\))?)\s+(.+)")
BULLET_PATTERN = re.compile(r"^[-•]\s+(.+)")


def clean_text(text: str) -> str:
    """
    Basic cleanup: remove extra spaces, normalize lines
    """
    text = text.replace("\r", "")
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join([line for line in lines if line])


def split_into_lines(text: str) -> List[str]:
    return text.split("\n")


def split_document_into_sections(document_text: str) -> List[str]:
    """
    Split a policy document into section-sized blocks.
    Clause-level chunking remains the extraction unit, but section splitting is
    useful for progress reporting and future orchestration.
    """
    text = clean_text(document_text)
    if not text:
        return []

    lines = split_into_lines(text)
    sections: List[str] = []
    current_section_lines: List[str] = []

    for line in lines:
        if is_section(line) and current_section_lines:
            sections.append("\n".join(current_section_lines))
            current_section_lines = [line]
            continue

        current_section_lines.append(line)

    if current_section_lines:
        sections.append("\n".join(current_section_lines))

    return sections


def is_section(line: str) -> bool:
    return bool(SECTION_PATTERN.match(line))


def is_clause(line: str) -> bool:
    return bool(CLAUSE_PATTERN.match(line))


def is_bullet(line: str) -> bool:
    return bool(BULLET_PATTERN.match(line))


def extract_clause_id(line: str) -> str:
    """
    Extract clause identifier like:
    2.2(c) or 3.1 or 1
    """
    match = CLAUSE_PATTERN.match(line)
    if match:
        return match.group(1)
    return ""


def extract_clause_text(line: str) -> str:
    match = CLAUSE_PATTERN.match(line)
    if match:
        return match.group(4)
    return line


def extract_bullet_text(line: str) -> str:
    match = BULLET_PATTERN.match(line)
    if match:
        return match.group(1)
    return line


def chunk_policy(text: str) -> List[PolicyChunk]:
    """
    Main function:
    Convert raw policy text into structured PolicyChunk objects.
    """

    text = clean_text(text)
    lines = split_into_lines(text)

    chunks: List[PolicyChunk] = []

    current_section = "Unknown Section"
    clause_counter = 1

    for line in lines:
        if is_section(line):
            current_section = line.strip()
            continue

        # Numbered clause
        if is_clause(line):
            clause_id = extract_clause_id(line)
            clause_text = extract_clause_text(line)

            chunks.append(
                PolicyChunk(
                    source_clause=f"{clause_id}",
                    section_title=current_section,
                    text=clause_text,
                )
            )
            continue

        # Bullet point
        if is_bullet(line):
            bullet_text = extract_bullet_text(line)

            chunks.append(
                PolicyChunk(
                    source_clause=f"{current_section}-B{clause_counter}",
                    section_title=current_section,
                    text=bullet_text,
                )
            )
            clause_counter += 1
            continue

        # Fallback: treat as free text clause
        if line:
            chunks.append(
                PolicyChunk(
                    source_clause=f"{current_section}-L{clause_counter}",
                    section_title=current_section,
                    text=line,
                )
            )
            clause_counter += 1

    return chunks


def load_policy_file(file_path: str) -> str:
    """
    Load policy file (txt / md)
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    # quick test
    sample_text = """
    Section 2: Three Way Match

    2.1 Invoice amount must match PO amount
    2.2(c) Escalate if invoice exceeds PO by >= 10%

    - GSTIN must be valid
    - PAN must match GSTIN
    """

    chunks = chunk_policy(sample_text)

    for c in chunks:
        print(c.model_dump())
