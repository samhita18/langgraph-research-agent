"""The model must cite papers as [1], [2]... These helpers write that list and check the citations."""
import re

RULE = ("Cite the papers you rely on by number, like [2] or [1][3], after each claim about them. "
        "Use only the papers listed. If they don't support a point, don't make it. ")


def numbered(analyses) -> str:
    return "\n\n".join(f"[{i}] {a['title']}\nContributions: {'; '.join(a['contributions']) or 'not stated'}\n"
                       f"Methods: {', '.join(a['methods']) or 'not stated'}\n"
                       f"Limitations: {', '.join(a['limitations']) or 'not stated'}" for i, a in enumerate(analyses, 1))


def expand(text: str) -> str:
    """[1, 3] -> [1][3]"""
    return re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]", lambda m: "".join(f"[{n.strip()}]" for n in m[1].split(",")), text)


def check(text: str, n_papers: int):
    """Remove citations of papers that don't exist. Returns the text and how many were removed."""
    bad = [m for m in re.findall(r"\[(\d+)\]", expand(text)) if not 1 <= int(m) <= n_papers]
    cleaned = re.sub(r"\s?\[(\d+)\]", lambda m: m[0] if 1 <= int(m[1]) <= n_papers else "", expand(text))
    return cleaned, len(bad)
