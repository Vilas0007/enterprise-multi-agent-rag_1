import re


def clean_text(text: str) -> str:
    """
    Clean extracted document text.

    - Remove null characters.
    - Normalize line endings.
    - Remove unnecessary spaces and tabs.
    - Remove excessive blank lines.
    - Remove leading and trailing whitespace.
    """

    if not text:
        return ""

    # Remove null characters.
    text = text.replace("\x00", "")

    # Normalize Windows and old Mac line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Replace tabs with spaces.
    text = text.replace("\t", " ")

    # Replace multiple spaces with one space.
    text = re.sub(r" {2,}", " ", text)

    # Remove spaces at the beginning and end of each line.
    lines = []

    for line in text.split("\n"):
        lines.append(line.strip())

    text = "\n".join(lines)

    # Replace three or more newlines with two newlines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove whitespace at the beginning and end.
    return text.strip()
