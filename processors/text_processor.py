"""Text processing utilities for cleaning and extracting keywords."""

import re


def extract_keywords(text):
    """Extract unique keywords (4+ letter words) from text.

    Returns up to 10 unique keywords in order of first appearance.
    """
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text)
    words = [word.lower() for word in words]

    unique_words = []
    for word in words:
        if word not in unique_words:
            unique_words.append(word)

    return unique_words[:10]


def clean_text(text):
    """Clean and normalize input text.

    - Strips leading/trailing whitespace
    - Collapses multiple whitespace/newlines into single spaces
    - Removes non-printable control characters
    """
    text = text.strip()

    # Remove non-printable control characters (keep newlines and tabs)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

    # Collapse multiple blank lines into a single newline
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Collapse multiple spaces/tabs into a single space
    text = re.sub(r'[^\S\n]+', ' ', text)

    return text