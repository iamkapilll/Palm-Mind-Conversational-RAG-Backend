from typing import Literal


ChunkingStrategy = Literal["fixed", "recursive"]

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


def fixed_size_chunking(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into fixed-size chunks with overlap."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    chunks: list[str] = []

    step = chunk_size - chunk_overlap

    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size].strip()

        if chunk:
            chunks.append(chunk)

        if start + chunk_size >= len(text):
            break

    return chunks


def recursive_chunking(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = 0,
) -> list[str]:
    """Split text recursively using natural text separators."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    chunk_limit = chunk_size - chunk_overlap

    separators = ["\n\n", "\n", ". ", " ", ""]

    def split_recursively(
        current_text: str,
        separator_index: int,
    ) -> list[str]:

        if len(current_text) <= chunk_limit:
            return [current_text.strip()]

        if separator_index >= len(separators):
            return [
                current_text[index:index + chunk_limit].strip()
                for index in range(0, len(current_text), chunk_limit)
                if current_text[index:index + chunk_limit].strip()
            ]

        separator = separators[separator_index]

        if separator == "":
            return [
                current_text[index:index + chunk_limit].strip()
                for index in range(0, len(current_text), chunk_limit)
                if current_text[index:index + chunk_limit].strip()
            ]

        parts = current_text.split(separator)

        if len(parts) == 1:
            return split_recursively(
                current_text,
                separator_index + 1,
            )

        chunks: list[str] = []
        current_chunk = ""

        for part in parts:
            candidate = (
                part
                if not current_chunk
                else current_chunk + separator + part
            )

            if len(candidate) <= chunk_limit:
                current_chunk = candidate
                continue

            if current_chunk.strip():
                chunks.extend(
                    split_recursively(
                        current_chunk + separator,
                        separator_index + 1,
                    )
                )

            current_chunk = part

        if current_chunk.strip():
            chunks.extend(
                split_recursively(
                    current_chunk,
                    separator_index + 1,
                )
            )

        return chunks

    chunks = [
        chunk
        for chunk in split_recursively(text, 0)
        if chunk.strip()
    ]

    if chunk_overlap:
        chunks = [
            chunk if index == 0 else chunks[index - 1][-chunk_overlap:] + chunk
            for index, chunk in enumerate(chunks)
        ]

    return chunks


def chunk_text(
    text: str,
    strategy: ChunkingStrategy,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Chunk text using the selected strategy."""

    if strategy == "fixed":
        return fixed_size_chunking(text, chunk_size, chunk_overlap)

    if strategy == "recursive":
        return recursive_chunking(text, chunk_size, chunk_overlap)

    raise ValueError(f"Unsupported chunking strategy: {strategy}")
