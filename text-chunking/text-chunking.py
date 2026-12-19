def text_chunking(tokens: list, chunk_size: int, overlap: int) -> list:
    """
    Returns fixed-size token chunks with the requested overlap.
    """
    # Write code here
    step = chunk_size - overlap
    chunks = []
    start = 0

    while start < len(tokens):
        chunks.append(tokens[start : start + chunk_size])
        if start + chunk_size >= len(tokens):
            break
        start += step

    return chunks