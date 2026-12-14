from pypdf import PdfReader

CHUNK_SIZE = 800   # characters per chunk
OVERLAP = 150      # characters shared between neighbouring chunks


def split_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """Cut a long text into overlapping pieces."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_chunks(pdf_path):
    """Return a list of {"text": ..., "page": ...} for the whole book."""
    reader = PdfReader(pdf_path)
    all_chunks = []
    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        # Remove broken characters (some math symbols) that crash embedding
        text = text.encode("utf-8", errors="ignore").decode("utf-8")
        if len(text) < 50:          # skip blank / picture-only pages
            continue
        for piece in split_text(text):
            all_chunks.append({"text": piece, "page": page_index + 1})
    return all_chunks


if __name__ == "__main__":
    chunks = load_chunks("ml_book.pdf")
    print("Total chunks:", len(chunks))
    print("\nExample chunk from page", chunks[100]["page"])
    print(chunks[100]["text"])