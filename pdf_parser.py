from pypdf import PdfReader

def extract_pdf_text(pdf_file_path):
    """
    Extracts text page-by-page from a PDF file using pypdf.
    """
    try:
        reader = PdfReader(pdf_file_path)
        text = ""
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n--- Page {i+1} ---\n" + page_text
        return text.strip()
    except Exception as e:
        print(f"Error extracting PDF text: {e}")
        return ""

def chunk_text(text, chunk_size=500, chunk_overlap=50):
    """
    Splits text into chunks of roughly `chunk_size` characters,
    with an overlap of `chunk_overlap` characters, attempting to split at word boundaries.
    """
    if not text:
        return []
    
    # Normalize whitespace
    text = " ".join(text.split())
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        
        # If we aren't at the end of the text, try to find a space character to split on
        if end < text_len:
            # Look backwards for a space character up to 10% of chunk size
            lookback = min(50, chunk_size // 10)
            space_idx = text.rfind(" ", end - lookback, end)
            if space_idx != -1:
                end = space_idx
                
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        start = end - chunk_overlap
        # Prevent infinite loops if progress is not made
        if start >= end:
            start = end
            
    return chunks
