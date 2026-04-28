"""Debug script to test PDF loading step by step"""
import sys
from pathlib import Path

# Test 1: Check if PDF file exists
pdf_path = Path('data/uploads/company_policy.pdf')
print(f"=== TEST 1: File Exists ===")
print(f"Checking: {pdf_path.absolute()}")
print(f"Exists: {pdf_path.exists()}")
print(f"Size: {pdf_path.stat().st_size if pdf_path.exists() else 'N/A'} bytes")
print()

if not pdf_path.exists():
    print("ERROR: PDF file not found!")
    sys.exit(1)

# Test 2: Try PyMuPDF extraction
print(f"=== TEST 2: PyMuPDF Extraction ===")
try:
    import fitz
    doc = fitz.open(str(pdf_path))
    print(f"Total pages: {len(doc)}")
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        print(f"Page {page_num}: {len(text)} characters")
        if text.strip():
            print(f"  Preview: {text[:200]}")
        else:
            print(f"  WARNING: No text extracted!")
            
            # Try different extraction methods
            print(f"  Trying text extraction method 'text'...")
            text_alt = page.get_text("text")
            print(f"    Result: {len(text_alt)} chars")
            
            # Check if page has images (might be scanned)
            images = page.get_images()
            print(f"  Images on page: {len(images)}")
    
    doc.close()
    print()
except Exception as e:
    print(f"ERROR in PyMuPDF: {e}")
    import traceback
    traceback.print_exc()
    print()

# Test 3: Try our loader
print(f"=== TEST 3: Our PDFLoaderService ===")
try:
    from src.ingestion.loaders import PDFLoaderService
    loader = PDFLoaderService()
    documents = loader.load_pdf(pdf_path)
    print(f"Loaded documents: {len(documents)}")
    for i, doc in enumerate(documents):
        print(f"Doc {i}: {len(doc.page_content)} chars")
        if doc.page_content.strip():
            print(f"  Preview: {doc.page_content[:200]}")
        print(f"  Metadata: {doc.metadata}")
    print()
except Exception as e:
    print(f"ERROR in PDFLoaderService: {e}")
    import traceback
    traceback.print_exc()
    print()

# Test 4: Try chunking
print(f"=== TEST 4: Chunking ===")
try:
    from src.ingestion.loaders import PDFLoaderService
    from src.ingestion.chunker import DocumentChunker
    
    loader = PDFLoaderService()
    documents = loader.load_pdf(pdf_path)
    
    print(f"Input documents: {len(documents)}")
    total_chars = sum(len(d.page_content) for d in documents)
    print(f"Total characters: {total_chars}")
    
    chunker = DocumentChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.split_documents(documents)
    
    print(f"Output chunks: {len(chunks)}")
    if chunks:
        for i, chunk in enumerate(chunks[:3]):
            print(f"Chunk {i}: {len(chunk.page_content)} chars")
            print(f"  Preview: {chunk.page_content[:100]}")
    else:
        print("WARNING: No chunks created!")
        
        # Test with dummy data
        print("\nTesting chunker with dummy data...")
        
        class DummyDoc:
            def __init__(self, content):
                self.page_content = content
                self.metadata = {'test': True}
        
        dummy_docs = [DummyDoc("This is a test document with enough content to be chunked. " * 50)]
        dummy_chunks = chunker.split_documents(dummy_docs)
        print(f"Dummy chunks created: {len(dummy_chunks)}")
        
except Exception as e:
    print(f"ERROR in Chunking: {e}")
    import traceback
    traceback.print_exc()
    print()

print("=== DEBUG COMPLETE ===")
