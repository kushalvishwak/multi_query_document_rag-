"""
Chunk Inspector - Run this to visually verify how a PDF is being chunked.
Usage:
  python inspect_chunks.py                          # inspects last uploaded PDF
  python inspect_chunks.py my_document.pdf          # inspects specific file in uploads/
  python inspect_chunks.py C:/full/path/to/file.pdf # inspects any PDF by full path
"""
import sys
from pathlib import Path

# Determine which PDF to inspect
uploads_dir = Path('data/uploads')

if len(sys.argv) > 1:
    arg = Path(sys.argv[1])
    # If just a filename, look in uploads directory
    if not arg.is_absolute() and not arg.exists():
        pdf_path = uploads_dir / arg
    else:
        pdf_path = arg
else:
    # Default: use the most recently uploaded PDF
    pdf_files = sorted(uploads_dir.glob('*.pdf'), key=lambda f: f.stat().st_mtime, reverse=True)
    if not pdf_files:
        print(f"ERROR: No PDF files found in {uploads_dir}")
        print(f"Usage: python inspect_chunks.py <filename.pdf>")
        sys.exit(1)
    pdf_path = pdf_files[0]
    print(f"[Auto-detected most recent upload: {pdf_path.name}]")

if not pdf_path.exists():
    print(f"ERROR: {pdf_path} not found.")
    sys.exit(1)

from src.ingestion.loaders import PDFLoaderService
from src.ingestion.chunker import DocumentChunker
from src.config.settings import settings

print(f"\n{'='*60}")
print(f"CHUNK INSPECTOR")
print(f"{'='*60}")
print(f"PDF     : {pdf_path}")
print(f"Chunk size   : {settings.chunk_size}")
print(f"Chunk overlap: {settings.chunk_overlap}")
print(f"{'='*60}\n")

# Load
print("Step 1: Loading PDF...")
loader = PDFLoaderService()
documents = loader.load_pdf(pdf_path)
total_chars = sum(len(d.page_content) for d in documents)
print(f"  → {len(documents)} pages, {total_chars} total characters\n")

# Chunk
print("Step 2: Chunking...")
chunker = DocumentChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
chunks = chunker.split_documents(documents)
print()

# Display all chunks
print(f"{'='*60}")
print(f"ALL {len(chunks)} CHUNKS:")
print(f"{'='*60}\n")

for i, chunk in enumerate(chunks):
    print(f"┌─ Chunk [{i+1}/{len(chunks)}] ──────────────────────────────────")
    print(f"│  Page     : {chunk.metadata.get('page', '?')}")
    print(f"│  Chars    : {len(chunk.page_content)}")
    print(f"│  Source   : {chunk.metadata.get('source_file', '?')}")
    print(f"│  OCR engine: {chunk.metadata.get('ocr_engine', 'direct')}")
    print(f"├─ Content ─────────────────────────────────────────────")
    # Show full content with line breaks
    for line in chunk.page_content.strip().split('\n'):
        print(f"│  {line}")
    print(f"└──────────────────────────────────────────────────────\n")

# Verify: check for any chunks that end mid-sentence
print(f"{'='*60}")
print(f"QUALITY CHECK:")
print(f"{'='*60}")
mid_sentence_cuts = 0
for i, chunk in enumerate(chunks):
    lines = chunk.page_content.strip().split('\n')
    # Get last non-empty, non-heading line
    last_meaningful = ''
    for line in reversed(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith('#') and not stripped.startswith('**'):
            last_meaningful = stripped
            break
    if last_meaningful and last_meaningful[-1] not in '.!?:)"\']':
        mid_sentence_cuts += 1
        print(f"  ⚠ Chunk [{i+1}] ends mid-sentence: '...{last_meaningful[-80:]}'")

if mid_sentence_cuts == 0:
    print(f"  ✓ All {len(chunks)} chunks end at proper boundaries!")
else:
    print(f"\n  {mid_sentence_cuts}/{len(chunks)} chunks have potential mid-sentence cuts.")
    print(f"  Tip: Increase chunk_size in .env to reduce mid-sentence cuts.")

print(f"\n{'='*60}")
print(f"SUMMARY: {len(chunks)} chunks | avg {sum(len(c.page_content) for c in chunks)//len(chunks)} chars each")
print(f"{'='*60}\n")
