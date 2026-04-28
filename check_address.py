from src.ingestion.loaders import PDFLoaderService
from src.ingestion.chunker import DocumentChunker

loader = PDFLoaderService()
docs = loader.load_pdf('data/uploads/company_policy.pdf')
chunker = DocumentChunker()
chunks = chunker.split_documents(docs)

print('=== RAW PAGE 0 TEXT (first 1500 chars) ===')
print(docs[0].page_content[:1500])

print('\n\n=== SEARCHING FOR ADDRESSES IN ALL CHUNKS ===')
keywords = ['address', 'noida', 'delhi', 'sector', 'c4', 'floor', 'derawal', '201301', '110009']
for i, chunk in enumerate(chunks):
    text_lower = chunk.page_content.lower()
    if any(k in text_lower for k in keywords):
        print(f'\nChunk [{i+1}] page={chunk.metadata.get("page")}:')
        print(chunk.page_content[:600])
        print('---')
