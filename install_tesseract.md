# Install Tesseract OCR

Your PDF is a scanned image PDF and requires OCR (Optical Character Recognition).

## Windows Installation

1. **Download Tesseract:**
   - Go to: https://github.com/UB-Mannheim/tesseract/wiki
   - Download the latest installer (e.g., `tesseract-ocr-w64-setup-5.3.3.20231005.exe`)

2. **Install:**
   - Run the installer
   - Use default installation path: `C:\Program Files\Tesseract-OCR`
   - Make sure to select "Add to PATH" during installation

3. **Verify Installation:**
   ```powershell
   tesseract --version
   ```

4. **If not in PATH, configure manually:**
   Add this to your code or set environment variable:
   ```python
   import pytesseract
   pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
   ```

## Alternative: Use a different PDF

If you don't want to install Tesseract, try uploading a **text-based PDF** (not a scanned document) instead.

## After Installation

Run the debug script again:
```powershell
python debug_pdf.py
```

Then restart Streamlit:
```powershell
streamlit run app.py
```
