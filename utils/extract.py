import pypdf
import sys

try:
    reader = pypdf.PdfReader("Volumetric non-invasive cardiac mapping for accessible global arrhythmia characterization.pdf")
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    with open("paper_text.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print("Extraction successful.")
except Exception as e:
    print(f"Error: {e}")
