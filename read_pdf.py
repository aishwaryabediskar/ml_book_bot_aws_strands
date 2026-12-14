from pypdf import PdfReader

reader = PdfReader("ml_book.pdf")
print("Number of pages:", len(reader.pages))

# Look at one page to check the text comes out properly
page_number = 21
text = reader.pages[page_number - 1].extract_text()
print(f"\n--- Page {page_number} ---")
print(text[:800])