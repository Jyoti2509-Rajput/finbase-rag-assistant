"""PDF -> cleaned, section-aware chunks with source metadata."""
import re, glob, os
import pdfplumber

HEAD = re.compile(r"^(Section \d+:.*|Q\d{3}:.*)")

def clean(line):
    line = re.sub(r"(?<![A-Za-z])n(?=\d)", "₹", line)  # rupee sign extracts as 'n'
    return re.sub(r"\s+", " ", line.replace("(cid:127)", "-")).strip()

def chunks(folder="data", size=900, overlap=1):
    out = []
    for path in sorted(glob.glob(f"{folder}/*.pdf")):
        section, buf, page = "Introduction", [], 1
        def flush(keep=0):
            nonlocal buf
            if buf:
                out.append({"source": os.path.basename(path), "page": buf[0][1], "section": section,
                            "text": section + "\n" + "\n".join(l for l, _ in buf)})
            buf = buf[-keep:] if keep else []
        with pdfplumber.open(path) as pdf:
            title = clean(pdf.pages[0].extract_text().split("\n")[0])
            for page, p in enumerate(pdf.pages, 1):
                for line in map(clean, p.extract_text().split("\n")):
                    if not line or "](#section" in line or line in (l for l, _ in buf):
                        continue
                    if HEAD.match(line):
                        flush()
                        section = line[:120]
                    buf.append((line, page))
                    if sum(len(l) for l, _ in buf) > size:
                        flush(overlap)
        flush()
        for c in out:
            if c["source"] == os.path.basename(path):
                c["text"] = title + "\n" + c["text"]
    return out
