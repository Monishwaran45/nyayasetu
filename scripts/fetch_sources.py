"""Download official scheme pages + linked guideline PDFs into data/raw/<scheme>/.

Usage: py -3.11 scripts/fetch_sources.py
Writes data/raw/manifest.csv (scheme, url, file, status, bytes, fetched_at).
Review every file before uploading to Forge; delete anything irrelevant.
"""
import csv
import datetime
import os
import re
import time
from urllib.parse import urljoin, urlparse

import requests
import truststore

truststore.inject_into_ssl()  # use the Windows certificate store (gov.in sites often send incomplete chains)
from lxml import html as lhtml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")
UA = {"User-Agent": "Mozilla/5.0 (research dataset builder)"}
PDF_KEYWORDS = re.compile(r"guideline|faq|eligib|scheme|operational|circular|notification", re.I)
MAX_PDFS_PER_SCHEME = 4
MAX_PDF_BYTES = 15 * 1024 * 1024

SOURCES = {
    "pm_kisan": ["https://pmkisan.gov.in/"],
    "pmay": [
        "https://pmaymis.gov.in/",
        "https://pmay-urban.gov.in/uploads/guidelines/62381c744c188-Updated-guidelines-of-PMAY-U.pdf",
        "https://pmayg.dord.gov.in/netiayHome/Uploaded/Guidelines-English_Book_Final.pdf",
    ],
    "pm_ujjwala": ["https://pmuy.gov.in/about.html"],
    "pm_mudra": [
        "https://www.mudra.org.in/",
        "https://www.mudra.org.in/faq",
        "https://financialservices.gov.in/index.php/pradhan-mantri-mudra-yojana-pmmy",
        "https://static.pib.gov.in/WriteReadData/specificdocs/documents/2026/apr/doc202648842601.pdf",
    ],
    "free_legal_aid": ["https://nalsa.gov.in/legal-aid"],
    "rti": [
        "https://rtionline.gov.in/",
        "https://rtionline.gov.in/faq.php",
        "https://www.heavyindustries.gov.in/sites/default/files/2023-10/rti_act_2005.pdf",
    ],
    "mgnrega": ["https://nrega.dord.gov.in/"],
    "pm_vishwakarma": ["https://pmvishwakarma.gov.in/"],
    "standup_india": ["https://www.standupmitra.in/"],
    "nsp_scholarships": ["https://scholarships.gov.in/"],
    "pm_sym_maandhan": ["https://maandhan.in/", "https://csc.gov.in/notification/FAQ%20PMSYM.PDF"],
    # pmjay.gov.in times out; NHA guideline PDFs are mirrored on the NHA S3WaaS CDN
    "pm_jay": [
        "https://cdnbbsr.s3waas.gov.in/s3169779d3852b32ce8b1a1724dbf5217d/uploads/2022/05/2022051092.pdf",
        "https://cdnbbsr.s3waas.gov.in/s3169779d3852b32ce8b1a1724dbf5217d/uploads/2024/11/20241104222942183.pdf",
    ],
    "atal_pension": [
        "https://pfrda.org.in/web/pfrda/schemes/atal-pension-yojana-apy",
        "https://pfrda.org.in/web/pfrda/w/faqs/atal-pension-yojana",
        "https://www.pfrda.org.in/documents/33652/307349/APY%20Subscriber%20Information%20Brochure%20English",
    ],
    "sukanya_samriddhi": ["https://www.nsiindia.gov.in/InternalPage.aspx?Id_Pk=89"],
}

# Linked PDFs that are off-topic for their scheme; never download.
SKIP_PDFS = re.compile(r"Agriculture_Infrastructure_Fund|Agriculture Infrastructure Fund|npci_base|Labour_Budget", re.I)


def page_text(tree):
    for bad in tree.xpath("//script|//style|//noscript|//nav|//footer|//header"):
        bad.drop_tree()
    text = tree.text_content()
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.splitlines()]
    return "\n".join(l for l in lines if len(l) > 2)


def fetch(url, **kw):
    return requests.get(url, headers=UA, timeout=90, **kw)


def main():
    os.makedirs(ROOT, exist_ok=True)
    rows = []
    now = datetime.datetime.now().isoformat(timespec="seconds")
    for scheme, urls in SOURCES.items():
        out_dir = os.path.join(ROOT, scheme)
        os.makedirs(out_dir, exist_ok=True)
        for i, url in enumerate(urls):
            try:
                r = fetch(url)
                r.raise_for_status()
                if r.content.startswith(b"%PDF"):  # direct PDF entry
                    name = re.sub(r"[^\w.-]", "_", os.path.basename(urlparse(url).path))[:100]
                    if not name.lower().endswith(".pdf"):
                        name += ".pdf"
                    with open(os.path.join(out_dir, name), "wb") as f:
                        f.write(r.content)
                    rows.append([scheme, url, name, "ok", len(r.content), now])
                    print("  [pdf]", name)
                    time.sleep(1)
                    continue
                # some portals (rtionline.gov.in) concatenate several HTML documents; strip outer tags so all are parsed
                body = re.sub(rb"(?i)<!DOCTYPE[^>]*>|</?(html|body|head)[^>]*>", b"", r.content)
                tree = lhtml.document_fromstring(body)
                links = {urljoin(url, a) for a in tree.xpath("//a/@href")}
                txt_name = "page_%d.txt" % i
                with open(os.path.join(out_dir, txt_name), "w", encoding="utf-8") as f:
                    f.write("SOURCE: %s\nFETCHED: %s\n\n%s" % (url, now, page_text(tree)))
                rows.append([scheme, url, txt_name, "ok", len(r.content), now])
                print("[ok]  ", scheme, url)
            except Exception as e:
                rows.append([scheme, url, "", "error: %s" % e, 0, now])
                print("[err] ", scheme, url, e)
                continue

            pdfs = [l for l in links if l.lower().split("?")[0].endswith(".pdf") and PDF_KEYWORDS.search(l)
                    and not SKIP_PDFS.search(l)]
            for pdf in sorted(pdfs)[:MAX_PDFS_PER_SCHEME]:
                name = re.sub(r"[^\w.-]", "_", os.path.basename(urlparse(pdf).path))[:100]
                try:
                    pr = fetch(pdf, stream=True)
                    pr.raise_for_status()
                    data = pr.raw.read(MAX_PDF_BYTES + 1, decode_content=True)
                    if len(data) > MAX_PDF_BYTES or not data.startswith(b"%PDF"):
                        raise ValueError("too large or not a PDF")
                    with open(os.path.join(out_dir, name), "wb") as f:
                        f.write(data)
                    rows.append([scheme, pdf, name, "ok", len(data), now])
                    print("  [pdf]", name)
                except Exception as e:
                    rows.append([scheme, pdf, "", "error: %s" % e, 0, now])
                time.sleep(1)
            time.sleep(1)

    with open(os.path.join(ROOT, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "url", "file", "status", "bytes", "fetched_at"])
        w.writerows(rows)
    print("\nManifest:", os.path.join(ROOT, "manifest.csv"))


if __name__ == "__main__":
    main()
