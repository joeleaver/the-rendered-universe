#!/usr/bin/env python3
"""Build a writeup from its template.

A template is the HTML with every figure written as a bare `IMG:key` token,
which this script replaces with the base64-inlined `writeup/key.png`. It then
checks that nothing was left behind, that the figures are numbered 1..N in
order, writes the self-contained HTML, and prints it to PDF with headless
Chrome.

    python3 tools/build_paper.py             # both documents
    python3 tools/build_paper.py paper       # the research report
    python3 tools/build_paper.py kids        # the version for young readers
    python3 tools/build_paper.py --html-only # skip the PDF step
"""
import base64
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
W = ROOT / "writeup"

TARGETS = {
    "paper": ("paper_template.html", "paper.html", "the-rendered-universe.pdf"),
    "kids": ("kids_template.html", "kids.html", "the-rendered-universe-for-kids.pdf"),
}


def assemble(template: pathlib.Path) -> str:
    src = template.read_text()

    def inline(m):
        key = m.group(1)
        png = W / f"{key}.png"
        if not png.exists():
            sys.exit(f"{template.name}: no figure file for IMG:{key} ({png})")
        data = base64.b64encode(png.read_bytes()).decode()
        return f'<img src="data:image/png;base64,{data}" alt="{key}">'

    html = re.sub(r"IMG:([a-z0-9_]+)", inline, src)

    # Nothing half-built may ship.
    assert "IMG:" not in html, "unreplaced IMG: token"
    assert not re.search(r'src="(?!data:)', html), "a src that is not a data: URI"
    nums = [int(n) for n in re.findall(r"<b>Figure (\d+)\.</b>", html)]
    assert nums == list(range(1, len(nums) + 1)), f"figure numbering is {nums}"
    return html


def to_pdf(html_path: pathlib.Path, pdf_path: pathlib.Path) -> None:
    cmd = [
        "google-chrome", "--headless", "--disable-gpu", "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri(),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not pdf_path.exists():
        sys.exit(f"chrome failed ({r.returncode}):\n{r.stderr[-2000:]}")


def main(argv):
    html_only = "--html-only" in argv
    names = [a for a in argv if not a.startswith("--")] or list(TARGETS)
    for name in names:
        if name not in TARGETS:
            sys.exit(f"unknown target {name!r}; choose from {', '.join(TARGETS)}")
        tpl, out_html, out_pdf = (W / f for f in TARGETS[name])
        html = assemble(tpl)
        out_html.write_text(html)
        n_fig = html.count("<figure>")
        msg = f"{out_html.name}: {len(html)/1e6:.1f} MB, {n_fig} figures"
        if not html_only:
            to_pdf(out_html, out_pdf)
            msg += f" -> {out_pdf.name} ({out_pdf.stat().st_size/1e6:.1f} MB)"
        print(msg)


if __name__ == "__main__":
    main(sys.argv[1:])
