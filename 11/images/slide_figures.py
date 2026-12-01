#!/usr/bin/env python3
"""Crop existing vector PDF panels for lecture 11 without redrawing them.

Run from the course root: python3 11/images/slide_figures.py
The manual's source PDFs are read-only. Only the fourteen named *-slide.pdf
files and previews/manifests under 11/build/slides-figures are written.
Crop rectangles below use PDF points and a TOP-LEFT origin, so their values
can be checked against a PDF viewer or pdftotext -bbox output. All artwork,
labels, fonts, numerical values, axes and legends remain source PDF vectors.
No numerical calculations or source plotting scripts are executed.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

try:
    from pypdf import PdfReader, PdfWriter, PageObject, Transformation
    from pypdf.generic import RectangleObject
except ImportError:
    # Use the configured Codex PDF runtime if the host Python lacks pypdf.
    runtime = Path('/home/vladimir/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/lib')
    for path in sorted(runtime.glob('python*/site-packages')):
        sys.path.append(str(path))
    from pypdf import PdfReader, PdfWriter, PageObject, Transformation
    from pypdf.generic import RectangleObject

HERE = Path(__file__).resolve().parent
PREVIEWS = HERE.parent / 'build' / 'slides-figures'

# source stem: [(output stem, (left, top, right, bottom)), ...].
# None at a right/bottom edge denotes that edge of the source MediaBox.
PANELS = {
    'overview-cycle': [
        ('overview-cycle-top-slide', (18., 26., 457., 316.)),
        ('overview-cycle-bottom-slide', (18., 339., 457., 520.)),
    ],
    'overview-pointing': [
        ('overview-pointing-vectors-slide', (0., 34., 405., 254.)),
        ('overview-pointing-plane-slide', (447., 0., None, None)),
    ],
    'overview-propulsion': [
        ('overview-propulsion-isp-slide', (0., 0., 332., None)),
        ('overview-propulsion-thrust-slide', (350., 0., None, None)),
    ],
    'overview-mixture': [
        ('overview-mixture-feed-slide', (0., 0., 367., 247.)),
        ('overview-mixture-residual-slide', (379., 0., None, None)),
    ],
    'overview-delay': [
        ('overview-delay-orbit-slide', (0., 0., 337., None)),
        ('overview-delay-cost-slide', (399., 0., None, None)),
    ],
    'overview-abort': [
        ('overview-abort-orbits-slide', (0., 0., 302., None)),
        ('overview-abort-elements-slide', (320., 0., None, None)),
    ],
    'galileo-recovery': [
        ('galileo-orbits-slide', (0., 0., 310., None)),
        ('galileo-heights-slide', (353., 0., None, None)),
    ],
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop_panel(source_path, output_path, top_box):
    # Reload each panel to avoid retaining a previous panel's CropBox.
    reader = PdfReader(source_path)
    if len(reader.pages) != 1:
        raise ValueError(f'{source_path.name}: expected one source page')
    source = reader.pages[0]
    width, height = float(source.mediabox.width), float(source.mediabox.height)
    left, top, right, bottom = top_box
    right = width if right is None else right
    bottom = height if bottom is None else bottom
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f'{source_path.name}: crop outside its MediaBox')
    # Convert top-origin geometry to PDF's bottom-origin coordinates.
    bottom_box = (left, height-bottom, right, height-top)
    source.cropbox = RectangleObject(bottom_box)
    cropped = PageObject.create_blank_page(width=right-left, height=bottom-top)
    # pypdf merges the source CropBox as a clipping path. Translation makes
    # the output MediaBox start at zero while preserving every source vector.
    cropped.merge_transformed_page(
        source, Transformation().translate(-left, -(height-bottom)), expand=False)
    writer = PdfWriter()
    writer.add_page(cropped)
    writer.add_metadata({'/Title': output_path.stem,
                         '/Subject': f'Unmodified vector panel cropped from {source_path.name}'})
    with output_path.open('wb') as stream:
        writer.write(stream)
    out = PdfReader(output_path).pages[0]
    out_width, out_height = float(out.mediabox.width), float(out.mediabox.height)
    assert abs(out_width-(right-left)) < 1e-5
    assert abs(out_height-(bottom-top)) < 1e-5
    return {'source': source_path.name, 'output': output_path.name,
            'crop_top_origin_pt': [left, top, right, bottom],
            'width_pt': out_width, 'height_pt': out_height,
            'width_mm': out_width*25.4/72, 'height_mm': out_height*25.4/72}


def main():
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    before = {name: sha256(HERE/f'{name}.pdf') for name in PANELS}
    records = []
    for source_name, panels in PANELS.items():
        for output_name, rectangle in panels:
            target = HERE/f'{output_name}.pdf'
            record = crop_panel(HERE/f'{source_name}.pdf', target, rectangle)
            subprocess.run(['pdftoppm', '-f', '1', '-l', '1', '-singlefile',
                            '-scale-to', '1300', '-png', str(target),
                            str(PREVIEWS/output_name)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            records.append(record)
    after = {name: sha256(HERE/f'{name}.pdf') for name in PANELS}
    assert before == after, 'A manual source PDF was modified'
    manifest = {'method': 'Vector-preserving PDF CropBox clipping and translation',
                'source_hashes_unchanged': before == after,
                'source_sha256': before, 'panels': records}
    (PREVIEWS/'crop-manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for record in records:
        print(f"{record['output']}: {record['width_pt']:.2f} x {record['height_pt']:.2f} pt")


if __name__ == '__main__':
    main()
