"""Screenshots drawn by real renderers (not by hand like make_tests.py), for
testing the screenshot coder: Qt widgets with Windows system fonts and
matplotlib charts. Writes testimgs/real/*.png.
  python make_screens.py qt    (needs PySide6; run with a Python that has it)
  python make_screens.py mpl   (needs matplotlib)
Nothing here comes from anyone's screen: every picture is drawn from the
text and numbers below (and one public-domain NASA photo from open_images/)."""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "testimgs" / "real"
W, H = 800, 500

CODE = '''def encode(img, lam=0.0):
    """img uint8 H x W x 3. Returns (bytes, the decoded picture)."""
    rgb = np.ascontiguousarray(np.asarray(img, np.uint8)).copy()
    H, W, _ = rgb.shape
    ids = np.zeros((H, W), np.int32)
    enc = ac.Encoder()
    ac._lib.pal_put(enc.h, H, W, rgb.ctypes.data, ids.ctypes.data, float(lam))
    return HEAD.pack(MAGIC, H, W, float(lam)) + enc.finish(), rgb


def decode(buf):
    magic, H, W, _ = HEAD.unpack_from(buf)
    assert magic == MAGIC, magic
    rgb = np.zeros((H, W, 3), np.uint8)
    for y in range(H):          # raster order
        for x in range(W):
            rgb[y, x] = palette[ids[y, x]]
    return rgb
'''

ARTICLE = """<h2>Image formats at a glance</h2>
<p>A picture can be stored as <b>pixels</b>, as <b>shapes</b> or as a mix of both.
Pixel formats such as <a href='#'>PNG</a> keep every value; transform formats such as
<a href='#'>JPEG</a>, <a href='#'>WebP</a> and <a href='#'>AVIF</a> keep what the eye notices
most and drop the rest.</p>
<h3>When each one wins</h3>
<ul><li>Photos: transform coders, because natural textures have few sharp edges.</li>
<li>Screenshots and charts: few colours and hard edges, so palettes and repeats.</li>
<li>Logos and diagrams: shapes, because they draw at any size.</li></ul>
<p>The table below lists typical sizes for a 800&times;500 picture at good quality.</p>
<table border='1' cellpadding='4' cellspacing='0'>
<tr><th>Format</th><th>Photo</th><th>Screenshot</th></tr>
<tr><td>PNG</td><td>620 KB</td><td>38 KB</td></tr>
<tr><td>JPEG</td><td>95 KB</td><td>71 KB</td></tr>
<tr><td>AVIF</td><td>41 KB</td><td>22 KB</td></tr></table>
<p style='color:#666'><i>Numbers are illustrative only.</i></p>"""


def qt():
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QPixmap
    from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout,
                                   QHeaderView, QLabel, QLineEdit, QListWidget, QPlainTextEdit, QProgressBar,
                                   QPushButton, QSlider, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget,
                                   QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)
    import os
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"   # 1 picture pixel = 1 screen pixel
    os.environ["QT_SCALE_FACTOR"] = "1"
    app = QApplication.instance() or QApplication(sys.argv + ["-platform", "windows:darkmode=0"])
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())   # light theme, whatever the PC uses
    app.setFont(QFont("Segoe UI", 9))
    OUT.mkdir(parents=True, exist_ok=True)

    def save(w, name):
        w.resize(W, H)
        w.show()
        app.processEvents()
        w.grab().toImage().convertToFormat(w.grab().toImage().Format.Format_RGB888).save(str(OUT / f"{name}.png"))
        w.close()
        print(name)

    # 1. settings dialog
    w = QWidget()
    lay = QHBoxLayout(w)
    side = QListWidget()
    side.addItems(["General", "Camera", "Light", "Inspection", "Reports", "Network", "About"])
    side.setCurrentRow(1)
    side.setMaximumWidth(150)
    lay.addWidget(side)
    right = QVBoxLayout()
    g = QGroupBox("Camera")
    f = QFormLayout(g)
    f.addRow("Address", QLineEdit("192.168.10.20"))
    cb = QComboBox()
    cb.addItems(["Mono 8", "Bayer RG 8", "RGB 8"])
    f.addRow("Pixel format", cb)
    sp = QSpinBox()
    sp.setRange(10, 1000000)
    sp.setValue(12000)
    sp.setSuffix(" us")
    f.addRow("Exposure", sp)
    sl = QSlider(Qt.Horizontal)
    sl.setValue(35)
    f.addRow("Gain", sl)
    f.addRow("", QCheckBox("Auto white balance"))
    c2 = QCheckBox("Keep colour gains")
    c2.setChecked(True)
    f.addRow("", c2)
    right.addWidget(g)
    g2 = QGroupBox("Status")
    v2 = QVBoxLayout(g2)
    v2.addWidget(QLabel("Connected, 5.1 frames per second"))
    pb = QProgressBar()
    pb.setValue(64)
    v2.addWidget(pb)
    right.addWidget(g2)
    bl = QHBoxLayout()
    bl.addStretch()
    for t in ("Test picture", "Cancel", "Save"):
        bl.addWidget(QPushButton(t))
    right.addLayout(bl)
    lay.addLayout(right)
    save(w, "qt_settings")

    # 2. table
    t = QTableWidget(22, 6)
    t.setHorizontalHeaderLabels(["Part", "Kind", "X (mm)", "Y (mm)", "Score", "Result"])
    import random
    rnd = random.Random(7)
    kinds = ["Resistor", "Capacitor", "Diode", "IC", "Connector", "Crystal"]
    for r in range(22):
        res = "Pass" if rnd.random() > 0.15 else "Fail"
        vals = [f"{kinds[r % 6][0]}{r + 1:03d}", kinds[rnd.randrange(6)], f"{rnd.uniform(0, 120):.2f}",
                f"{rnd.uniform(0, 80):.2f}", f"{rnd.uniform(0.6, 1):.3f}", res]
        for c, v in enumerate(vals):
            it = QTableWidgetItem(v)
            if c == 5:
                it.setForeground(QColor("#1a7f37" if res == "Pass" else "#cf222e"))
            t.setItem(r, c, it)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.setAlternatingRowColors(True)
    save(t, "qt_table")

    # 3. code editor (pygments colours)
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import PythonLexer
    ed = QTextBrowser()
    ed.setHtml(highlight(CODE, PythonLexer(), HtmlFormatter(noclasses=True, style="friendly")))
    ed.setFont(QFont("Consolas", 10))
    save(ed, "qt_code")

    # 4. document
    doc = QTextBrowser()
    doc.setHtml(ARTICLE)
    save(doc, "qt_doc")

    # 5. dashboard with a photo, a tree and tabs
    w = QWidget()
    lay = QHBoxLayout(w)
    tree = QTreeWidget()
    tree.setHeaderLabels(["Jobs"])
    for j in ("Board A", "Board B", "Board C"):
        it = QTreeWidgetItem([j])
        for s in ("Top side", "Bottom side", "Labels"):
            it.addChild(QTreeWidgetItem([s]))
        tree.addTopLevelItem(it)
    tree.expandAll()
    tree.setMaximumWidth(180)
    lay.addWidget(tree)
    tabs = QTabWidget()
    page = QWidget()
    pv = QVBoxLayout(page)
    pic = QLabel()
    src = sorted((ROOT / "open_images").glob("nasa_*.jpg"))[3]
    from PIL import Image
    ph = Image.open(src).convert("RGB")
    ph.thumbnail((560, 330), Image.LANCZOS)
    tmp = OUT / "_photo.png"
    ph.save(tmp)
    pic.setPixmap(QPixmap(str(tmp)))
    tmp.unlink()
    pic.setAlignment(Qt.AlignCenter)
    pv.addWidget(pic)
    pv.addWidget(QLabel(f"Last picture: {src.name}   |   12 checks, 11 passed, 1 failed"))
    tabs.addTab(page, "Live")
    tabs.addTab(QPlainTextEdit("log"), "Log")
    tabs.addTab(QWidget(), "Statistics")
    lay.addWidget(tabs)
    save(w, "qt_dashboard")


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)

    def save(fig, name):
        fig.savefig(OUT / f"{name}.png", dpi=100)
        plt.close(fig)
        print(name)

    fig, ax = plt.subplots(figsize=(W / 100, H / 100))
    x = np.arange(60)
    for k, lab in enumerate(("AVIF", "JPEG XL", "WebP", "ours")):
        ax.plot(x, 30 + 8 * np.log1p(x / (3 + k)) + rng.normal(0, 0.3, len(x)), label=lab, lw=1.6)
    ax.set_xlabel("file size (KB)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Rate-distortion curves (illustrative)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save(fig, "mpl_lines")

    fig, axs = plt.subplots(1, 2, figsize=(W / 100, H / 100))
    cats = ["doc", "chart", "ui", "ui2", "photo"]
    vals = rng.uniform(1, 9, (3, 5))
    for k in range(3):
        axs[0].bar(np.arange(5) + k * 0.27, vals[k], width=0.27, label=f"set {k + 1}")
    axs[0].set_xticks(np.arange(5) + 0.27, cats)
    axs[0].legend()
    axs[0].set_title("Sizes (KB)")
    pts = rng.normal(0, 1, (400, 2))
    axs[1].scatter(pts[:, 0], pts[:, 1], c=pts[:, 0] * pts[:, 1], cmap="viridis", s=12)
    axs[1].set_title("Scatter")
    fig.tight_layout()
    save(fig, "mpl_bars_scatter")

    fig, ax = plt.subplots(figsize=(W / 100, H / 100))
    im = ax.imshow(np.sin(np.linspace(0, 6, 120)[None]) * np.cos(np.linspace(0, 4, 80)[:, None]), cmap="magma")
    fig.colorbar(im)
    ax.set_title("Heat map")
    fig.tight_layout()
    save(fig, "mpl_heatmap")


if __name__ == "__main__":
    {"qt": qt, "mpl": mpl}[sys.argv[1]]()
