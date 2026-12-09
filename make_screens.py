"""Screenshots drawn by real renderers (not by hand like make_tests.py), for
testing the screenshot coder: Qt widgets with Windows system fonts and
matplotlib charts. Writes testimgs/real/*.png.
  python make_screens.py qt    (needs PySide6; run with a Python that has it)
  python make_screens.py mpl   (needs matplotlib)
  python make_screens.py web   (QtWebEngine: Chromium pages from the HTML below)
  python make_screens.py cleartype   (PySide6 + numpy + Pillow: subpixel text)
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


CSS = """body{font-family:'Segoe UI',sans-serif;margin:0;background:#f6f8fa;color:#1f2328}
.top{background:linear-gradient(90deg,#0b5cad,#6a3fc8);color:#fff;padding:14px 22px;font-size:20px;
box-shadow:0 2px 8px rgba(0,0,0,.25)} .wrap{padding:18px 22px}
.card{background:#fff;border-radius:10px;box-shadow:0 1px 6px rgba(0,0,0,.12);padding:14px 16px;margin:0 14px 14px 0;
display:inline-block;width:200px;vertical-align:top} .big{font-size:30px;font-weight:600}
.ok{color:#1a7f37}.bad{color:#cf222e} .bar{height:10px;border-radius:5px;background:#e6e9ee;margin-top:8px}
.bar i{display:block;height:10px;border-radius:5px;background:linear-gradient(90deg,#2da44e,#7ee2a8)}
button{background:#0b5cad;color:#fff;border:0;border-radius:6px;padding:8px 16px;font-size:14px}
input,select{border:1px solid #c9d1d9;border-radius:6px;padding:7px;font-size:14px;width:260px}
label{display:block;margin:12px 0 4px;font-weight:600} pre{background:#fff;border:1px solid #d0d7de;border-radius:8px;
padding:12px;font:13px Consolas,monospace} a{color:#0b5cad}"""

PAGES = {
    "web_article": "<div class=top>Notes</div><div class=wrap>" + ARTICLE + "</div>",
    "web_dashboard": "<div class=top>Line 3 &middot; inspection</div><div class=wrap>" + "".join(
        f"<div class=card><div>{t}</div><div class='big {c}'>{v}</div><div class=bar><i style='width:{w}%'></i></div></div>"
        for t, v, c, w in (("Boards today", "1,284", "", 72), ("Passed", "98.7%", "ok", 98), ("Failed", "17", "bad", 12),
                           ("Avg. cycle", "1.12 s", "", 56), ("Camera", "online", "ok", 100), ("Light", "COM7", "", 40),
                           ("Disk", "61%", "", 61), ("Next service", "12 days", "", 30))) + "</div>",
    "web_form": "<div class=top>New job</div><div class=wrap><label>Name</label><input value='Board A - top side'>"
                "<label>Camera</label><select><option>Basler, 5 MP</option></select><label>Exposure (us)</label>"
                "<input value='12000'><label>Notes</label><input value='Check the seated parts first'><br><br>"
                "<button>Create job</button> &nbsp; <a href='#'>Cancel</a></div>",
    "web_code": "<div class=top>pal.py</div><div class=wrap><pre>" + CODE.replace("<", "&lt;") + "</pre></div>",
}


def web():
    """Chromium (QtWebEngine) pages from the HTML above; no network."""
    import os
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    os.environ["QT_SCALE_FACTOR"] = "1"
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in PAGES.items():
        v = QWebEngineView()
        v.resize(W, H)
        loop = QEventLoop()
        v.loadFinished.connect(lambda ok: QTimer.singleShot(800, loop.quit))
        v.setHtml(f"<html><head><style>{CSS}</style></head><body>{body}</body></html>")
        v.show()
        loop.exec()
        img = v.grab().toImage()
        img.convertToFormat(img.Format.Format_RGB888).save(str(OUT / f"{name}.png"))
        v.close()
        print(name)


def cleartype():
    """Subpixel (ClearType-like) versions of the Qt text screens: the widget is
    drawn 3x wider, the 3 subpixels of each pixel take R, G, B after a
    [1 2 3 2 1] / 9 filter along the row (as LCD font filters do)."""
    import os
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    os.environ["QT_SCALE_FACTOR"] = "1"
    import numpy as np
    from PySide6.QtGui import QFont, QImage, QPainter
    from PySide6.QtWidgets import QApplication, QTextBrowser
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import PythonLexer
    app = QApplication.instance() or QApplication(sys.argv + ["-platform", "windows:darkmode=0"])
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    app.setFont(QFont("Segoe UI", 9))
    for name, html in (("ct_doc", ARTICLE), ("ct_code", highlight(CODE, PythonLexer(), HtmlFormatter(noclasses=True, style="friendly")))):
        w = QTextBrowser()
        w.setHtml(html)
        w.resize(W, H)
        w.show()
        app.processEvents()
        img = QImage(3 * W, H, QImage.Format_RGB888)
        img.fill(0xFFFFFF)
        p = QPainter(img)
        p.scale(3, 1)
        from PySide6.QtCore import QPoint
        w.render(p, QPoint(0, 0))
        p.end()
        a = np.frombuffer(img.constBits(), np.uint8).reshape(H, img.bytesPerLine())[:, :3 * W * 3].reshape(H, 3 * W, 3)
        lum = a.astype(np.float64).mean(2)                       # subpixel coverage
        k = np.array([1, 2, 3, 2, 1]) / 9
        f = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 2, mode="edge"), k, "valid"), 1, lum)
        sub = f.reshape(H, W, 3)                                 # R, G, B subpixels of each pixel
        col = a.reshape(H, W, 3, 3).astype(np.float64).mean(2)   # the pixel's own colour
        grey = col.mean(2, keepdims=True)
        out = np.clip(col - grey + sub, 0, 255).round().astype(np.uint8)
        from PIL import Image
        Image.fromarray(out).save(OUT / f"{name}.png")
        w.close()
        print(name)


if __name__ == "__main__":
    {"qt": qt, "mpl": mpl, "web": web, "cleartype": cleartype}[sys.argv[1]]()
