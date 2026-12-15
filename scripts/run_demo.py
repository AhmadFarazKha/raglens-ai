"""Run the full RAGLens demo and regenerate every artifact in outputs/.

Produces, all from a real sweep run on the bundled sample data:
  outputs/report.json        machine-readable sweep report
  outputs/report.md          human-readable report with recommendation
  outputs/metrics_chart.png  grouped bar chart of the measured metrics
  outputs/cli_output.png     rendered capture of real CLI output
  outputs/raglens_demo.mp4   labeled results-walkthrough video (ffmpeg)

The core library is stdlib-only; this script additionally needs Pillow
for images and ffmpeg on PATH for the video.

Usage:  python scripts/run_demo.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raglens.evaluate import sweep_configs  # noqa: E402

OUT = ROOT / "outputs"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
BG = (15, 23, 42)
PANEL = (30, 41, 59)
TEXT = (226, 232, 240)
MUTED = (148, 163, 184)
COLORS = [(45, 212, 191), (251, 191, 36), (96, 165, 250)]  # teal, amber, blue


def font(name: str, size: int):
    from PIL import ImageFont

    for candidate in (FONT_DIR / name, Path("C:/Windows/Fonts") / name):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def wrap(draw, text, fnt, max_width):
    lines = []
    for paragraph in text.split("\n"):
        words, line = paragraph.split(), ""
        for word in words:
            trial = f"{line} {word}".strip()
            if draw.textlength(trial, font=fnt) <= max_width:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def draw_wrapped(draw, xy, text, fnt, fill, max_width, line_gap=8):
    x, y = xy
    for line in wrap(draw, text, fnt, max_width):
        draw.text((x, y), line, font=fnt, fill=fill)
        y += fnt.size + line_gap
    return y


# ---------------------------------------------------------------- report
def write_reports(report: dict) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    k = report["k"]
    lines = [
        "# RAGLens AI — chunking sweep report",
        "",
        f"Corpus: {report['num_documents']} documents | "
        f"Labeled questions: {report['num_questions']} | k = {k} | "
        "Retriever: TF-IDF baseline (lexical, not embeddings)",
        "",
        f"| Config | Chunks | Avg chunk words | Recall@{k} | Precision@{k} | MRR | Hit@{k} |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report["configs"]:
        m = c["metrics"]
        lines.append(
            f"| {c['name']} | {c['num_chunks']} | {c['avg_chunk_words']} | "
            f"{m['recall_at_k']:.3f} | {m['precision_at_k']:.3f} | "
            f"{m['mrr']:.3f} | {m['hit_rate_at_k']:.3f} |"
        )
    lines += [
        "",
        f"**Recommended: {report['recommended']}**",
        "",
        report["recommendation"],
        "",
        "Note: Precision@3 is capped at 0.333 for single-gold questions, "
        "so ~0.36 here means the gold document is essentially always in "
        "the top 3. This is a 10-document sample corpus: treat the "
        "ranking of configs as a method demo, not a universal rule.",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------- chart
def draw_chart(report: dict, path: Path, size=(1280, 720)):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    title_f = font("DejaVuSans-Bold.ttf", 34)
    label_f = font("DejaVuSans.ttf", 21)
    small_f = font("DejaVuSans.ttf", 18)
    bold_f = font("DejaVuSans-Bold.ttf", 20)
    d.text((48, 34), "RAGLens AI — measured retrieval metrics by chunking config",
           font=title_f, fill=TEXT)
    d.text((48, 84), f"{report['num_documents']} docs, {report['num_questions']} labeled "
                     f"questions, k={report['k']}, TF-IDF baseline (real run)",
           font=label_f, fill=MUTED)

    metrics = [("recall_at_k", f"Recall@{report['k']}"),
               ("precision_at_k", f"Precision@{report['k']}"),
               ("mrr", "MRR"),
               ("hit_rate_at_k", f"Hit@{report['k']}")]
    left, top, right, bottom = 90, 170, 1230, 560
    # gridlines 0.0 .. 1.0
    for i in range(6):
        value = i / 5
        y = bottom - value * (bottom - top)
        d.line([(left, y), (right, y)], fill=(51, 65, 85), width=1)
        d.text((left - 52, y - 11), f"{value:.1f}", font=small_f, fill=MUTED)
    group_w = (right - left) / len(metrics)
    bar_w = 62
    for gi, (key, label) in enumerate(metrics):
        cx = left + group_w * gi + group_w / 2
        for ci, config in enumerate(report["configs"]):
            value = config["metrics"][key]
            x0 = cx - (bar_w * 3 + 16) / 2 + ci * (bar_w + 8)
            y0 = bottom - value * (bottom - top)
            d.rounded_rectangle([x0, y0, x0 + bar_w, bottom], radius=6,
                                fill=COLORS[ci])
            d.text((x0 + bar_w / 2, y0 - 26), f"{value:.2f}", font=bold_f,
                   fill=TEXT, anchor="ma")
        d.text((cx, bottom + 14), label, font=label_f, fill=TEXT, anchor="ma")
    # legend
    lx = 90
    for ci, config in enumerate(report["configs"]):
        d.rounded_rectangle([lx, 640, lx + 26, 666], radius=4, fill=COLORS[ci])
        label = f"{config['name']} ({config['num_chunks']} chunks)"
        d.text((lx + 36, 642), label, font=label_f, fill=TEXT)
        lx += 36 + d.textlength(label, font=label_f) + 48
    img.save(path)
    return img


# ------------------------------------------------------------ cli output
def capture_cli() -> str:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    parts = []
    for argv in (
        [sys.executable, "-m", "raglens", "sweep"],
        [sys.executable, "-m", "raglens", "search",
         "how does HNSW speed up vector search", "--k", "3"],
    ):
        shown = " ".join(
            ["python", "-m", "raglens"]
            + [f'"{a}"' if " " in a else a for a in argv[3:]]
        )
        proc = subprocess.run(argv, cwd=ROOT, env=env,
                              capture_output=True, text=True, check=True)
        parts.append(f"$ {shown}\n{proc.stdout.rstrip()}")
    return "\n\n".join(parts)


def draw_cli(text: str, path: Path):
    from PIL import Image, ImageDraw

    lines: list[str] = []
    for raw in text.split("\n"):
        lines.extend(textwrap.wrap(raw, width=104) or [""])
    mono = font("DejaVuSansMono.ttf", 19)
    width, line_h, pad = 1280, 27, 36
    height = pad * 2 + 44 + line_h * len(lines)
    img = Image.new("RGB", (width, height), (2, 6, 23))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([14, 14, width - 14, height - 14], radius=14,
                        fill=BG, outline=(51, 65, 85), width=2)
    for i, color in enumerate([(248, 113, 113), (251, 191, 36), (74, 222, 128)]):
        d.ellipse([pad + i * 30, 32, pad + 16 + i * 30, 48], fill=color)
    d.text((pad + 110, 30), "raglens — real CLI output", font=mono, fill=MUTED)
    y = pad + 44
    for line in lines:
        color = COLORS[0] if line.startswith("$") else TEXT
        if line.startswith("Recommended"):
            color = COLORS[1]
        d.text((pad, y), line, font=mono, fill=color)
        y += line_h
    img.save(path)
    return img


# ------------------------------------------------------------------ video
def video_frames(report: dict, chart_img, tmp: Path) -> list[Path]:
    from PIL import Image, ImageDraw

    size = (1280, 720)
    title_f = font("DejaVuSans-Bold.ttf", 52)
    head_f = font("DejaVuSans-Bold.ttf", 36)
    body_f = font("DejaVuSans.ttf", 27)
    mono_f = font("DejaVuSansMono.ttf", 24)
    frames: list[Path] = []

    def new_frame(kicker: str):
        img = Image.new("RGB", size, BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, size[0], 10], fill=COLORS[0])
        d.text((64, 48), kicker.upper(), font=font("DejaVuSans-Bold.ttf", 20),
               fill=COLORS[0])
        d.text((64, 668), "RAGLens AI · Ahmad Faraz Khan · results walkthrough",
               font=font("DejaVuSans.ttf", 19), fill=MUTED)
        return img, d

    def save(img, name):
        path = tmp / name
        img.save(path)
        frames.append(path)

    # 1 — title / problem
    img, d = new_frame("RAG evaluation · TF-IDF baseline")
    d.text((64, 120), "RAGLens AI", font=title_f, fill=TEXT)
    draw_wrapped(d, (64, 210),
                 "Evaluate your retrieval pipeline before you wire it to an LLM. "
                 "Most RAG failures are retrieval failures: if the right passage "
                 "never reaches the prompt, the model cannot answer correctly.",
                 body_f, TEXT, 1120, 12)
    draw_wrapped(d, (64, 420),
                 "Pure Python standard library · zero dependencies · "
                 "chunking + TF-IDF from scratch + Recall@k / Precision@k / MRR",
                 body_f, COLORS[1], 1120, 12)
    save(img, "frame1.png")

    # 2 — how it works
    img, d = new_frame("How it works")
    d.text((64, 100), "Three stages, fully inspectable", font=head_f, fill=TEXT)
    steps = [
        ("1  CHUNK", "Sentence-aware splitting with configurable size and overlap. Titles travel with every chunk."),
        ("2  INDEX + RETRIEVE", "TF-IDF vectors built from scratch, cosine search, document ranked by its best chunk."),
        ("3  EVALUATE", "Labeled questions scored with Recall@k, Precision@k, MRR and hit rate across chunking configs."),
    ]
    y = 180
    for head, body in steps:
        d.rounded_rectangle([64, y, 1216, y + 128], radius=14, fill=PANEL)
        d.text((92, y + 18), head, font=font("DejaVuSans-Bold.ttf", 25), fill=COLORS[0])
        draw_wrapped(d, (92, y + 56), body, font("DejaVuSans.ttf", 24), TEXT, 1080, 8)
        y += 152
    save(img, "frame2.png")

    # 3 — chart (real numbers)
    save(chart_img.resize(size), "frame3.png")

    # 4 — results table + recommendation
    img, d = new_frame("Measured results · real run")
    d.text((64, 100), "Chunking sweep on the bundled sample", font=head_f, fill=TEXT)
    k = report["k"]
    rows = [f"{'config':<16}{'chunks':>7}{f'Recall@{k}':>10}{f'Prec@{k}':>9}{'MRR':>8}{f'Hit@{k}':>8}"]
    for c in report["configs"]:
        m = c["metrics"]
        rows.append(f"{c['name']:<16}{c['num_chunks']:>7}{m['recall_at_k']:>10.3f}"
                    f"{m['precision_at_k']:>9.3f}{m['mrr']:>8.3f}{m['hit_rate_at_k']:>8.3f}")
    y = 180
    for i, row in enumerate(rows):
        d.rounded_rectangle([64, y - 8, 1216, y + 40], radius=8,
                            fill=PANEL if i else (19, 78, 74))
        d.text((88, y), row, font=mono_f, fill=TEXT)
        y += 62
    draw_wrapped(d, (64, y + 24), report["recommendation"], body_f, COLORS[1], 1150, 12)
    save(img, "frame4.png")

    # 5 — honest limitations
    img, d = new_frame("Honest limits")
    d.text((64, 100), "A baseline, not an embedding model", font=head_f, fill=TEXT)
    bullets = [
        "TF-IDF matches shared words: paraphrases with no keyword overlap will miss. That is the point of a baseline.",
        "Sample corpus is 10 documents and 12 questions: config ranking here does not generalize to your data.",
        "An embedding retriever plugs in behind the same fit/search interface, then must beat these numbers.",
        "Next: hybrid BM25 + embeddings, reranker scoring, and larger labeled sets from real user questions.",
    ]
    y = 190
    for bullet in bullets:
        d.ellipse([70, y + 10, 84, y + 24], fill=COLORS[0])
        y = draw_wrapped(d, (108, y), bullet, body_f, TEXT, 1090, 10) + 26
    save(img, "frame5.png")
    return frames


def make_video(report: dict, chart_img, path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        frames = video_frames(report, chart_img, tmp)
        concat = tmp / "concat.txt"
        lines = []
        for frame in frames:
            lines.append(f"file '{frame}'")
            lines.append("duration 3")
        lines.append(f"file '{frames[-1]}'")
        concat.write_text("\n".join(lines), encoding="utf-8")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat),
             "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-t", "15",
             "-movflags", "+faststart", str(path)],
            check=True, capture_output=True, text=True,
        )


def main() -> int:
    documents = json.loads((ROOT / "examples" / "corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "examples" / "questions.json").read_text(encoding="utf-8"))
    report = sweep_configs(documents, questions, k=3)
    write_reports(report)
    chart = draw_chart(report, OUT / "metrics_chart.png")
    draw_cli(capture_cli(), OUT / "cli_output.png")
    make_video(report, chart, OUT / "raglens_demo.mp4")
    for c in report["configs"]:
        m = c["metrics"]
        print(f"{c['name']:<16} chunks={c['num_chunks']:<4} "
              f"Recall@3={m['recall_at_k']:.3f} Precision@3={m['precision_at_k']:.3f} "
              f"MRR={m['mrr']:.3f} Hit@3={m['hit_rate_at_k']:.3f}")
    print(f"Recommended: {report['recommended']}")
    print(f"Artifacts written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
