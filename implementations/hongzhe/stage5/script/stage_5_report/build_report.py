"""Build the Stage 5 report from recorded experiment results.

The report is a draft until --code-url points to an accessible copy of the code.
No test scores or training settings are filled in without a results JSON file.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


REPO = Path(__file__).resolve().parents[2]
COURSE = REPO.parent
DEFAULT_RESULTS = REPO / "result" / "stage_5_result" / "experiment_results.json"
DEFAULT_REPORT = COURSE / "Project" / "Stage 5" / "ECS170_Stage5_Report_Draft.docx"
DATASETS = ("cora", "citeseer", "pubmed")
DISPLAY = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
RUNS = ("baseline", "deeper")
METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
def load_team(path: Path) -> tuple[str, list[tuple[str, str, str]]]:
    """Read the current roster from a local file kept outside this repository."""
    data = json.loads(path.read_text(encoding="utf-8"))
    name = data.get("team_name")
    members = data.get("members")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Team JSON needs a nonempty team_name")
    if not isinstance(members, list) or not 1 <= len(members) <= 5:
        raise ValueError("Team JSON needs 1 to 5 members")
    roster = []
    for member in members:
        if not isinstance(member, dict):
            raise ValueError("Each team member must be an object")
        fields = tuple(member.get(key) for key in ("name", "student_id", "email"))
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise ValueError("Each member needs name, student_id, and email")
        roster.append(fields)
    return name, roster


def font(size: int = 24, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def require_results(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Experiment results not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    expected_splits = {"cora": (7, 20, 150), "citeseer": (6, 20, 200), "pubmed": (3, 20, 200)}
    for name in DATASETS:
        dataset = data["datasets"][name]
        classes, train_per_class, test_per_class = expected_splits[name]
        for run_name in RUNS:
            run = dataset["runs"][run_name]
            for metric in METRICS:
                value = run["test_metrics"][metric]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid {name}/{run_name}/{metric}: {value!r}")
            if not run["history"]["train_loss"]:
                raise ValueError(f"No training-loss history for {name}/{run_name}")
        split = dataset["split"]
        if (
            dataset["n_classes"] != classes
            or split["train_per_class"] != train_per_class
            or split["test_per_class"] != test_per_class
            or split["train_count"] != classes * train_per_class
            or split["test_count"] != classes * test_per_class
        ):
            raise ValueError(f"Official train/test counts are not met for {name}")
        if split["train_count"] + split["val_count"] + split["test_count"] > dataset["n_nodes"]:
            raise ValueError(f"Impossible split sizes for {name}")
    return data


def architecture_figure(dataset: dict, path: Path) -> None:
    hidden = dataset["runs"]["baseline"]["model"]["hidden_dims"]
    n_features, n_classes = dataset["n_features"], dataset["n_classes"]
    labels = [f"Node features\nN x {n_features}"]
    before = n_features
    for width in hidden:
        labels.append(f"GCN + ReLU\n{before} to {width}")
        before = width
    labels.append(f"GCN output\n{before} to {n_classes}")
    labels.append("Node class\nlogits")
    image = Image.new("RGB", (1800, 235), "white")
    draw = ImageDraw.Draw(image)
    title_font = font(27, bold=True)
    body_font = font(24)
    draw.text((25, 10), "Baseline graph convolutional network", fill="#19344b", font=title_font)
    margin, gap = 26, 40
    width = (1800 - 2 * margin - gap * (len(labels) - 1)) / len(labels)
    for i, label in enumerate(labels):
        x0 = int(margin + i * (width + gap))
        x1 = int(x0 + width)
        draw.rounded_rectangle((x0, 70, x1, 190), radius=16, fill="#e9f2fa", outline="#406581", width=3)
        lines = label.split("\n")
        for j, line in enumerate(lines):
            box = draw.textbbox((0, 0), line, font=body_font)
            tx = x0 + (width - (box[2] - box[0])) / 2
            draw.text((tx, 98 + 32 * j), line, fill="#19344b", font=body_font)
        if i < len(labels) - 1:
            arrow_x = x1 + 7
            y = 130
            draw.line((arrow_x, y, arrow_x + 27, y), fill="#406581", width=4)
            draw.polygon(((arrow_x + 27, y), (arrow_x + 18, y - 8), (arrow_x + 18, y + 8)), fill="#406581")
    draw.text((26, 209), "Each GCN layer uses the graph adjacency with self-loops and symmetric normalization.", fill="#425b6b", font=font(20))
    image.save(path)


def loss_figure(data: dict, path: Path) -> None:
    image = Image.new("RGB", (1800, 595), "white")
    draw = ImageDraw.Draw(image)
    title_font, axis_font = font(24, bold=True), font(19)
    train_color, val_color = "#1f77b4", "#d17c22"
    for panel, name in enumerate(DATASETS):
        x = 35 + panel * 595
        left, top, right, bottom = x + 55, 75, x + 555, 520
        run = data["datasets"][name]["runs"]["baseline"]
        train = [float(v) for v in run["history"]["train_loss"]]
        val = [float(v) for v in run["history"].get("val_loss", [])]
        ymax = max(train + val) * 1.08
        ymax = max(ymax, 1e-6)
        draw.text((x + 65, 17), DISPLAY[name], fill="#19344b", font=title_font)
        draw.line((left, top, left, bottom, right, bottom), fill="#32475b", width=3)
        for tick in range(5):
            yy = bottom - tick * (bottom - top) / 4
            value = ymax * tick / 4
            draw.line((left - 6, yy, right, yy), fill="#e4e9ed", width=2)
            draw.text((x, yy - 10), f"{value:.2f}", fill="#465764", font=axis_font)
        draw.text((left + 200, bottom + 17), "Epoch", fill="#465764", font=axis_font)
        draw.text((x + 4, top - 29), "Loss", fill="#465764", font=axis_font)
        draw.text((left, bottom + 17), "1", fill="#465764", font=axis_font)
        draw.text((right - 45, bottom + 17), str(len(train)), fill="#465764", font=axis_font)
        for values, color in ((train, train_color), (val, val_color)):
            if not values:
                continue
            coords = [
                (left + i * (right - left) / max(len(values) - 1, 1), bottom - v * (bottom - top) / ymax)
                for i, v in enumerate(values)
            ]
            if len(coords) == 1:
                cx, cy = coords[0]
                draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=color)
            else:
                draw.line(coords, fill=color, width=4, joint="curve")
        lx = x + 340
        draw.line((lx, 32, lx + 26, 32), fill=train_color, width=4)
        draw.text((lx + 31, 21), "train", fill="#465764", font=axis_font)
        if val:
            draw.line((lx + 100, 32, lx + 126, 32), fill=val_color, width=4)
            draw.text((lx + 131, 21), "val", fill="#465764", font=axis_font)
    image.save(path)


def set_cell_text(cell, value: str, bold: bool = False) -> None:
    cell.text = ""
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run(value)
    run.font.name = "Times New Roman"
    run.font.size = Pt(8.5)
    run.bold = bold


def add_table(doc: Document, headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, value in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], value, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_heading(doc: Document, text: str, level: int) -> None:
    p = doc.add_paragraph(style="Heading 1" if level == 1 else "Heading 2")
    p.add_run(text)


def add_paragraph(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(3)


def add_link(doc: Document, url: str) -> None:
    if not url.startswith(("https://", "http://")):
        raise ValueError("--code-url must be an http(s) URL")
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    relationship = p.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "145A88")
    props.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(underline)
    run.append(props)
    text = OxmlElement("w:t")
    text.text = url
    run.append(text)
    link.append(run)
    p._p.append(link)


def pct(value: float) -> str:
    return f"{100 * value:.2f}"


def build_document(data: dict, output: Path, code_url: str | None, team_name: str, team: list[tuple[str, str, str]], tmp: Path) -> None:
    architecture = tmp / "architecture.png"
    losses = tmp / "losses.png"
    architecture_figure(data["datasets"]["cora"], architecture)
    loss_figure(data, losses)

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = Inches(0.62)
    sec.left_margin = sec.right_margin = Inches(0.68)
    sec.header_distance = sec.footer_distance = Inches(0.32)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    normal.paragraph_format.line_spacing = 1
    normal.paragraph_format.space_after = Pt(3)
    for style_name, size in (("Heading 1", 10.5), ("Heading 2", 10)):
        style = styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(5)
        style.paragraph_format.space_after = Pt(2)
        style.paragraph_format.keep_with_next = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("ECS 170, Fall 2026 — Stage 5 Project Report")
    run.font.name = "Times New Roman"
    run.font.size = Pt(13)
    run.bold = True
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(team_name)
    run.font.size = Pt(10.5)
    run.bold = True
    add_table(doc, ("Team member", "Student ID", "Email"), team)

    add_heading(doc, "1. Task Description", 1)
    add_paragraph(
        doc,
        "We train graph convolutional networks (GCNs) to classify nodes in the instructor-provided "
        "Cora, CiteSeer, and PubMed citation graphs. Each experiment uses a random class-balanced "
        "training set, a disjoint validation set, and a disjoint test set. The graph structure and "
        "node features are available to the network. Only training labels enter gradient updates; "
        "validation labels select the checkpoint, and test labels are reserved for evaluation.",
    )

    add_heading(doc, "2. Model Description", 1)
    baseline_model = data["datasets"]["cora"]["runs"]["baseline"]["model"]
    deeper_model = data["datasets"]["cora"]["runs"]["deeper"]["model"]
    add_paragraph(
        doc,
        "Each layer aggregates neighboring node representations using the adjacency matrix with "
        "self-loops and symmetric degree normalization, then applies a learned linear map. Hidden "
        "layers use ReLU and dropout; the final layer produces one logit per class. The baseline "
        f"has hidden dimensions {baseline_model['hidden_dims']} and dropout {baseline_model['dropout']}; "
        f"the depth ablation uses hidden dimensions {deeper_model['hidden_dims']} and dropout "
        f"{deeper_model['dropout']}. Cross-entropy is calculated on training nodes only.",
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(architecture), width=Inches(7.0))
    add_paragraph(doc, "Figure 1. Baseline GCN architecture; each dataset uses its own input and class dimensions.")

    add_heading(doc, "3. Experiment Settings", 1)
    add_heading(doc, "3.1 Dataset Description", 2)
    dataset_rows: list[tuple[str, ...]] = []
    for name in DATASETS:
        ds = data["datasets"][name]
        sp = ds["split"]
        dataset_rows.append((DISPLAY[name], str(ds["n_nodes"]), str(ds["n_features"]), str(ds["n_classes"]),
                             str(sp["train_count"]), str(sp["val_count"]), str(sp["test_count"])))
    add_table(doc, ("Dataset", "Nodes", "Features", "Classes", "Train", "Val", "Test"), dataset_rows)
    split_text = "; ".join(
        f"{DISPLAY[name]} {data['datasets'][name]['split']['train_per_class']}/"
        f"{data['datasets'][name]['split']['test_per_class']}"
        for name in DATASETS
    )
    split_seeds = "; ".join(
        f"{DISPLAY[name]} {data['datasets'][name]['split']['seed']}" for name in DATASETS
    )
    add_paragraph(doc, f"Train/test nodes per class: {split_text}. Samples are disjoint. "
                       f"Split seeds: {split_seeds}.")

    add_heading(doc, "3.2 Detailed Experimental Setups", 2)
    setup_rows: list[tuple[str, ...]] = []
    for name in DATASETS:
        for run_name in RUNS:
            run = data["datasets"][name]["runs"][run_name]
            tr = run["training"]
            model = run["model"]
            setup_rows.append((DISPLAY[name], run_name, str(model["hidden_dims"]),
                               str(model["dropout"]), str(tr["learning_rate"]),
                               str(tr["weight_decay"]), str(tr["best_epoch"])))
    add_table(doc, ("Dataset", "Model", "Hidden dims", "Dropout", "LR", "Weight decay", "Best epoch"), setup_rows)
    first_training = data["datasets"]["cora"]["runs"]["baseline"]["training"]
    training_seeds = "; ".join(
        f"{DISPLAY[name]} {data['datasets'][name]['runs']['baseline']['training']['seed']}"
        for name in DATASETS
    )
    add_paragraph(doc, f"Device: {data['device']}; base random seed: {data['seed']}. "
                       f"Training seeds: {training_seeds}. "
                       f"Features: {data['feature_preprocessing']}. "
                       f"Optimizer: {first_training['optimizer']}. "
                       f"Initialization: {baseline_model['initialization']}. "
                       f"The requested maximum is {first_training['epochs_requested']} epochs; "
                       f"early stopping patience is {first_training['patience']}. "
                       "The checkpoint with the lowest validation loss is used for test evaluation.")

    add_heading(doc, "3.3 Evaluation Metrics", 2)
    add_paragraph(doc, "Accuracy is the fraction of correctly classified test nodes. Precision, "
                       "recall, and F1 are computed for each class and averaged equally across classes (macro average).")

    add_heading(doc, "3.4 Source Code", 2)
    if code_url:
        add_link(doc, code_url)
    else:
        add_paragraph(doc, "PENDING: Add an accessible GitHub or shared-drive link to the Stage 5 source code before submission.")

    add_heading(doc, "3.5 Training Convergence Plot", 2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(losses), width=Inches(7.0))
    add_paragraph(doc, "Figure 2. Baseline training loss and validation loss by epoch on each dataset.")
    selected_epochs = "; ".join(
        f"{DISPLAY[name]} {data['datasets'][name]['runs']['baseline']['training']['best_epoch']}"
        for name in DATASETS
    )
    cite_history = data["datasets"]["citeseer"]["runs"]["baseline"]["history"]
    cite_best = data["datasets"]["citeseer"]["runs"]["baseline"]["training"]["best_epoch"]
    if (
        all(data["datasets"][name]["runs"]["baseline"]["history"]["train_loss"][-1]
            < data["datasets"][name]["runs"]["baseline"]["history"]["train_loss"][0]
            for name in DATASETS)
        and cite_history["val_loss"][-1] > cite_history["val_loss"][cite_best - 1]
        and cite_history["train_loss"][-1] < cite_history["train_loss"][cite_best - 1]
    ):
        add_paragraph(doc, "Training loss fell on all three datasets; CiteSeer validation loss rose "
                           "after its early minimum while training loss continued to fall. "
                           f"Lowest-validation-loss baseline checkpoints were at epochs {selected_epochs}.")
    else:
        add_paragraph(doc, f"Lowest-validation-loss baseline checkpoints were at epochs {selected_epochs}.")

    add_heading(doc, "3.6 Model Performance", 2)
    score_rows: list[tuple[str, ...]] = []
    for name in DATASETS:
        for run_name in RUNS:
            m = data["datasets"][name]["runs"][run_name]["test_metrics"]
            score_rows.append((DISPLAY[name], run_name, *(pct(m[k]) for k in METRICS)))
    add_table(doc, ("Dataset", "Model", "Accuracy %", "Precision %", "Recall %", "F1 %"), score_rows)

    add_heading(doc, "3.7 Ablation Studies", 2)
    changes = {}
    for name in DATASETS:
        runs = data["datasets"][name]["runs"]
        base = runs["baseline"]["test_metrics"]["f1_macro"]
        deeper = runs["deeper"]["test_metrics"]["f1_macro"]
        changes[name] = 100 * (deeper - base)
    if changes["pubmed"] > 0 and changes["cora"] < 0 and changes["citeseer"] < 0:
        interpretation = (
            f"Adding one hidden GCN layer raised PubMed test macro F1 by {changes['pubmed']:.2f} "
            f"percentage points, while Cora and CiteSeer fell by {-changes['cora']:.2f} and "
            f"{-changes['citeseer']:.2f} points, respectively."
        )
    else:
        interpretation = "Adding one hidden GCN layer changed test macro F1 by " + "; ".join(
            f"{DISPLAY[name]} {changes[name]:+.2f} percentage points" for name in DATASETS
        ) + "."
    add_paragraph(doc, interpretation + " These differences describe one sampled split and seed; "
                       "they do not establish statistical significance.")

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("ECS 170 Stage 5  |  ")
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    footer._p.append(page)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--code-url", help="Accessible published source-code URL")
    parser.add_argument("--team-json", type=Path, required=True,
                        help="Local team roster JSON, kept outside the Git repository")
    args = parser.parse_args()
    data = require_results(args.results)
    team_name, team = load_team(args.team_json)
    with tempfile.TemporaryDirectory(prefix="ecs170-stage5-report-") as tmp:
        build_document(data, args.output, args.code_url, team_name, team, Path(tmp))
    print(args.output)


if __name__ == "__main__":
    main()
