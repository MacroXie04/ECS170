"""Build the separate Stage 5 PDF from completed, audited result files."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, Flowable,
)

ROOT = Path(__file__).resolve().parents[2]
PAPER = "https://arxiv.org/pdf/1609.02907"
CODE = "https://github.com/MacroXie04/ECS170/tree/Zz_Wang/script/stage_5_script"
TARGETS = {"cora": 80.1, "citeseer": 67.9, "pubmed": 78.9}
TARGET_SEMS = {"cora": 0.5, "citeseer": 0.5, "pubmed": 0.7}
NAMES = ["cora", "citeseer", "pubmed"]


class Architecture(Flowable):
    def __init__(self):
        super().__init__()
        self.width = 528
        self.height = 75

    def draw(self):
        canvas = self.canv
        labels = [
            ["Node features X", "N x F"],
            ["Dropout > GCN", "F > H"],
            ["ReLU embedding", "N x H"],
            ["Dropout > GCN", "H > C logits"],
            ["Softmax / argmax", "Node classes"],
        ]
        box_width = 94
        for index, lines in enumerate(labels):
            x = index * 108
            canvas.setFillColor(colors.HexColor("#edf3fa"))
            canvas.setStrokeColor(colors.HexColor("#30638e"))
            canvas.roundRect(x, 25, box_width, 43, 4, fill=1)
            canvas.setFillColor(colors.HexColor("#172a3a"))
            canvas.setFont("Helvetica", 8.5)
            canvas.drawCentredString(x + box_width / 2, 52, lines[0])
            canvas.drawCentredString(x + box_width / 2, 37, lines[1])
            if index < len(labels) - 1:
                canvas.line(x + box_width, 46, x + 106, 46)
                canvas.line(x + 103, 49, x + 106, 46)
                canvas.line(x + 103, 43, x + 106, 46)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(0, 8, "Both GCN layers aggregate with the same normalized sparse adjacency matrix.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "result" / "stage_5_result")
    parser.add_argument("--team-info", type=Path, required=True, help="Local JSON with team_name and members")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads((args.results / "audit.json").read_text())
    if audit["status"] != "passed":
        raise ValueError("Result audit must pass before building the report")
    summaries = {}
    records = {}
    for name in NAMES:
        summaries[name] = json.loads((args.results / name / "summary.json").read_text())
        config = summaries[name]["final"]["configuration"]
        seed = summaries[name]["final"]["seeds"][0]
        records[name] = json.loads((args.results / name / config / f"seed_{seed}" / "record.json").read_text())
    team = json.loads(args.team_info.read_text())
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Body10", fontName="Helvetica", fontSize=10, leading=12, spaceAfter=6))
    styles.add(ParagraphStyle("Small9", fontName="Helvetica", fontSize=8.5, leading=10.5, spaceAfter=4))
    styles.add(ParagraphStyle("Heading12", fontName="Helvetica-Bold", fontSize=12, leading=14,
                             textColor=colors.HexColor("#234e70"), spaceBefore=8, spaceAfter=6))
    styles.add(ParagraphStyle("Title16", fontName="Helvetica-Bold", fontSize=16, leading=19, spaceAfter=6))
    styles.add(ParagraphStyle("Table9", fontName="Helvetica", fontSize=9, leading=11))
    styles.add(ParagraphStyle("Caption9", fontName="Helvetica", fontSize=8.5, leading=10.5,
                             alignment=TA_CENTER, spaceAfter=6))
    story = []

    def paragraph(text, style="Body10"):
        story.append(Paragraph(text, styles[style]))

    def heading(text):
        paragraph(text, "Heading12")

    def table(rows, widths):
        cells = []
        for row in rows:
            cells.append([])
            for cell in row:
                cells[-1].append(Paragraph(escape(str(cell)), styles["Table9"]))
        result = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        result.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5eef6")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#4c6b83")),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#d0dbe3")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(result)
        story.append(Spacer(1, 6))

    paragraph("ECS 170 Artificial Intelligence - Fall 2026", "Small9")
    paragraph("Course Project: Stage 5 Report", "Title16")
    paragraph("<b>Team:</b> " + escape(team["team_name"]))
    rows = [["Team member", "Student ID", "Email"]]
    for member in team["members"]:
        rows.append([member["name"], member["student_id"], member["email"]])
    table(rows, [165, 115, 248])
    paragraph("This report covers Zizheng Wang's implementation and experiments on the Zz_Wang branch.", "Small9")
    heading("Section 1: Task Description")
    paragraph("We trained graph convolutional networks to classify documents in Cora, Citeseer and Pubmed. "
              "Each node contains a document feature vector, and citation links connect the nodes. "
              "The model learns node embeddings from features and neighboring nodes using only 20 training labels per class.")
    heading("Section 2: Model Description")
    paragraph("We implemented graph convolution directly in PyTorch. Each layer first transforms features with a learned "
              "weight matrix and then aggregates them with a sparse normalized adjacency matrix: "
              "H<sub>l+1</sub> = activation(Ahat H<sub>l</sub> W<sub>l</sub>). "
              "We add self loops and use Ahat = D<sup>-1/2</sup> (A + I) D<sup>-1/2</sup>, where D contains the row sums of A + I.")
    story.append(Architecture())
    paragraph("Figure 1. Two-layer GCN. H is the hidden width; F and C depend on the dataset. "
              "Cross-entropy receives raw logits. The depth-3 comparison adds one hidden GCN and ReLU.", "Caption9")
    heading("Section 3: Experiment Settings")
    heading("3.1 Dataset Description")
    rows = [["Dataset", "Nodes", "Features", "Classes", "Train / val / test"]]
    for name in NAMES:
        record = records[name]
        stats = record["statistics"]
        sizes = record["split_sizes"]
        rows.append([name.capitalize(), f'{stats["nodes"]:,}', f'{stats["features"]:,}', stats["classes"],
                     f'{sizes["train"]} / {sizes["val"]} / {sizes["test"]}'])
    table(rows, [90, 66, 70, 57, 245])
    paragraph("We used the instructor's node/link files and adapted the supplied Dataset_Loader_Node_Classification.py. "
              "We map node IDs to matrix rows, sort class names, remove repeated edges, treat citations as undirected, "
              "and normalize each feature row by its sum. Zero feature rows stay zero. "
              "The provided Citeseer data has 3,312 nodes, which differs from the 3,327-node version in the paper.")
    paragraph("For each random split, we sample 20 training nodes per class. We then sample 150 test nodes per class in Cora "
              "and 200 per class in Citeseer and Pubmed, following the dataset ReadMe. From the remaining nodes, we select "
              "500 validation nodes for Cora/Pubmed and 29 per class (174 total) for Citeseer. The three sets are disjoint. All graph features and edges are available for "
              "transductive propagation; only training labels contribute to the gradient.")

    story.append(PageBreak())
    heading("3.2 Detailed Experimental Setups")
    paragraph("The baseline uses two GCN layers, hidden width 16, ReLU, dropout 0.5 before each layer, and Xavier uniform "
              "weight initialization. There are no bias terms. Adam uses learning rate 0.01. The objective is mean training "
              "cross-entropy plus 0.5 x the L2 coefficient x the squared norm of the first layer weights. The baseline coefficient is 0.0005. We run at most 200 full-graph "
              "epochs for Cora and Pubmed, and 500 for Citeseer, on CPU with two threads. Training stops after 30 epochs without a lower validation cross-entropy; "
              "we restore the checkpoint with the lowest validation loss.")
    paragraph("We compare baseline, hidden32, depth3, no_dropout and no_edges on three matched splits per dataset. "
              "Citeseer also compares hidden64, low_l2 (32 hidden units, L2 coefficient 0.00005) and tfidf "
              "(32 hidden units, smoothed IDF weighting followed by row normalization). IDF uses document frequency over all graph features, without labels. "
              "The no_edges control uses identity propagation, equivalent to an MLP, and is excluded from GCN selection. "
              "For each dataset, we select the GCN with the highest mean validation accuracy; ties use lower mean validation loss. "
              "We save this decision before evaluating tests, then extend that configuration to seven additional splits. "
              "The final result includes all ten prescribed seeds. Each seed controls both partitioning and initialization.")
    paragraph("Cora and Pubmed use seeds 170-179. An initial 200-epoch Citeseer experiment gave 66.11% mean test accuracy; "
              "all three no_dropout tuning runs reached their minimum validation loss at the training limit. We retained "
              "that pilot and extended training to 500 epochs on seeds 270-279, obtaining 65.74%. Its tuning validation sets "
              "contained only 6, 2 and 7 AI nodes out of 500, despite the balanced course test. We then fixed balanced validation, "
              "the three added candidates, and seeds 370-379 before the final Citeseer experiment. Both pilots are retained; "
              "the final result is not pooled with them or selected by the best test seed.", "Small9")
    rows = [["Dataset", "Chosen configuration", "Layer dimensions", "Parameters / L2"]]
    for name in NAMES:
        record = records[name]
        settings = record["model_settings"]
        dimensions = [settings["input_size"]]
        for _ in range(settings["depth"] - 1):
            dimensions.append(settings["hidden_size"])
        dimensions.append(settings["class_count"])
        parameters = 0
        for index in range(len(dimensions) - 1):
            parameters += dimensions[index] * dimensions[index + 1]
        rows.append([name.capitalize(), record["configuration"], " > ".join(map(str, dimensions)),
                     f'{parameters:,} / {record["first_layer_l2"]}'])
    table(rows, [75, 133, 200, 120])
    heading("3.3 Evaluation Metrics")
    paragraph("Accuracy is the fraction of correctly classified test nodes. Precision measures how many predictions for a class "
              "are correct; recall measures how many nodes of that class are found. F1 is their harmonic mean. "
              "We report macro precision, recall and F1, averaging equally over classes. Results are arithmetic means over "
              "ten runs. SD describes variation across runs; SEM = SD / sqrt(10).")
    heading("3.4 Source Code")
    paragraph(f'<link href="{CODE}" color="#1b5f9c">MacroXie04/ECS170 - Zz_Wang / script/stage_5_script</link>. '
              'Implementation files are in local_code/stage_5_code; saved results are in result/stage_5_result.', "Small9")
    heading("References")
    paragraph(f'[1] T. N. Kipf and M. Welling. Semi-Supervised Classification with Graph Convolutional Networks. '
              f'ICLR 2017. <link href="{PAPER}" color="#1b5f9c">arXiv:1609.02907</link>.', "Small9")
    paragraph('[2] ECS 170 Fall 2026 project description, Stage 5 dataset ReadMe, supplied '
              'Dataset_Loader_Node_Classification.py, and Stage 2-5 report template.', "Small9")
    paragraph('[3] Jiawei Zhang. ECS 170: Project Stage 5 Required Scores. Canvas message, December 1, 2026.', "Small9")
    paragraph('[4] Original GCN authors\' implementation: '
              '<link href="https://github.com/tkipf/gcn" color="#1b5f9c">github.com/tkipf/gcn</link>. '
              'Used as a reference for normalization and training settings; the GCN model here is implemented in PyTorch.', "Small9")
    story.append(PageBreak())
    heading("3.5 Training Convergence Plot")
    story.append(Image(str(args.results / "learning_curves.png"), width=528, height=269))
    paragraph("Figure 2. Training and validation cross-entropy (top) and accuracy (bottom), using the first seed of each dataset's final experiment. "
              "Dashed vertical lines mark the restored checkpoints. Training curves use evaluation mode, "
              "so dropout is disabled. The plotted cross-entropy excludes the L2 penalty. Test labels are not used in these curves.", "Caption9")

    heading("3.6 Model Performance")
    rows = [["Dataset", "Accuracy (%)", "Macro precision", "Macro recall", "Macro F1"]]
    for name in NAMES:
        final = summaries[name]["final"]
        cells = [name.capitalize(), f'{100 * final["accuracy"]["mean"]:.2f} +/- {100 * final["accuracy"]["sd"]:.2f}']
        for metric in ["macro_precision", "macro_recall", "macro_f1"]:
            cells.append(f'{final[metric]["mean"]:.4f}')
        rows.append(cells)
    table(rows, [78, 140, 108, 104, 98])
    paragraph("Table 1. Final held-out test metrics averaged over ten random splits and initializations. "
              "The +/- values in this table are sample SD, not SEM.", "Caption9")
    rows = [["Dataset", "Our mean +/- SEM (%)", "Professor's reference (%)", "Difference (pp)"]]
    for name in NAMES:
        final = summaries[name]["final"]["accuracy"]
        mean = 100 * final["mean"]
        rows.append([name.capitalize(), f'{mean:.2f} +/- {100 * final["sem"]:.2f}',
                     f'{TARGETS[name]:.1f} +/- {TARGET_SEMS[name]:.1f}', f'{mean - TARGETS[name]:+.2f}'])
    table(rows, [78, 160, 166, 124])
    paragraph("Table 2. Reference comparison with the GCN random-split row in Kipf and Welling, Table 2, page 7. "
              "The paper reports SEM over ten random splits. The professor's December 1 message identifies these reference "
              "means. Our tests follow the course's balanced per-class counts, whereas the paper uses 1,000 test nodes. "
              "These results are a course reproduction with a different evaluation sample, rather than an identical benchmark.", "Caption9")
    paragraph("Cora and Pubmed exceed the reference means. Citeseer reaches 66.48%, which is 1.42 percentage points below "
              "the 67.9% reference mean. We therefore do not claim to exceed all three reference scores. "
              "The retained pilots and final fixed-seed results show both the changes attempted and the remaining gap.", "Small9")
    story.append(PageBreak())
    heading("3.7 Ablation Studies")
    rows = [["Configuration", "Cora val / test (%)", "Citeseer val / test (%)", "Pubmed val / test (%)"]]
    for config_name in ["baseline", "hidden32", "depth3", "no_dropout", "no_edges", "hidden64", "low_l2", "tfidf"]:
        row = [config_name]
        for name in NAMES:
            cell = "Not run"
            for ablation in summaries[name]["ablations"]:
                if ablation["configuration"] == config_name:
                    cell = f'{100 * ablation["mean_val_accuracy"]:.2f} / {100 * ablation["test_accuracy_mean"]:.2f}'
            row.append(cell)
        rows.append(row)
    table(rows, [105, 141, 141, 141])
    paragraph("Table 3. Paired comparisons on three tuning splits: 170-172 for Cora/Pubmed and 370-372 for Citeseer. All variants use the same split within "
              "each seed. Validation scores determined the GCN configuration; test scores were added after selection. "
              "The selected configuration's final ten-run score in Table 1 uses seven additional splits.", "Caption9")
    paragraph("Increasing the hidden width and removing dropout have different effects across datasets. "
              "The third layer does not consistently improve validation accuracy. The no_edges control is lower than the "
              "selected GCN on all three datasets, supporting the value of citation information in this experiment. "
              "With only three paired tuning splits, small differences between configurations should be interpreted cautiously.")
    heading("Reproducibility and checks")
    paragraph("Each run saves its data hashes, class order, indices, settings, learning history, checkpoint and test predictions. "
              "An independent audit reloads every checkpoint, regenerates the partitions, verifies class counts and disjointness, "
              "and recomputes the metrics. Unit tests also confirm that changing only test labels cannot change training or "
              "checkpoint selection. The report is generated from these audited files.")

    heading("Node Embeddings and Interpretation")
    paragraph("The hidden representation of every node is saved for the first seed of each selected configuration. "
              "We use principal component analysis to project the learned vectors into two dimensions. "
              "PCA fits the vectors for the full graph, and the plot shows only test nodes, colored by their actual classes. "
              "Labels are used for coloring after training, not as PCA inputs.")
    story.append(Image(str(args.results / "embeddings.png"), width=528, height=149))
    paragraph("Figure 3. Two-dimensional PCA views of learned node embeddings. The plot summarizes only two directions "
              "of variation; overlapping points do not directly measure classification accuracy.", "Caption9")
    paragraph("The ten final runs measure combined variation in both the sampled nodes and the initial weights. "
              "They do not isolate initialization noise. The first three splits also inform configuration selection through "
              "their validation labels, while their test labels remain held out. Further evaluation on new splits would provide "
              "a stronger estimate of performance beyond this fixed experiment.")

    def footer(canvas, document):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#536677"))
        canvas.drawString(42, 24, "ECS 170 | Stage 5 | Zizheng Wang")
        canvas.drawRightString(570, 24, str(document.page))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(args.output), pagesize=(612, 792), leftMargin=42, rightMargin=42,
                                 topMargin=36, bottomMargin=36, title="ECS170 Stage 5 Report - Zizheng Wang",
                                 author="Zizheng Wang")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(args.output)


if __name__ == "__main__":
    main()
