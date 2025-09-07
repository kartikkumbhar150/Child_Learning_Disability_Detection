# report_generator.py
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from fpdf import FPDF
from predict import predict_file
from scipy.signal import welch

OUTPUT_DIR = "reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def compute_bandpowers(segment, fs=128):
    # segment shape: (time, channels)
    freqs, psd = welch(segment, fs=fs, nperseg=128, axis=0)
    bands = {'delta':(1,4),'theta':(4,8),'alpha':(8,13),'beta':(13,30),'gamma':(30,45)}
    res = {}
    for b,(low,high) in bands.items():
        idx = (freqs >= low) & (freqs <= high)
        res[b] = psd[idx,:].sum(axis=0)  # per-channel
    return res  # dict of arrays (channels,)

def make_pdf_report(matfile_path, out_pdf=None):
    report, probs, segs = predict_file(matfile_path)
    # compute bandpowers on first segment as example
    bandpowers = compute_bandpowers(segs[0])
    # plot mean probability over segments
    plt.figure()
    plt.plot(probs[:,1])
    plt.title("ADHD Probability per Segment")
    plt.xlabel("Segment index")
    plt.ylabel("P(ADHD)")
    prob_plot = os.path.join(OUTPUT_DIR, "prob_plot.png")
    plt.savefig(prob_plot)
    plt.close()

    # simple bandpower table (average across channels)
    bp_means = {k: float(v.mean()) for k,v in bandpowers.items()}

    # build pdf
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 8, f"EEG ADHD Report - {report['file']}", ln=True)
    pdf.ln(4)
    pdf.cell(0, 6, f"Prediction (subject-level): {'ADHD' if report['prediction_label'] == 1 else 'Control'}", ln=True)
    pdf.cell(0, 6, f"Mean ADHD probability: {report['mean_adhd_probability']:.4f}", ln=True)
    pdf.cell(0, 6, f"Segments used: {report['segments_used']}", ln=True)
    pdf.ln(6)
    pdf.cell(0, 6, "Bandpowers (mean across channels):", ln=True)
    for k,v in bp_means.items():
        pdf.cell(0, 6, f"  {k}: {v:.6e}", ln=True)
    pdf.ln(6)
    pdf.image(prob_plot, x=10, w=180)
    out_pdf = out_pdf or os.path.join(OUTPUT_DIR, f"{os.path.splitext(report['file'])[0]}_report.pdf")
    pdf.output(out_pdf)
    print("Saved report to", out_pdf)
    return out_pdf

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", required=True, help="Path to .mat file to generate report for")
    args = parser.parse_args()
    make_pdf_report(args.mat)
