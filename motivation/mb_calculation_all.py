"""
MB_calculation.py

Calculate the waste ratio of MB (Macroblock, 16x16) alignment for object bounding boxes.
This script demonstrates that MB-granularity region selection inherently introduces
significant irrelevant enhancement overhead (background pixels within MB-aligned regions).

Key insight: "In X% of frames, at least Y% of pixels in MB-aligned regions are background,
indicating that MB granularity naturally brings significant irrelevant enhancement overhead."

Supports multiple cameras: auto-discovers all videos under the video directory,
computes per-camera statistics, generates per-camera CDF plots, a combined CDF plot,
and a summary table image.
"""

import cv2
import numpy as np
import os
import glob
from collections import defaultdict
import matplotlib.pyplot as plt


FIG_SINGLE = (4.0, 2.8)
FONT_LABEL = 12
FONT_TICK = 8
FONT_LEGEND = 8
FONT_ANNOT = 8
LINE_WIDTH = 1.4


# ============================================================
# Data Loading
# ============================================================

def load_gt_annotations(gt_file):
    """
    Load ground truth annotations from file.
    Format: frame_id, object_id, x, y, w, h, ...

    Returns:
        dict {frame_id: [(object_id, x, y, w, h), ...]}
    """
    annotations = defaultdict(list)
    with open(gt_file, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split(',')
            if len(parts) < 6:
                continue
            try:
                frame_id = int(float(parts[0]))
                object_id = int(float(parts[1]))
                x, y, w, h = (int(float(v)) for v in parts[2:6])
                annotations[frame_id].append((object_id, x, y, w, h))
            except ValueError:
                continue
    return annotations


# ============================================================
# MB Alignment Core
# ============================================================

def align_bbox_to_mb(x, y, w, h, mb_size=16, frame_width=640, frame_height=360):
    """
    Align a bounding box to MB (macroblock) grid boundaries.

    - Top-left corner: floor to nearest MB boundary
    - Bottom-right corner: ceil to nearest MB boundary
    - Clamp to frame boundaries
    """
    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h

    x1_aligned = (x1 // mb_size) * mb_size
    y1_aligned = (y1 // mb_size) * mb_size
    x2_aligned = ((x2 + mb_size - 1) // mb_size) * mb_size
    y2_aligned = ((y2 + mb_size - 1) // mb_size) * mb_size

    x1_aligned = max(0, x1_aligned)
    y1_aligned = max(0, y1_aligned)
    x2_aligned = min(frame_width, x2_aligned)
    y2_aligned = min(frame_height, y2_aligned)

    return (x1_aligned, y1_aligned, x2_aligned - x1_aligned, y2_aligned - y1_aligned)


def compute_waste_ratio_for_frame(boxes, mb_size=16, frame_width=640, frame_height=360):
    """
    Compute the waste ratio for a single frame.

    Uses binary masks to handle overlapping boxes correctly.
    waste_ratio = 1 - A / A1
      A  = union area of original bounding boxes
      A1 = union area of MB-aligned bounding boxes

    Returns:
        (waste_ratio, A, A1) or (None, 0, 0) if no valid boxes
    """
    if len(boxes) == 0:
        return None, 0, 0

    original_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
    aligned_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)

    for (object_id, x, y, w, h) in boxes:
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_width, x + w)
        y2 = min(frame_height, y + h)

        if x2 > x1 and y2 > y1:
            original_mask[y1:y2, x1:x2] = 1

        xa, ya, wa, ha = align_bbox_to_mb(x, y, w, h, mb_size, frame_width, frame_height)
        if wa > 0 and ha > 0:
            aligned_mask[ya:ya + ha, xa:xa + wa] = 1

    A = int(np.sum(original_mask))
    A1 = int(np.sum(aligned_mask))

    if A1 == 0:
        return None, A, A1

    waste_ratio = 1.0 - A / A1
    return waste_ratio, A, A1


# ============================================================
# Visualization
# ============================================================

def visualize_mb_alignment(frame, boxes, mb_size=16, frame_width=640, frame_height=360):
    """
    Create a visualization showing original boxes (green), MB-aligned boxes (red),
    and the MB grid (gray).
    """
    vis_frame = frame.copy()

    for x in range(0, frame_width, mb_size):
        cv2.line(vis_frame, (x, 0), (x, frame_height), (200, 200, 200), 1)
    for y in range(0, frame_height, mb_size):
        cv2.line(vis_frame, (0, y), (frame_width, y), (200, 200, 200), 1)

    for (object_id, x, y, w, h) in boxes:
        cv2.rectangle(vis_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        xa, ya, wa, ha = align_bbox_to_mb(x, y, w, h, mb_size, frame_width, frame_height)
        cv2.rectangle(vis_frame, (xa, ya), (xa + wa, ya + ha), (0, 0, 255), 2)

        overlay = vis_frame.copy()
        cv2.rectangle(overlay, (xa, ya), (xa + wa, ya + ha), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.15, vis_frame, 0.85, 0, vis_frame)

        cv2.putText(vis_frame, f"ID:{object_id}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    return vis_frame


# ============================================================
# Plotting
# ============================================================

def plot_single_cdf(waste_ratios, cam_name, output_dir):
    """Generate and save CDF plot for a single camera (same style as original)."""
    sorted_ratios = np.sort(waste_ratios)*100
    cdf = np.arange(1, len(sorted_ratios) + 1) / len(sorted_ratios)
    median_val = np.median(waste_ratios)
    mean_val = np.mean(waste_ratios)
    pct_above_30 = np.mean(waste_ratios >= 0.3) * 100

    fig, ax = plt.subplots(1, 1, figsize=FIG_SINGLE)

    ax.plot(sorted_ratios, cdf, color='#2196F3', linewidth=LINE_WIDTH, label='CDF')
    ax.axvline(x=median_val*100, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
               label=f'Median = {median_val:.2%}')
    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    ax.fill_between(sorted_ratios, cdf, where=(sorted_ratios >= 0.3),
                    alpha=0.15, color='red',
                    label=f'{pct_above_30:.0f}% frames with waste >= 30%')

    ax.set_xlabel('Waste Ratio (%)', fontsize=FONT_LABEL)
    ax.set_ylabel('CDF', fontsize=FONT_LABEL)
    # ax.set_title(f'CDF of MB-Alignment Waste Ratio — {cam_name}\n'
    #              f'(Fraction of background pixels in MB-aligned object regions)', fontsize=13)
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 1)
    ax.set_xticks([20, 40, 60, 80])
    ax.tick_params(axis='both', labelsize=FONT_TICK)
    
    ax.legend(loc='lower right', fontsize=FONT_LEGEND)
    ax.annotate(f'Mean waste = {mean_val:.1%}\n'
                f'{pct_above_30:.0f}% frames >= 30% waste',
                xy=(mean_val*100, 0.5), xytext=(mean_val*100 + 0.15, 0.3),
                fontsize=FONT_ANNOT, color='darkred',
                arrowprops=dict(arrowstyle='->', color='darkred', lw=1.5),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='darkred'))

    plt.tight_layout()
    for ext in ('png', 'pdf'):
        path = os.path.join(output_dir, f"waste_ratio_cdf_{cam_name}.{ext}")
        plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    CDF plot saved: {output_dir}/waste_ratio_cdf_{cam_name}.[png|pdf]")


def plot_combined_cdf(all_results, output_dir):
    """Plot all cameras' CDFs on a single figure for comparison."""
    colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0',
              '#00BCD4', '#795548', '#607D8B']

    fig, ax = plt.subplots(figsize=FIG_SINGLE)

    # Merge all cameras' waste ratios for overall fill
    all_ratios = np.concatenate(list(all_results.values()))
    all_sorted = np.sort(all_ratios)*100
    all_cdf = np.arange(1, len(all_sorted) + 1) / len(all_sorted)
    overall_mean = np.mean(all_ratios)
    overall_median = np.median(all_ratios)
    overall_pct_above_30 = np.mean(all_ratios >= 0.3) * 100

    # Fill the overall >=30% region as background
    # ax.fill_between(all_sorted, all_cdf, where=(all_sorted >= 0.3),
    #                 alpha=0.10, color='red',
    #                 label=f'Overall: {overall_pct_above_30:.0f}% frames with waste >= 30%')

    for i, (cam_name, ratios) in enumerate(all_results.items()):
        sorted_r = np.sort(ratios)
        cdf = np.arange(1, len(sorted_r) + 1) / len(sorted_r)
        color = colors[i % len(colors)]
        mean_val = np.mean(ratios)
        cam_label = f"c{int(cam_name[1:])}" if cam_name.startswith("c") and cam_name[1:].isdigit() else cam_name
        ax.plot(sorted_r*100, cdf, color=color, linewidth=LINE_WIDTH,
                label=f'{cam_label} (mean={mean_val:.1%})')
        
    # ax.axvline(x=overall_median*100, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
    #            label=f'Overall median = {overall_median*100:.1f}%')
    ax.axvline(x=overall_mean*100, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    # ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
    
    ax.annotate(#f'Overall mean = {overall_mean*100:.1f}%\n'
                f'In about {overall_pct_above_30:.0f}% frames,\n'
                f'background >= 30%',
                xy=(overall_mean*100, 0.5), xytext=(overall_mean*100 + 12, 0.62),
                fontsize=FONT_ANNOT, color='black',
                arrowprops=dict(arrowstyle='->', color='black', lw=0.8),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='black', linewidth=0.7))
    
    ax.set_xlabel('Fraction of Background (%)', fontsize=FONT_LABEL)
    ax.set_ylabel('CDF', fontsize=FONT_LABEL)

    # ax.set_title('CDF of MB-Alignment Waste Ratio (All Cameras)', fontsize=14)
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 1)
    ax.set_xticks([20, 40, 60, 80])
    ax.tick_params(axis='both', labelsize=FONT_TICK)
    # ax.set_xlim(0, 1)
    # ax.set_ylim(0, 1.02)

    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=FONT_LEGEND)

    plt.tight_layout()
    for ext in ('png', 'pdf'):
        path = os.path.join(output_dir, f"waste_ratio_cdf_combined.{ext}")
        plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Combined CDF saved: {output_dir}/waste_ratio_cdf_combined.[png|pdf]")

def plot_combined_cdf_test(all_results, output_dir):
    """Plot all cameras' CDFs on a single figure for comparison."""
    colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0',
              '#00BCD4', '#795548', '#607D8B']

    fig, ax = plt.subplots(figsize=FIG_SINGLE)

    # Merge all cameras' waste ratios for overall fill
    all_ratios = np.concatenate(list(all_results.values()))
    all_sorted = np.sort(all_ratios)
    all_cdf = np.arange(1, len(all_sorted) + 1) / len(all_sorted)
    overall_mean = np.mean(all_ratios)
    overall_pct_above_30 = np.mean(all_ratios >= 0.3) * 100

    # Fill the overall >=30% region as background
    ax.fill_between(all_sorted, all_cdf, where=(all_sorted >= 0.3),
                    alpha=0.12, color='red',
                    label=f'Overall: {overall_pct_above_30:.0f}% frames with waste >= 30%')

    # Plot each camera's CDF
    for i, (cam_name, ratios) in enumerate(all_results.items()):
        sorted_r = np.sort(ratios)
        cdf = np.arange(1, len(sorted_r) + 1) / len(sorted_r)
        color = colors[i % len(colors)]
        mean_val = np.mean(ratios)
        ax.plot(sorted_r, cdf, color=color, linewidth=LINE_WIDTH,
                label=f'{cam_name} (mean={mean_val:.1%})')

    # Overall median line
    overall_median = np.median(all_ratios)
    ax.axvline(x=overall_median*100, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
               label=f'Overall median = {overall_median:.2%}')
    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.5)

    # Annotation
    ax.annotate(f'Overall mean = {overall_mean:.1%}\n'
                f'{overall_pct_above_30:.0f}% frames >= 30% waste',
                xy=(overall_mean, 0.5), xytext=(overall_mean + 0.15, 0.25),
                fontsize=FONT_ANNOT, color='darkred',
                arrowprops=dict(arrowstyle='->', color='darkred', lw=1.5),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='darkred'))

    ax.set_xlabel('Waste Ratio (%)', fontsize=FONT_LABEL)
    ax.set_ylabel('CDF', fontsize=FONT_LABEL)
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 1)
    plt.tick_params(axis='both', labelsize=FONT_TICK)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=FONT_LEGEND)

    plt.tight_layout()
    for ext in ('png', 'pdf'):
        path = os.path.join(output_dir, f"waste_ratio_cdf_combined.{ext}")
        plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Combined CDF saved: {output_dir}/waste_ratio_cdf_combined.[png|pdf]")

def plot_summary_table(summary_list, output_dir):
    """Generate a summary table image with per-camera statistics."""
    columns = ['Camera', 'Frames', 'Mean', 'Median', 'Std', 'Min', 'Max',
               '>=30% waste', '>=50% waste']
    cell_text = []
    for s in summary_list:
        cell_text.append([
            s['cam_name'],
            str(s['num_frames']),
            f"{s['mean']:.2%}",
            f"{s['median']:.2%}",
            f"{s['std']:.4f}",
            f"{s['min']:.2%}",
            f"{s['max']:.2%}",
            f"{s['pct_above_30']:.1f}%",
            f"{s['pct_above_50']:.1f}%",
        ])

    # Average row
    avg = {k: np.mean([s[k] for s in summary_list])
           for k in ['mean', 'median', 'std', 'min', 'max', 'pct_above_30', 'pct_above_50']}
    total_frames = sum(s['num_frames'] for s in summary_list)
    cell_text.append([
        'Average', str(total_frames),
        f"{avg['mean']:.2%}", f"{avg['median']:.2%}", f"{avg['std']:.4f}",
        f"{avg['min']:.2%}", f"{avg['max']:.2%}",
        f"{avg['pct_above_30']:.1f}%", f"{avg['pct_above_50']:.1f}%",
    ])

    fig, ax = plt.subplots(figsize=(14, 1.2 + 0.5 * len(cell_text)))
    ax.axis('off')
    ax.set_title('MB-Alignment Waste Ratio Summary (per camera)',
                 fontsize=15, fontweight='bold', pad=20)

    table = ax.table(cellText=cell_text, colLabels=columns,
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.8)

    # Style header row
    for j in range(len(columns)):
        table[0, j].set_facecolor('#2196F3')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Style average row (last data row)
    last_row = len(cell_text)
    for j in range(len(columns)):
        table[last_row, j].set_facecolor('#FFF9C4')
        table[last_row, j].set_text_props(fontweight='bold')

    # Alternate row colors for data rows
    for i in range(1, len(cell_text)):
        color = '#F5F5F5' if i % 2 == 0 else 'white'
        if i == len(cell_text):
            continue
        for j in range(len(columns)):
            table[i, j].set_facecolor(color)

    plt.tight_layout()
    for ext in ('png', 'pdf'):
        path = os.path.join(output_dir, f"waste_ratio_summary_table.{ext}")
        plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Summary table saved: {output_dir}/waste_ratio_summary_table.[png|pdf]")


# ============================================================
# Per-camera Processing
# ============================================================

def process_single_camera(video_path, gt_path, cam_name, output_dir,
                          sample_interval=10, mb_size=16, num_vis_frames=3):
    """
    Process a single camera: compute waste ratios, save CDF, visualizations, details.

    Returns:
        (waste_ratios_array, stats_dict) or (None, None) on failure
    """
    cam_dir = os.path.join(output_dir, cam_name)
    vis_dir = os.path.join(cam_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    print(f"\n{'─' * 60}")
    print(f"  Camera: {cam_name}")
    print(f"  Video:  {video_path}")
    print(f"  GT:     {gt_path}")

    # Load annotations
    annotations = load_gt_annotations(gt_path)
    if not annotations:
        print(f"  WARNING: No annotations found, skipping {cam_name}")
        return None, None

    frame_ids = sorted(annotations.keys())
    total_objects = sum(len(v) for v in annotations.values())
    print(f"  GT: {len(annotations)} annotated frames, "
          f"range [{frame_ids[0]}, {frame_ids[-1]}], {total_objects} objects")

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  WARNING: Cannot open video, skipping {cam_name}")
        return None, None

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  Video: {frame_width}x{frame_height}, {total_frames} frames")

    # GT offset: video frame 1 = GT frame_ids[0]
    gt_offset = frame_ids[0] - 1

    # Process frames
    waste_ratios = []
    frame_details = []
    video_frame_idx = 0
    sampled_count = 0
    vis_saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        video_frame_idx += 1

        if video_frame_idx % sample_interval != 0:
            continue

        gt_frame_id = video_frame_idx + gt_offset
        boxes = annotations.get(gt_frame_id, [])

        if len(boxes) == 0:
            continue

        sampled_count += 1

        waste_ratio, A, A1 = compute_waste_ratio_for_frame(
            boxes, mb_size, frame_width, frame_height
        )

        if waste_ratio is not None:
            waste_ratios.append(waste_ratio)
            frame_details.append({
                'video_frame': video_frame_idx,
                'gt_frame': gt_frame_id,
                'num_objects': len(boxes),
                'actual_area': A,
                'mb_aligned_area': A1,
                'waste_ratio': waste_ratio
            })

        # Save a few visualizations
        if vis_saved < num_vis_frames and waste_ratio is not None:
            vis = visualize_mb_alignment(frame, boxes, mb_size, frame_width, frame_height)
            # cv2.putText(vis,
            #             f"Frame {video_frame_idx} | Objs: {len(boxes)} | "
            #             f"A={A} A1={A1} | Waste: {waste_ratio:.2%}",
            #             (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            vis_path = os.path.join(vis_dir, f"mb_vis_frame_{video_frame_idx:05d}.png")
            cv2.imwrite(vis_path, vis)
            vis_saved += 1

        if sampled_count % 50 == 0:
            print(f"    Sampled {sampled_count} frames, "
                  f"video_frame={video_frame_idx}, waste={waste_ratio:.4f}")

    cap.release()

    if not waste_ratios:
        print(f"  WARNING: No valid waste ratios for {cam_name}")
        return None, None

    waste_ratios = np.array(waste_ratios)

    # Compute statistics
    stats = {
        'cam_name': cam_name,
        'num_frames': len(waste_ratios),
        'mean': float(np.mean(waste_ratios)),
        'median': float(np.median(waste_ratios)),
        'std': float(np.std(waste_ratios)),
        'min': float(np.min(waste_ratios)),
        'max': float(np.max(waste_ratios)),
        'pct_above_30': float(np.mean(waste_ratios >= 0.3) * 100),
        'pct_above_50': float(np.mean(waste_ratios >= 0.5) * 100),
    }

    print(f"  [{cam_name}] Results ({stats['num_frames']} sampled frames):")
    print(f"    Mean:   {stats['mean']:.2%}  |  Median: {stats['median']:.2%}")
    print(f"    Min:    {stats['min']:.2%}   |  Max:    {stats['max']:.2%}   |  Std: {stats['std']:.4f}")
    print(f"    >= 30% waste: {stats['pct_above_30']:.1f}% of frames")
    print(f"    >= 50% waste: {stats['pct_above_50']:.1f}% of frames")

    # Per-camera CDF plot
    plot_single_cdf(waste_ratios, cam_name, cam_dir)

    # Save detailed CSV
    csv_path = os.path.join(cam_dir, "waste_ratio_details.csv")
    with open(csv_path, 'w') as f:
        f.write("video_frame,gt_frame,num_objects,actual_area,mb_aligned_area,waste_ratio\n")
        for d in frame_details:
            f.write(f"{d['video_frame']},{d['gt_frame']},{d['num_objects']},"
                    f"{d['actual_area']},{d['mb_aligned_area']},{d['waste_ratio']:.6f}\n")

    return waste_ratios, stats


# ============================================================
# Camera Discovery
# ============================================================

def discover_cameras(video_dir, gt_dir):
    """
    Auto-discover camera video/GT pairs.
    Looks for *_aligned.avi in video_dir and matching *_aligned_gt.txt in gt_dir.

    Returns: sorted list of (video_path, gt_path, cam_name)
    """
    pairs = []
    video_files = sorted(glob.glob(os.path.join(video_dir, "*_aligned.avi")))

    for vp in video_files:
        basename = os.path.basename(vp)
        cam_name = basename.replace("_aligned.avi", "")
        gt_name = f"{cam_name}_aligned_gt.txt"
        gt_path = os.path.join(gt_dir, gt_name)

        if os.path.exists(gt_path):
            pairs.append((vp, gt_path, cam_name))
        else:
            print(f"  WARNING: GT not found for {cam_name}: {gt_path}")

    return pairs


# ============================================================
# Main
# ============================================================

def main():
    # ===== Configuration =====
    video_dir = "./dataset/aligned_videos_640"
    gt_dir = "./dataset/aligned_gt_640"
    output_dir = "./motivation/mb_calculation_out"

    sample_interval = 10  # Sample every N frames
    mb_size = 16           # Macroblock size
    num_vis_frames = 3     # Number of visualization frames per camera

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("MB Alignment Waste Ratio Calculation (Multi-Camera)")
    print("=" * 80)
    print(f"  Video dir:       {video_dir}")
    print(f"  GT dir:          {gt_dir}")
    print(f"  Output dir:      {output_dir}")
    print(f"  Sample interval: every {sample_interval} frames")
    print(f"  MB size:         {mb_size}x{mb_size}")
    print("=" * 80)

    # Discover cameras
    camera_pairs = discover_cameras(video_dir, gt_dir)
    if not camera_pairs:
        print("ERROR: No camera video/GT pairs found!")
        print(f"  Searched video dir: {os.path.abspath(video_dir)}")
        print(f"  Searched GT dir:    {os.path.abspath(gt_dir)}")
        return

    print(f"\nFound {len(camera_pairs)} camera(s):")
    for vp, gp, cn in camera_pairs:
        print(f"  {cn}: {os.path.basename(vp)} + {os.path.basename(gp)}")

    # ===== Process each camera =====
    all_results = {}       # cam_name -> waste_ratios array
    summary_list = []      # list of stats dicts

    for video_path, gt_path, cam_name in camera_pairs:
        ratios, stats = process_single_camera(
            video_path, gt_path, cam_name, output_dir,
            sample_interval=sample_interval,
            mb_size=mb_size,
            num_vis_frames=num_vis_frames
        )
        if ratios is not None:
            all_results[cam_name] = ratios
            summary_list.append(stats)

    if not summary_list:
        print("\nERROR: No cameras produced valid results!")
        return

    # ===== Cross-camera Summary =====
    print(f"\n{'=' * 80}")
    print("Cross-Camera Summary")
    print(f"{'=' * 80}")

    # Generate combined CDF plot
    print(f"Generating combined CDF plot...")
    plot_combined_cdf(all_results, output_dir)

    # Console table
    header = (f"{'Camera':<10} {'Frames':>7} {'Mean':>8} {'Median':>8} "
              f"{'Std':>8} {'Min':>8} {'Max':>8} {'>=30%':>8} {'>=50%':>8}")
    print(header)
    print("─" * len(header))
    for s in summary_list:
        print(f"{s['cam_name']:<10} {s['num_frames']:>7} {s['mean']:>7.2%} "
              f"{s['median']:>7.2%} {s['std']:>8.4f} {s['min']:>7.2%} "
              f"{s['max']:>7.2%} {s['pct_above_30']:>7.1f}% {s['pct_above_50']:>7.1f}%")
    print("─" * len(header))

    # Average row
    avg = {k: np.mean([s[k] for s in summary_list])
           for k in ['mean', 'median', 'std', 'min', 'max', 'pct_above_30', 'pct_above_50']}
    total_f = sum(s['num_frames'] for s in summary_list)
    print(f"{'Average':<10} {total_f:>7} {avg['mean']:>7.2%} "
          f"{avg['median']:>7.2%} {avg['std']:>8.4f} {avg['min']:>7.2%} "
          f"{avg['max']:>7.2%} {avg['pct_above_30']:>7.1f}% {avg['pct_above_50']:>7.1f}%")

    # Generate summary table image
    print(f"\nGenerating summary table image...")
    plot_summary_table(summary_list, output_dir)

    print(f"\n{'=' * 80}")
    print(f"All outputs saved to: {os.path.abspath(output_dir)}/")
    print(f"{'=' * 80}")
    print("Done!")

if __name__ == '__main__':
    main()
