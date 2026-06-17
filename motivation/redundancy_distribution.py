import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def load_aligned_gt_files(gt_dir):
    """
    Load all aligned gt files
    
    Args:
        gt_dir: Directory containing aligned gt files
    
    Returns:
        dict: Dictionary with camera_id as key and DataFrame as value
    """
    cameras = ['c001', 'c002', 'c003', 'c004']
    gt_data = {}
    
    for cam_id in cameras:
        gt_file = os.path.join(gt_dir, f"{cam_id}_aligned_gt.txt")
        
        if os.path.exists(gt_file):
            try:
                # Read gt file
                df = pd.read_csv(gt_file, header=None, 
                               names=['frame_id', 'object_id', 'left', 'top', 'width', 'height', '1', 'a', 'b', 'c'])
                gt_data[cam_id] = df
                print(f"Loaded {cam_id}: {len(df)} annotations, {len(df['object_id'].unique())} unique objects")
            except Exception as e:
                print(f"Error loading {cam_id}: {e}")
        else:
            print(f"File not found: {gt_file}")

    print(f"Total cameras loaded: {len(gt_data)}")
    total_rows = sum(len(df) for df in gt_data.values())
    print(f"Total annotations from {len(gt_data)}: {total_rows}")
    print(f"Total unique objects: {len(set.union(*(set(df['object_id'].unique()) for df in gt_data.values())))}")
    
    return gt_data

def analyze_object_redundancy(gt_data):
    """
    Analyze object redundancy across cameras
    
    Args:
        gt_data: Dictionary of camera gt data
    
    Returns:
        dict: Analysis results
    """
    # Dictionary to store which cameras each object appears in
    object_cameras = defaultdict(set)
    
    # Collect all object IDs and their camera appearances
    for cam_id, df in gt_data.items():
        unique_objects = df['object_id'].unique()
        for obj_id in unique_objects:
            object_cameras[obj_id].add(cam_id)
    
    # Count objects by number of cameras they appear in
    camera_count_distribution = defaultdict(int)
    
    for obj_id, cameras in object_cameras.items():
        num_cameras = len(cameras)
        camera_count_distribution[num_cameras] += 1
    
    # Calculate total objects
    total_objects = len(object_cameras)
    
    # Calculate normalized probabilities
    camera_counts = sorted(camera_count_distribution.keys())
    probabilities = {}
    
    for nc in camera_counts:
        count = camera_count_distribution[nc]
        probability = count / total_objects
        probabilities[nc] = {
            'count': count,
            'probability': probability,
            'percentage': probability * 100
        }
    
    # Detailed analysis
    results = {
        'total_objects': total_objects,
        'camera_count_distribution': dict(camera_count_distribution),
        'probabilities': probabilities,
        'object_cameras': dict(object_cameras)
    }
    
    return results

def analyze_synchronized_object_redundancy(gt_data):
    """
    Analyze, for synchronized frames, how many cameras each object appears in.
    """
    # sync with frame_id and object_id and find objects appearing in different cameras in the same frame

    merged = defaultdict(list)
    for cam_id, df in gt_data.items():
        for _, row in df.iterrows():
            key = (row['frame_id'], row['object_id'])
            merged[key].append(cam_id)

    # Save merged to txt file
    merged_save_path = "/home/qinghuan/Xinyan/Redundancyenhance/AICity22_Track1_MTMC_Tracking/Motivation/merged_frame_object.txt"
    with open(merged_save_path, "w") as f:
        f.write("frame_id,object_id,camera_list\n")
        for key, cam_list in merged.items():
            frame_id, object_id = key
            cameras = ",".join(cam_list)
            f.write(f"{frame_id},{object_id},[{cameras}]\n")
    print(f"saving merged results to: {merged_save_path}")

    # sort merged by number of cameras (decending)
    sorted_save_path = "/home/qinghuan/Xinyan/Redundancyenhance/AICity22_Track1_MTMC_Tracking/Motivation/sorted_cam_list.txt"
    sorted_items = sorted(merged.items(), key=lambda x: len(x[1]), reverse=True)
    with open(sorted_save_path, "w") as f:
        f.write("frame_id,object_id,camera_list\n")
        for key, cam_list in sorted_items:
            frame_id, object_id = key
            cameras = ",".join(cam_list)
            f.write(f"{frame_id},{object_id},[{cameras}]\n")
    print(f"saving sorted results to: {sorted_save_path}")

    # === Group same redundancy level and same object_id together ===
    grouped_save_path = "/home/qinghuan/Xinyan/Redundancyenhance/AICity22_Track1_MTMC_Tracking/Motivation/grouped_object_id.txt"

    # Read sorted_merged_sync_frame.txt
    with open(sorted_save_path, "r") as f:
        lines = f.readlines()

    header = lines[0]
    data_lines = lines[1:]

    # Parse each line to extract frame_id, object_id, cam_list
    parsed = []
    for line in data_lines:
        frame_id, object_id, cam_list_str = line.strip().split(",", 2)
        # Remove brackets from cam_list
        cam_list = cam_list_str.strip()[1:-1].split(",")
        parsed.append({
            "frame_id": int(frame_id),
            "object_id": int(object_id),
            "cam_list": cam_list,
            "num_cams": len(cam_list)
        })

    # Record the first appearance order of each object_id (for stable sorting)
    object_order = {}
    for idx, item in enumerate(parsed):
        if item["object_id"] not in object_order:
            object_order[item["object_id"]] = idx

    # Sort by cam_list size (num_cams) descending, then by object_id first appearance order
    parsed_sorted = sorted(
        parsed,
        key=lambda x: (-x["num_cams"], object_order[x["object_id"]])
    )

    # Write to new file
    with open(grouped_save_path, "w") as f:
        f.write(header)
        for item in parsed_sorted:
            cams = ",".join(item["cam_list"])
            f.write(f"{item['frame_id']},{item['object_id']},[{cams}]\n")
    print(f"saving adjusted sorted results to: {grouped_save_path}")
   
    # count number of objects appearing in 4/3/2/1 cameras
    cam_count_stats = {4: set(), 3: set(), 2: set(), 1: set()}
    for item in parsed_sorted:
        num_cams = item["num_cams"]
        obj_id = item["object_id"]
        if num_cams in cam_count_stats:
            cam_count_stats[num_cams].add(obj_id)
    
    for nc in [4, 3, 2, 1]:
        print(f"Number of unique objects appearing in {nc} cameras: {len(cam_count_stats[nc])}")
    
    # Prepare results for return
    camera_count_distribution = {nc: len(cam_count_stats[nc]) for nc in [1, 2, 3, 4]}
    total_objects = sum(camera_count_distribution.values())
    probabilities = {nc: camera_count_distribution[nc] / total_objects for nc in camera_count_distribution}

    results = {
        'total_objects': total_objects,
        'camera_count_distribution': camera_count_distribution,
        'probabilities': probabilities
    }
    return results

def compute_enhancement_counts(gt_data):
    """
    Compute enhancement counts with and without spatial redundancy removal.
    """
    # 1. Without redundancy removal: total number of objects in all cameras and frames
    total_count = 0
    for cam_id, df in gt_data.items():
        total_count += len(df)

    # 2. With spatial redundancy removal: for the same frame and object, only count once (take the largest bbox), no temporal deduplication
    # key: (frame_id, object_id)
    merged = defaultdict(list)
    merged_dedup = defaultdict(list)

    for cam_id, df in gt_data.items():
        for _, row in df.iterrows():
            key = (row['frame_id'], row['object_id'])
            bbox_area = row['width'] * row['height']
            merged[key].append((bbox_area, cam_id, row['left'], row['top'], row['width'], row['height']))

    # For each key, only keep the largest bbox (but only count once)
    dedup_count = 0
    redundant_removed = 0
    for key, bbox_list in merged.items():
        # If object_id appears in multiple cameras in the same frame, keep only the largest bbox
        if len(bbox_list) > 1:
            # sort by area descending
            bbox_list.sort(key=lambda x: x[0], reverse=True)
            merged_dedup[key] = bbox_list[0]
            dedup_count += 1
            redundant_removed += (len(bbox_list) - 1)
        else:
            merged_dedup[key] = bbox_list[0]
            dedup_count += 1

    print("\n" + "="*60)
    print("ENHANCEMENT COUNTS")
    print("="*60)
    print(f"Enhancement count without redundancy removal (total objects): {total_count}")
    print(f"Enhancement count with spatial redundancy removal: {total_count-redundant_removed}")
    print("="*60)


def print_analysis_summary(results):
    """
    Print detailed analysis summary
    
    Args:
        results: Analysis results from analyze_object_redundancy
    """
    print("\n" + "="*60)
    print("MULTI-CAMERA REDUNDANCY ANALYSIS SUMMARY")
    print("="*60)
    
    total_objects = results['total_objects']
    print(f"Total unique objects: {total_objects}")
    print()
    
    print("Object distribution by camera coverage:")
    print("-" * 40)
    
    for nc in sorted(results['probabilities'].keys()):
        data = results['probabilities'][nc]
        count = data['count']
        percentage = data['percentage']
        
        # Create simple bar visualization
        bar_length = int(percentage / 2)  # Scale down for display
        bar = "█" * bar_length
        
        print(f"{nc} camera(s): {count:4d} objects ({percentage:5.1f}%) {bar}")
    
    print()
    print("Analysis insights:")
    print("-" * 20)
    
    # Calculate some insights
    single_camera_objects = results['probabilities'].get(1, {'count': 0, 'percentage': 0})
    multi_camera_objects = sum(data['count'] for nc, data in results['probabilities'].items() if nc > 1)
    multi_camera_percentage = (multi_camera_objects / total_objects) * 100
    
    print(f"• Objects visible in only 1 camera: {single_camera_objects['count']} ({single_camera_objects['percentage']:.1f}%)")
    print(f"• Objects visible in multiple cameras: {multi_camera_objects} ({multi_camera_percentage:.1f}%)")
    
    if 4 in results['probabilities']:
        all_cameras = results['probabilities'][4]
        print(f"• Objects visible in all 4 cameras: {all_cameras['count']} ({all_cameras['percentage']:.1f}%)")
    
    # Calculate average camera coverage
    total_coverage = sum(nc * data['count'] for nc, data in results['probabilities'].items())
    avg_coverage = total_coverage / total_objects
    print(f"• Average camera coverage per object: {avg_coverage:.2f}")

def plot_redundancy_distribution(results, save_path=None):
    """
    Plot redundancy distribution as bar chart
    
    Args:
        results: Analysis results
        save_path: Path to save the plot (optional)
    """
    # Prepare data for plotting
    camera_counts = sorted(results['probabilities'].keys())
    probabilities = [results['probabilities'][nc] for nc in camera_counts]
    object_counts = [results['camera_count_distribution'][nc] for nc in camera_counts]
    
    # Create the plot
    fig, ax1 = plt.subplots(1, 1, figsize=(8, 6))
    
    # Plot 1: Probability distribution
    bars1 = ax1.bar(camera_counts, probabilities, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Number of cameras', fontsize=18)
    ax1.set_ylabel('Object occurrence ratio', fontsize=18)
    # ax1.set_title('Object Redundancy Distribution\n(Normalized Probabilities)')
    ax1.set_xticks(camera_counts)
    ax1.tick_params(axis='x', labelsize=14)
    ax1.tick_params(axis='y', labelsize=14)
    ax1.grid(True, alpha=0.3)
    
    ax1.set_ylim(0, 0.7)  # 从0到0.7

    # Add percentage labels on bars
    for i, (bar, prob) in enumerate(zip(bars1, probabilities)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{prob*100:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=14)
    
    plt.tight_layout()
    
    
    # Save plot if path provided
    if save_path:
        print("save_path:" + save_path)
        if os.path.isdir(save_path):
            filename = "redundancy_distribution.png"
            full_path = os.path.join(save_path, filename)
        else:
            full_path = save_path

        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        print(f"redundancy_distribution saved to: {full_path}")
    
    plt.close()
    # plt.show()

def compute_enhancement_counts(results):
    """
    Compute enhancement counts:
    - naive_count: total number of objects (no redundancy removal, i.e. all frames counted)
    - dedup_count: redundancy-aware count (objects in 2/3/4 cameras only enhanced once)
    Returns: naive_count, dedup_count
    """
    # Naive: sum of all objects (each camera/frame counted)
    # naive_count = sum(results['camera_count_distribution'].values())
    naive_count = sum(nc * results['camera_count_distribution'][nc] for nc in results['camera_count_distribution'])
    dedup_count = sum(results['camera_count_distribution'].values())

    # Redundancy-aware: only count each object once if it appears in >=2 cameras
    # dedup_count = results['camera_count_distribution'].get(1, 0) \
    #             + results['camera_count_distribution'].get(2, 0) \
    #             + results['camera_count_distribution'].get(3, 0) \
    #             + results['camera_count_distribution'].get(4, 0)

    # Actually, dedup_count is just the total unique objects (each object only counted once)
    # If you want to count only those in >=2 cameras, use:
    # dedup_count = sum(results['camera_count_distribution'][nc] for nc in [2,3,4])

    # For your example, if you want dedup_count = only objects in 2/3/4 cameras:
    # dedup_count = sum(results['camera_count_distribution'][nc] for nc in [2,3,4])

    return naive_count, dedup_count

def plot_enhancement_comparison(naive, dedup, save_path=None):
    """
    Plot comparison between Naive enhancement and Redundancy-aware enhancement
    """
    categories = ['Case 2', 'Case 1']
    raw_values = [dedup, naive]
    # values = [v / 100 for v in raw_values]
    # colors = ['lightcoral', 'steelblue']
    colors = ['lightcoral', 'steelblue']  # 使用相同的白色或浅色
    hatches = ['///', '\\\\']  # 不同方向的斜线图案
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(9,5.5))
    
    # 创建柱状图
    bars = ax.barh(categories, raw_values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5, height=0.5, hatch=hatches)
    
    # 设置标签和标题
    # ax.set_ylabel(fontsize=18)
    ax.set_xlabel('Number of enhanced objects', fontsize=18)
    # ax.set_title('Comparison of Enhancement Methods\nNaive vs Redundancy-aware', fontsize=16, fontweight='bold')
    
    # 设置Y轴范围
    ax.set_xlim(0, 550)
    
    # 添加网格
    ax.grid(True, alpha=0.3, axis='x')
    
    # 在柱子上添加数值标签
    # for i, (bar, value) in enumerate(zip(bars, values)):
    #     # height = bar.get_height()
    #     ax.text(bar.get_x() + bar.get_width()/2., height + 5,
    #             f'{value}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # 在柱子上添加数值标签 - 调整位置适应水平柱状图
    # for i, (bar, value) in enumerate(zip(bars, values)):
    #     width = bar.get_width()
    #     ax.text(width + 5, bar.get_y() + bar.get_height()/2.,
    #             f'{value}', ha='left', va='center', fontweight='bold', fontsize=12)
    
    # 计算重复增强比例并添加标注
    # reduction_ratio = ((287 - 89) / 287) * 100
    # ax.text(0.5, 250, f'Reduction: {reduction_ratio:.1f}%', 
    #         ha='center', va='center', fontsize=12, fontweight='bold',
    #         bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    # 设置刻度字体大小
    # ax.tick_params(axis='both', labelsize=14)
    ax.tick_params(axis='y', labelsize=18)  # Case 1, Case 2的字体大小
    ax.tick_params(axis='x', labelsize=14)  # X轴数字的字体大小
    
    # 调整Y轴标签，确保完全显示
    # plt.subplots_adjust(left=0.23)  # 增加左边距，给Y轴标签留更多空间

    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        if os.path.isdir(save_path):
            filename = "enhancement_counts.png"
            full_path = os.path.join(save_path, filename)
        else:
            full_path = save_path
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        print(f"enhancement_counts saved to: {full_path}")
    plt.close()
    # plt.show()

def plot_sr_saving(save_path=None):
    k = np.array([1, 2, 3, 4])
    # saving = (1 - 1/k) * 100  # 0, 50, 66.7, 75
    theoretical = (1 - 1/k) * 100 # 0, 50, 66.7, 75
    #practical = np.array([0.0, 50.2, 66.6, 75.2])
    practical = np.array([0.0, 84.3, 85.6, 88.5])

    plt.figure(figsize=(8,6))
    plt.plot(k, theoretical, '-o', color='#0072B2', linewidth=3, markersize=8, label='Theoretical')
    for i, val in enumerate(theoretical):
        if val > 0:
            plt.text(k[i], val-5, f'{val:.1f}%', ha='center', fontsize=14)

    # plt.plot(k, practical, '--s', color='#D55E00', linewidth=2, markersize=8, label='Practical')
    # plt.scatter(k, practical, s=100, color='#D55E00', marker='s', label='Practical', zorder=3)
    # for i, val in enumerate(practical):
    #     plt.text(k[i], val-5, f'{val:.1f}%', ha='center', fontsize=12, color='#D55E00')
    plt.plot(k, practical, '--s', color='#D55E00', linewidth=3, markersize=8, label='Practical')
    for i, val in enumerate(practical):
        if val > 0:
            plt.text(k[i], val-5, f'{val:.1f}%', ha='center', fontsize=14)

    plt.xlabel('Number of cameras', fontsize=18)
    plt.ylabel('SR saving (%)', fontsize=18)
    # plt.title('Redundancy Degree vs. Theoretical SR Computation Saving')
    plt.ylim(0, 90)
    plt.xlim(0.8, 4.2)
    plt.grid(True, alpha=0.3)
    plt.xticks([1, 2, 3, 4], fontsize=14)
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    # plt.fill_between(k, theoretical, practical, color='gray', alpha=0.15, label='Gap (Δ)')
    plt.legend(fontsize=14, loc='lower right')
    plt.tight_layout()

    # Save plot if path provided
    if save_path:
        if os.path.isdir(save_path):
            filename = "SR_saving_practical.png"
            full_path = os.path.join(save_path, filename)
        else:
            full_path = save_path
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        print(f"SR_saving saved to: {full_path}")
    plt.close()
    #plt.show()


def analyze_pixel_redundancy(gt_data):
    """
    Analyze pixel-level redundancy across cameras.
    
    For each (frame_id, object_id), find which cameras it appears in and each bbox area.
    Group by number of cameras (1/2/3/4).
    For each group:
      - naive_area: sum of all bbox areas across all cameras
      - unique_area: for each (frame_id, object_id), pick the camera with the SMALLEST bbox area
      - redundant_area: naive_area - unique_area
    Then divide by the number of (frame_id, object_id) entries in that group to get per-instance averages.
    
    Returns:
        dict: {num_cams: {'naive_avg': ..., 'unique_avg': ..., 'redundant_avg': ..., 'count': ...}}
    """
    # Collect all (frame_id, object_id) -> list of (area, cam_id)
    merged = defaultdict(list)
    for cam_id, df in gt_data.items():
        for _, row in df.iterrows():
            key = (row['frame_id'], row['object_id'])
            area = row['width'] * row['height']
            merged[key].append((area, cam_id))
    
    # Group by number of cameras
    group_stats = {nc: {'naive_area_sum': 0, 'unique_area_sum': 0, 'count': 0} for nc in [1, 2, 3, 4]}
    # Collect detailed records per group for debugging
    group_details = {nc: [] for nc in [1, 2, 3, 4]}
    
    for key, cam_list in merged.items():
        num_cams = len(cam_list)
        if num_cams not in group_stats:
            continue
        
        frame_id, object_id = key
        # naive_area: sum of all bbox areas across all cameras
        naive_area = sum(area for area, _ in cam_list)
        # unique_area: smallest bbox area (keep only the minimum-area view)
        unique_area = min(area for area, _ in cam_list)
        
        group_stats[num_cams]['naive_area_sum'] += naive_area
        group_stats[num_cams]['unique_area_sum'] += unique_area
        group_stats[num_cams]['count'] += 1
        
        # Save detail for this entry
        group_details[num_cams].append({
            'frame_id': frame_id,
            'object_id': object_id,
            'cam_areas': [(cam, area) for area, cam in cam_list],
            'naive_area': naive_area,
            'unique_area': unique_area,
            'redundant_area': naive_area - unique_area
        })
    
    # === Print detailed info for objects in 4 cameras ===
    print("\n" + "=" * 80)
    print("DETAILED: Objects appearing in 4 cameras (same frame)")
    print("=" * 80)
    details_4 = sorted(group_details[4], key=lambda x: (x['object_id'], x['frame_id']))
    for d in details_4:
        cam_info = " | ".join([f"{cam}:{area:.0f}px²" for cam, area in sorted(d['cam_areas'])])
        print(f"  frame={d['frame_id']:>4d}, obj={d['object_id']:>3d} | {cam_info} | "
              f"naive={d['naive_area']:.0f} unique={d['unique_area']:.0f} redundant={d['redundant_area']:.0f}")
    print(f"  Total instances in 4 cameras: {len(details_4)}")
    
    # Also print summary for 3 cameras
    print("\n" + "-" * 80)
    print(f"DETAILED: Objects appearing in 3 cameras ({len(group_details[3])} instances, showing first 20)")
    print("-" * 80)
    details_3 = sorted(group_details[3], key=lambda x: (x['object_id'], x['frame_id']))
    for d in details_3[:20]:
        cam_info = " | ".join([f"{cam}:{area:.0f}px²" for cam, area in sorted(d['cam_areas'])])
        print(f"  frame={d['frame_id']:>4d}, obj={d['object_id']:>3d} | {cam_info} | "
              f"naive={d['naive_area']:.0f} unique={d['unique_area']:.0f} redundant={d['redundant_area']:.0f}")
    
    # Save all detailed records to file
    detail_save_path = os.path.join(os.path.dirname(__file__), "pixel_redundancy_details.txt")
    with open(detail_save_path, "w") as f:
        f.write("num_cams,frame_id,object_id,cam_areas,naive_area,unique_area,redundant_area\n")
        for nc in [4, 3, 2, 1]:
            for d in sorted(group_details[nc], key=lambda x: (x['object_id'], x['frame_id'])):
                cam_str = ";".join([f"{cam}={area:.0f}" for cam, area in sorted(d['cam_areas'])])
                f.write(f"{nc},{d['frame_id']},{d['object_id']},{cam_str},"
                        f"{d['naive_area']:.0f},{d['unique_area']:.0f},{d['redundant_area']:.0f}\n")
    print(f"\nAll detailed records saved to: {detail_save_path}")
    
    # Compute per-instance averages
    results = {}
    print("\n" + "=" * 60)
    print("PIXEL-LEVEL REDUNDANCY ANALYSIS (SUMMARY)")
    print("=" * 60)
    for nc in [1, 2, 3, 4]:
        stats = group_stats[nc]
        count = stats['count']
        if count == 0:
            results[nc] = {'naive_avg': 0, 'unique_avg': 0, 'redundant_avg': 0, 'count': 0}
            continue
        
        naive_avg = stats['naive_area_sum'] / count
        unique_avg = stats['unique_area_sum'] / count
        redundant_avg = naive_avg - unique_avg
        
        results[nc] = {
            'naive_avg': naive_avg,
            'unique_avg': unique_avg,
            'redundant_avg': redundant_avg,
            'count': count
        }
        if naive_avg > 0:
            print(f"  {nc} camera(s): {count} instances | "
                  f"naive_avg={naive_avg:.1f}px² | unique_avg={unique_avg:.1f}px² | "
                  f"redundant_avg={redundant_avg:.1f}px² ({redundant_avg/naive_avg*100:.1f}% redundant)")
        else:
            print(f"  {nc} camera(s): {count} instances | no data")
    print("=" * 60)
    
    return results


def plot_pixel_redundancy(pixel_results, save_path=None):
    """
    Plot stacked bar chart: unique pixels vs redundant pixels per camera count.
    
    Args:
        pixel_results: dict from analyze_pixel_redundancy
        save_path: directory or file path to save the plot
    """
    camera_counts = [1, 2, 3, 4]
    unique_vals = [pixel_results[nc]['unique_avg'] for nc in camera_counts]
    redundant_vals = [pixel_results[nc]['redundant_avg'] for nc in camera_counts]
    
    x = np.arange(len(camera_counts))
    width = 0.5
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Stacked bar: unique (bottom) + redundant (top)
    bars_unique = ax.bar(x, unique_vals, width, label='Unique pixels',
                         color='steelblue', alpha=0.8, edgecolor='black')
    bars_redundant = ax.bar(x, redundant_vals, width, bottom=unique_vals,
                            label='Redundant pixels', color='lightcoral', alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Number of cameras', fontsize=18)
    ax.set_ylabel('Average pixel area (px²)', fontsize=18)
    ax.set_xticks(x)
    ax.set_xticklabels(camera_counts)
    ax.tick_params(axis='x', labelsize=14)
    ax.tick_params(axis='y', labelsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(fontsize=14, loc='upper left')
    
    # Add redundancy percentage labels on top of bars
    for i, nc in enumerate(camera_counts):
        naive = unique_vals[i] + redundant_vals[i]
        if naive > 0 and redundant_vals[i] > 0:
            pct = redundant_vals[i] / naive * 100
            ax.text(x[i], naive + naive * 0.02,
                    f'{pct:.1f}%', ha='center', va='bottom',
                    fontweight='bold', fontsize=12, color='red')
    
    plt.tight_layout()
    
    if save_path:
        if os.path.isdir(save_path):
            filename = "pixel_redundancy.png"
            full_path = os.path.join(save_path, filename)
        else:
            full_path = save_path
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        print(f"pixel_redundancy saved to: {full_path}")
    plt.close()


def main():
    """
    Main function to run redundancy analysis
    """
    print("=== Multi-Camera Object Redundancy Analysis ===")
    
    # Directory containing aligned gt files
    #gt_dir = "/home/qinghuan/Xinyan/Redundancyenhance/AICity22_Track1_MTMC_Tracking/aligned_gt"
    gt_dir = "./dataset_preprocessing/aligned_gt_640"

    # Load gt data
    print("\n1. Loading aligned gt files...")
    gt_data = load_aligned_gt_files(gt_dir)
    
    if len(gt_data) == 0:
        print("No gt files loaded. Please check the file paths.")
        return
    
    # Analyze redundancy
    print("\n2. Analyzing object redundancy...")
    results = analyze_object_redundancy(gt_data)
    
    # Print summary
    print_analysis_summary(results)

    # Analyze synchronized frame redundancy
    results = analyze_synchronized_object_redundancy(gt_data)

    # Generate camera-object occurrence plot
    plot_save_path = "./fig_motivation"
    plot_redundancy_distribution(results, save_path=plot_save_path)

    # compute enhacnement counts
    # compute_enhancement_counts(gt_data)
    naive_count, dedup_count = compute_enhancement_counts(results)
    plot_enhancement_comparison(naive_count, dedup_count, save_path=plot_save_path)

    # plot theoretical SR saving
    plot_sr_saving(save_path=plot_save_path)

    # Analyze and plot pixel-level redundancy
    print("\n3. Analyzing pixel-level redundancy...")
    pixel_results = analyze_pixel_redundancy(gt_data)
    plot_pixel_redundancy(pixel_results, save_path=plot_save_path)
    
    print("\nRedundancy analysis completed!")

if __name__ == "__main__":
    main()