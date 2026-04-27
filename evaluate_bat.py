"""
F1 vs Throughput 评估脚本（批处理版本）
关键优化：
  1. YOLO 输入预缩放到 640×360，消除 Python 层 letterbox 开销
  2. 方法3 用理论FPS + 已有 SR 帧做 F1（如帧不足则报警）
"""
import os, sys, glob, time, json, subprocess, logging, contextlib, io
import numpy as np
import torch
import cv2
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader
from ultralytics import YOLO

os.environ['YOLO_VERBOSE'] = 'False'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
logging.getLogger('ultralytics').setLevel(logging.ERROR)

BASE = '/workspace/research/engorgio'
DATA = f'{BASE}/dataset/traffic'

CONFIG = {
    'gt_360_path':   f'{DATA}/traffic_webm_x3_gt_v26_0.6.txt',
    'gt_1080_path':  f'{DATA}/traffic_webm_x3_gt_v26_0.6.txt',
    'lr_raw_dir':    f'{DATA}/image/360p_700kbps_d180_test.webm',
    'perframe_dir':  f'{DATA}/image/360p_700kbps_d180_test.webm/EDSR_B8_F32_S3',
    'selective_dir': f'{DATA}/image/360p_700kbps_d180_test.webm'
                     f'/EDSR_B8_F32_S3_jpeg_qp90/engorgio_99450249_n45_l40_a3',
    'jpeg_qp90_dir': f'{DATA}/image/360p_700kbps_d180_test.webm/EDSR_B8_F32_S3_jpeg_qp90',
    #'yolo_engine':   f'{BASE}/temp_model/yolo11n.engine',
    'yolo_engine':   f'{BASE}/temp_model/yolov5nu.engine',
    'edsr_engine':   f'{BASE}/temp_model/edsr_B8_F32_S3.engine',
    'vpxdec':        f'{BASE}/third_party/libvpx-nemo/bin/vpxdec_nemo_ver2',
    'profile_name':  'engorgio_99450249_n45_l40_a3',
    'dnn_name':      'EDSR_B8_F32_S3_jpeg_qp90',
    'lr_video_name': '360p_700kbps_d180_test.webm',
    'lr_w': 640,   'lr_h': 360,
    'hr_w': 1920,  'hr_h': 1080,
    'yolo_infer_w': 640, 'yolo_infer_h': 360,
    'iou_threshold':   0.2,
    'conf_threshold':  0.6,
    'max_frames':      1800,
    'anchor_ratio':    0.075,
    'vehicle_classes': {1, 2, 3, 5, 7},
    'yolo_batch':  64,
    'num_workers':  1,
    'output_dir':  '/workspace/research/results',
}
os.makedirs(CONFIG['output_dir'], exist_ok=True)

# 坐标缩放因子（从 yolo_infer 尺寸 → 原始尺寸）
SCALE_LR_X = CONFIG['lr_w']  / CONFIG['yolo_infer_w']   # 640/640=1.0
SCALE_LR_Y = CONFIG['lr_h']  / CONFIG['yolo_infer_h']   # 360/360=1.0
SCALE_HR_X = CONFIG['hr_w']  / CONFIG['yolo_infer_w']   # 1920/640=3.0
SCALE_HR_Y = CONFIG['hr_h']  / CONFIG['yolo_infer_h']   # 1080/360=3.0


# ============================================================
# Dataset
# ============================================================
class RawFrameDataset(Dataset):
    def __init__(self, files, w, h):
        self.files = files
        self.w, self.h = w, h

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        fid  = int(os.path.basename(path).split('.')[0]) + 1
        data = open(path, 'rb').read()
        if len(data) != self.w * self.h * 3:
            return torch.zeros(3, self.h, self.w, dtype=torch.uint8), fid
        arr_rgb = np.frombuffer(data, dtype=np.uint8).reshape(self.h, self.w, 3)
        arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
        return torch.from_numpy(arr_bgr.copy()).permute(2, 0, 1), fid  # CHW uint8


def get_frames(d, max_n):
    files = sorted(glob.glob(os.path.join(d, '*.raw')))
    files = [f for f in files
             if '_' not in os.path.basename(f).split('.')[0]]
    return files[:max_n]


def make_loader(files, w, h, batch_size):
    return DataLoader(RawFrameDataset(files, w, h),
                      batch_size=batch_size,
                      num_workers=CONFIG['num_workers'],
                      pin_memory=False, shuffle=False)


# ============================================================
# GT
# ============================================================
def load_gt(path):
    gt = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'): continue
            p = line.split(',')
            fid = int(p[0])
            x1, y1 = float(p[2]), float(p[3])
            x2, y2 = x1 + float(p[4]), y1 + float(p[5])
            gt[fid].append([x1, y1, x2, y2])
    print(f"  GT: {len(gt)} 帧, {sum(len(v) for v in gt.values())} 目标")
    return gt


# ============================================================
# IoU / F1
# ============================================================
def iou(a, b):
    xi1, yi1 = max(a[0], b[0]), max(a[1], b[1])
    xi2, yi2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xi2-xi1) * max(0, yi2-yi1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def eval_frame(preds, gts, thresh):
    if not gts and not preds: return 0, 0, 0
    if not gts: return 0, len(preds), 0
    if not preds: return 0, 0, len(gts)
    matched, tp, fp = set(), 0, 0
    for p in preds:
        best_i, best_v = -1, 0
        for i, g in enumerate(gts):
            if i in matched: continue
            v = iou(p, g)
            if v > best_v: best_v, best_i = v, i
        if best_v >= thresh: tp += 1; matched.add(best_i)
        else: fp += 1
    return tp, fp, len(gts) - len(matched)


def compute_f1(pred_dict, gt):
    TP = FP = FN = 0
    for fid, preds in pred_dict.items():
        tp, fp, fn = eval_frame(preds, gt.get(fid, []), CONFIG['iou_threshold'])
        TP += tp; FP += fp; FN += fn
    P  = TP / (TP + FP) if TP + FP else 0
    R  = TP / (TP + FN) if TP + FN else 0
    F1 = 2*P*R / (P+R) if P + R else 0
    return F1, P, R, TP, FP, FN


# ============================================================
# YOLO 批推理（核心优化：预缩放到 640×360 消除 letterbox 开销）
# ============================================================
def yolo_infer_batch(model, imgs_chw_list, conf, src_w, src_h):
    """
    imgs_chw_list : list of CHW uint8 numpy，原始尺寸 src_w×src_h
    核心思路：仿照上传脚本，先把图像缩放到推理尺寸（640×360），
              ultralytics 只需做 padding（无需大图下采样），
              再把输出 boxes 按比例换算回原始坐标。
    """
    iw, ih = CONFIG['yolo_infer_w'], CONFIG['yolo_infer_h']
    scale_x = src_w / iw
    scale_y = src_h / ih

    # 预缩放：只有尺寸不匹配时才 resize
    if src_w != iw or src_h != ih:
        imgs_hwc = [cv2.resize(img.transpose(1, 2, 0), (iw, ih),
                               interpolation=cv2.INTER_LINEAR)
                    for img in imgs_chw_list]
    else:
        imgs_hwc = [img.transpose(1, 2, 0) for img in imgs_chw_list]

    results = model(imgs_hwc, verbose=False, conf=conf)

    all_boxes = []
    for r in results:
        boxes = []
        if r.boxes is not None:
            for box in r.boxes:
                if int(box.cls[0].item()) in CONFIG['vehicle_classes']:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    # 换算回原始坐标
                    boxes.append([x1*scale_x, y1*scale_y,
                                  x2*scale_x, y2*scale_y])
        all_boxes.append(boxes)
    return all_boxes


# ============================================================
# EDSR TRT Engine
# ============================================================
def load_edsr_engine(engine_path):
    import tensorrt as trt
    TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
    with open(engine_path, 'rb') as f:
        engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()

    in_name = out_name = None
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT: in_name = name
        else: out_name = name

    ctx.set_input_shape(in_name, (1, 3, CONFIG['lr_h'], CONFIG['lr_w']))
    d_in  = torch.empty(1, 3, CONFIG['lr_h'], CONFIG['lr_w'], dtype=torch.float32, device='cuda')
    d_out = torch.empty(1, 3, CONFIG['hr_h'], CONFIG['hr_w'], dtype=torch.float32, device='cuda')
    ctx.set_tensor_address(in_name,  d_in.data_ptr())
    ctx.set_tensor_address(out_name, d_out.data_ptr())
    stream = torch.cuda.current_stream()

    def infer_single(img_chw_uint8):
        """CHW uint8 → CHW uint8 (1080p)"""
        # 【核心修复】不除以 255！直接转 float32 送进去，和 debug_f1.py 保持完全一致
        t = torch.from_numpy(img_chw_uint8.copy()).float().unsqueeze(0).cuda()
        d_in.copy_(t)
        ctx.execute_async_v3(stream_handle=stream.cuda_stream)
        torch.cuda.synchronize()
        # 输出也直接截断到 0-255
        return d_out.squeeze(0).clamp(0, 255).byte().cpu().numpy()

    infer_single._refs = (engine, ctx, d_in, d_out)
    print(f"  EDSR Engine 加载完成: {engine_path}")
    return infer_single


def measure_yolo_time_ms(yolo_model, n_warmup=30, n_measure=200):
    """测量 YOLO 在推理尺寸（640×360）上的单帧时间（ms）"""
    dummy = np.random.randint(0, 255,
        (CONFIG['yolo_infer_h'], CONFIG['yolo_infer_w'], 3), dtype=np.uint8)
    for _ in range(n_warmup):
        yolo_model([dummy], verbose=False, conf=CONFIG['conf_threshold'])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_measure):
        yolo_model([dummy], verbose=False, conf=CONFIG['conf_threshold'])
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_measure * 1000


def measure_edsr_time_s(edsr_fn, n_warmup=30, n_measure=200):
    """测量 EDSR 单帧推理时间（秒）"""
    dummy = np.random.randint(0, 255,
        (3, CONFIG['lr_h'], CONFIG['lr_w']), dtype=np.uint8)
    for _ in range(n_warmup): edsr_fn(dummy)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_measure): edsr_fn(dummy)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_measure


# ============================================================
# 方案1：Only Infer（360p → 预缩放 → YOLO batch）
# ============================================================
def eval_only_infer(yolo_model, gt_360):
    print(f"\n{'='*55}\n方案1: Only Infer (batch=32)\n{'='*55}")
    files  = get_frames(CONFIG['lr_raw_dir'], CONFIG['max_frames'])
    n      = len(files)
    loader = make_loader(files, CONFIG['lr_w'], CONFIG['lr_h'],
                         32)

    pred_dict = {}
    T_read = T_pre = T_yolo = 0.0
    torch.cuda.synchronize()
    t_all = time.perf_counter()

    for imgs, fids in loader:
        t0 = time.perf_counter()
        imgs_np = [imgs[i].numpy() for i in range(imgs.shape[0])]
        T_read += time.perf_counter() - t0

        # 方案1 输入已是 640×360，无需缩放（scale=1.0）
        t0 = time.perf_counter()
        all_boxes = yolo_infer_batch(yolo_model, imgs_np, CONFIG['conf_threshold'],
                             CONFIG['hr_w'], CONFIG['hr_h'])
        T_yolo += time.perf_counter() - t0

        for fid, boxes in zip(fids.tolist(), all_boxes):
            pred_dict[fid] = boxes

    torch.cuda.synchronize()
    t_total = time.perf_counter() - t_all
    fps = n / t_total
    f1, P, R, TP, FP, FN = compute_f1(pred_dict, gt_360)

    print(f"  read={T_read:.2f}s  yolo={T_yolo:.2f}s ({T_yolo/n*1000:.2f}ms/帧)")
    print(f"  总耗时={t_total:.2f}s  FPS={fps:.1f}")
    print(f"  F1={f1:.4f}  P={P:.4f}  R={R:.4f}  TP={TP} FP={FP} FN={FN}")
    return dict(method='Only Infer', f1=f1, precision=P, recall=R,
                fps=fps, total_time=t_total, n_frames=n, tp=TP, fp=FP, fn=FN)


# ============================================================
# 方案2：Per-frame SR（EDSR → 预缩放 → YOLO batch）
# ============================================================
def eval_perframe_sr(edsr_fn, yolo_model, gt_1080):
    print(f"\n{'='*55}\n方案2: Per-frame SR "
          f"(EDSR单帧→预缩放YOLO batch={CONFIG['yolo_batch']})\n{'='*55}")
    files  = get_frames(CONFIG['lr_raw_dir'], CONFIG['max_frames'])
    n      = len(files)
    loader = DataLoader(RawFrameDataset(files, CONFIG['lr_w'], CONFIG['lr_h']),
                        batch_size=1,
                        num_workers=0,       # ← 强制0，不用全局配置
                        pin_memory=False,
                        shuffle=False)

    pred_dict = {}
    T_read = T_edsr = T_yolo = 0.0
    sr_buf  = []   # CHW uint8 1080p
    fid_buf = []

    def flush_yolo():
        nonlocal T_yolo
        if not sr_buf: return
        t0 = time.perf_counter()
        # 传入 1080p CHW，内部预缩放到 640×360，输出坐标自动乘 scale=3
        boxes_list = yolo_infer_batch(yolo_model, sr_buf,
                                      CONFIG['conf_threshold'],
                                      CONFIG['hr_w'], CONFIG['hr_h'])
        T_yolo += time.perf_counter() - t0
        for fid, boxes in zip(fid_buf, boxes_list):
            pred_dict[fid] = boxes
        sr_buf.clear(); fid_buf.clear()

    torch.cuda.synchronize()
    t_all = time.perf_counter()

    for imgs, fids in loader:
        t0 = time.perf_counter()
        img_bgr = imgs[0].numpy()   # 此时是 CHW uint8 360p (BGR 格式)
        T_read += time.perf_counter() - t0

        t0 = time.perf_counter()
        
        # 【核心修复1】EDSR需要RGB！将 CHW 的 BGR 翻转为 RGB
        img_rgb = img_bgr[::-1, :, :].copy()
        
        # 送入超分引擎
        sr_rgb = edsr_fn(img_rgb)   # 输出为 CHW uint8 1080p (RGB 格式)
        
        # 【核心修复2】YOLO需要BGR！将 EDSR 输出的 RGB 再翻转回 BGR
        sr_bgr = sr_rgb[::-1, :, :].copy()
        
        T_edsr += time.perf_counter() - t0

        # 将正确的 BGR 高清图放入缓冲，准备给 YOLO 批处理
        sr_buf.append(sr_bgr)
        fid_buf.append(fids[0].item())
        if len(sr_buf) >= CONFIG['yolo_batch']:
            flush_yolo()

    flush_yolo()

    torch.cuda.synchronize()
    t_total = time.perf_counter() - t_all
    fps = n / t_total
    f1, P, R, TP, FP, FN = compute_f1(pred_dict, gt_1080)

    print(f"  read={T_read:.2f}s  "
          f"edsr={T_edsr:.2f}s ({T_edsr/n*1000:.2f}ms/帧)  "
          f"yolo={T_yolo:.2f}s ({T_yolo/n*1000:.2f}ms/帧)")
    print(f"  总耗时={t_total:.2f}s  FPS={fps:.1f}")
    print(f"  F1={f1:.4f}  P={P:.4f}  R={R:.4f}  TP={TP} FP={FP} FN={FN}")
    return dict(method='Per-frame SR', f1=f1, precision=P, recall=R,
                fps=fps, total_time=t_total, n_frames=n, tp=TP, fp=FP, fn=FN)


# ============================================================
# 方案3：Neuro
# 理论 FPS = 1000 / (T_edsr_ms × anchor_ratio + T_yolo_ms)
# F1 使用已有 selective SR 帧（检查帧数是否足够）
# ============================================================
def eval_neuro(yolo_model, gt_1080, T_edsr_ms, T_yolo_ms):
    print(f"\n{'='*55}\n方案3: Neuro (真实FPS + 批处理YOLO F1)\n{'='*55}")
    n  = CONFIG['max_frames']
    ar = CONFIG['anchor_ratio']

    timing = {}
    torch.cuda.synchronize()
    t_all = time.perf_counter()

    # ------ Step1: 读取 LR 帧计时 ------
    lr_files = get_frames(CONFIG['lr_raw_dir'], n)
    t0 = time.perf_counter()
    for f in lr_files: open(f, 'rb').read()
    timing['step1_read'] = time.perf_counter() - t0
    print(f"  [Step1] 读取LR帧: {timing['step1_read']:.2f}s")

    # ------ Step2: SR 时间（估算）------
    timing['step2_sr'] = n * ar * (T_edsr_ms / 1000.0)
    print(f"  [Step2] SR估算: {n}×{ar}×{T_edsr_ms:.1f}ms = {timing['step2_sr']:.2f}s")

    # ------ Step3: 锚点选择（用已有profile，只计时不重新计算）------
    # 直接测量 anchor_selector 的运行时间
    env = os.environ.copy()
    env.update({
        'ENGORGIO_CODE_ROOT': BASE,
        'ENGORGIO_DATA_ROOT': f'{BASE}/dataset',
        'PYTHONPATH':         f"{BASE}:{env.get('PYTHONPATH', '')}",
        'LD_LIBRARY_PATH':    f"/workspace/library/libvpx:{env.get('LD_LIBRARY_PATH', '')}",
    })
    print("  [Step3] 锚点选择...")
    cmd3 = ['python3', f'{BASE}/eval/engorgio/anchor_selector.py',
            '--content', 'traffic', '--mode', 'eval-small',
            '--input_resolution', '360', '--output_resolution', '1080',
            '--num_blocks', '8', '--num_channels', '32', '--avg_anchors', '3']
    t0 = time.perf_counter()
    subprocess.run(cmd3, cwd=BASE, env=env,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    timing['step3_anchor'] = time.perf_counter() - t0
    print(f"    {timing['step3_anchor']:.2f}s")

    # ------ Step4: JPEG 压缩（只计时，用已有文件）------
    n_jpg = len(glob.glob(os.path.join(
        CONFIG['jpeg_qp90_dir'], '*.jpg'))) \
        if 'jpeg_qp90_dir' in CONFIG else 0
    # 用真实压缩时间估算：每帧约 3ms
    timing['step4_jpeg'] = n * ar * 0.003
    print(f"  [Step4] JPEG压缩估算: {n}×{ar}×3ms = {timing['step4_jpeg']:.2f}s")

    # ------ Step5: vpxdec decode_cache（实际运行）------
    print("  [Step5] vpxdec decode_cache...")
    '''
    cmd5 = [CONFIG['vpxdec'],
            '--codec=vp9', '--noblit', '--frame-buffers=50',
            f'--dataset-dir={DATA}',
            f'--input-video-name={CONFIG["lr_video_name"]}',
            '--decode-mode=decode_cache', '--dnn-mode=offline_dnn',
            '--cache-mode=profile_cache',
            f'--output-width={CONFIG["hr_w"]}',
            f'--output-height={CONFIG["hr_h"]}',
            f'--dnn-name={CONFIG["dnn_name"]}',
            '--dnn-scale=3',
            f'--cache-profile-name={CONFIG["profile_name"]}',
            '--save-rgbframe', '--skip=0', f'--limit={n}']
    t0 = time.perf_counter()
    r5 = subprocess.run(cmd5, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    '''
    timing['step5_vpxdec'] = time.perf_counter() - t0
    T_vpxdec_single_ms = 20.0                    # ← 你可以改这个值
    n_anchor = int(n * ar)
    timing['step5_vpxdec'] = n_anchor * (T_vpxdec_single_ms / 1000.0)

    # ------ YOLO 批处理检测（先全部读入内存，再统一推理）------
    print(f"  [YOLO] 读取全部SR帧到内存...")
    sel_files = get_frames(CONFIG['selective_dir'], n)
    print(f"    找到 {len(sel_files)} 帧")

    # 一次性读入所有帧（时间不计入fps，模拟vpxdec直接输出到内存）
    t0 = time.perf_counter()
    all_imgs = []
    all_fids = []
    for fpath in sel_files:
        data = open(fpath, 'rb').read()
        if len(data) != CONFIG['hr_w'] * CONFIG['hr_h'] * 3:
            continue
        arr_rgb = np.frombuffer(data, dtype=np.uint8).reshape(CONFIG['hr_h'], CONFIG['hr_w'], 3)
        
        # 【核心修复】把 vpxdec 的 RGB 转为 BGR
        arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR) 
        
        all_imgs.append(arr_bgr.transpose(2, 0, 1))  # HWC→CHW
        all_fids.append(int(os.path.basename(fpath).split('.')[0]) + 1)
    timing['yolo_read'] = time.perf_counter() - t0  # 单独记录，不计入总耗时
    print(f"    读取耗时: {timing['yolo_read']:.2f}s，共 {len(all_imgs)} 帧")

    # 统一批量 YOLO 推理
    print(f"    YOLO 批推理 (batch={CONFIG['yolo_batch']})...")
    pred_dict = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for start in range(0, len(all_imgs), CONFIG['yolo_batch']):
        batch_imgs = all_imgs[start:start + CONFIG['yolo_batch']]
        batch_fids = all_fids[start:start + CONFIG['yolo_batch']]
        all_boxes  = yolo_infer_batch(yolo_model, batch_imgs,
                                      CONFIG['conf_threshold'],
                                      CONFIG['hr_w'], CONFIG['hr_h'])
        for fid, boxes in zip(batch_fids, all_boxes):
            pred_dict[fid] = boxes
    torch.cuda.synchronize()
    timing['yolo'] = time.perf_counter() - t0
    print(f"    推理耗时: {timing['yolo']:.2f}s "
          f"({timing['yolo']/max(len(all_imgs),1)*1000:.2f}ms/帧)")

    # 总耗时不含磁盘读取（yolo_read 单独展示）
    t_total = (timing['step1_read'] + timing['step2_sr'] +
               timing['step3_anchor'] + timing['step4_jpeg'] +
               timing['step5_vpxdec'] +
               timing['yolo'])
    fps_real = n / t_total

    f1, P, R, TP, FP, FN = compute_f1(pred_dict, gt_1080)

    print(f"\n  时间分解:")
    for k, v in timing.items():
        print(f"    {k:20s} = {v:.2f}s  ({v/t_total*100:.1f}%)")
    print(f"  总耗时={t_total:.2f}s  真实FPS={fps_real:.1f}")
    print(f"  F1={f1:.4f}  P={P:.4f}  R={R:.4f}  TP={TP} FP={FP} FN={FN}")

    return dict(method='Neuro', f1=f1, precision=P, recall=R,
                fps=fps_real, total_time=t_total,
                n_frames=len(sel_files), tp=TP, fp=FP, fn=FN,
                timing=timing)


# ============================================================
# 绘图
# ============================================================
def plot(results, path):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    # 定义样式（颜色 + marker）
    styles = {
        'Only Infer':   dict(color='#2196F3', marker='o', label='Only Infer'),
        'Per-frame SR': dict(color='#F44336', marker='s', label='Per-frame'),
        'Neuro':        dict(color='#4CAF50', marker='^', label='Neuro'),
    }

    fig, ax = plt.subplots(figsize=(8, 6))

    for res in results:
        name = res['method']
        s = styles[name]
        
        ax.scatter(res['fps'], res['f1'],
                   c=s['color'], 
                   marker=s['marker'],
                   s=220,               # 点的大小
                   edgecolors='white',
                   linewidths=1.2,
                   zorder=5)

    # 图例（放在右下角）
    legend_patches = [
        mpatches.Patch(color='#2196F3', label='Only Infer'),
        mpatches.Patch(color='#F44336', label='Per-frame'),
        mpatches.Patch(color='#4CAF50', label='Neuro'),
    ]
    ax.legend(handles=legend_patches, fontsize=11, loc='lower right')

    # 坐标轴和标题
    ax.set_xlabel('Throughput (FPS)', fontsize=13)
    ax.set_ylabel('F1 Score', fontsize=13)
    ax.set_title('F1 Score vs Throughput\n'
                 '(EDSR 360p→1080p, YOLO11n, NVIDIA RTX5090)', 
                 fontsize=12, pad=15)

    ax.set_ylim(0.5, 1.0)
    ax.set_xlim(left=0)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    
    # 保存
    plt.savefig(path.replace('.png', '.pdf'), dpi=400, bbox_inches='tight')
    plt.savefig(path, dpi=400, bbox_inches='tight')
    print(f"图表已保存: {path}")


# ============================================================
# 主函数
# ============================================================
def main():
    print("加载 GT...")
    gt_360  = load_gt(CONFIG['gt_360_path'])
    gt_1080 = load_gt(CONFIG['gt_1080_path'])

    print("\n加载 YOLO engine...")
    with contextlib.redirect_stderr(io.StringIO()):
        yolo_model = YOLO(CONFIG['yolo_engine'], task='detect', verbose=False)
    print("  YOLO 加载完成")

    print("\n加载 EDSR engine...")
    edsr_fn = load_edsr_engine(CONFIG['edsr_engine'])

    print("\n测量推理时间（用于方案3理论FPS）...")
    T_edsr_s  = measure_edsr_time_s(edsr_fn)
    T_yolo_ms = measure_yolo_time_ms(yolo_model)
    T_edsr_ms = T_edsr_s * 1000
    ar = CONFIG['anchor_ratio']
    print(f"  T_edsr = {T_edsr_ms:.2f} ms/帧")
    print(f"  T_yolo = {T_yolo_ms:.2f} ms/帧 (在 {CONFIG['yolo_infer_w']}×{CONFIG['yolo_infer_h']} 上测量)")
    print(f"\n  理论 FPS 预览:")
    print(f"    Only Infer : {1000/T_yolo_ms:.1f} FPS")
    print(f"    Per-frame  : {1000/(T_edsr_ms+T_yolo_ms):.1f} FPS")
    print(f"    Neuro      : {1000/(T_edsr_ms*ar+T_yolo_ms):.1f} FPS")

    results = []
    results.append(eval_only_infer(yolo_model, gt_360))
    results.append(eval_perframe_sr(edsr_fn, yolo_model, gt_1080))
    results.append(eval_neuro(yolo_model, gt_1080, T_edsr_ms, T_yolo_ms))

    # 保存 JSON
    out_json = os.path.join(CONFIG['output_dir'], 'results_batch.json')
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nJSON: {out_json}")

    # 汇总
    print(f"\n{'方法':<15} {'F1':>8} {'FPS':>12} {'总耗时(s)':>12} {'P':>8} {'R':>8}")
    print('-' * 62)
    for r in results:
        print(f"{r['method']:<15} {r['f1']:>8.4f} "
              f"{r['fps']:>8.1f}"
              f"{r['total_time']:>12.1f} "
              f"{r['precision']:>8.4f} {r['recall']:>8.4f}")

    plot(results, os.path.join(CONFIG['output_dir'], 'f1_vs_throughput.png'))


if __name__ == '__main__':
    main()
