from __future__ import annotations

import multiprocessing as mp
import os
import time
from multiprocessing import shared_memory
from typing import Any

import cv2
import numpy as np

from RACE.artifacts import Proposal
from RACE.proposal_generation import DEFAULT_CONFIG as PROPOSAL_DEFAULT_CONFIG
from RACE.proposal_generation import _consolidate_boxes, _split_merged_blob


PROPOSAL_WORKER_DEFAULT_CONFIG = {
    "proposal_warmup_frames": 300,
    "proposal_history": 500,
    "proposal_var_threshold": 60.0,
    "proposal_min_area": 200,
    "proposal_detect_shadows": False,
    "proposal_use_grayscale": True,
}


class OnlineProposalGenerator:
    """Online background-subtraction proposal generator shared by all modes."""

    def __init__(
        self,
        camera_ids: list[str],
        *,
        cfg: dict[str, Any] | None = None,
    ):
        base_cfg = dict(PROPOSAL_DEFAULT_CONFIG)
        base_cfg.update(
            {
                "gt_dir": "",
                "split_debug": False,
                "split_debug_paper_mode": False,
                "warmup_frames": PROPOSAL_WORKER_DEFAULT_CONFIG["proposal_warmup_frames"],
                "history": PROPOSAL_WORKER_DEFAULT_CONFIG["proposal_history"],
                "var_threshold": PROPOSAL_WORKER_DEFAULT_CONFIG["proposal_var_threshold"],
                "min_area": PROPOSAL_WORKER_DEFAULT_CONFIG["proposal_min_area"],
                "detect_shadows": PROPOSAL_WORKER_DEFAULT_CONFIG["proposal_detect_shadows"],
                "use_grayscale": PROPOSAL_WORKER_DEFAULT_CONFIG["proposal_use_grayscale"],
            }
        )
        if cfg:
            base_cfg.update(cfg)
        self.cfg = base_cfg
        self.camera_ids = list(camera_ids)
        self.back_subs = {
            cam_id: cv2.createBackgroundSubtractorMOG2(
                history=self.cfg["history"],
                varThreshold=self.cfg["var_threshold"],
                detectShadows=self.cfg["detect_shadows"],
            )
            for cam_id in self.camera_ids
        }
        self.close_kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.cfg["kernel_close_size"], self.cfg["kernel_close_size"]),
            )
            if self.cfg["kernel_close_size"] > 0 else None
        )
        self.open_kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.cfg["kernel_open_size"], self.cfg["kernel_open_size"]),
            )
            if self.cfg["kernel_open_size"] > 0 else None
        )
        self.processed_frames = 0
        self.generated: list[Proposal] = []

    def process_frame(
        self,
        frame_id: int,
        frames: dict[str, np.ndarray],
    ) -> tuple[dict[str, list[Proposal]], dict[str, Any]]:
        """Update MOG2 state and emit per-camera proposal boxes for one frame."""

        self.processed_frames += 1
        if self.processed_frames <= int(self.cfg["warmup_frames"]):
            learning_rate = float(self.cfg["warmup_learning_rate"])
            record = False
        else:
            learning_rate = float(self.cfg["detection_learning_rate"])
            record = True

        proposals_by_camera: dict[str, list[Proposal]] = {}
        num_boxes = 0
        bgsub_time = 0.0
        gray_time = 0.0
        mog2_time = 0.0
        morphology_time = 0.0
        contour_time = 0.0
        consolidate_time = 0.0
        split_time = 0.0
        materialize_time = 0.0
        for cam_id in self.camera_ids:
            frame = frames.get(cam_id)
            if frame is None:
                continue
            t0 = time.time()
            bgsub_input = frame
            if self.cfg.get("use_grayscale", False):
                t_gray = time.time()
                bgsub_input = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray_time += time.time() - t_gray
            t_mog2 = time.time()
            fg_mask = self.back_subs[cam_id].apply(bgsub_input, learningRate=learning_rate)
            mog2_time += time.time() - t_mog2
            bgsub_time += time.time() - t0

            t0 = time.time()
            if self.cfg["detect_shadows"]:
                _, fg_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
            if self.close_kernel is not None:
                fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.close_kernel)
            if self.open_kernel is not None:
                fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.open_kernel)
            morphology_time += time.time() - t0

            if not record:
                proposals_by_camera[cam_id] = []
                continue

            t0 = time.time()
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour_time += time.time() - t0

            boxes = []
            for cnt in contours:
                if cv2.contourArea(cnt) < self.cfg["min_area"]:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if h <= 0:
                    continue
                aspect_ratio = w / float(h)
                if not (self.cfg["min_aspect_ratio"] < aspect_ratio < self.cfg["max_aspect_ratio"]):
                    continue
                boxes.append((x, y, w, h))

            t0 = time.time()
            boxes = _consolidate_boxes(boxes, self.cfg)
            consolidate_time += time.time() - t0

            tagged = []
            t0 = time.time()
            for box in boxes:
                tagged.extend(
                    _split_merged_blob(
                        box,
                        fg_mask,
                        self.cfg,
                        prior=None,
                        stats=None,
                        allow=("h", "v"),
                        debug_list=None,
                    )
                )
            split_time += time.time() - t0

            proposals = []
            t0 = time.time()
            for idx, (bbox, tag) in enumerate(tagged):
                x, y, w, h = bbox
                proposal = Proposal(
                    proposal_id=f"{cam_id}_f{frame_id:06d}_p{idx:04d}",
                    camera_id=cam_id,
                    frame_id=frame_id,
                    bbox=(int(x), int(y), int(w), int(h)),
                    score=float(w * h),
                    source_frame=frame_id,
                    metadata={"split_tag": tag},
                )
                proposals.append(proposal)
                self.generated.append(proposal)
            materialize_time += time.time() - t0
            proposals_by_camera[cam_id] = proposals
            num_boxes += len(proposals)

        return proposals_by_camera, {
            "record": record,
            "learning_rate": learning_rate,
            "processed_frames": self.processed_frames,
            "num_proposals": num_boxes,
            "bgsub_seconds": bgsub_time,
            "gray_seconds": gray_time,
            "mog2_seconds": mog2_time,
            "morphology_seconds": morphology_time,
            "contour_seconds": contour_time,
            "consolidate_seconds": consolidate_time,
            "split_seconds": split_time,
            "materialize_seconds": materialize_time,
        }


def _camera_proposal_worker_main(
    camera_id: str,
    video_path: str,
    cfg: dict[str, Any],
    task_queue: Any,
    result_queue: Any,
    shm_name: str,
    shm_shape: tuple[int, int, int, int, int],
    shm_dtype: str,
) -> None:
    """Worker process loop for one camera."""

    cv2.setNumThreads(1)
    cv2.setUseOptimized(True)
    cv2.ocl.setUseOpenCL(False)

    generator_cfg = dict(cfg)
    generator_cfg["proposal_camera_workers"] = 1
    generator = OnlineProposalGenerator([camera_id], cfg=generator_cfg)
    frame_shm = shared_memory.SharedMemory(name=shm_name)
    frame_buffer = np.ndarray(shm_shape, dtype=np.dtype(shm_dtype), buffer=frame_shm.buf)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        result_queue.put(
            {
                "kind": "error",
                "camera_id": camera_id,
                "message": f"Failed to open video for {camera_id}: {video_path}",
            }
        )
        return

    try:
        while True:
            task = task_queue.get()
            kind = task.get("kind")
            if kind == "close":
                break
            if kind != "prepare":
                continue

            job_id = str(task["job_id"])
            start_frame = int(task["start_frame"])
            gop = int(task["gop"])
            slot = int(task["slot"])
            max_frame = task.get("max_frame")
            if max_frame is not None:
                max_frame = int(max_frame)
            worker_started = time.time()

            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start_frame - 1))
            frame_ids: list[int] = []
            frame_refs_by_frame: dict[int, dict[str, Any]] = {}
            proposals_by_frame: dict[int, list[Proposal]] = {}
            recorded_frame_ids: list[int] = []
            decode_time = 0.0
            shm_write_time = 0.0
            proposal_process_time = 0.0
            bgsub_time = 0.0
            gray_time = 0.0
            mog2_time = 0.0
            morphology_time = 0.0
            contour_time = 0.0
            consolidate_time = 0.0
            split_time = 0.0
            materialize_time = 0.0

            for offset in range(gop):
                frame_id = start_frame + offset
                if max_frame is not None and frame_id > max_frame:
                    break

                t0 = time.time()
                ret, frame = cap.read()
                decode_time += time.time() - t0
                if not ret or frame is None:
                    break

                frame_ids.append(frame_id)
                if frame.shape != tuple(shm_shape[2:]):
                    raise RuntimeError(
                        f"Unexpected frame shape for {camera_id}: got {frame.shape}, expected {tuple(shm_shape[2:])}"
                    )
                t0 = time.time()
                frame_buffer[slot, offset] = frame
                shm_write_time += time.time() - t0
                frame_refs_by_frame[frame_id] = {"slot": slot, "offset": offset}

                t0 = time.time()
                frame_props, frame_stats = generator.process_frame(frame_id, {camera_id: frame})
                proposal_process_time += time.time() - t0
                if bool(frame_stats.get("record", False)):
                    recorded_frame_ids.append(frame_id)
                proposals_by_frame[frame_id] = frame_props.get(camera_id, [])
                bgsub_time += float(frame_stats.get("bgsub_seconds", 0.0))
                gray_time += float(frame_stats.get("gray_seconds", 0.0))
                mog2_time += float(frame_stats.get("mog2_seconds", 0.0))
                morphology_time += float(frame_stats.get("morphology_seconds", 0.0))
                contour_time += float(frame_stats.get("contour_seconds", 0.0))
                consolidate_time += float(frame_stats.get("consolidate_seconds", 0.0))
                split_time += float(frame_stats.get("split_seconds", 0.0))
                materialize_time += float(frame_stats.get("materialize_seconds", 0.0))

            frame_bytes = len(frame_ids) * int(np.prod(shm_shape[2:])) * np.dtype(shm_dtype).itemsize
            payload = {
                "kind": "prepared",
                "job_id": job_id,
                "camera_id": camera_id,
                "frame_ids": frame_ids,
                "recorded_frame_ids": recorded_frame_ids,
                "frame_refs_by_frame": frame_refs_by_frame,
                "proposals_by_frame": proposals_by_frame,
                "stats": {
                    "decode_seconds": decode_time,
                    "shm_write_seconds": shm_write_time,
                    "proposal_process_seconds": proposal_process_time,
                    "worker_total_seconds": time.time() - worker_started,
                    "frame_bytes": frame_bytes,
                    "bgsub_seconds": bgsub_time,
                    "gray_seconds": gray_time,
                    "mog2_seconds": mog2_time,
                    "morphology_seconds": morphology_time,
                    "contour_seconds": contour_time,
                    "consolidate_seconds": consolidate_time,
                    "split_seconds": split_time,
                    "materialize_seconds": materialize_time,
                },
            }
            put_started = time.time()
            result_queue.put(payload)
            queue_put_time = time.time() - put_started
            result_queue.put(
                {
                    "kind": "put_stats",
                    "job_id": job_id,
                    "camera_id": camera_id,
                    "queue_put_seconds": queue_put_time,
                    "worker_total_with_put_seconds": time.time() - worker_started,
                }
            )
    finally:
        frame_shm.close()
        cap.release()


class ProposalWorkerPool:
    """Owns one proposal process and two shared-memory GOP slots per camera."""

    NUM_FRAME_SLOTS = 2

    def __init__(
        self,
        camera_ids: list[str],
        *,
        video_dir: str,
        cfg: dict[str, Any],
        gop: int,
    ):
        self.camera_ids = list(camera_ids)
        self.video_dir = str(video_dir)
        self.gop = int(gop)
        self._ctx = mp.get_context("spawn")
        self._task_queues: dict[str, Any] = {}
        self._result_queues: dict[str, Any] = {}
        self._processes: dict[str, mp.Process] = {}
        self._submit_count = 0
        self._frame_shms: dict[str, shared_memory.SharedMemory] = {}
        self._frame_shapes: dict[str, tuple[int, int, int, int, int]] = {}
        self._frame_arrays: dict[str, np.ndarray] = {}
        frame_dtype = np.dtype(np.uint8)

        for cam_id in self.camera_ids:
            video_path = os.path.join(self.video_dir, f"{cam_id}_aligned.avi")
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"Missing video for {cam_id}: {video_path}")
            probe = cv2.VideoCapture(video_path)
            if not probe.isOpened():
                raise RuntimeError(f"Failed to open video for {cam_id}: {video_path}")
            frame_w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            frame_h = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
            probe.release()
            shm_shape = (self.NUM_FRAME_SLOTS, self.gop, frame_h, frame_w, 3)
            frame_shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shm_shape)) * frame_dtype.itemsize)
            self._frame_shms[cam_id] = frame_shm
            self._frame_shapes[cam_id] = shm_shape
            self._frame_arrays[cam_id] = np.ndarray(shm_shape, dtype=frame_dtype, buffer=frame_shm.buf)
            task_queue = self._ctx.Queue(maxsize=2)
            result_queue = self._ctx.Queue(maxsize=2)
            process = self._ctx.Process(
                target=_camera_proposal_worker_main,
                args=(
                    cam_id,
                    video_path,
                    dict(cfg),
                    task_queue,
                    result_queue,
                    frame_shm.name,
                    shm_shape,
                    frame_dtype.name,
                ),
                daemon=True,
            )
            process.start()
            self._task_queues[cam_id] = task_queue
            self._result_queues[cam_id] = result_queue
            self._processes[cam_id] = process

    def submit(self, job_id: str, *, start_frame: int, max_frame: int | None = None) -> None:
        """Assign a GOP to every camera worker, rotating between shm slots."""

        slot = self._submit_count % self.NUM_FRAME_SLOTS
        self._submit_count += 1
        task = {
            "kind": "prepare",
            "job_id": str(job_id),
            "start_frame": int(start_frame),
            "max_frame": int(max_frame) if max_frame is not None else None,
            "gop": self.gop,
            "slot": slot,
        }
        for cam_id in self.camera_ids:
            self._task_queues[cam_id].put(task)

    def frame_view(self, camera_id: str, slot: int, offset: int) -> np.ndarray:
        """Return a single decoded BGR frame view from shared memory."""

        return self._frame_arrays[camera_id][int(slot), int(offset)]

    def frame_block(self, camera_id: str, slot: int, offset_start: int, offset_end: int) -> np.ndarray:
        """Return a contiguous GOP slice for one camera from shared memory."""

        return self._frame_arrays[camera_id][int(slot), int(offset_start):int(offset_end)]

    def collect(self, job_id: str) -> dict[str, dict[str, Any]]:
        """Collect all camera payloads for one GOP and attach queue timings."""

        results: dict[str, dict[str, Any]] = {}
        get_total_seconds = 0.0
        for cam_id in self.camera_ids:
            get_started = time.time()
            payload = self._result_queues[cam_id].get()
            get_seconds = time.time() - get_started
            get_total_seconds += get_seconds
            payload.setdefault("stats", {})["queue_get_seconds"] = get_seconds
            if payload.get("kind") == "error":
                raise RuntimeError(payload.get("message", f"Worker failure for camera {cam_id}"))
            if payload.get("kind") != "prepared":
                raise RuntimeError(f"Unexpected worker payload for camera {cam_id}: {payload}")
            if str(payload.get("job_id")) != str(job_id):
                raise RuntimeError(
                    f"Mismatched worker job for camera {cam_id}: expected {job_id}, got {payload.get('job_id')}"
                )
            stats_started = time.time()
            put_stats = self._result_queues[cam_id].get()
            stats_get_seconds = time.time() - stats_started
            get_total_seconds += stats_get_seconds
            if put_stats.get("kind") != "put_stats":
                raise RuntimeError(f"Unexpected worker put-stats payload for camera {cam_id}: {put_stats}")
            if str(put_stats.get("job_id")) != str(job_id):
                raise RuntimeError(
                    f"Mismatched worker put-stats job for camera {cam_id}: expected {job_id}, got {put_stats.get('job_id')}"
                )
            payload["stats"]["queue_put_seconds"] = float(put_stats.get("queue_put_seconds", 0.0))
            payload["stats"]["queue_put_stats_get_seconds"] = stats_get_seconds
            payload["stats"]["worker_total_with_put_seconds"] = float(put_stats.get("worker_total_with_put_seconds", 0.0))
            results[cam_id] = payload
        for payload in results.values():
            payload.setdefault("stats", {})["collect_total_seconds"] = get_total_seconds
        return results

    def close(self) -> None:
        for cam_id in self.camera_ids:
            queue = self._task_queues.get(cam_id)
            if queue is None:
                continue
            try:
                queue.put({"kind": "close"})
            except Exception:
                pass
        for process in self._processes.values():
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        self._processes.clear()
        self._task_queues.clear()
        self._result_queues.clear()
        for frame_shm in self._frame_shms.values():
            try:
                frame_shm.close()
            except Exception:
                pass
            try:
                frame_shm.unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass
        self._frame_shms.clear()
        self._frame_shapes.clear()
        self._frame_arrays.clear()
