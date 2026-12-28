"""
Comprehensive Verification and Benchmark Test Suite for Subprocess IPC Emotion Architecture.
Tests persistent worker lifecycle, multiple consecutive inferences, IPC latency overhead,
worker crash detection, self-healing recovery, and overlay rendering.
"""

import os
import sys
import time
import json
import cv2
import numpy as np

from emotion_detector import DeepFaceEmotionDetector


def run_benchmark():
    print("=" * 70)
    print("SUBPROCESS IPC EMOTION ARCHITECTURE BENCHMARK & VERIFICATION")
    print("=" * 70)

    # 1. Measure Worker Startup / Warmup
    print("\n[TEST 1] Initializing DeepFaceEmotionDetector and measuring worker startup...")
    t_start = time.perf_counter()
    detector = DeepFaceEmotionDetector(detector_backend="opencv", timeout_seconds=5.0)
    startup_latency = time.perf_counter() - t_start
    print(f"-> Worker successfully spawned and ready in: {startup_latency:.3f} s")
    assert detector.worker_proc is not None, "Worker process failed to start!"
    assert detector.worker_proc.poll() is None, "Worker process terminated prematurely!"
    initial_pid = detector.worker_proc.pid
    print(f"-> Initial Persistent Worker PID: {initial_pid}")

    # Load or generate test frame
    test_img_path = "assets/temp_frame.jpg"
    if not os.path.exists(test_img_path):
        print("Generating synthetic face test frame...")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
    else:
        frame = cv2.imread(test_img_path)

    # 2. Consecutive Inference Benchmark
    print("\n[TEST 2] Running 10 consecutive inference requests through persistent IPC...")
    latencies = []
    ipc_overheads = []

    for i in range(1, 11):
        t0 = time.perf_counter()
        result = detector.detect_emotion(frame)
        total_time = time.perf_counter() - t0
        latencies.append(total_time * 1000)

        inner_ms = result.get("inference_time_ms", 0.0)
        ipc_ms = (total_time * 1000) - inner_ms
        ipc_overheads.append(ipc_ms)

        print(
            f"  Request {i:2d}: Success={result['success']} | "
            f"Emotion={result['dominant_emotion']} ({result['confidence']:.1f}%) | "
            f"Total: {total_time*1000:.1f}ms (DeepFace: {inner_ms:.1f}ms, IPC+IO: {ipc_ms:.1f}ms)"
        )

        assert result["success"] is True, f"Request {i} failed: {result.get('error_message')}"
        assert detector.worker_proc.pid == initial_pid, "Worker PID changed during normal requests!"

    avg_total = np.mean(latencies)
    std_total = np.std(latencies)
    avg_ipc = np.mean(ipc_overheads)
    std_ipc = np.std(ipc_overheads)
    print(f"\n-> Average Total Latency: {avg_total:.1f} ms (+/- {std_total:.1f} ms)")
    print(f"-> Average IPC + Disk Overhead: {avg_ipc:.1f} ms (+/- {std_ipc:.1f} ms)")

    # 3. Verify Schema Integrity
    print("\n[TEST 3] Verifying Schema Integrity for Streamlit UI compatibility...")
    sample_res = result
    expected_keys = [
        "success", "emotion", "dominant_emotion", "confidence",
        "emotions", "emotion_scores", "region", "inference_time_ms", "error_message"
    ]
    for key in expected_keys:
        assert key in sample_res, f"Missing key '{key}' in result dictionary!"

    for emo in ["Happy", "Sad", "Angry", "Fear", "Surprise", "Neutral", "Disgust"]:
        assert emo in sample_res["emotion_scores"], f"Missing emotion '{emo}' in emotion_scores!"

    print("-> Schema verified: Contains all required primary and secondary keys.")

    # 4. Verify Overlay Rendering
    print("\n[TEST 4] Verifying bounding box & badge overlay rendering...")
    annotated = detector.draw_emotion_overlay(frame, sample_res)
    assert annotated is not None and annotated.shape == frame.shape, "Overlay rendering failed!"
    print(f"-> Overlay successfully rendered onto frame shape {annotated.shape}")

    # 5. Intentional Crash & Self-Healing Recovery Test
    print("\n[TEST 5] Testing Crash Detection & Self-Healing Worker Recovery...")
    print(f"-> Intentionally terminating worker process (PID {initial_pid})...")
    detector.worker_proc.kill()
    detector.worker_proc.wait()
    assert detector.worker_proc.poll() is not None, "Worker was not killed!"
    print(f"-> Worker successfully killed. Status poll: {detector.worker_proc.poll()}")

    print("-> Issuing new detect_emotion request. Detector should detect dead worker and auto-recover...")
    t_rec = time.perf_counter()
    recovery_result = detector.detect_emotion(frame)
    rec_time = time.perf_counter() - t_rec

    assert recovery_result["success"] is True, f"Recovery request failed: {recovery_result.get('error_message')}"
    new_pid = detector.worker_proc.pid
    print(f"-> Auto-recovery SUCCESSFUL in {rec_time:.3f} s!")
    print(f"-> New Worker PID: {new_pid} (Different from old PID {initial_pid}: {new_pid != initial_pid})")
    assert new_pid != initial_pid, "PID did not change after recovery!"
    assert detector.worker_crashes == 1, "worker_crashes metric did not increment!"
    assert detector.worker_recoveries == 1, "worker_recoveries metric did not increment!"

    # 6. Clean Shutdown Test
    print("\n[TEST 6] Testing clean subprocess termination & zombie prevention...")
    detector.cleanup()
    time.sleep(0.5)
    assert detector.worker_proc is None, "Worker process pointer not cleared!"
    print("-> Clean shutdown verified: Subprocess exited cleanly, no zombie processes.")

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)

    # Output JSON summary for automated reporting
    report = {
        "worker_startup_seconds": round(startup_latency, 3),
        "total_consecutive_requests": 10,
        "successful_requests": 10,
        "avg_total_latency_ms": round(float(avg_total), 1),
        "std_total_latency_ms": round(float(std_total), 1),
        "avg_ipc_overhead_ms": round(float(avg_ipc), 1),
        "std_ipc_overhead_ms": round(float(std_ipc), 1),
        "worker_crashes_detected": detector.worker_crashes,
        "worker_recoveries_successful": detector.worker_recoveries,
        "initial_pid": initial_pid,
        "recovered_pid": new_pid
    }
    with open("assets/benchmark_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nBenchmark metrics written to assets/benchmark_report.json")


if __name__ == "__main__":
    run_benchmark()
