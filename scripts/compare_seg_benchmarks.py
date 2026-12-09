"""Compară rapoarte YOLO26n-seg produse pe aceleași intrări și cu același protocol."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Compara doua rapoarte summary.json.")
    parser.add_argument("reference", type=Path, help="De exemplu, raportul PC.")
    parser.add_argument("candidate", type=Path, help="De exemplu, raportul Jetson.")
    args = parser.parse_args()
    reference, candidate = [json.loads(path.read_text(encoding="utf-8"))
                            for path in (args.reference, args.candidate)]
    if reference.get("schema_version") != 1 or candidate.get("schema_version") != 1:
        raise SystemExit("Sunt necesare doua rapoarte generate cu benchmarkul actualizat.")
    for key, explanation in (
        ("protocol", "Secventa, configurarile sau protocolul difera."),
        ("frame_manifest", "Lista ori continutul cadrelor difera."),
        ("model_identity", "Fisierele ONNX sau greutatile PyTorch difera."),
    ):
        if reference[key] != candidate[key]:
            raise SystemExit(explanation)
    print(f"A: {reference['environment']['gpu']} | B: {candidate['environment']['gpu']}")
    print(f"Secventa: {reference['protocol']['sequence']}, {reference['frames']} cadre")
    print(f"{'Config':<10} {'A ms':>9} {'B ms':>9} {'A p95':>9} {'B p95':>9} "
          f"{'A FPS':>9} {'B FPS':>9} {'A/B ms':>9}")
    for backend in reference["protocol"]["backends"]:
        first = reference["summary"][backend]
        second = candidate["summary"][backend]
        first_ms = first["pipeline_mean_ms_median_of_runs"]
        second_ms = second["pipeline_mean_ms_median_of_runs"]
        print(f"{backend:<10} {first_ms:>9.2f} {second_ms:>9.2f} "
              f"{first['pipeline_p95_ms_median_of_runs']:>9.2f} "
              f"{second['pipeline_p95_ms_median_of_runs']:>9.2f} "
              f"{first['pipeline_fps_from_median_latency']:>9.2f} "
              f"{second['pipeline_fps_from_median_latency']:>9.2f} "
              f"{first_ms / second_ms:>8.2f}x")
    print(f"Speedup FP16 vs FP32: A {reference['pipeline_speedup_fp16_over_fp32']:.2f}x, "
          f"B {candidate['pipeline_speedup_fp16_over_fp32']:.2f}x")
    print("A/B ms peste 1 inseamna ca B a avut latenta mai mica.")
    print("\nMemorie MiB (A / B)")
    for backend in reference["protocol"]["backends"]:
        first = reference["summary"][backend]["memory"]
        second = candidate["summary"][backend]["memory"]
        torch_memory = f"alocari PyTorch {first['torch_peak_allocated_mib']:.1f} / {second['torch_peak_allocated_mib']:.1f}"
        rss = f"RAM proces {first['process_rss_sampled_peak_mib']:.1f} / {second['process_rss_sampled_peak_mib']:.1f}"
        context = ""
        if "trt_context_device_mib" in first:
            context = f"; context TensorRT {first['trt_context_device_mib']:.1f} / {second['trt_context_device_mib']:.1f}"
        print(f"{backend}: {torch_memory}; {rss}{context}")


if __name__ == "__main__":
    main()
