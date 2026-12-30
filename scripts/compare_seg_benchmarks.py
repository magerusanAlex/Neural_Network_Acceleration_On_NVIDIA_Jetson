"""Compară rapoarte YOLO26n-seg produse pe aceleași intrări și cu același protocol."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def load_report(path):
    if path.suffix.lower() != ".zip":
        return json.loads(path.read_text(encoding="utf-8"))
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        summaries = names & {"summary.json", "summary_trt.json"}
        if len(summaries) != 1 or len(names) != len(archive.namelist()):
            raise ValueError(f"{path}: raport lipsa sau continut ambiguu.")
        report = json.loads(archive.read(summaries.pop()))
        progress = json.loads(archive.read("progress.json"))
        for backend in report["protocol"]["backends"]:
            for i in range(1, report["repeats"] + 1):
                expected = progress["completed"][f"{backend}/{i}"]
                files = [f"{backend}/run_{i}.json"]
                if i == 1:
                    files.extend(f"{backend}/predictions/frame_{n:04d}.npz"
                                 for n in range(report["frames"]))
                for name in files:
                    if name not in names or hashlib.sha256(archive.read(name)).hexdigest() != expected.get(name):
                        raise ValueError(f"{path}: fisier lipsa sau modificat: {name}")
        if archive.testzip() is not None:
            raise ValueError(f"{path}: eroare CRC.")
    print(f"{path.name}: rapoartele si predictiile din arhiva sunt verificate.")
    return report


def main():
    parser = argparse.ArgumentParser(description="Compara doua rapoarte JSON sau arhive ZIP.")
    parser.add_argument("reference", type=Path, help="De exemplu, raportul PC.")
    parser.add_argument("candidate", type=Path, help="De exemplu, raportul Jetson.")
    args = parser.parse_args()
    try:
        reference, candidate = map(load_report, (args.reference, args.candidate))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Raport incomplet sau invalid: {error}") from error
    if reference.get("schema_version") != 1 or candidate.get("schema_version") != 1:
        raise SystemExit("Sunt necesare doua rapoarte generate cu benchmarkul actualizat.")
    if reference["frame_manifest"] != candidate["frame_manifest"]:
        raise SystemExit("Lista ori continutul cadrelor difera.")
    protocol_a, protocol_b = reference["protocol"].copy(), candidate["protocol"].copy()
    backends, other = protocol_a.pop("backends"), protocol_b.pop("backends")
    if protocol_a != protocol_b:
        raise SystemExit("Secventa, configurarile sau protocolul difera.")
    if backends != other:
        if {tuple(backends), tuple(other)} != {("fp32", "fp16"), ("fp32", "fp16", "pytorch")}:
            raise SystemExit("Configuratii incompatibile.")
        print("PyTorch lipseste dintr-un raport. Compar doar TensorRT FP32 si FP16.")
        backends = ["fp32", "fp16"]
    keys = ["onnx_sha256"]
    if "pytorch" in backends:
        keys.append("weights_sha256")
    for key in keys:
        if not reference["model_identity"].get(key) or reference["model_identity"][key] != candidate["model_identity"].get(key):
            raise SystemExit(f"Modelele difera sau lipseste {key}.")
    print(f"A: {reference['environment']['gpu']} | B: {candidate['environment']['gpu']}")
    print(f"Secventa: {reference['protocol']['sequence']}, {reference['frames']} cadre")
    print(f"{'Config':<10} {'A ms':>9} {'B ms':>9} {'A p95':>9} {'B p95':>9} "
          f"{'A FPS':>9} {'B FPS':>9} {'A/B ms':>9}")
    for backend in backends:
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
    for backend in backends:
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
