"""Compare predictions by matching same-class instances, without ground truth."""
import numpy as np


def box_iou(a, b):
    start = np.maximum(a[:2], b[:2])
    end = np.minimum(a[2:4], b[2:4])
    intersection = np.prod(np.maximum(end - start, 0))
    area_a = np.prod(np.maximum(a[2:4] - a[:2], 0))
    area_b = np.prod(np.maximum(b[2:4] - b[:2], 0))
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def compare_instances(cpu_boxes, cpu_masks, gpu_boxes, gpu_masks):
    print("\n--- COMPARAȚIE SEGMENTARE ---")
    print(f"Referință: {len(cpu_boxes)}")
    print(f"Candidat: {len(gpu_boxes)}")

    available = set(range(len(gpu_boxes)))
    unmatched_cpu = []
    measurements = []

    # Asociere greedy: întâi obiectele CPU cu încredere mai mare.
    # Asociem doar aceeași clasă și IoU chenar >= 0.5.
    for i in np.argsort(-cpu_boxes[:, 4]):
        reference = cpu_boxes[i]
        best_j = None
        best_iou = -1.0

        for j in sorted(available):
            candidate = gpu_boxes[j]

            if int(reference[5]) != int(candidate[5]):
                continue

            overlap = box_iou(reference, candidate)
            if overlap > best_iou:
                best_iou = overlap
                best_j = j

        if best_j is None or best_iou < 0.5:
            unmatched_cpu.append(int(i))
            continue

        available.remove(best_j)

        mask_a = cpu_masks[i]
        mask_b = gpu_masks[best_j]

        intersection = np.count_nonzero(mask_a & mask_b)
        union = np.count_nonzero(mask_a | mask_b)
        mask_iou = intersection / union if union else 1.0

        score_difference = abs(
            float(reference[4]) - float(gpu_boxes[best_j, 4])
        )
        coordinate_difference = float(
            np.abs(reference[:4] - gpu_boxes[best_j, :4]).max()
        )

        measurements.append(
            (best_iou, mask_iou, score_difference, coordinate_difference)
        )

        print(
            f"A[{i}] ↔ B[{best_j}] "
            f"clasă={int(reference[5])} | "
            f"IoU chenar={best_iou:.6f} | "
            f"IoU mască={mask_iou:.6f} | "
            f"dif. scor={score_difference:.6f}"
        )

    print(f"\nPerechi asociate: {len(measurements)}")
    print(f"Detecții A fără pereche: {unmatched_cpu}")
    print(f"Detecții B fără pereche: {sorted(available)}")

    if measurements:
        values = np.asarray(measurements)

        print(f"IoU minim chenare: {values[:, 0].min():.6f}")
        print(f"IoU mediu măști: {values[:, 1].mean():.6f}")
        print(f"IoU minim măști: {values[:, 1].min():.6f}")
        print(f"Diferență maximă scor: {values[:, 2].max():.6f}")
        print(
            "Diferență maximă coordonate în imaginea originală: "
            f"{values[:, 3].max():.4f} pixeli"
        )

    return {
        "cpu_count": len(cpu_boxes),
        "gpu_count": len(gpu_boxes),
        "unmatched_cpu": unmatched_cpu,
        "unmatched_gpu": sorted(available),
        # Fiecare rând: box_iou, mask_iou, diferență scor,
        # diferență maximă coordonate.
        "measurements": [
            [float(value) for value in row]
            for row in measurements
        ],
    }
