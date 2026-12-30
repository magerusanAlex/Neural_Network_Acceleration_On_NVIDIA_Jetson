# Accelerarea segmentării YOLO26n-seg pe NVIDIA Jetson

Proiect SSC P3. Aplicația segmentează obiecte din trafic în imagini RGB FLIR ADAS v2. Comparăm PyTorch FP32 cu TensorRT FP32 și FP16 pe aceleași cadre. Două kerneluri CUDA pregătesc intrarea în rețea și reconstruiesc măștile obiectelor.

## Pregătire

Folosește un mediu Python cu PyTorch și torchvision pentru CUDA, TensorRT 10, Ultralytics, OpenCV, NumPy, Pillow și psutil. Pe Jetson alege pachete compatibile cu JetPack. Pentru WSL vezi [scriptul de instalare](scripts/setup_wsl.sh).

Datele și modelele binare se păstrează local. Pune greutățile COCO în `models/yolo26/segment/yolo26n-seg.pt` și directoarele FLIR `images_rgb_val` și `video_rgb_test` în `data/raw/flir_adas_v2/`. Exportă modelul o dată cu `python scripts/onnx_export.py`. Pentru comparații între plăci folosește aceleași fișiere PT și ONNX pe ambele sisteme. Verificarea compară amprentele lor cu raportul de referință.

Rulează comenzile din rădăcina proiectului. Construiește fiecare motor TensorRT pe placa țintă.

```bash
python scripts/check_jetson.py
python scripts/build_engine.py --precision fp32
python scripts/build_engine.py --precision fp16
python src/inference/seg_pipeline.py
```

## Demo și benchmark

`python scripts/demo.py` afișează măștile pe trei secvențe de câte 150 de cadre. Folosește Spațiu pentru pauză și Esc pentru oprire. Opțiunea `--no-video` rulează doar măsurătorile, iar `--record` salvează un MP4.

Benchmarkul separat folosește cadrele 6393–6542 din secvența `video-msNEBxJE5PPDqenBM`. Fiecare configurație rulează de trei ori cu 30 de cadre de încălzire și 150 măsurate. Latența include transferul pe GPU, preprocesarea, inferența, postprocesarea și sincronizarea. Decodarea și afișarea sunt excluse.

```bash
python src/inference/benchmark_seg_pipeline.py --with-pytorch --output results/benchmark_rgb
python scripts/compare_seg_benchmarks.py benchmarks/pc_gtx1650.json results/benchmark_rgb/benchmark.zip
```

După o întrerupere, repetă aceeași comandă pentru a relua rulările lipsă. Schimbarea codului, a modelelor sau a parametrilor necesită un director nou. Dacă eșuează doar PyTorch, folosește `benchmark_trt.zip` pentru comparația TensorRT.

## Rezultate pe GTX 1650

| Configurație | Mediana latențelor medii | FPS |
|---|---:|---:|
| PyTorch FP32 | 21,74 ms | 45,99 |
| TensorRT FP32 | 10,76 ms | 92,95 |
| TensorRT FP16 | 8,26 ms | 121,04 |

[Raportul PC](benchmarks/pc_gtx1650.json) conține timpii pe etape, memoria și concordanța predicțiilor. [Verificarea kernelurilor](benchmarks/cuda_kernel_check_gtx1650.json) compară măștile folosind aceleași ieșiri TensorRT FP32. Validarea completă pe Jetson este în curs.

## Segmentare termică

[Experimentul termic](training/README.md) adaptează YOLO26n-seg la cinci clase. Cele 93 de imagini cu poligoane contribuie la învățarea măștilor și a detecțiilor. Alte 100 de cadre FLIR contribuie doar la detecție. Pe cele 14 imagini de test dintr-o singură filmare, modelul obține 47,96% mAP50 pentru măști.

Modelul termic se evaluează separat în PyTorch. Pipeline-ul TensorRT de mai sus folosește încă ieșirile modelului RGB cu 80 de clase.
