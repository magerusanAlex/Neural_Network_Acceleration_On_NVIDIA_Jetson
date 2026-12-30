# Antrenarea locală a modelului YOLO termic

Modelul de bază este YOLO26n-seg preantrenat pe COCO. Scriptul adaptează modelul la cinci clase, în ordinea `bicycle`, `car`, `motorcycle`, `person`, `traffic light`. Fișierul final `yolo_thermal.pt` se poate încărca direct cu Ultralytics.

## Rezultatul rulării pe GTX 1650

Antrenarea a durat 28 min 20 s și s-a oprit după 18 epoci. Modelul salvat provine din epoca 10. Pe cele 14 imagini de test cu 96 de măști, mAP50 este 47,96%, iar mAP50–95 este 22,50%. Aceste imagini provin dintr-o singură filmare. Pentru comparația între versiuni am folosit chenarele din aceleași opt filmări independente.

| 80 de cadre FLIR, 779 de obiecte | v1, best.pt | yolo_thermal.pt |
|---|---:|---:|
| Detecții corecte | 257 | 269 |
| Alarme false | 88 | 123 |
| Obiecte ratate | 522 | 510 |
| Precizie | 74,49% | 68,62% |
| Recall | 32,99% | 34,53% |
| F1 | 45,73% | 45,94% |

Modelul nou a găsit 14 persoane și 4 semafoare în plus, dar a ratat 6 mașini în plus. Ambele modele au găsit 2 dintre cele 29 de motociclete. Scorul F1 este apropiat. Mai multe detalii pe clase apar în `yolo_thermal.metrics.json`, iar în `results.csv` apar măsurătorile pe fiecare epocă.

## Datele folosite

| Sursă | Cadre | Filmări | Adnotări | Utilizare |
|---|---:|---:|---:|---|
| v1, antrenare | 93 | 6 | 898 de poligoane | Clase, chenare și măști |
| v2, antrenare | 100 | 94 | 1.501 chenare FLIR | Clase și chenare |
| v1, validare | 22 | 2 | 182 de poligoane | Selectarea modelului |
| v1, test | 14 | 1 | 96 de poligoane | Evaluarea segmentării |

Filmele sunt disjuncte între grupuri. Din cele 138 de imagini v1 cu poligoane, 9 cadre din fostul test provin din filme alocate acum antrenării. Le-am exclus pentru a evita antrenarea pe acele cadre. Noul grup de test diferă de testul vechi, chiar dacă ambele au 14 imagini. În noul test lipsesc motocicletele și există câte un singur exemplu de bicicletă și semafor.

În `dataset/manifest.csv` apar numele fiecărei imagini, filmarea, grupul și amprenta SHA-256. `dataset/counts.json` conține numărul de adnotări pe clasă.

## Unde se face antrenarea

În `train.py`, funcția `main` încarcă greutățile de bază și apelează `model.train`. `ThermalTrainer` construiește două încărcătoare de date. `AlternatingLoader` alternează loturi de câte două imagini din cele două surse, până la epuizarea ambelor.

Funcția `ThermalLoss.loss` folosește etichetele disponibile la fiecare pas. Pe v1, YOLO26 calculează eroarea de detecție și eroarea măștilor. Pe v2, modelul folosește etichete YOLO de detecție cu cinci câmpuri. Eroarea de segmentare este zero pentru aceste loturi. Această regulă se aplică ambelor ramuri de antrenare YOLO26. Astfel, dreptunghiurile FLIR nu sunt tratate ca siluete ale obiectelor.

Parametrii principali sunt rezoluția de 640 px, AdamW, rata inițială de învățare 0,001, cel mult 25 de epoci și oprire după 8 epoci consecutive fără progres pe validare. Antrenarea folosește un singur GPU CUDA. Implementarea folosește interfețele interne din Ultralytics 8.4.203. Versiunile mediului local sunt în `mediu.txt`.

## Reproducerea experimentului

Rulează din rădăcina proiectului, cu un GPU CUDA și versiunile din [mediu.txt](mediu.txt). Imaginile, adnotările și greutățile se păstrează local. Ai nevoie de următoarele fișiere.

- `models/yolo26/segment/yolo26n-seg.pt` cu greutățile COCO inițiale.
- Exportul YOLO v1 cu `data.yaml` și directoarele `train`, `valid`, `test`, fiecare cu `images` și `labels`. Ordinea claselor trebuie să coincidă cu cea de mai sus.
- Selecția v2 de 100 de JPG-uri FLIR originale, cu numele neschimbate.
- Adnotările FLIR pentru antrenare și setul independent `video_thermal_test` pentru evaluare.

Înlocuiește căile pentru v1 și v2 cu directoarele locale. Pregătirea creează `training/dataset` și verifică separarea pe filmări. Dacă ai pregătit deja datele, treci direct la antrenare.

```bash
python training/prepare.py --v1 Antrenare_SSC/date --v2 Termic_v2_pentru_adnotare --coco data/raw/flir_adas_v2/images_thermal_train/coco.json
python training/train.py --base models/yolo26/segment/yolo26n-seg.pt
```

La final, scriptul afișează calea către `yolo_thermal.pt`, modelul cu cel mai bun rezultat pe validare. Folosește calea afișată la `--weights`. Pentru comparația cu v1, adaugă `--reference` urmat de calea către modelul anterior.

```bash
python training/evaluate.py --weights training/runs/yolo_thermal/weights/yolo_thermal.pt --flir data/raw/flir_adas_v2/video_thermal_test
```

În testul independent, scriptul eșantionează câte 10 cadre distribuite uniform în fiecare filmare. La pragul de încredere 0,25, asociază fiecare predicție, în ordinea descrescătoare a scorului, cu cel mult un chenar adnotat din aceeași clasă la IoU de cel puțin 0,50. Salvează rezultatele în fișierul `.metrics.json` de lângă model.
