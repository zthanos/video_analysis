# video_scrabber

Τοπική ανάλυση αθλητικών βίντεο με AI. Αθλήματα: **τένις** και **τρέξιμο σε διάδρομο** (βλ. «Τρέξιμο»).

Τι κάνει στο τένις:
1. Βρίσκει και παρακολουθεί τον αθλητή (YOLO + ByteTrack, στη GPU μέσω ROCm).
2. Βγάζει στάση σώματος με 26 σημεία, μαζί με πέλματα (RTMPose Halpe26 μέσω `rtmlib`).
3. Απομονώνει κάθε χτύπημα από τις κορυφές ταχύτητας του καρπού του χεριού με τη ρακέτα.
4. Κατατάσσει το χτύπημα (forehand / backhand / serve_overhead) με κανόνες και μετράει τη στάση σώματος.
5. Γράφει βίντεο με σκελετό, ένα clip ανά χτύπημα, CSV και JSON.

## Γρήγορη εκκίνηση (βήμα-βήμα)

```bash
cd ~/projects/research/video_scrabber

# 1. Εργαλεία συστήματος (μία φορά)
sudo apt install rocm ffmpeg
sudo usermod -aG render,video $USER      # μετά logout/login
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Περιβάλλον Python (μία φορά, και μετά από κάθε αλλαγή στο pyproject.toml)
bash setup.sh                            # uv sync + έλεγχος GPU

# 3. Δοκιμαστικό βίντεο (60 δευτ. από YouTube, μόνο για προσωπική δοκιμή)
uv run yt-dlp -f "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]" \
  --download-sections "*0:30-1:30" -o test.mp4 "https://www.youtube.com/watch?v=c_XAVNpco0s"

# 4. Ανάλυση
uv run analyze.py test.mp4 --hand right --min-speed 2
ls out/test/                             # annotated.mp4, clips/, strokes.csv, summary.json
```

Αν υπάρχει παλιό `.venv` από το προηγούμενο setup με pip, σβήσ' το πρώτα (`rm -rf .venv`):
το uv φτιάχνει το δικό του `.venv` με Python 3.12.

## Λεπτομέρειες εγκατάστασης (Ubuntu 26.04, RX 7900 XTX)

```bash
# ROCm του συστήματος (για rocminfo / rocm-smi, και για MIGraphX αργότερα)
sudo apt install rocm ffmpeg
sudo usermod -aG render,video $USER   # μετά logout/login
rocminfo | grep gfx                    # πρέπει να δείξει gfx1100

curl -LsSf https://astral.sh/uv/install.sh | sh   # αν δεν έχεις uv
bash setup.sh                          # = uv sync + έλεγχος ότι το PyTorch βλέπει τη GPU
```

Το uv κατεβάζει μόνο του την Python 3.12 (`.python-version`), οπότε δεν χρειάζεται python στο σύστημα.
Το PyTorch για ROCm έρχεται από το index `pytorch-rocm` στο `pyproject.toml`. Για νεότερη έκδοση ROCm
άλλαξε εκεί το URL και τρέξε `uv lock --upgrade && uv sync`.

Τα μοντέλα κατεβαίνουν αυτόματα την πρώτη φορά στο `~/.cache/video-scrabber` (YOLO από το GitHub των Ultralytics, RTMPose από το download.openmmlab.com).

### Εναλλακτικά χωρίς uv (venv + pip)

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.4
pip install "ultralytics>=8.3" "rtmlib>=0.0.13" "onnxruntime>=1.20" opencv-python numpy scipy lap pytest yt-dlp
python analyze.py test.mp4 --hand right
```

## Χρήση

```bash
uv run analyze.py προπόνηση.mp4 --sport tennis --hand right
```

Δοκιμαστικό κομμάτι από YouTube (μόνο για προσωπική δοκιμή):

```bash
uv run yt-dlp -f "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]" \
  --download-sections "*0:30-1:30" -o test.mp4 "<URL>"
```

Σε slow-motion βίντεο ο καρπός φαίνεται αργός: δοκίμασε `--min-speed 1` ή `2`.

Αποτελέσματα στο `out/<όνομα βίντεο>/`:

| αρχείο | περιεχόμενο |
|---|---|
| `annotated.mp4` | όλο το βίντεο με σκελετό, χρώμα ανά είδος χτυπήματος |
| `report.md` | πίνακες για όλη τη συνεδρία (μέσοι όροι ανά είδος, ένα χτύπημα ανά γραμμή) |
| `clips/stroke_XX_<type>.mp4` | ένα κομμάτι ανά χτύπημα (≈0,8 s πριν, 0,6 s μετά) |
| `clips/stroke_XX_<type>.json` | metadata του χτυπήματος: μετρικές, φάσεις, τιμές καρέ-καρέ |
| `clips/stroke_XX_<type>.md` | τα ίδια σε πίνακες Markdown, με έτοιμο prompt για LLM |
| `clips/stroke_XX_<type>_{backswing,impact,finish}.jpg` | εικόνες των φάσεων κλειδιών, κομμένες γύρω από τον παίκτη |
| `strokes.csv` | ένα χτύπημα ανά γραμμή με όλες τις μετρικές |
| `keypoints.csv` | τα 26 σημεία ανά καρέ (x, y, score) |
| `summary.json` | μέσοι όροι ανά είδος χτυπήματος, ρυθμίσεις, tracks |
| `tracking.npz`, `pose.npz` | cache: ξανατρέχοντας με άλλες ρυθμίσεις ανάλυσης δεν ξανακάνει τα αργά βήματα |

Χρήσιμες επιλογές:
- `--min-speed 6` κατώφλι ταχύτητας καρπού σε μήκη κορμού/δευτ. Χαμηλότερο = περισσότερα χτυπήματα.
- `--track-id N` αν διάλεξε λάθος άτομο (τα ids είναι στο `summary.json` → `tracks_frames`).
- `--imgsz 1280` μέγεθος εισόδου του ανιχνευτή. Μεγαλύτερο βρίσκει καλύτερα τη μπάλα, που χρησιμοποιείται για τη στιγμή της επαφής.
- `--det-model yolo26m.pt` για νεότερο ανιχνευτή, `--pose-mode performance` για ακριβέστερη στάση.
- `--pose-device migraphx` για RTMPose στη GPU, αν το onnxruntime σου έχει MIGraphX (προεπιλογή: CPU).
- `--no-video --no-clips` για γρήγορη ανάλυση χωρίς βίντεο (οι εικόνες των φάσεων γράφονται πάντα).

## Τρέξιμο

```bash
uv run analyze.py διάδρομος.mp4 --sport running
```

**Λήψη:** σταθερή κάμερα ακριβώς από το πλάι, στο ύψος της λεκάνης και οριζόντια, με όλο το σώμα στο κάδρο, 30–60 δευτερόλεπτα.
Προτίμησε 120 fps, τουλάχιστον 60. Αν το κινητό αποθηκεύσει το βίντεο σε αργή κίνηση, βγαίνουν όλες οι γωνίες αλλά όχι ο ρυθμός
και ο χρόνος επαφής.

Αποτελέσματα στο `out/<όνομα βίντεο>/`:

| αρχείο | περιεχόμενο |
|---|---|
| `annotated.mp4` | όλο το βίντεο με σκελετό. Λευκή γραμμή = κατακόρυφος, κόκκινη = κορμός, έντονο = το πόδι που πατά |
| `report.md` | όλες οι μετρήσεις, αριστερό και δεξί πόδι δίπλα δίπλα |
| `clips/{left,right}_steps_{contact,midstance,toe_off}.jpg` | επαφή, μέση της στήριξης και απογείωση κάθε ποδιού |
| `running.json`, `keypoints.csv`, `summary.json` | τα ίδια δεδομένα για προγράμματα |

Οι ορισμοί των μετρήσεων είναι στο [CONTRACT.md](CONTRACT.md), «Τρέξιμο». Το `evaluate.py` αφορά μόνο το τένις.

## Αξιολόγηση από LLM

Για ένα χτύπημα, δώσε στο LLM το `clips/stroke_XX_<type>.md` και τις τρεις εικόνες `.jpg`
(και το `.mp4`, αν το μοντέλο δέχεται βίντεο). Στο τέλος του `.md` υπάρχει έτοιμο prompt.
Για ολόκληρη τη συνεδρία, δώσε το `report.md`. Οι φάσεις στους πίνακες είναι
`preparation` → `forward_swing` → `impact` → `follow_through`.

### Αυτόματα με Ollama (τοπικά)

```bash
ollama pull qwen3.5:4b                                  # μία φορά
uv run evaluate.py out/test --stroke 1                  # αξιολόγηση του 1ου χτυπήματος
uv run evaluate.py out/test --stroke 1 --images         # + οι 3 εικόνες (το qwen3.5 δέχεται εικόνες)
uv run evaluate.py out/test --all                       # όλα τα χτυπήματα + ομαδοποίηση
uv run evaluate.py out/test --all --no-llm              # μόνο κανόνες, χωρίς Ollama
```

Το script στέλνει στο μοντέλο το `.md` του χτυπήματος, που έχει όλα τα δεδομένα του `.json`, μαζί με τις
σημαίες των κανόνων, και ζητά απάντηση σε σταθερό σχήμα JSON: βαθμός 1–10, σύνοψη, δυνατά σημεία,
θέματα (τι, γιατί, πώς) και ασκήσεις. Αν η απάντηση δεν είναι έγκυρο JSON, ξαναρωτά μία φορά με thinking.
Αυτό χρειάζεται επειδή κάποιες εκδόσεις του Ollama αγνοούν το σχήμα όταν το thinking είναι κλειστό.

Έξοδοι:
- `clips/stroke_XX_<type>.eval.md` και `.eval.json`: η αξιολόγηση του χτυπήματος.
- `ratings.md` και `ratings.json` (με `--all`): πόσα «Καλά» (≥7), «Μέτρια» (5–6) και «Για βελτίωση» (≤4)
  ανά είδος, τα συχνότερα θέματα, και το καλύτερο και το χειρότερο χτύπημα κάθε είδους για σύγκριση.

Οι σημαίες των κανόνων (`vscrab/coach.py`, λίστα `RULES`) είναι απλά όρια 2D: λίγο λύγισμα γονάτων,
επαφή κοντά στο σώμα, μικρή περιστροφή ώμων, λυγισμένο χέρι, χαμηλή επαφή, έντονη κλίση κορμού.
Χωρίς LLM, ο βαθμός βγαίνει από αυτές: 9 μείον 2 για κάθε σοβαρή και 1 για κάθε ήπια.

## Μετρικές ανά χτύπημα

| στήλη | τι σημαίνει |
|---|---|
| `impact_s` | στιγμή επαφής: η μπάλα πιο κοντά στη ρακέτα, αλλιώς η κορυφή ταχύτητας καρπού |
| `contact_source` | από πού βγήκε η επαφή: `ball+racket`, `ball+wrist` ή `wrist_speed` |
| `peak_wrist_speed` | μέγιστη ταχύτητα καρπού, σε μήκη κορμού/δευτ. |
| `elbow_angle_impact` | γωνία αγκώνα στην επαφή (180° = τεντωμένο χέρι) |
| `min_knee_angle_prep` | πόσο λύγισαν τα γόνατα στην προετοιμασία (μικρότερο = πιο χαμηλά) |
| `knee_angle_impact` | γωνία γονάτων στην επαφή |
| `trunk_lean_impact` | κλίση κορμού από την κατακόρυφο |
| `shoulder_hip_separation_max` | μέγιστη διαφορά γραμμής ώμων και λεκάνης ("X-factor", σε 2D, 0–90°) |
| `shoulder_turn_range` | εύρος περιστροφής της γραμμής των ώμων στη διάρκεια του χτυπήματος |
| `wrist_height_impact` | ύψος καρπού πάνω από τη λεκάνη, σε μήκη κορμού |
| `contact_lateral_offset` | πόσο στο πλάι του σώματος έγινε η επαφή (+ = πλευρά ρακέτας) |

**Περιορισμοί v1:** όλα είναι 2D, άρα οι γωνίες εξαρτώνται από τη γωνία λήψης. Καλύτερα αποτελέσματα
με σταθερή κάμερα πίσω από τη baseline ή από το πλάι, και σύγκριση χτυπημάτων μέσα στο ίδιο βίντεο.
Η μπάλα δεν φαίνεται σε κάθε καρέ στα 30 fps. Τότε η «επαφή» είναι η κορυφή ταχύτητας του καρπού (`contact_source`).
Τα 30 fps είναι οριακά για γρήγορα χτυπήματα. Με 60 ή 120 fps η επαφή βγαίνει πολύ ακριβέστερα.

## Εγκατάσταση σε άλλο project

Άλλη εφαρμογή εγκαθιστά μια συγκεκριμένη έκδοση και την καλεί. Η συμφωνία (κλήση, αρχεία, πεδία) είναι στο
[CONTRACT.md](CONTRACT.md), οι αλλαγές ανά έκδοση στο [CHANGELOG.md](CHANGELOG.md).

Χρειάζεται Python 3.12 και Linux x86_64. Το wheel δεν μεταφέρει τις ρυθμίσεις του ROCm: χωρίς αυτές το PyTorch έρχεται από το
PyPI και δεν βλέπει την AMD GPU. Βάλε λοιπόν πρώτα στο `pyproject.toml` του άλλου project:

```toml
[project]
requires-python = "==3.12.*"      # αλλιώς το uv μπορεί να διαλέξει νεότερη Python

[tool.uv]
# Τα wheels του ROCm υπάρχουν μόνο για Linux x86_64.
environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]

[tool.uv.sources]
torch = { index = "pytorch-rocm" }
torchvision = { index = "pytorch-rocm" }
pytorch-triton-rocm = { index = "pytorch-rocm" }

[[tool.uv.index]]
name = "pytorch-rocm"
url = "https://download.pytorch.org/whl/rocm6.4"
explicit = true
```

και μετά, από τον φάκελο της έκδοσης:

```bash
(cd /διαδρομή/0.3.0 && sha256sum -c SHA256SUMS)
uv add torch torchvision pytorch-triton-rocm /διαδρομή/0.3.0/video_scrabber-0.3.0-py3-none-any.whl
uv run video-scrabber version --json
uv run video-scrabber analyze match.mp4 analysis/ --hand right --json
```

Οι ακριβείς εκδόσεις πακέτων με τις οποίες δοκιμάστηκε κάθε έκδοση είναι στο [CHANGELOG.md](CHANGELOG.md).

Γίνεται και από το tag. Τότε το `uv` διαβάζει μόνο του το index του ROCm, και φτάνουν τα `requires-python` και `environments`:
`uv add "video-scrabber @ git+https://github.com/zthanos/video_analysis@v0.3.0"`.

Τα μοντέλα κατεβαίνουν στην πρώτη ανάλυση, στο `~/.cache/video-scrabber`, με έλεγχο checksum. Άλλη διαδρομή: μεταβλητή
`VIDEO_SCRABBER_MODELS` ή `--models-dir`.

## Δοκιμές

```bash
uv run pytest tests       # συνθετικός σκελετός, δεν χρειάζεται μοντέλα ή GPU
```

## Δομή

```
analyze.py          CLI με όλες τις ρυθμίσεις και τα επιπλέον αρχεία
vscrab/api.py       analyze_video: το σημείο εισόδου για άλλες εφαρμογές
vscrab/cli.py       εντολή video-scrabber
vscrab/pipeline.py  τα στάδια με τη σειρά, cache
vscrab/models.py    φάκελος και λήψη μοντέλων
vscrab/tracking.py  YOLO + ByteTrack, επιλογή αθλητή, γεφύρωμα αλλαγών id
vscrab/pose.py      RTMPose Halpe26 (rtmlib), CPU ή MIGraphX
vscrab/signals.py   καθάρισμα/εξομάλυνση σημείων, γωνίες, ταχύτητες
vscrab/tennis.py    ανίχνευση χτυπημάτων, κατάταξη, μετρικές
vscrab/running.py   διασκελισμοί, στάση, αξιοπιστία για το τρέξιμο
vscrab/render.py    overlay βίντεο και clips
vscrab/export.py    CSV / JSON
vscrab/report.py    metadata και πίνακες ανά χτύπημα για LLM
vscrab/coach.py     κανόνες, κλήση Ollama, ομαδοποίηση με βαθμό
evaluate.py         CLI αξιολόγησης
vscrab/reliability.py  αξιοπιστία ανά μέτρηση
vscrab/result.py    result.json για άλλες εφαρμογές
```
