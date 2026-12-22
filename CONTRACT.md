# Σύνδεση με άλλες εφαρμογές (schema 1.0)

Μια άλλη εφαρμογή (π.χ. το AI Fitness Coach) γράφει το βίντεο σε κοινό φάκελο, καλεί το `serve.py` και
διαβάζει το `result.json`. Δεν χρειάζεται να ξέρει τίποτα για YOLO, pose ή LLM.

## Κοινός φάκελος

```
MEDIA_ROOT/<παίκτης>/<activity>/<media>/
  source.mp4            το γράφει η εφαρμογή
  analysis/             το γράφει μόνο η υπηρεσία
    status.json         πρόοδος
    result.json         αποτέλεσμα, μόνο όταν state = done
    images/*.jpg        stop καρέ
    _work/              ενδιάμεσα αρχεία και cache, δεν είναι μέρος της συμφωνίας
```

Η υπηρεσία δέχεται όποια δομή φακέλων θέλει η εφαρμογή, αρκεί να είναι μέσα στο `MEDIA_ROOT`.
Κάθε βίντεο θέλει δικό του φάκελο `output`.

## Κλήσεις

`POST /jobs`, με `Authorization: Bearer <VIDEO_ANALYSIS_KEY>`. Οι διαδρομές είναι σχετικές με το `MEDIA_ROOT`.

```json
{"video": "1/123/a1/source.mp4", "output": "1/123/a1/analysis",
 "sport": "tennis", "hand": "right", "lang": "el"}
```

| απάντηση | πότε |
|---|---|
| `202` | μπήκε στην ουρά· το σώμα είναι το `status.json`. Αν το ίδιο `output` είναι ήδη στην ουρά, δεν μπαίνει δεύτερη φορά |
| `400` `bad_request` | λάθος πεδίο, ή διαδρομή έξω από το `MEDIA_ROOT` |
| `401` `unauthorized` | λάθος κλειδί |
| `404` `video_not_found` | δεν υπάρχει το βίντεο |
| `500` `not_writable` | η υπηρεσία δεν έχει δικαίωμα εγγραφής στον φάκελο |

Τα σφάλματα έχουν σώμα `{"error": {"code", "message"}}`. Το `GET /health` δεν θέλει κλειδί και δίνει
`status`, `sports`, `schema_version`, `module_version` και `jobs` (πόσες αναλύσεις εκκρεμούν).

## status.json

```json
{"state": "running", "stage": "pose", "percent": 52,
 "updated_at": "2026-12-22T20:40:00+00:00", "error": null, "attempts": 1, "job": {}}
```

- `state`: `queued`, `running`, `done`, `error`.
- `stage`: `tracking`, `pose`, `rendering`, `evaluation` ή `null`.
- `error.code`: `no_person`, `unreadable_video`, `analysis_failed`, `timeout`, `interrupted`, `bad_request`,
  `video_not_found`, `internal`.
- Αν η υπηρεσία κλείσει στη μέση, η ανάλυση ξαναρχίζει στην επόμενη εκκίνηση. Αν όμως πέσει δύο
  φορές από μόνη της στο ίδιο βίντεο, γίνεται `error` με `interrupted`.
- Σε νέα ανάλυση το παλιό `result.json` μένει στη θέση του μέχρι να ετοιμαστεί το καινούργιο.

## result.json

| πεδίο | περιεχόμενο |
|---|---|
| `schema_version`, `module_version`, `created_at` | εκδόσεις και ώρα (UTC) |
| `sport`, `hand`, `lang` | όπως ζητήθηκαν |
| `video` | `fps`, `duration_s`, `width`, `height` |
| `summary` | `text`, `events_total`, `groups` (`good`, `ok`, `needs_work`) |
| `events[]` | ένα ανά χτύπημα (βλ. κάτω) |
| `warnings[]` | κείμενα για τον χρήστη |

Κάθε `event`:

| πεδίο | περιεχόμενο |
|---|---|
| `id`, `type`, `label`, `type_confidence`, `time_s` | ποιο χτύπημα και πότε |
| `rating` (1–10), `group` | βαθμός και ομάδα |
| `text_source` | `llm` ή `rules` |
| `summary` | σύνοψη ή `null` |
| `images[]` | `role` (`backswing`, `impact`, `finish`), `file` σχετικό με το `analysis/`, `caption` |
| `metrics[]` | `key`, `label`, `value`, `unit` |
| `issues[]` | `title`, και όπου υπάρχουν `why`, `fix`, `code`, `image_role` (αλλιώς `null`) |
| `strengths[]`, `drills[]` | κείμενα |

Το `image_role` λέει σε ποιο καρέ φαίνεται το λάθος. Σήμερα είναι `null`: θα συμπληρωθεί όταν το δίνει
η αξιολόγηση. Μέχρι τότε η εφαρμογή δείχνει το λάθος κάτω από όλα τα καρέ του χτυπήματος.

Τα κείμενα γράφονται από γλωσσικό μοντέλο: η εφαρμογή να τα δείχνει ως απλό κείμενο, όχι ως HTML.

## Εκδόσεις

Νέο προαιρετικό πεδίο, νέο `role` ή νέο `code`: `1.0` → `1.1`. Ο αναγνώστης αγνοεί ό,τι δεν ξέρει.
Αλλαγή που χαλάει υπάρχοντα αναγνώστη: `2.0`.
