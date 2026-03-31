# סוכן קולי בזמן אמת — Realtime AI Voice Agent

סוכן שיחה קולי מבוסס Python המשלב דיבור, ראייה ממצלמה, וזיכרון מתמשך בשיחה זורמת וטבעית. הסוכן מתנהג כחבר — עונה כשנשאלים ושותק כשלא.

---

## תוכן עניינים

- [תכונות עיקריות](#תכונות-עיקריות)
- [ארכיטקטורה](#ארכיטקטורה)
- [זרימת מידע](#זרימת-מידע)
- [מבנה קבצים](#מבנה-קבצים)
- [התקנה](#התקנה)
- [הגדרות](#הגדרות)
- [הפעלה](#הפעלה)
- [כיוונון פרמטרים](#כיוונון-פרמטרים)
- [קבצי Prompts](#קבצי-prompts)
- [לוגים](#לוגים)

---

## תכונות עיקריות

- **שיחה קולית בזמן אמת** — מיקרופון → VAD → OpenAI Realtime API → רמקול, ללא השהייה מורגשת
- **Barge-in** — המשתמש יכול להפסיק את הסוכן באמצע דיבור ולהתחיל שוב
- **ראייה ממצלמה** — GPT-4o Vision מנתח פריים כל ~3 שניות ומחזיר תיאור טקסטואלי שמוזרק כ-context
- **תגובה פרואקטיבית** — אם הסוכן מזהה משהו יוצא דופן במצלמה (אש, עשן, מסמך שמוצג) — הוא מגיב מיוזמתו
- **זיכרון חי** — אחרי כל תור GPT-4o-mini מעדכן "פרופיל משתמש" קומפקטי שנשמר בין הפעלות
- **פילטור רעשים** — VAD (webrtcvad) ברמה 3 + סף אנרגיה מינימלי (RMS) + דרישת מינימום frames — מסנן הקלדות, שיעולים, ורעשי רקע
- **תמונה נוכחית** — כל frame שנלכד נשמר ל־`preview/last_frame.jpg` לצפייה

---

## ארכיטקטורה

המערכת מורכבת מ-**5 משימות asyncio** שרצות במקביל ומשתפות `AgentContext`:

```
┌─────────────────────────────────────────────────────────────────┐
│                        AgentContext                             │
│  agent_state │ audio_queue │ latest_vision │ audio_player │ ... │
└──────┬───────────────┬──────────────┬──────────────┬───────────┘
       │               │              │              │
  task 1           task 2         task 3         task 4         task 5
audio_capture    gpt_sender    gpt_receiver   audio_player    camera
       │               │              │              │              │
  מיקרופון        WebSocket      WebSocket       רמקול         מצלמה
  + VAD           שליחה          קבלה          sounddevice   + Vision API
```

### תיאור כל משימה

| משימה | תיאור |
|-------|--------|
| `task_audio_capture` | קוראת chunks מהמיקרופון, מריצה VAD + בדיקת RMS, מכניסה frames לתור. כשמתחיל דיבור — מפעילה רענון vision במקביל. |
| `task_gpt_sender` | מרוקנת את תור האודיו ושולחת chunks ל-API. מזהה שקט (timeout), מבצע commit ושולחת בקשה לתגובה. |
| `task_gpt_receiver` | מקבלת events מה-WebSocket: audio delta → תור נגינה, transcript delta → זיכרון, response.done → איפוס מצב. |
| `task_audio_player` | מנגנת TTS ברציפות ללא gaps דרך sounddevice OutputStream. |
| `task_camera` | מריץ את ה-vision pipeline כל ~3 שניות: לכידת frame, זיהוי תנועה, תיאור GPT-4o, שמירת preview. |

---

## זרימת מידע

### תור קולי רגיל

```
מיקרופון (16kHz float32)
    ↓
VAD level 3 + RMS > 0.004
    ↓ (25+ frames = 750ms של דיבור אמיתי)
audio_queue
    ↓
resample 16kHz → 24kHz
    ↓
input_audio_buffer.append (WebSocket)
    ↓
[שקט 1.3s]
    ↓
input_audio_buffer.commit
    ↓
response.create (instructions = system_prompt + זיכרון + vision)
    ↓
response.audio.delta → AudioPlayer PCM queue
    ↓
sounddevice OutputStream → רמקול (24kHz)
    ↓
response.done → מיקרופון מופעל מחדש (רק אחרי שהתור PCM מתרוקן)
```

### Vision pipeline

```
task_camera כל 3s
    ↓
CameraCapture.capture_raw() [thread pool]
    ↓
שמירה → preview/last_frame.jpg
    ↓
MotionDetector.update() — frame diff
    ↓ (יש תנועה משמעותית או cache ישן >15s)
GPT-4o Vision (Chat Completions API)
    ↓
VisionResult.description → ctx.latest_vision
    ↓
MotionDetector.is_noteworthy()? → תגובה פרואקטיבית
```

### זיכרון

```
response.done
    ↓
MemoryAgent.commit_turn(full_text)
    ↓ (fire-and-forget)
GPT-4o-mini: עדכן פרופיל משתמש
    ↓
memory/user_profile.txt (מתמיד בין הפעלות)
    ↓
מוזרק כ-context בכל response.create
```

---

## מבנה קבצים

```
realtime_agent/
│
├── main.py                    # כניסה ראשית — AgentContext + 5 tasks
│
├── config/
│   ├── settings.py            # הגדרות מ-.env (Pydantic Settings)
│   └── constants.py           # קבועים (event names, אנרגיה, VAD, vision)
│
├── audio/
│   ├── input_stream.py        # AudioStream — קריאת מיקרופון עם sounddevice
│   ├── output_player.py       # AudioPlayer — נגינה רציפה ללא gaps
│   └── vad.py                 # VADProcessor — עטיפה ל-webrtcvad
│
├── gpt/
│   └── realtime_client.py     # GPTRealtimeClient — WebSocket + session config
│
├── vision/
│   ├── camera.py              # CameraCapture — לכידת frame + JPEG encoding
│   ├── motion_detector.py     # MotionDetector — frame diff + noteworthy check
│   └── vision_service.py      # VisionService — pipeline מלא + cache + preview
│
├── agents/
│   ├── decision_agent.py      # DecisionAgent — בניית instructions, should_use_vision
│   └── memory_agent.py        # MemoryAgent — פרופיל משתמש חי
│
├── core/
│   ├── enums.py               # AgentState, AudioState, LogEvent
│   └── exceptions.py          # חריגות מותאמות
│
├── utils/
│   ├── audio_utils.py         # המרות float32↔int16, base64, resample
│   ├── file_utils.py          # קריאה/כתיבה לקבצי פרופיל ו-prompt
│   └── logger.py              # Loguru setup
│
├── prompts/
│   ├── system_prompt.txt      # הגדרת אופי הסוכן
│   ├── vision_describe_prompt.txt  # הוראות ל-GPT-4o Vision
│   └── user_profile_prompt.txt    # הוראות לעדכון פרופיל משתמש
│
├── memory/
│   └── user_profile.txt       # פרופיל משתמש מתמיד (נוצר אוטומטית)
│
├── preview/
│   └── last_frame.jpg         # הframe האחרון שנלכד (נוצר אוטומטית)
│
├── logs/                      # קבצי לוג (נוצר אוטומטית)
├── requirements.txt
└── .env                       # OPENAI_API_KEY (לא מועלה ל-git)
```

---

## התקנה

### דרישות מקדימות

- Python 3.11+
- מיקרופון ורמקולים
- מצלמה (webcam)
- OpenAI API Key עם גישה ל-`gpt-4o-realtime-preview`

### שלבים

```bash
# שכפול הפרויקט
cd realtime_agent

# יצירת סביבה וירטואלית
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# התקנת תלויות
pip install -r requirements.txt
```

### קובץ `.env`

צור קובץ `.env` בתיקיית הפרויקט:

```env
OPENAI_API_KEY=sk-...
```

הגדרות אופציונליות נוספות ב-`.env`:

```env
# מצלמה
CAMERA_DEVICE_INDEX=0

# שמע
VAD_LEVEL=3
SAMPLE_RATE=16000
SILENCE_TIMEOUT_SEC=1.3

# מודלים
REALTIME_MODEL=gpt-4o-realtime-preview
MEMORY_MODEL=gpt-4o-mini

# Vision
FRAME_SEND_INTERVAL_SEC=3.0
VISION_DESCRIPTION_MAX_AGE_SEC=15.0
VISION_PROACTIVE_ENABLED=true
VISION_PROACTIVE_MIN_INTERVAL_SEC=120.0

# לוגים
LOG_LEVEL=INFO
```

---

## הפעלה

```bash
python main.py
```

הסוכן יציג:
```
Agent is ready. Start speaking...
```

לסיום — `Ctrl+C`.

---

## כיוונון פרמטרים

### בעיות VAD / רעשים

| בעיה | פרמטר לשנות | קובץ |
|------|-------------|------|
| עונה על רעשים / הקלדות | העלה `SPEECH_MIN_RMS` (כרגע 0.004) | `config/constants.py` |
| לא שומע דיבור שקט | הורד `SPEECH_MIN_RMS` | `config/constants.py` |
| מגיב לחצי משפטים | העלה `MIN_SPEECH_FRAMES` (כרגע 25) | `config/constants.py` |
| חותך משפטים ארוכים | העלה `SILENCE_TIMEOUT_SEC` (כרגע 1.3) | `config/settings.py` |
| VAD רגיש מדי | שנה `VAD_LEVEL` ל-3 (מקסימום) | `config/settings.py` |

**כיצד לכייל `SPEECH_MIN_RMS`:** בלוגים תראה שורות כמו:
```
VAD=speech but RMS=0.0031 < threshold — treating as noise
```
הערך שמופיע הוא ה-RMS בפועל. הגדר את הסף מעט מתחת ל-RMS של הדיבור שלך.

### Vision

| בעיה | פרמטר לשנות |
|------|-------------|
| תמונה ישנה מדי | הורד `VISION_DESCRIPTION_MAX_AGE_SEC` |
| תגובות פרואקטיביות תכופות מדי | העלה `VISION_PROACTIVE_MIN_INTERVAL_SEC` |
| לא מזהה תנועה | הורד `VISION_MOTION_THRESHOLD` ב-settings |
| מצלמה לא נפתחת (Windows) | ודא `CAMERA_DEVICE_INDEX=0` |

---

## קבצי Prompts

### `prompts/system_prompt.txt`
מגדיר את אופי הסוכן. חשוב: הסוכן מוגדר כ**חבר** ולא כעוזר — לא מציע עזרה, לא שואל שאלות המשך, עונה ושותק.

### `prompts/vision_describe_prompt.txt`
הוראות ל-GPT-4o Vision לתאר מה הוא רואה במצלמה. תמיד מחזיר תיאור קצר וענייני.

### `prompts/user_profile_prompt.txt`
הוראות ל-GPT-4o-mini לעדכן את פרופיל המשתמש אחרי כל תור — מוסיף מידע חדש, מסיר מיושן, מתקן שינויים.

---

## לוגים

הלוגים נכתבים גם לקונסול וגם לקובץ ב-`logs/` עם rotation אוטומטי (10MB / 14 יום).

רמות לוג שימושיות:

| אירוע | רמה | משמעות |
|-------|------|---------|
| `AUDIO_SPEECH_DETECTED` | INFO | VAD זיהה תחילת דיבור |
| `GPT_SEND_COMMIT` | INFO | אודיו הועבר ל-API |
| `GPT_REQUEST_RESPONSE` | INFO | בקשה לתגובה נשלחה |
| `GPT_RESPONSE_DONE` | INFO | תגובה הושלמה |
| `VISION_DESCRIBE_OK` | INFO | Vision API ענה בהצלחה |
| `CAMERA_CAPTURE_FAIL` | ERROR | מצלמה לא זמינה |
| `VAD=speech but RMS<threshold` | DEBUG | רעש נחסם |

להצגת לוגי DEBUG:
```env
LOG_LEVEL=DEBUG
```

---

## תלויות

| ספרייה | שימוש |
|---------|--------|
| `openai` | Realtime API (WebSocket), GPT-4o Vision, GPT-4o-mini |
| `websockets` | חיבור WebSocket ידני ל-Realtime API |
| `sounddevice` | קריאת מיקרופון ונגינה רציפה |
| `webrtcvad` | Voice Activity Detection |
| `opencv-python` | לכידת פריים ממצלמה + JPEG encoding |
| `numpy` | עיבוד אות אודיו + חישוב RMS |
| `pydantic-settings` | טעינת הגדרות מ-.env |
| `loguru` | לוגים עם rotation |
