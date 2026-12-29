#!/usr/bin/env python3
"""Video studio: one source in, platform-ready videos out. See CLAUDE.md for the workflow.

  studio.py ingest VIDEO --kind talk|screen|broll   transcribe a recording into projects/<slug>/
  studio.py render SLUG [--clip ID]                 render the clips listed in projects/<slug>/clips.json
  studio.py compose SLUG                            build a video from projects/<slug>/script.json (written content)
  studio.py check SLUG                              verify every output and the post copy
  studio.py hub SLUG                                print the records to save in the Content Hub
"""
import argparse, difflib, json, os, re, subprocess, sys, tempfile, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FPS = 30
PLATFORMS = ["youtube", "youtube_shorts", "tiktok", "instagram", "linkedin"]
SHAPES = json.loads((ROOT / "shapes.json").read_text())
BRAND = json.loads((ROOT / "brand.json").read_text())
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def die(msg):
    sys.exit(f"error: {msg}")


def ff(*args):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", *map(str, args)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-1500:]}")


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True)
    if r.returncode:
        die(f"cannot read {path}: {r.stderr.strip()}")
    d = json.loads(r.stdout)
    v = next((s for s in d["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    out = {"duration": float(d["format"].get("duration", 0)),
           "audio": any(s["codec_type"] == "audio" for s in d["streams"])}
    if v:
        w, h = v["width"], v["height"]
        rot = next((abs(int(s["rotation"])) for s in v.get("side_data_list", []) if "rotation" in s), 0)
        if rot % 180 == 90:
            w, h = h, w
        out |= {"width": w, "height": h, "hdr": v.get("color_transfer") in ("arib-std-b67", "smpte2084")}
    return out


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "video"


def load(slug, name):
    p = ROOT / "projects" / slug / name
    if not p.exists():
        die(f"{p} does not exist")
    return json.loads(p.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


# ---------- speech ----------

def transcribe(wav, language=None):
    import numpy as np
    from faster_whisper import WhisperModel
    # Decode with ffmpeg: the PyAV release that pip picks does not always match faster-whisper.
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(wav), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    model = WhisperModel(os.environ.get("STUDIO_MODEL", "small"), device="cpu", compute_type="int8",
                         download_root=str(ROOT / "models/whisper"))
    segs, info = model.transcribe(np.frombuffer(pcm, np.float32), word_timestamps=True, vad_filter=True, language=language)
    out = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
            "words": [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3)} for w in s.words]}
           for s in segs]
    return {"language": info.language, "segments": out}


def stamp(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def ingest(a):
    src = Path(a.video).resolve()
    info = probe(src)
    if "width" not in info:
        die("that file has no video in it")
    slug = a.slug or slugify(src.stem)
    d = ROOT / "projects" / slug
    if (d / "project.json").exists() and not a.redo:
        die(f"projects/{slug} already exists. Use --slug for a new name or --redo to transcribe again")
    d.mkdir(parents=True, exist_ok=True)
    save(d / "project.json", {"slug": slug, "title": a.title or src.stem, "kind": a.kind, "source": str(src), **info})
    if info["audio"]:
        ff("-i", src, "-vn", "-ac", 1, "-ar", 16000, d / "audio.wav")
        t = transcribe(d / "audio.wav", a.language)
    else:
        t = {"language": None, "segments": []}
    save(d / "transcript.json", t)
    (d / "transcript.txt").write_text("\n".join(f"[{stamp(s['start'])} = {s['start']}s] {s['text']}" for s in t["segments"]))
    # A sheet of stills so the editor can see the picture as well as read the words.
    step = max(info["duration"] / 20, 0.5)
    ff("-i", src, "-vf", f"fps=1/{step},scale=320:-2,tile=5x4", "-frames:v", 1, d / "stills.jpg")
    print(f"projects/{slug}: {info['duration']:.0f}s, {info['width']}x{info['height']}, "
          f"{sum(len(s['words']) for s in t['segments'])} words ({t['language']}), stills every {step:.1f}s")


# ---------- editing decisions ----------

def grid(t):
    return round(t * FPS) / FPS


def pauses(wav, start, end, words, longest):
    """Silent stretches longer than `longest` seconds that contain no recognised word."""
    import numpy as np
    with wave.open(str(wav)) as w:
        sr = w.getframerate()
        w.setpos(min(int(start * sr), w.getnframes()))
        x = np.frombuffer(w.readframes(int((end - start) * sr)), dtype=np.int16).astype(float)
    hop = sr // 50
    x = x[:len(x) // hop * hop].reshape(-1, hop)
    if not len(x):
        return []
    level = np.sqrt((x ** 2).mean(1)) + 1
    quiet = level < np.percentile(level, 95) * 0.04
    runs, i = [], 0
    while i < len(quiet):
        j = i
        while j < len(quiet) and quiet[j] == quiet[i]:
            j += 1
        if quiet[i]:
            s, e = start + i * .02, start + j * .02
            # Whisper often stretches a word into the silence beside it: pull those words back to the
            # edge of the silence. A word that sits wholly inside it is quiet speech, so leave that alone.
            hit = [w for w in words if s < (w["s"] + w["e"]) / 2 < e]
            if e - s > longest and all(w["e"] > e - .05 or w["s"] < s + .05 for w in hit):
                for w in words:
                    if s < w["s"] < e < w["e"] + .05:
                        w["s"], w["e"] = e - .05, max(w["e"], e + .1)
                    elif w["s"] <= s + .05 and s < w["e"] <= e:
                        w["s"], w["e"] = min(w["s"], s - .1), s + .05
                runs.append((s, e))
        i = j
    return runs


def keep_pieces(start, end, cuts, pad=0.18):
    out, t = [], start
    for s, e in cuts:
        s2, e2 = (s + pad if s > start else s), (e - pad if e < end else e)
        if s2 - t >= 0.3:
            out.append((grid(t), grid(s2)))
            t = e2
        elif s <= start:
            t = e2
    if end - t >= 0.1:
        out.append((grid(t), grid(end)))
    return out


def faces(src, start, end):
    """(time, centre x, centre y) of the largest face, as fractions of the frame, sampled 2.5 times a second."""
    import cv2, numpy as np
    model = ROOT / "models/yunet.onnx"
    if not model.exists():
        print("warning: face model missing, cropping to the centre. Run setup.sh", file=sys.stderr)
        return []
    info = probe(src)
    W = 640
    H = round(W * info["height"] / info["width"] / 2) * 2
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-t", str(end - start), "-i", str(src),
                        "-vf", f"fps=2.5,scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    frames = np.frombuffer(p.stdout, np.uint8)
    frames = frames[:len(frames) // (W * H * 3) * (W * H * 3)].reshape(-1, H, W, 3)
    det = cv2.FaceDetectorYN.create(str(model), "", (W, H), 0.7)
    out = []
    for i, f in enumerate(frames):
        _, found = det.detect(f)
        if found is not None and len(found):
            x, y, w, h = max(found, key=lambda r: r[2] * r[3])[:4]
            out.append((start + i / 2.5, (x + w / 2) / W, (y + h / 2) / H))
    return out


def follow(pieces, track):
    """Give each piece a crop centre, splitting a piece where the speaker moves and stays moved."""
    if not track:
        return [(s, e, .5, .4) for s, e in pieces]
    med = lambda v: sorted(v)[len(v) // 2]
    out, last = [], (track[0][1], track[0][2])
    for s, e in pieces:
        pts = [p for p in track if s <= p[0] < e]
        t, cur = s, []
        for i, p in enumerate(pts):
            ahead = pts[i:i + 3]
            if (len(cur) >= 3 and len(ahead) == 3 and p[0] - t > 1
                    and all(abs(q[1] - med([c[1] for c in cur])) > .08 for q in ahead)):
                out.append((t, grid(p[0]), med([c[1] for c in cur]), med([c[2] for c in cur])))
                t, cur = grid(p[0]), []
            cur.append(p)
        if cur:
            last = (med([c[1] for c in cur]), med([c[2] for c in cur]))
        out.append((t, e, *last))
    return out


# ---------- captions ----------

def ass_colour(h):
    h = h.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def ass_time(t):
    c = max(0, round(t * 100))
    return f"{c // 360000}:{c // 6000 % 60:02d}:{c // 100 % 60:02d}.{c % 100:02d}"


def ass_text(s):
    return s.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def caption_groups(words, limit):
    out, cur = [], []
    for w in words:
        last_of_sentence = len(cur) == limit and w["w"][-1:] in ".?!"
        if cur and ((len(cur) >= limit and not last_of_sentence) or w["s"] - cur[-1]["e"] > .6 or cur[-1]["w"][-1:] in ".?!"):
            out.append(cur)
            cur = []
        cur.append(w)
    return out + [cur] if cur else out


def write_ass(path, shape, words, total, hook=None, hook_seconds=3.5, caption_bottom=None):
    s = SHAPES[shape]
    W, H = s["size"]
    size = s["caption_size"]
    white, hi, bg = ass_colour(BRAND["text"]), ass_colour(BRAND["highlight"]), ass_colour(BRAND["background"])
    lines = [f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{BRAND['font']},{size},{white},&H00101010,&H80000000,0,1,{size * .09:.0f},2,2,{s['side']},{s['side']},{caption_bottom or s['caption_bottom']},1
Style: Hook,{BRAND['font']},{s['hook_size']},{white},{bg},{bg},0,3,{s['hook_size'] * .28:.0f},0,8,{s['side']},{s['side']},{s['hook_top']},1

[Events]
Format: Layer, Start, End, Style, Text"""]
    if hook:
        lines.append(f"Dialogue: 1,{ass_time(0)},{ass_time(min(hook_seconds, total))},Hook,{ass_text(hook)}")
    groups = caption_groups(words, s["caption_words"])
    for gi, g in enumerate(groups):
        nxt = groups[gi + 1][0]["s"] if gi + 1 < len(groups) else total
        for i, w in enumerate(g):
            a = w["s"]
            b = g[i + 1]["s"] if i + 1 < len(g) else min(w["e"] + .35, nxt)
            if round(b * 100) <= round(a * 100):
                continue
            text = " ".join(f"{{\\c{hi}&}}{ass_text(x['w'])}{{\\c{white}&}}" if j == i else ass_text(x["w"])
                            for j, x in enumerate(g))
            lines.append(f"Dialogue: 0,{ass_time(a)},{ass_time(b)},Cap,{text}")
    path.write_text("\n".join(lines) + "\n")


def write_srt(path, words):
    def t(x):
        ms = round(x * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    path.write_text("\n".join(f"{i}\n{t(g[0]['s'])} --> {t(g[-1]['e'])}\n{' '.join(w['w'] for w in g)}\n"
                              for i, g in enumerate(caption_groups(words, 9), 1)))


# ---------- rendering ----------

def crop_box(W, H, ar, cx, cy, zoom=1.0):
    cw = min(W, H * ar) / zoom
    ch = cw / ar
    x = min(max(cx * W - cw / 2, 0), W - cw)
    y = min(max(cy * H - ch * .38, 0), H - ch)
    return f"crop={int(cw) // 2 * 2}:{int(ch) // 2 * 2}:{int(x)}:{int(y)}"


def region(r, W, H):
    x, y, w, h = r
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 - x + 1e-6 and 0 < h <= 1 - y + 1e-6):
        die(f"region {r} must be [x, y, width, height] as fractions of the frame")
    return f"crop={int(w * W) // 2 * 2}:{int(h * H) // 2 * 2}:{int(x * W)}:{int(y * H)}"


def picture(layout, info, size, clip, cx, cy, zoom):
    """The filter graph that turns a source frame into the target frame."""
    W, H = size
    w, h = info["width"], info["height"]
    tone = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p," if info.get("hdr") else "")
    head = f"[0:v]{tone}fps={FPS}"
    if layout == "stack":
        if not (clip.get("focus") and clip.get("cam")):
            die(f"clip {clip['id']}: layout 'stack' needs both 'focus' and 'cam' regions")
        top = round(H * .55) // 2 * 2
        cover = lambda a, b: f"scale={a}:{b}:force_original_aspect_ratio=increase,crop={a}:{b}"
        fit = (f"scale={W}:{top}:force_original_aspect_ratio=decrease,"
               f"pad={W}:{top}:(ow-iw)/2:(oh-ih)/2:0x{BRAND['background'][1:]}")
        return (f"{head},split[a][b];[a]{region(clip['focus'], w, h)},{fit}[t];"
                f"[b]{region(clip['cam'], w, h)},{cover(W, H - top)}[u];[t][u]vstack,setsar=1[v]")
    if layout == "crop":
        return f"{head},{crop_box(w, h, W / H, cx, cy, zoom)},scale={W}:{H}:flags=lanczos,setsar=1[v]"
    focus = region(clip["focus"], w, h) + "," if clip.get("focus") else ""
    fg = f"scale={W}:{H}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos"
    y = "(H-h)*0.44"
    if info["kind"] == "screen":
        return (f"{head},{focus}{fg},pad={W}:{H}:(ow-iw)/2:(oh-ih)*0.44:0x{BRAND['background'][1:]},setsar=1[v]")
    return (f"{head},{focus}split[a][b];[a]scale={W // 8}:{H // 8}:force_original_aspect_ratio=increase,"
            f"crop={W // 8}:{H // 8},gblur=sigma=6,eq=brightness=-0.12,scale={W}:{H}[bg];[b]{fg}[fg];"
            f"[bg][fg]overlay=(W-w)/2:{y},setsar=1[v]")


def choose_layout(info, size, clip):
    if clip.get("layout"):
        if clip["layout"] not in ("crop", "fit", "stack"):
            die(f"clip {clip['id']}: unknown layout {clip['layout']}")
        return clip["layout"]
    src, dst = info["width"] / info["height"], size[0] / size[1]
    if info["kind"] == "screen":
        return "fit"
    return "crop" if src >= dst or src / dst > .5 else "fit"


def finish(silent_video, audio, ass, out, total, music=None):
    """Burn captions in, set loudness to -14 LUFS, and write an MP4 every platform accepts."""
    pre = "[1:a]anull"
    inputs = ["-i", audio]
    if music:
        inputs += ["-stream_loop", -1, "-i", music]
        pre = (f"[1:a]asplit[sp][key];[2:a]volume=0.25[m];[m][key]sidechaincompress=threshold=0.03:ratio=6:release=400[d];"
               f"[sp][d]amix=duration=first:normalize=0")
    target = "loudnorm=I=-14:TP=-1.5:LRA=11"
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-f", "lavfi", "-i", "anullsrc", *map(str, inputs),
                        "-filter_complex", f"{pre},{target}:print_format=json[a]", "-map", "[a]", "-t", str(total),
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"\{[^{}]*input_i[^{}]*\}", r.stderr)
    m = json.loads(m[0]) if m else {}
    if m and "inf" not in m["input_i"]:
        target += (f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
                   f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    esc = lambda p: str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    vf = f"ass='{esc(ass)}':fontsdir='{esc(ROOT / 'assets/fonts')}'" if ass else "null"
    ff("-i", silent_video, *inputs, "-filter_complex", f"[0:v]{vf},format=yuv420p[v];{pre},{target},aresample=48000[a]",
       "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", 19, "-profile:v", "high",
       "-g", FPS * 2, "-c:a", "aac", "-b:a", "192k", "-ac", 2, "-t", total, "-movflags", "+faststart", out)


def join(parts, out, tmp):
    lst = tmp / f"{out.stem}.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
    ff("-f", "concat", "-safe", 0, "-i", lst, "-c", "copy", out)


def render_clip(slug, info, words, clip):
    d = ROOT / "projects" / slug
    src = info["source"]
    if not Path(src).exists():
        die(f"the source video is missing: {src}")
    start = float(clip.get("start", 0))
    end = min(float(clip.get("end", info["duration"])), info["duration"])
    if end - start < 1:
        die(f"clip {clip['id']}: end must be at least a second after start")
    inside = [dict(w) for w in words if start <= (w["s"] + w["e"]) / 2 <= end]
    tighten = clip.get("tighten", info["kind"] == "talk")
    cuts = pauses(d / "audio.wav", start, end, inside, .7) if tighten and info["audio"] else []
    pieces = keep_pieces(start, end, cuts)
    shapes = clip.get("shapes") or ["vertical", "feed"]
    for s in shapes:
        if s not in SHAPES:
            die(f"clip {clip['id']}: unknown shape {s}")
    layouts = {s: choose_layout(info, SHAPES[s]["size"], clip) for s in shapes}
    needs_faces = info["kind"] == "talk" and "crop" in layouts.values()
    placed = follow(pieces, faces(src, start, end) if needs_faces else [])
    placed = [p for p in placed if p[1] - p[0] >= 1 / FPS]
    total = sum(e - s for s, e, *_ in placed)

    # Move every word onto the edited timeline.
    timed, at = [], 0
    for s, e, *_ in placed:
        for w in inside:
            if s <= (w["s"] + w["e"]) / 2 < e:
                timed.append({"w": w["w"], "s": at + max(w["s"], s) - s, "e": at + min(w["e"], e) - s})
        at += e - s

    out_dir = d / "out"
    out_dir.mkdir(exist_ok=True)
    made = []
    with tempfile.TemporaryDirectory(prefix="studio") as t:
        t = Path(t)

        def sound(i):
            s, e, *_ = placed[i]
            p, n = t / f"a{i:04d}.wav", e - s
            if info["audio"]:
                ff("-ss", s, "-i", src, "-t", n, "-vn", "-af",
                   f"aresample=48000,aformat=channel_layouts=stereo,apad,atrim=0:{n:.6f},"
                   f"afade=t=in:d=0.01,afade=t=out:st={n - .012:.6f}:d=0.012", p)
            else:
                ff("-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{n:.6f}", p)
            return p

        def video(shape, i):
            s, e, cx, cy = placed[i]
            # A small push-in on alternate cuts hides the jump where a pause was removed.
            zoom = 1.08 if i % 2 and layouts[shape] == "crop" and clip.get("punch", True) else 1.0
            p = t / f"{shape}{i:04d}.mkv"
            ff("-ss", s, "-i", src, "-filter_complex",
               picture(layouts[shape], info, SHAPES[shape]["size"], clip, cx, cy, zoom).replace("[v]", ",tpad=stop_mode=clone:stop=5[v]"),
               "-map", "[v]", "-frames:v", round((e - s) * FPS), "-c:v", "libx264", "-preset", "veryfast",
               "-crf", 14, "-pix_fmt", "yuv420p", p)
            return p

        with ThreadPoolExecutor(3) as pool:
            a_parts = list(pool.map(sound, range(len(placed))))
            join(a_parts, t / "audio.wav", t)
            for shape in shapes:
                parts = list(pool.map(lambda i: video(shape, i), range(len(placed))))
                join(parts, t / f"{shape}.mkv", t)
                for p in parts:
                    p.unlink()
        for shape in shapes:
            burn = clip.get("captions", shape != "wide")
            write_ass(t / "c.ass", shape, timed if burn else [], total, clip.get("hook"),
                      # Stacked layout: captions go on the seam, clear of the face below it.
                      caption_bottom=round(SHAPES[shape]["size"][1] * .45 - SHAPES[shape]["caption_size"] * .6)
                      if layouts[shape] == "stack" else None)
            out = out_dir / f"{clip['id']}_{shape}.mp4"
            finish(t / f"{shape}.mkv", t / "audio.wav", t / "c.ass", out, total, clip.get("music"))
            ff("-ss", min(1, total / 2), "-i", out, "-frames:v", 1, "-q:v", 3, out.with_suffix(".jpg"))
            made.append(out)
        write_srt(out_dir / f"{clip['id']}.srt", timed)
    print(f"{clip['id']}: {end - start:.1f}s -> {total:.1f}s, {len(cuts)} pauses cut, "
          + ", ".join(f"{p.name} ({layouts[s]})" for s, p in zip(shapes, made)))


def render(a):
    info = load(a.slug, "project.json")
    words = [w for s in load(a.slug, "transcript.json")["segments"] for w in s["words"]]
    clips = load(a.slug, "clips.json")
    if len({c["id"] for c in clips}) != len(clips):
        die("two clips share an id")
    todo = [c for c in clips if not a.clip or c["id"] == a.clip]
    if not todo:
        die("no clip matches")
    for c in todo:
        if c["id"] != slugify(c["id"]):
            die(f"clip id {c['id']!r}: use lower-case letters, digits and hyphens")
        render_clip(a.slug, info, words, c)


# ---------- video from written content ----------

def speak(text, out):
    """Placeholder narration with an offline voice. A recording of the creator is always better."""
    from piper_tts import PiperVoice
    m = ROOT / "models" / f"{BRAND['voice']}.onnx"
    if not m.exists():
        die(f"voice model {m.name} is missing. Run setup.sh")
    speak.voice = getattr(speak, "voice", None) or PiperVoice.load(str(m))
    with wave.open(str(out), "wb") as w:
        speak.voice.synthesize_wav(text, w)


def align(script_words, heard, total):
    """Put the timing that was heard onto the words that were written."""
    norm = lambda s: re.sub(r"[^\w]", "", s.lower())
    m = difflib.SequenceMatcher(None, [norm(w) for w in script_words], [norm(h["w"]) for h in heard], autojunk=False)
    times = [None] * len(script_words)
    for b in m.get_matching_blocks():
        for k in range(b.size):
            times[b.a + k] = (heard[b.b + k]["s"], heard[b.b + k]["e"])
    i = 0
    while i < len(times):
        if times[i]:
            i += 1
            continue
        j = i
        while j < len(times) and not times[j]:
            j += 1
        s = times[i - 1][1] if i else 0
        e = max(times[j][0] if j < len(times) else total, s)
        for k in range(i, j):
            times[k] = (s + (e - s) * (k - i) / (j - i), s + (e - s) * (k - i + 1) / (j - i))
        i = j
    return [{"w": w, "s": s, "e": e} for w, (s, e) in zip(script_words, times)], sum(b.size for b in m.get_matching_blocks())


def card(path, size, headline, shape):
    """A branded text slide, drawn 1.2x too large so it can drift without going soft."""
    from PIL import Image, ImageDraw, ImageFont
    W, H = (round(x * 1.2) for x in size)
    im = Image.new("RGB", (W, H), BRAND["background"])
    dr = ImageDraw.Draw(im)
    room_w, room_h = W * .74, H * .36
    for px in range(int(W * .13), 20, -4):
        font = ImageFont.truetype(str(ROOT / BRAND["font_file"]), px)
        lines, cur = [], ""
        for word in headline.split():
            if cur and dr.textlength(f"{cur} {word}", font) > room_w:
                lines.append(cur)
                cur = word
            else:
                cur = f"{cur} {word}".strip()
        lines.append(cur)
        if max(dr.textlength(l, font) for l in lines) <= room_w and len(lines) * px * 1.12 <= room_h:
            break
    y = H * .40 - len(lines) * px * 1.12 / 2
    for l in lines:
        dr.text((W * .13, y), l, font=font, fill=BRAND["text"])
        y += px * 1.12
    dr.rectangle([W * .13, y + px * .35, W * .13 + W * .16, y + px * .35 + max(6, px * .09)], fill=BRAND["highlight"])
    im.save(path)


def compose(a):
    d = ROOT / "projects" / a.slug
    sc = load(a.slug, "script.json")
    scenes, cid = sc["scenes"], sc.get("id", "video")
    if not scenes or not all(s.get("say", "").strip() for s in scenes):
        die("every scene needs 'say'")
    (d / "out").mkdir(exist_ok=True)
    asset = lambda p: Path(p) if Path(p).is_absolute() else d / p
    with tempfile.TemporaryDirectory(prefix="studio") as t:
        t = Path(t)
        if sc.get("voiceover"):
            ff("-i", asset(sc["voiceover"]), "-vn", "-ac", 1, "-ar", 48000, t / "voice.wav")
        else:
            parts = []
            for i, s in enumerate(scenes):
                speak(s["say"], t / f"say{i}.wav")
                ff("-i", t / f"say{i}.wav", "-af", "apad=pad_dur=0.35", "-ac", 1, "-ar", 48000, t / f"p{i}.wav")
                parts.append(t / f"p{i}.wav")
            join(parts, t / "voice.wav", t)
        total = grid(probe(t / "voice.wav")["duration"])
        heard = [w for s in transcribe(t / "voice.wav", sc.get("language"))["segments"] for w in s["words"]]
        flat = [w for s in scenes for w in s["say"].split()]
        words, matched = align(flat, heard, total)
        if matched < len(flat) * .6:
            die(f"only {matched} of {len(flat)} script words were heard in the voice-over. Is it the right recording?")
        # Each scene runs until the next one's first word.
        starts, n = [], 0
        for s in scenes:
            starts.append(0 if not n else max(grid(words[n]["s"] - .1), starts[-1] + .5))
            n += len(s["say"].split())
        spans = list(zip(starts, starts[1:] + [total]))
        for shape in sc.get("shapes") or ["vertical", "feed"]:
            W, H = SHAPES[shape]["size"]
            parts = []
            for i, (s, (b, e)) in enumerate(zip(scenes, spans)):
                frames, p = round((e - b) * FPS), t / f"{shape}{i}.mkv"
                vis = asset(s["visual"]) if s.get("visual") else None
                if vis and not vis.exists():
                    die(f"scene {i + 1}: {vis} does not exist")
                enc = ["-frames:v", frames, "-c:v", "libx264", "-preset", "veryfast", "-crf", 14, "-pix_fmt", "yuv420p", p]
                cover = lambda w, h: f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
                if vis and vis.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".m4v"):
                    ff("-stream_loop", -1, "-ss", s.get("from", 0), "-i", vis, "-an", "-vf",
                       f"fps={FPS},{cover(W, H)},setsar=1", *enc)
                else:
                    if not vis:
                        vis = t / f"card{shape}{i}.png"
                        card(vis, (W, H), s.get("headline") or s["say"], shape)
                    k = f"(on/{max(frames, 1)})"
                    z = f"1+0.06*{k}" if i % 2 == 0 else f"1.06-0.06*{k}"
                    ff("-i", vis, "-vf", f"{cover(W * 2, H * 2)},zoompan=z='{z}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2'"
                       f":d={frames}:s={W}x{H}:fps={FPS},setsar=1", *enc)
                parts.append(p)
            join(parts, t / f"{shape}.mkv", t)
            write_ass(t / "c.ass", shape, words if sc.get("captions", True) else [], total, sc.get("hook"))
            out = d / "out" / f"{cid}_{shape}.mp4"
            music = asset(sc["music"]) if sc.get("music") else None
            finish(t / f"{shape}.mkv", t / "voice.wav", t / "c.ass", out, total, music)
            ff("-ss", min(1, total / 2), "-i", out, "-frames:v", 1, "-q:v", 3, out.with_suffix(".jpg"))
        write_srt(d / "out" / f"{cid}.srt", words)
    print(f"{cid}: {total:.1f}s, {len(scenes)} scenes, {matched}/{len(flat)} script words timed from the voice")


# ---------- checks and hub records ----------

def items(slug):
    d = ROOT / "projects" / slug
    if (d / "clips.json").exists():
        return json.loads((d / "clips.json").read_text())
    if (d / "script.json").exists():
        s = json.loads((d / "script.json").read_text())
        return [{"id": "video", **s}]
    die("nothing to check: no clips.json or script.json")


def copy_problems(platform, p):
    tags = re.findall(r"#\w+", p.get("text", ""))
    if platform.startswith("youtube"):
        if not p.get("title"):
            yield "needs a title"
        if len(p.get("title", "")) > 100:
            yield "title is over 100 characters"
        if len(p.get("text", "")) > 5000:
            yield "description is over 5,000 characters"
        if re.search("[<>]", p.get("title", "") + p.get("text", "")):
            yield "YouTube rejects < and >"
    elif not p.get("text"):
        yield "needs text"
    limit = {"tiktok": 2200, "instagram": 2200, "linkedin": 3000}.get(platform)
    if limit and len(p.get("text", "")) > limit:
        yield f"text is over {limit:,} characters"
    if platform == "instagram" and len(tags) > 5:
        yield "more than 5 hashtags"


def shape_for(platform):
    return next(k for k, s in SHAPES.items() if platform in s["for"])


def check(a):
    d, bad = ROOT / "projects" / a.slug, 0
    for it in items(a.slug):
        for shape in it.get("shapes") or ["vertical", "feed"]:
            f, notes = d / "out" / f"{it['id']}_{shape}.mp4", []
            if not f.exists():
                notes.append("not rendered")
            else:
                i = probe(f)
                if [i["width"], i["height"]] != SHAPES[shape]["size"]:
                    notes.append(f"wrong size {i['width']}x{i['height']}")
                if i["duration"] > SHAPES[shape]["max_seconds"]:
                    notes.append(f"{i['duration']:.0f}s is too long for this shape")
                r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(f), "-af", "ebur128", "-vn", "-f", "null", "-"],
                                   capture_output=True, text=True).stderr
                lufs = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", r)[-1])
                if not -16.5 < lufs < -12:
                    notes.append(f"loudness is {lufs} LUFS, expected about -14")
            print(("PROBLEM " if notes else "ok      ") + f"{f.name}" + (": " + "; ".join(notes) if notes else f"  {i['duration']:.1f}s {lufs} LUFS"))
            bad += bool(notes)
        for plat, p in it.get("posts", {}).items():
            notes = ["unknown platform"] if plat not in PLATFORMS else list(copy_problems(plat, p))
            if not notes and shape_for(plat) not in (it.get("shapes") or ["vertical", "feed"]):
                notes = [f"needs the {shape_for(plat)} shape, which is not rendered"]
            if notes:
                print(f"PROBLEM {it['id']} / {plat}: {'; '.join(notes)}")
            bad += bool(notes)
    sys.exit(1 if bad else 0)


def hub(a):
    d = ROOT / "projects" / a.slug
    meta = json.loads((d / "project.json").read_text()) if (d / "project.json").exists() else load(a.slug, "script.json")
    ops = [{"op": "set", "path": f"videos/{a.slug}", "data": {
        "title": meta.get("title", a.slug), "kind": meta.get("kind", "written"), "stage": "ready", "notes": ""}}]
    for it in items(a.slug):
        for plat, p in it.get("posts", {}).items():
            f = f"{it['id']}_{shape_for(plat)}.mp4"
            ops.append({"op": "set", "path": f"posts/{a.slug}--{it['id']}--{plat}", "data": {
                "video": a.slug, "platform": plat, "title": p.get("title") or it.get("hook") or it["id"],
                "text": p.get("text", ""), "file": f"projects/{a.slug}/out/{f}",
                "status": "ready" if (d / "out" / f).exists() else "draft", "date": p.get("date", ""), "url": ""}})
    print(json.dumps(ops, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("video")
    p.add_argument("--kind", choices=["talk", "screen", "broll"], required=True)
    p.add_argument("--title")
    p.add_argument("--slug")
    p.add_argument("--language")
    p.add_argument("--redo", action="store_true")
    p = sub.add_parser("render")
    p.add_argument("slug")
    p.add_argument("--clip")
    for c in ("compose", "check", "hub"):
        sub.add_parser(c).add_argument("slug")
    a = ap.parse_args()
    {"ingest": ingest, "render": render, "compose": compose, "check": check, "hub": hub}[a.cmd](a)
