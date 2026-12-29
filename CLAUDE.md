# Video studio

Turns the creator's recordings and written pieces into videos for YouTube, Shorts, TikTok, Instagram and LinkedIn,
and records every post in their Content hub. The creator talks to Claude; Claude runs the tools. They may not be technical.

First time in a new container: `./setup.sh` (installs packages, downloads speech and face models).

## A recording: "repurpose this video"

1. `python3 studio.py ingest VIDEO --kind talk|screen|broll`
2. Read `projects/<slug>/transcript.txt` in full and look at `stills.jpg`.
3. Choose clips. A good clip makes one complete point, opens on its strongest line (no "so", "hi guys", or
   references to something said earlier), ends on a finished thought, and usually runs 20 to 75 seconds.
   Choose only as many as are really good. Use segment start and end times.
4. Write `projects/<slug>/clips.json`, show the creator the choices in a short list (hook, length, why), then render.
5. `python3 studio.py render <slug>` (`--clip ID` redoes one), then `python3 studio.py check <slug>`.
6. Look at each `out/*.jpg` and a few more frames. Check names and jargon in the `.srt`: fix mistakes in
   `transcript.json` (keep the word timings) and render again.
7. Send the videos and save the posts in the hub.

```json
[{"id": "one-idea", "hook": "You don't need to post every day", "start": 12.4, "end": 58.0,
  "shapes": ["vertical", "feed"],
  "posts": {
    "youtube_shorts": {"title": "...", "text": "description"},
    "tiktok": {"text": "caption #tag"}, "instagram": {"text": "caption #tag"}, "linkedin": {"text": "post"}}}]
```

- Shapes: `vertical` 9:16 is one file for Shorts, TikTok and Instagram. `feed` 4:5 is LinkedIn. `wide` 16:9 is YouTube.
- Full YouTube video: a clip with no `start`/`end`, `"shapes": ["wide"]`. Captions are off for `wide` by default;
  upload the `.srt` instead. Write chapters in the description, timed against the edited `.srt`, the first at 0:00.
- `layout`: `crop` follows the speaker's face, `fit` shows the whole frame, `stack` puts the screen above the webcam.
  The default is `crop` for talk and `fit` for screen.
- `focus` and `cam`: `[x, y, width, height]` as fractions of the frame. For screen tutorials set `focus` to the part
  that matters, or the text is unreadable on a phone. `stack` needs both.
- `tighten`: cuts silences over 0.7s. On by default only for `talk`. `punch: false` stops the zoom that hides cuts.
- `music`: absolute path to a file the creator has the rights to. It ducks under speech.

## Written content: "turn this post into a video"

Write `projects/<slug>/script.json`, then `compose`, `check`, look, send, save to the hub.

```json
{"title": "Batch your content", "hook": "Stop posting daily", "voiceover": "voice.m4a",
 "scenes": [{"say": "exact words spoken", "headline": "words on the card"},
            {"say": "...", "visual": "photo.jpg"}, {"say": "...", "visual": "clip.mp4", "from": 3}],
 "posts": {}}
```

- Prefer the creator's own voice: give them the script, ask for one phone recording, set `voiceover`. Scenes time
  themselves to it. Without `voiceover` an offline American English synthetic voice is used; say so when sending it.
- Rewrite for the ear: hook, one idea, short sentences, one clear next step. Do not read the article aloud.
- A scene with no `visual` becomes a brand-coloured text card. Paths are relative to the project folder.

## Post text

Write in the creator's voice, using their own words from the transcript. Never invent results, numbers or stories.
Write each platform separately: YouTube title is searchable; TikTok and Instagram open on the hook, with 3 to 5
specific hashtags; LinkedIn is a short standalone post with line breaks and at most 3 hashtags.

## Content hub

Artifact slug `713cb988-4129-4375-bb31-4208238b4f42`, https://claude.ai/artifact/Ez1rd9XKDxoghJ6S58gjt5
Use the claude-artifacts tools (`db_list`, `db_write`). Page source: `hub/index.html`.

- `videos/<id>`: title, kind (talk screen broll written), stage (idea script film edit ready done), notes
- `posts/<id>`: video, platform, title, text, file, status (draft ready posted), date (YYYY-MM-DD or ""), url

`python3 studio.py hub <slug>` prints the `db_write` ops. First `db_list` both collections:
- New ids: send the ops as printed, at most 50 a call. If the creator already added this video by hand, use its id.
- Ids that exist: never `set`. `update` only `file` and any text the creator asked to change, with `ifVersion`.
  They edit text, dates and statuses there, and those edits win.
- The hub also answers "what should I make next?": look for videos with missing platforms and ideas in `videos`.

Nothing here posts to the platforms. The creator uploads each file and marks it posted in the hub.

## Look

`brand.json` holds colours, font and voice; `shapes.json` holds sizes, caption positions and safe margins.
`inbox/`, `projects/` and `models/` are not in git, so send finished videos before the session ends.
