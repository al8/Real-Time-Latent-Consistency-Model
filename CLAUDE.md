# Shape Shifter: working notes

Fork of `radames/Real-Time-Latent-Consistency-Model`, running on Apple Silicon.
The goal is a tabletop exhibit like the Exploratorium's "Shape Shifter": objects
under a camera, a live AI version beside them, and themed prompts.

**Keep this file current.** When you learn a new fact, gotcha, or measurement,
update the matching section in the same change. Replace what is no longer true.
Label what is measured and what is a guess. This repo is public, so leave out
personal details and local paths.

## Run it

Needs Python 3.15, uv, Node 20 or later, and macOS 14 or later.

```bash
uv venv --python 3.15 .venv
source .venv/bin/activate
uv pip install --only-binary :all: -r server/requirements-mac.txt
(cd frontend && npm install && npm run build)
python server/main.py --host 127.0.0.1 --pipeline img2imgSDTurbo --taesd --compel
```

Open http://localhost:7860. Run the server from the repo root, because it serves
`frontend/public` by relative path.

- After a frontend change, run `npm run build` and reload the page.
- After a Python change, restart the server.
- Do not install `server/requirements.txt` on a Mac. Its pins are old and conflict.
- The flag is `--taesd`. The upstream README's `--use-taesd` does not exist.
- To compare two pipelines, run the second with `--port 7861`. They share the GPU,
  so start only one at a time.
- Models download to `~/.cache/huggingface/hub`: sd-turbo 4.8 GB, the ControlNet
  for controlnetSDTurbo 695 MB, SDXS 2.8 GB, taesd 9 MB,
  and the models for controlnetDepthHyperSD about 5.7 GB.

## How it works

1. The page (SvelteKit, built to static files) draws the webcam to a 512x512 canvas.
2. The server sends `send_frame` over `/api/ws/{id}`. The page replies with the
   settings and a JPEG.
3. `/api/stream/{id}` runs `Pipeline.predict()` and streams MJPEG back. Each frame
   is sent twice, except to Firefox, to work around a Chromium bug.

- `server/main.py`: FastAPI app, websocket, stream loop.
- `server/connection_manager.py`: one queue of frames per viewer.
- `server/pipelines/<name>.py`: one `Pipeline` class per recipe, chosen at startup
  with `--pipeline`. There is no live switching.
- `InputParams` fields define the page's controls. A new field with a `field=` type
  appears on the page with no frontend change.
- `server/device.py`: uses MPS with float16 for every pipeline.

## Gotchas

- **Strength rounds to whole steps in diffusers.** At 1 step, every strength from
  0.5 to 0.99 gives the same image, or zero steps and a crash
  (`stack expects a non-empty TensorList`). img2imgSDTurbo and img2imgSDXS512 avoid
  this by passing `timesteps`. controlnetDepthHyperSD replaces the scheduler's
  `set_timesteps`, because ControlNet pipelines have no `timesteps` argument. controlnetSDTurbo still rounds, so keep its strength
  at 1.0. Expect the same problem in other img2img pipelines.
- **Not every scheduler accepts `timesteps`.** PNDM does not. Switch to
  `EulerDiscreteScheduler`, as img2imgSDXS512 does.
- **Guidance above 1.0 runs the UNet twice per frame.** At 1.0 the negative prompt
  does nothing, so the page hides it.
- **Give uvicorn the app object, not `"main:app"`.** The string imports the module
  again and loads the model twice. Only `--reload` needs it.
- **Clear the frame queue before asking for a frame.** Otherwise one stale frame
  always waits in line, which adds about 180 ms of lag.
- **Keep `predict()` in the single worker thread.** On the event loop it blocks every
  other request. More than one worker would run the pipeline concurrently.
- **`compel` returns the prompt and negative prompt as a batch of two.** Split them,
  or the pipeline makes two images per frame. img2imgSDTurbo and
  controlnetDepthHyperSD do this. Other pipelines have not been checked with
  `--compel`.
- **Stop every track of the old camera stream when replacing it**
  (`replaceStream` in `mediaStream.ts`), or the camera stays on.
- **Hide form fields with CSS, not `{#if}`.** Fields reset to their default on mount.
- **The image safety filter is off.** Decide on it before any public showing.
- pruna was removed from the repo on purpose.

## Performance

Measured on a MacBook Air (M5, 24 GB) at 512x512, 1 step, float16, `--taesd`.

| Setup | Live FPS | Lag | Server memory |
|---|---|---|---|
| img2imgSDTurbo as first run (float32, guidance 1.1, model loaded twice) | 1.2 | not measured | 11 GB |
| img2imgSDTurbo now | 4.6-5.1 | 310-340 ms | about 4 GB |
| img2imgSDTurbo, guidance above 1.0 | 2.8-3.2 | not measured | |
| controlnetSDTurbo, guidance 1.0 | 3.7 | 390 ms | about 5 GB |
| img2imgSDXS512 | 6.5-7.5 | 170-280 ms | about 3 GB |
| controlnetDepthHyperSD | 3.2 cool | not measured | about 4.5 GB |

In three alternating runs, img2imgSDXS512 averaged 7.2 FPS and img2imgSDTurbo 4.7.
SDXS does not cache its prompt yet. With cached prompts the model alone ran at 9.1
FPS against 5.3.

- The GPU is the limit, at about 98% busy. The UNet took 172 of 244 ms per frame,
  the tiny decoder 23, the tiny encoder 21, and the text encoder 18 (now cached).
- controlnetDepthHyperSD went from 2.8 to 3.2 FPS (three alternating cool runs) by
  running the depth model in float16 at 392x392 instead of float32 at 518x518, and by
  caching the prompt. The depth step fell from 54 to 16 ms. Sizes below 392 were no
  faster and lost detail. What is left per frame: UNet 165 ms, ControlNet 63, tiny
  decoder 18, tiny encoder 16. Unloading the fused LoRA did not help.
- JPEG work is about 3 ms per frame. A different web framework would not help.
- **The fanless Air throttles under sustained load.** Check it with
  `notifyutil -g com.apple.system.thermalpressurelevel` (0 is normal, higher is
  hotter, no sudo needed). `pmset -g therm` shows nothing on this Mac even when it
  throttles. Log the level with every benchmark and let the Mac cool to 0 first.
  Unless marked, the numbers above were taken without this check.
- Heat costs img2imgSDTurbo 18% in about 5 minutes: from a cool start it ran at 5.4 FPS,
  reached level 1 after about 2 minutes and level 2 after about 3, and was at 4.4 FPS
  and still falling when the test ended.
- FPS once fell to 1-3 for a few minutes. Throttling is the likely cause.
- Other apps share the GPU. Compare versions in alternating runs, not against old
  numbers.
- `python server/smoke_sdturbo.py in.jpg out.png` times the model without the web app.

Not tried yet: 384x384 (44% fewer pixels, may lose quality), `--torch-compile`,
Core ML, and a one-hour run to see how far heat slows it down.

## What looks good

Tested on a drawn picture of flat coloured blocks and on one photo of a coffee cup,
not yet on objects under the real camera.

- **The best strength for img2imgSDTurbo depends on the subject.** For the photo it was
  **0.5-0.65**: with "ancient city" the cup became a ruined tower. At 0.8 no trace of
  the cup was left. The flat drawing needed 0.7-0.8, where each block became a fish or
  a building with the same colour and place. Start at 0.55-0.6 with real objects.
- controlnetDepthHyperSD keeps the 3D shape even at strength 0.9-1.0. The cup became a
  stone amphitheatre. It suits objects with height. Flat shapes stay flat shapes with
  new textures. ControlNet scale 0.5 looked better than 1.0.
- controlnetSDTurbo keeps outlines and changes colours. At strength 1.0 the blocks
  became walled boxes and pools.
- img2imgSDXS512 changes objects in the same way at 0.75-0.85, but looks soft and hazy
  below 1.0. At 1.0 it is sharp and ignores the objects. A likely reason is that the
  model was trained for a single step from full noise.
- Prompt weights such as `(colourful fish)1.6` work with `--compel`. A range of 0.5 to
  1.6 is a sensible guess.
- Some images contain bits of fake text. Changing the seed or prompt may help.

## Pipeline status

With `requirements-mac.txt`, 28 of 30 pipelines import. `img2imgFlux` needs
optimum-quanto and a gated model. `controlnetMistoLineHyperSDXL` needs controlnet-aux.

| Pipeline | Run on this Mac |
|---|---|
| img2imgSDTurbo | Yes, the fastest that looks good |
| controlnetSDTurbo | Yes |
| img2imgSDXS512 | Yes, faster but softer |
| controlnetDepthHyperSD | Yes, keeps 3D shape; the current favourite for the exhibit |
| All others | No, they only import |

From reading the code, not from running it:

- `pix2pixTurbo` imports but cannot run on a Mac. Its model code calls `.cuda()`
  throughout and needs porting.
- `img2imgSDXLTurbo` downloads about 14 GB unless it is changed to load the fp16 files.

## Frontend packages

Updated within their current major versions. The 5 findings left in `npm audit` are
in build tools and need breaking upgrades (SvelteKit 3), which were skipped.
