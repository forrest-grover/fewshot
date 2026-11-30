# Audio

A task holds images or audio files, depending on its embedder. Create it with an audio embedder and it takes audio wherever an image task takes images: uploads, `add`, `import`, the inbox, prediction, URLs, evaluation, `bench` and exports.

```bash
pip install -c constraints.txt -e ".[audio]"      # the Docker image has it already
fewshot create birds --embedder clap:laion/larger_clap_general
fewshot import birds ./recordings                 # ./recordings/<class>/<clip>
```

There are two audio presets. CLAP, `clap:laion/larger_clap_general`, is trained on sounds such as animals, machines and music, and it reads class descriptions and names as text. Whisper small, `whisper:openai/whisper-small`, is a speech model for spoken words and voices, and it reads no text. Pick the one that matches what your classes differ in, and check with `fewshot compare TASK --presets`, which tries both on an audio task. Other `clap:<repo>` and `whisper:<repo>` models work as well.

A fused CLAP model, one whose config enables fusion such as `clap:laion/clap-htsat-fused`, gave each clip a random vector until the fix in this release, and the embedding cache keeps those vectors under the same model name. If you embedded audio with a fused model before upgrading, delete the cache file, `cache.sqlite` in the workspace (`fewshot cache info` shows its path), and its `-wal` and `-shm` files while nothing is running, so the clips are embedded again. `fewshot cache prune` doesn't help: it keeps the vectors that tasks use. Other models, the CLAP preset included, gave the same vectors before and are unaffected.

A clip's example can be highlighted as a box on its spectrogram, a stretch of the clip over a band of pitches, drawn in the web UI or given with `fewshot example region TASK ID START TOP END BOTTOM`: START and END are shares of the clip's length, TOP and BOTTOM shares of the spectrogram's height (mel scale, 8 kHz at 0 down to 0 Hz at 1), and `0` and `1` keep every pitch; see [labelling.md](labelling.md#highlighting-what-tells-a-class). Window search, crop search for clips, then also hears each clip to predict as 3 half-length windows.

fewshot decodes audio with PyAV. `add` and `import` read `.wav`, `.flac`, `.mp3`, `.ogg`, `.opus`, `.m4a`, `.aac`, `.webm` and `.aiff` files. A clip is cut into windows of the model's length, 10 s for CLAP and 30 s for Whisper, and the windows' vectors are averaged. Clips longer than 5 minutes are embedded from their first 5 minutes. A file with a sample that isn't a number (NaN or infinity, which a 32-bit float WAV can hold) is refused, and samples far past full scale are clipped. A packet FFmpeg can't decode, such as a damaged frame or the tag at the start of a second MP3 joined to the first, is skipped, as players skip it. A file is refused if more than a quarter of the packets read fail, not counting failures in a run that starts with an ID3 tag, which is where a joined MP3's cover art splits into packets. Decoding also stops, refusing the file, once it has read more than 1024 packets plus 3000 for each second of sound they gave, so a file whose first 1024 packets give no sound is refused, and so is a file of packets a few samples long. Common encoders write at most a few hundred packets a second (Opus's shortest frames give 400). The cap admits FLAC's smallest blocks, 16 samples, at up to 48 kHz; at 96 kHz, FLAC blocks of 32 samples or more. A file at the cap takes about 11 s of one core to decode 5 minutes of sound. Cover art splits into about 160 packets per MB, so a joined MP3 is refused for its art only if the art is over about 6 MB plus 6 MB for each second of sound before it.

The audio protocol is the one in [models.md](models.md#how-accuracy-is-measured), run on ESC-50 and on 35 words of Speech Commands. To run it on a folder of `<class>/<clip>` folders:

```bash
fewshot bench ./clips --embedder clap:laion/larger_clap_general --way 0 --query 50 --episodes 3 --shots 1 --shots 16 --names
```
