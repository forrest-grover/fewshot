# Audio

A task holds images or audio files, depending on its embedder. Create it with an audio embedder and it takes audio wherever an image task takes images: uploads, `add`, `import`, the inbox, prediction, URLs, evaluation, `bench` and exports.

```bash
pip install -c constraints.txt -e ".[audio]"      # the Docker image has it already
fewshot create birds --embedder clap:laion/larger_clap_general
fewshot import birds ./recordings                 # ./recordings/<class>/<clip>
```

There are two audio presets. CLAP, `clap:laion/larger_clap_general`, is trained on sounds such as animals, machines and music, and it reads class descriptions and names as text. Whisper small, `whisper:openai/whisper-small`, is a speech model for spoken words and voices, and it reads no text. Pick the one that matches what your classes differ in, and check with `fewshot compare TASK --presets`, which tries both on an audio task. Other `clap:<repo>` and `whisper:<repo>` models work as well.

fewshot decodes audio with PyAV. `add` and `import` read `.wav`, `.flac`, `.mp3`, `.ogg`, `.opus`, `.m4a`, `.aac`, `.webm` and `.aiff` files. A clip is cut into windows of the model's length, 10 s for CLAP and 30 s for Whisper, and the windows' vectors are averaged. Clips longer than 5 minutes are embedded from their first 5 minutes. A packet FFmpeg can't decode, such as a damaged frame or the tag at the start of a second MP3 joined to the first, is skipped, as players skip it. A file is refused if more than a quarter of the packets read fail. Once 1024 packets have failed, that share is checked as each further one fails, and decoding stops at the first point it is passed; a file whose first 1024 packets give no sound is refused too.

The audio protocol is the one in [models.md](models.md#how-accuracy-is-measured), run on ESC-50 and on 35 words of Speech Commands. To run it on a folder of `<class>/<clip>` folders:

```bash
fewshot bench ./clips --embedder clap:laion/larger_clap_general --way 0 --query 50 --episodes 3 --shots 1 --shots 16 --names
```
