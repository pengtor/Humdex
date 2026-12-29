import html
import os

import gradio as gr

from music_search_engine.config import AUDIO_DIR
from music_search_engine.engine import SearchEngine
from music_search_engine.preview_audio import default_cache_dir, preview_audio

EXAMPLES = [
    "chill acoustic guitar",
    "aggressive drums",
    "dreamy synths",
    "hip hop beat",
]
MAX_RESULTS = 20


def card_html(result, audio_available=True):
    title = html.escape(result["title"])
    artist = html.escape(result["artist"])
    genre = html.escape(result["genre_top"])
    license_name = html.escape(result["license"])
    audio_line = (
        ""
        if audio_available
        else '<div style="color:#b91c1c;font-size:.9em">Audio unavailable</div>'
    )
    return (
        '<div style="padding-top:6px">'
        f'<div style="font-size:1.05em;font-weight:600">'
        f'{result["rank"]}. {title}</div>'
        f'<div style="opacity:.85">Artist: {artist} &middot; '
        f'Genre: {genre} &middot; Score: {result["score"]:.4f}</div>'
        f'<div style="opacity:.7;font-size:.9em">'
        f'License: {license_name}</div>'
        f"{audio_line}</div>"
    )


def result_updates(results):
    updates = []
    for index in range(MAX_RESULTS):
        if index < len(results):
            result = results[index]
            preview = preview_audio(
                result["path"],
                track_label=result["track_id"],
            )
            updates.append(
                gr.update(
                    value=card_html(result, audio_available=preview is not None),
                    visible=True,
                )
            )
            if preview is not None:
                updates.append(
                    gr.update(value=str(preview), visible=True)
                )
            else:
                updates.append(gr.update(value=None, visible=False))
        else:
            updates.append(gr.update(value="", visible=False))
            updates.append(gr.update(value=None, visible=False))
    return tuple(updates)


def make_search_fn(engines):
    def search(query, top_k, setup_name):
        query = (query or "").strip()
        if not query:
            return result_updates([])
        results = engines[setup_name].search(query, int(top_k))
        return result_updates(results)

    return search


def make_example_fn(engines, example):
    search = make_search_fn(engines)

    def run_example(top_k, setup_name):
        return (example, *search(example, top_k, setup_name))

    return run_example


def build_demo(engines):
    search = make_search_fn(engines)

    with gr.Blocks(title="Humdex") as demo:
        gr.Markdown(
            "# Humdex\n"
            "Text-to-music search over FMA small. Type a description and "
            "listen to the closest tracks."
        )
        with gr.Row():
            query = gr.Textbox(
                label="Describe the music",
                placeholder="e.g. dreamy synths",
                scale=4,
            )
            setup = gr.Radio(
                choices=["best", "baseline"],
                value="best",
                label="Setup",
                scale=1,
            )
        with gr.Row():
            top_k = gr.Slider(
                minimum=5,
                maximum=MAX_RESULTS,
                value=10,
                step=1,
                label="Number of results",
            )
            search_button = gr.Button("Search", variant="primary")
        with gr.Row():
            example_buttons = [gr.Button(example, size="sm") for example in EXAMPLES]

        result_components = []
        for _ in range(MAX_RESULTS):
            info = gr.Markdown(visible=False)
            audio = gr.Audio(
                type="filepath",
                label="Audio",
                show_label=False,
                interactive=False,
                visible=False,
            )
            result_components.extend([info, audio])

        search_button.click(
            fn=search,
            inputs=[query, top_k, setup],
            outputs=result_components,
        )
        query.submit(
            fn=search,
            inputs=[query, top_k, setup],
            outputs=result_components,
        )
        for button, example in zip(example_buttons, EXAMPLES):
            button.click(
                fn=make_example_fn(engines, example),
                inputs=[top_k, setup],
                outputs=[query, *result_components],
            )

    return demo


def main():
    engines = {name: SearchEngine(name) for name in ("best", "baseline")}
    demo = build_demo(engines)
    port = int(
        os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860"))
    )
    server_name = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    demo.queue(default_concurrency_limit=1).launch(
        server_name=server_name,
        server_port=port,
        allowed_paths=[
            str(AUDIO_DIR.resolve()),
            str(default_cache_dir().resolve()),
        ],
        show_error=True,
    )


if __name__ == "__main__":
    main()
