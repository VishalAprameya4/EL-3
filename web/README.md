# Laya Router Chat

The local React experience includes a product introduction, a scroll-linked illustration of the routing decision, and a chat console. The chart illustrates the routing steps. The console displays actual results from the project router and Ollama.

From the repository root, install the Python dependency and build the frontend.

```sh
python -m pip install requests==2.33.1
npm --prefix web ci
npm --prefix web run build
python -m app.web_server
```

Open `http://127.0.0.1:8502` for the landing page or `http://127.0.0.1:8502/console` for the chat workspace. For frontend work, keep the Python server running and use `npm --prefix web run dev`.

Live chat needs both Ollama model tags, `qwen2.5:1.5b` and `qwen2.5:7b`, and the team's [router and calibration artifacts](../Notes/laya_training_brief.md). The team router is a top-level `router.py` that provides the [agreed route function](../Notes/interfaces.md#2-router-function). The app reads the [frozen generation configuration](../config/generation.json) and keeps chats in the active tab.

## Artwork and animation

The React Bits Decrypted Text component by David Haz is included under its [upstream license](src/react-bits/LICENSE.md). The hero artwork was generated with built-in ImageGen and is stored at `public/routing-knot.webp`. Motion handles the pointer and scroll transforms. The page respects a visitor's reduced-motion preference.

ImageGen prompt

> Use case: stylized-concept. Create a square hero artwork only for a design-forward local AI routing website, like a premium experimental design studio poster or an electronic music visual. One large sculptural bifurcation or three-way toroidal knot formed from many closely packed parallel strands of precise acid-chartreuse optical fiber and brushed black wire, sweeping diagonally from bottom-left to top-right, with two separated lobes and an unmistakable glossy woven wireframe silhouette. Physically based monochrome studio rendering, sharp lime highlights, deeper green shadows, striking mathematical sculptural form, subtle photographic film grain. All negative space and all four corners must be a uniform near-black (#0c0e09). Compose the bold object almost to the frame edge on upper-right and lower-left but keep the edges naturally fading cleanly to near-black. Art-directed, editorial, tangible and mechanical. No person, no lettering, no logos, no captions, no UI, no borders, no floating glitter, no purple, no blue. The only colors are acid chartreuse and near black. The image will be cropped into a dark editorial layout and supplemented by separate vector animation.
