```

██████╗ ██████╗ ███████╗██████╗ ██╗ ██████╗████████╗     ██╗ ██████╗ ███╗   ██╗
██╔══██╗██╔══██╗██╔════╝██╔══██╗██║██╔════╝╚══██╔══╝     ██║██╔═══██╗████╗  ██║
██████╔╝██████╔╝█████╗  ██║  ██║██║██║        ██║        ██║██║   ██║██╔██╗ ██║
██╔═══╝ ██╔══██╗██╔══╝  ██║  ██║██║██║        ██║        ██║██║   ██║██║╚██╗██║
██║     ██║  ██║███████╗██████╔╝██║╚██████╗   ██║███████╗██║╚██████╔╝██║ ╚████║
╚═╝     ╚═╝  ╚═╝╚══════╝╚═════╝ ╚═╝ ╚═════╝   ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝

```


<div align="center">

**An AI inference engine for Scratch and TurboWarp.**

[![Version](https://img.shields.io/badge/version-1.7.5-blue?style=for-the-badge)](https://github.com/Bentolamb/Predict_ion)

[![Platform](https://img.shields.io/badge/platform-TurboWarp-orange?style=for-the-badge)](https://turbowarp.org/)

[![Model](https://img.shields.io/badge/model-Qwen3--0.6B-green?style=for-the-badge)](https://huggingface.co/Qwen)

[**Try Predict_ion**](https://bentolamb.github.io/predict_ion/) · [**Discord Community**](https://discord.com/invite/t8bn7e8ekD)

<img width="800" height="449" alt="gif" src="https://github.com/user-attachments/assets/22bf698c-805b-4cc9-8cb2-796bff8b71fe" />

</div>

---

# What is Predict_ion?

Predict_ion is a TurboWarp project that runs an AI called **Kit**, based on Qwen3-0.6B.

It brings AI inference into a Scratch-based environment, allowing you to interact with a language model directly through your browser.

You can chat with Kit, experiment with generation parameters, work with code-related prompts and much more.

# Run it yourself

**Easiest, no install (Windows .exe, Mac .app or a single .html):**

1. Download `Predict_ion.sb3` from this repo (or the release).
2. Open the [TurboWarp Packager](https://packager.turbowarp.org/), choose that file, and click Package.
3. Download the result and open it.

Kit downloads its weights (about 1.3 GB) from Hugging Face on the first launch and keeps them in the browser/app storage, so later launches work offline. The first launch needs the internet.

**From source:** download the ZIP, then double-click `start.bat` (Windows) or run `./start.sh` (Mac/Linux). This needs Python 3 or Node.js. Opening `index.html` directly does not work (browsers block it).

`tools/make_sb3.py` rebuilds `Predict_ion.sb3` from `assets/`.

# Features

- **Local inference:** Run Kit in your browser.

- **Lightweight model:** Powered by Qwen3-0.6B.

- **Generation:** Adjust parameters to change how Kit responds.

- **Markdown support:** Responses can contain formatted Markdown.

- **LaTeX support:** Display expressions.

- **TurboWarp integration:** Built using the TurboWarp environment.

- **Continuous development:** Regular updates, improvements and new features.

# How can I use it?

There are currently two ways to run Predict_ion.

### 1. GitHub Pages (Recommended)

The way to get started is through the hosted version:

**[Open Predict_ion](https://bentolamb.github.io/predict_ion/)**

No manual setup is required. Just open the page. Start using Kit.

### 2. Run from source

You can also download the repositorys source code:

1. Open this repository.

2. Click **Code → Download ZIP**.

3. Extract the downloaded folder.

4. Open the `HTML` file inside the project folder.

*But*, there's a catch with running from the source: You need to be connected to the internet when the project starts, so that the weights can be downloaded!
Sorry for the ones who wanted to run it locally. 2.0.0 will fix that!

**Note:** Predict_ion does not currently have a downloadable installer or application. Downloading the source code and running its HTML file is the alternative to using GitHub Pages.

# Meet Kit

Kit is the AI assistant powering Predict_ion.

It uses Qwen3-0.6B, a small language model designed to make lightweight inference possible.

Kit is designed to be helpful, conversational and capable of handling a variety of tasks.

# Releases

Predict_ion follows a versioned release system:

v#.@.%

*#*: Major version
*@*: Small additions or a bunch of bug fixes
*%*: Bug fixes or other very small fixes

New releases bring improvements, fixes and new features.

# Roadmap

Predict_ion is actively. Theres plenty more planned.

Some of the planned improvements include:

- Improved memory and conversation handling.

- More capable code-related features.

- A code mode.

- Improved interface and user experience.

- Further inference optimizations.

- More customization options.

The project will continue evolving as development progresses.

# Community

Have questions, suggestions or just want to follow development? Feel free to join our Discord server:

**[Discord Invite Link: Official Predict_ion Server](https://discord.com/invite/t8bn7e8ekD)**

# Contributing

Suggestions, bug reports and ideas are always welcome!

If you find a bug or have an idea for a feature, feel free to open an issue on GitHub or discuss it in the Discord server.

# Credits

- **Creator & Developer:** Bento

- **Language Model:** Qwen3-0.6B by Alibaba Cloud

- **Environment:** TurboWarp

- **Community:** Predict_ion Discord members
